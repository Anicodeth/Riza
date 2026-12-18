"""Append-only, content-addressed experiment registry.

Every experiment run, successful or not, produces one immutable JSON record:

    experiments/runs/<date>/<experiment_id>-<sha256[:16]>.json

and one line in ``experiments/registry.jsonl``. The file name embeds the hash of the
file's own bytes, records are never overwritten, and ``python -m lab verify`` re-hashes
every listed artifact. Each index line is also linked into a SHA-256 hash chain in
``experiments/registry.chain.jsonl``, so an edited, removed or reordered line, or a line
appended around this module, is detected. Standard library only.

Usage::

    from lab import registry

    with registry.run("EXP-003", hypothesis="R-001", sources=["guo2017"],
                      config={"lr": 0.1}, seeds=[11, 23],
                      datasets=[registry.Dataset("cifar10", "1.0", "<sha256>")],
                      packages=["torch"]) as run:
        run.log_metric("nll", 0.41, seed=11, split="test")
        run.note_failure("seed 23 diverged at step 900")
"""
from __future__ import annotations

import dataclasses
import datetime as dt
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import re
import subprocess
import sys
import time
import traceback
import tracemalloc
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Literal, Mapping, Sequence

from . import __version__
from .io import ROOT

SCHEMA = "riza.run/1"
INDEX = Path("experiments") / "registry.jsonl"
CHAIN = Path("experiments") / "registry.chain.jsonl"
CHAIN_SCHEMA = "riza.registry-chain/1"
RUNS = Path("experiments") / "runs"
Status = Literal["completed", "failed", "partial"]
STATUSES: frozenset[str] = frozenset({"completed", "failed", "partial"})
_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


def canonical_bytes(data: Any) -> bytes:
    """The exact serialization written to disk (and therefore hashed)."""
    text = json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
    return (text + "\n").encode("utf-8")


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


@dataclasses.dataclass(frozen=True)
class Dataset:
    """A dataset reference. ``sha256`` is the digest of the exact bytes used."""
    name: str
    version: str
    sha256: str

    def validate(self) -> None:
        if not self.name or not self.version:
            raise ValueError("dataset name and version required")
        if not _HEX64.match(self.sha256):
            raise ValueError(f"dataset {self.name!r}: sha256 must be 64 lowercase hex chars")

    @classmethod
    def from_file(cls, path: Path, name: str, version: str) -> "Dataset":
        digest = hashlib.sha256()
        with Path(path).open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                digest.update(chunk)
        return cls(name, version, digest.hexdigest())

    @classmethod
    def coerce(cls, value: "Dataset | Mapping[str, str]") -> "Dataset":
        d = value if isinstance(value, Dataset) else cls(**dict(value))
        d.validate()
        return d


@dataclasses.dataclass(frozen=True)
class GitState:
    commit: str
    dirty: bool | None


def git_state(cwd: Path = ROOT) -> GitState:
    """HEAD commit and whether tracked files differ from it. ``unknown`` without git."""
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True,
                              text=True, timeout=10)
        if head.returncode != 0:
            return GitState("unknown", None)
        # The registry's own outputs are excluded, so a run does not mark later runs dirty.
        status = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--", ":(top)",
                                 f":(top,exclude){INDEX.as_posix()}", f":(top,exclude){RUNS.as_posix()}"],
                                cwd=cwd, capture_output=True, text=True, timeout=10)
        dirty = bool(status.stdout.strip()) if status.returncode == 0 else None
        return GitState(head.stdout.strip(), dirty)
    except (OSError, subprocess.SubprocessError):
        return GitState("unknown", None)


def environment(packages: Sequence[str] = ()) -> dict[str, Any]:
    versions: dict[str, str | None] = {}
    for name in packages:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {"python": platform.python_version(), "implementation": platform.python_implementation(),
            "platform": platform.platform(), "system": platform.system(),
            "machine": platform.machine(), "lab_version": __version__, "packages": versions}


def _windows_peak_working_set() -> int | None:
    """Process peak working set via psapi (stdlib ctypes); None when unavailable."""
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

        counters = Counters()
        counters.cb = ctypes.sizeof(Counters)
        psapi = ctypes.WinDLL("psapi")
        kernel32 = ctypes.WinDLL("kernel32")
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        if psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            return int(counters.PeakWorkingSetSize)
    except (OSError, AttributeError, ValueError):
        pass
    return None


MemoryMode = Literal["auto", "tracemalloc", "off"]


class _MemoryProbe:
    """Peak memory, cheapest reliable source first.

    ``auto``: ``resource`` max RSS (POSIX) -> psapi peak working set (Windows) -> ``tracemalloc``.
    The first two are process-lifetime peaks (an upper bound for the run) with no overhead;
    ``tracemalloc`` is scoped to the run but counts Python heap allocations only and slows
    allocation-heavy code several-fold, so it is used only when nothing else is available
    or when requested explicitly with ``memory="tracemalloc"``.
    """

    def __init__(self, mode: MemoryMode) -> None:
        if mode not in ("auto", "tracemalloc", "off"):
            raise ValueError("memory must be 'auto', 'tracemalloc' or 'off'")
        self.mode = mode
        self.kind = "off"
        self.started_tracemalloc = False
        self.source = "disabled"

    def start(self) -> None:
        if self.mode == "off":
            return
        if self.mode == "auto":
            try:
                import resource  # noqa: F401  (POSIX only)
                self.kind, self.source = "resource", "resource.getrusage(RUSAGE_SELF).ru_maxrss; process lifetime peak"
                return
            except ImportError:
                pass
            if _windows_peak_working_set() is not None:
                self.kind, self.source = "psapi", "GetProcessMemoryInfo PeakWorkingSetSize; process lifetime peak"
                return
        if not tracemalloc.is_tracing():
            tracemalloc.start()
            self.started_tracemalloc = True
        tracemalloc.reset_peak()
        self.kind, self.source = "tracemalloc", "tracemalloc peak during run; Python heap allocations only"

    def stop(self) -> int | None:
        if self.kind == "resource":
            import resource
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            return int(peak if sys.platform == "darwin" else peak * 1024)
        if self.kind == "psapi":
            return _windows_peak_working_set()
        if self.kind == "tracemalloc":
            peak = tracemalloc.get_traced_memory()[1]
            if self.started_tracemalloc:
                tracemalloc.stop()
            return int(peak)
        return None


def _check_summary(value: Any, what: str) -> None:
    """Uncertainty summaries: finite reals, ints, strings, None, and lists/dicts of those."""
    if value is None or isinstance(value, str):
        return
    if isinstance(value, bool):
        raise ValueError(f"{what} must not be a boolean")
    if isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"{what} must be finite")
        return
    if isinstance(value, (list, tuple)):
        for i, v in enumerate(value):
            _check_summary(v, f"{what}[{i}]")
        return
    if isinstance(value, dict):
        for k, v in value.items():
            if not isinstance(k, str):
                raise ValueError(f"{what}: keys must be strings")
            _check_summary(v, f"{what}.{k}")
        return
    raise ValueError(f"{what} has unsupported type {type(value).__name__}")


def _jsonable(value: Any) -> Any:
    """Last-resort conversion used only when a record would otherwise fail to serialize."""
    if isinstance(value, float) and not math.isfinite(value):
        return repr(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_jsonable(v) for v in value]
    return repr(value)


def _finite(value: Any, what: str) -> float | int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{what} must be a real number")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{what} must be finite; use note_failure for diverged runs")
    return value


class Run:
    """Mutable builder for one run. Fields may be refined inside the ``with`` block."""

    def __init__(self, experiment_id: str, *, hypothesis: str | None, open_problems: Sequence[str],
                 sources: Sequence[str], config: Mapping[str, Any] | None, seeds: Sequence[int],
                 datasets: Sequence[Dataset | Mapping[str, str]], packages: Sequence[str],
                 title: str = "") -> None:
        if not _ID.match(experiment_id):
            raise ValueError("experiment id must match " + _ID.pattern)
        self.experiment_id = experiment_id
        self.title = title
        self.hypothesis = hypothesis
        self.open_problems = list(open_problems)
        self.sources = list(sources)
        self.config: dict[str, Any] = dict(config or {})
        self.seeds = list(seeds)
        self.datasets = [Dataset.coerce(d) for d in datasets]
        self.packages = list(packages)
        self.metrics: list[dict[str, Any]] = []
        self.uncertainty: dict[str, Any] = {}
        self.failures: list[dict[str, Any]] = []
        self.limitations: list[str] = []
        self.result: Any = None
        self.forced_status: Status | None = None
        self.record: dict[str, Any] | None = None
        self.path: Path | None = None
        self.sha256: str | None = None

    def log_metric(self, name: str, value: float, *, seed: int | None = None, split: str | None = None,
                   step: int | None = None, **labels: Any) -> None:
        entry: dict[str, Any] = {"name": name, "value": _finite(value, f"metric {name!r}")}
        for key, val in (("seed", seed), ("split", split), ("step", step)):
            if val is not None:
                entry[key] = val
        entry.update(labels)
        self.metrics.append(entry)

    def set_uncertainty(self, name: str, **summary: Any) -> None:
        """E.g. ``set_uncertainty("nll", mean=.., sd=.., n=5, method="sd across seeds")``.

        Values must be finite reals, ints, strings or None (or lists/dicts of those); anything
        else raises ValueError immediately, inside the ``with`` block, so the run is recorded
        as failed rather than breaking serialization at exit.
        """
        _check_summary(summary, f"uncertainty {name!r}")
        self.uncertainty[name] = summary

    def note_failure(self, message: str, *, seed: int | None = None, kind: str = "note") -> None:
        """Record a non-fatal failure; a run with failures but no exception is ``partial``."""
        entry: dict[str, Any] = {"kind": kind, "message": str(message)}
        if seed is not None:
            entry["seed"] = seed
        self.failures.append(entry)

    def add_limitation(self, text: str) -> None:
        self.limitations.append(text)

    def attach_result(self, payload: Any) -> None:
        """Attach the experiment's full structured result (stored verbatim)."""
        self.result = payload

    def mark_partial(self, reason: str) -> None:
        self.forced_status = "partial"
        self.note_failure(reason, kind="partial")


class Registry:
    """Registry rooted at ``root`` (the repository, or a staging output directory)."""

    def __init__(self, root: Path = ROOT, *, code_root: Path = ROOT) -> None:
        self.root = Path(root).resolve()
        self.code_root = code_root

    @property
    def index_path(self) -> Path:
        return self.root / INDEX

    def git(self) -> GitState:
        """Current commit and dirty flag; sampled fresh on every call (no caching)."""
        return git_state(self.code_root)

    @contextmanager
    def run(self, experiment_id: str, *, hypothesis: str | None = None,
            open_problems: Sequence[str] = (), sources: Sequence[str] = (),
            config: Mapping[str, Any] | None = None, seeds: Sequence[int] = (),
            datasets: Sequence[Dataset | Mapping[str, str]] = (), packages: Sequence[str] = (),
            title: str = "", day: str | None = None, memory: MemoryMode = "auto") -> Iterator[Run]:
        run = Run(experiment_id, hypothesis=hypothesis, open_problems=open_problems, sources=sources,
                  config=config, seeds=seeds, datasets=datasets, packages=packages, title=title)
        day = day or dt.date.today().isoformat()
        dt.date.fromisoformat(day)
        started = _now()
        git = self.git()  # sampled at entry: the state the run's code was loaded from
        probe = _MemoryProbe(memory)
        probe.start()
        t0 = time.perf_counter()
        try:
            yield run
        except GeneratorExit:
            raise
        except BaseException as exc:
            wall = time.perf_counter() - t0
            run.failures.append({"kind": "exception", "type": type(exc).__name__, "message": str(exc),
                                 "traceback": traceback.format_exc(limit=20)})
            try:
                self._commit(run, "failed", git, day, started, wall, probe.stop(), probe.source)
            except Exception as commit_exc:  # never mask the experiment's own exception
                exc.add_note(f"lab.registry: {commit_exc}")
            raise
        wall = time.perf_counter() - t0
        status: Status = run.forced_status or ("partial" if run.failures else "completed")
        self._commit(run, status, git, day, started, wall, probe.stop(), probe.source)

    def _commit(self, run: Run, status: Status, git: GitState, day: str, started: str, wall: float,
                peak: int | None, peak_source: str) -> None:
        record = {
            "schema": SCHEMA, "run_uuid": uuid.uuid4().hex,
            "experiment_id": run.experiment_id, "title": run.title,
            "hypothesis": run.hypothesis, "open_problems": run.open_problems, "sources": run.sources,
            "git": {"commit": git.commit, "dirty": git.dirty},
            "environment": environment(run.packages),
            "datasets": [dataclasses.asdict(d) for d in run.datasets],
            "config": run.config, "seeds": run.seeds,
            "metrics": run.metrics, "uncertainty": run.uncertainty,
            "resources": {"wall_time_s": round(wall, 6), "peak_memory_bytes": peak,
                          "peak_memory_source": peak_source},
            "status": status, "failures": run.failures, "limitations": run.limitations,
            "started_at": started, "finished_at": _now(), "result": run.result,
        }
        serialization_error: ValueError | TypeError | None = None
        try:
            data = canonical_bytes(record)
        except (ValueError, TypeError) as e:
            # E.g. NaN in config or a non-JSON object in the result: keep the evidence, mark it failed.
            serialization_error = e
            record["status"] = status = "failed"
            record["failures"] = list(record["failures"]) + [
                {"kind": "serialization", "type": type(e).__name__, "message": str(e)}]
            record = _jsonable(record)
            data = canonical_bytes(record)
        digest = hashlib.sha256(data).hexdigest()
        rel = RUNS / day / f"{run.experiment_id}-{digest[:16]}.json"
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        # "xb" refuses to overwrite: an identical record already on disk is an error, not a no-op.
        with path.open("xb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        self._append({"id": run.experiment_id, "path": rel.as_posix(), "sha256": digest,
                      "status": status, "commit": git.commit, "created_at": record["finished_at"]})
        run.record, run.path, run.sha256 = record, path, digest
        if serialization_error is not None:
            raise ValueError("run recorded as failed: record was not JSON-serializable "
                             f"({serialization_error})") from serialization_error

    def _append(self, entry: Mapping[str, Any]) -> None:
        """Append one index line, then extend the hash chain over it (docs/registry.md)."""
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        before = len(_lines(self.index_path))
        if before == 0 and not self.chain_path.exists():
            # A fresh registry (staging, tests) starts its chain at an empty genesis.
            self._write_chain([genesis_link([], _now())], create=True)
        head = self._chain_head()
        line = json.dumps(entry, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
        with self.index_path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())
        # Extend the chain only if it already covered every earlier line. A line appended
        # without this method (a hand edit, `cat >>`) stays unchained, and so does every
        # later line, until a reviewed `python -m lab chain sync`; verify reports the gap.
        if head is not None and head[0] == before:
            self._write_chain([next_link(head[1], before + 1, line.rstrip("\n").encode("utf-8"))])

    def entries(self) -> list[dict[str, Any]]:
        if not self.index_path.exists():
            return []
        out = []
        for n, line in enumerate(self.index_path.read_text(encoding="utf-8").splitlines(), 1):
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError as e:
                    raise ValueError(f"{INDEX}:{n}: invalid JSON ({e.msg})") from e
        return out

    def register_existing(self, path: Path, *, status: Status, commit: str, created_at: str,
                          note: str = "backfilled") -> dict[str, Any]:
        """Index an artifact written before the registry existed (no rewrite of its bytes)."""
        path = Path(path).resolve()
        rel = path.relative_to(self.root).as_posix()
        if any(e.get("path") == rel for e in self.entries()):
            raise FileExistsError(f"{rel} already registered")
        if status not in STATUSES:
            raise ValueError("invalid status")
        data = json.loads(path.read_text(encoding="utf-8"))
        entry = {"id": data.get("experiment_id") or data["id"], "path": rel,
                 "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "status": status,
                 "commit": commit, "created_at": created_at, "note": note}
        self._append(entry)
        return entry

    # --- hash chain over the index (tamper evidence for experiments/registry.jsonl) ---

    @property
    def chain_path(self) -> Path:
        return self.root / CHAIN

    def chain(self) -> list[dict[str, Any]]:
        if not self.chain_path.exists():
            return []
        out = []
        for n, line in enumerate(self.chain_path.read_text(encoding="utf-8").splitlines(), 1):
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError as e:
                    raise ValueError(f"{CHAIN.as_posix()}:{n}: invalid JSON ({e.msg})") from e
        return out

    def _chain_head(self) -> tuple[int, str] | None:
        """(last chained index line number, its chain hash), or None without a usable chain."""
        try:
            links = self.chain()
        except ValueError:
            return None
        if not links or not isinstance(links[-1].get("n"), int) or not isinstance(links[-1].get("chain"), str):
            return None
        return links[-1]["n"], links[-1]["chain"]

    def _write_chain(self, links: Sequence[Mapping[str, Any]], *, create: bool = False) -> None:
        self.chain_path.parent.mkdir(parents=True, exist_ok=True)
        text = "".join(json.dumps(link, sort_keys=True) + "\n" for link in links)
        with self.chain_path.open("x" if create else "a", encoding="utf-8", newline="\n") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())

    def chain_init(self) -> dict[str, Any]:
        """One-time genesis anchored at the current tail of an existing index (no line is rewritten)."""
        if self.chain_path.exists():
            raise FileExistsError(f"{CHAIN.as_posix()} already exists")
        link = genesis_link(_lines(self.index_path), _now())
        self._write_chain([link], create=True)
        return link

    def verify_chain(self) -> tuple[list[str], list[int]]:
        """(problems, unchained index line numbers). The index is checked byte for byte."""
        chain_name, index_name = CHAIN.as_posix(), INDEX.as_posix()
        lines = _lines(self.index_path)
        if not self.chain_path.exists():
            if not lines:
                return [], []
            return [f"{chain_name}: missing; run `python -m lab chain init` once to anchor the existing index"], []
        try:
            links = self.chain()
        except ValueError as e:
            return [str(e)], []
        if not links or links[0].get("kind") != "genesis" or links[0].get("schema") != CHAIN_SCHEMA:
            return [f"{chain_name}: first line must be a {CHAIN_SCHEMA} genesis"], []
        g = links[0]
        n0 = g.get("n")
        if not isinstance(n0, int) or isinstance(n0, bool) or n0 < 0 or n0 > len(lines):
            return [f"{chain_name}: genesis anchors {n0!r} lines but the index has {len(lines)} (index truncated?)"], []
        expected = genesis_link(lines[:n0], str(g.get("created_at", "")))
        if g.get("anchor_sha256") != expected["anchor_sha256"]:
            return [f"{index_name}: lines 1-{n0} differ from the genesis anchor (pre-chain lines were edited)"], []
        if g.get("chain") != expected["chain"]:
            return [f"{chain_name}: genesis chain hash is wrong"], []
        prev = g["chain"]
        for i, link in enumerate(links[1:], 1):
            n = n0 + i
            if link.get("kind") != "link" or link.get("n") != n:
                return [f"{chain_name}:{i + 1}: expected a link for index line {n}, "
                        f"found {link.get('kind')!r} n={link.get('n')!r}"], []
            if n > len(lines):
                return [f"{index_name}: line {n} is chained but missing (index truncated)"], []
            want = next_link(prev, n, lines[n - 1])
            if link.get("prev") != prev:
                return [f"{chain_name}:{i + 1}: prev does not match the previous link (chain spliced)"], []
            if link.get("line_sha256") != want["line_sha256"]:
                return [f"{index_name}: line {n} differs from its chained hash "
                        "(edited, reordered, or merged out of order)"], []
            if link.get("chain") != want["chain"]:
                return [f"{chain_name}:{i + 1}: chain hash is wrong"], []
            prev = link["chain"]
        last = n0 + len(links) - 1
        unchained = list(range(last + 1, len(lines) + 1))
        if unchained:
            return [f"{index_name}: lines {unchained[0]}-{unchained[-1]} are not in the hash chain "
                    "(appended without lab.registry); after review run `python -m lab chain sync`"], unchained
        return [], []

    def chain_head(self) -> dict[str, Any] | None:
        """The last link (genesis included); quote its ``chain`` value to anchor the state externally."""
        links = self.chain()
        return links[-1] if links else None

    def chain_sync(self) -> int:
        """Chain index lines that were appended outside ``_append`` (e.g. a union merge).

        Refuses unless every existing link verifies, so it can only extend the chain, never
        rewrite it. Returns the number of links added.
        """
        if not self.chain_path.exists():
            raise FileNotFoundError(f"{CHAIN.as_posix()} missing; run `python -m lab chain init` first")
        problems, unchained = self.verify_chain()
        if problems and not unchained:
            raise ValueError("; ".join(problems))
        head = self._chain_head()
        if head is None:
            raise ValueError(f"{CHAIN.as_posix()}: unreadable head")
        lines = _lines(self.index_path)
        prev, links = head[1], []
        for n in unchained:
            links.append(next_link(prev, n, lines[n - 1]))
            prev = links[-1]["chain"]
        if links:
            self._write_chain(links)
        return len(links)

    def verify(self) -> list[str]:
        """Return a list of problems; empty means every listed artifact matches its hash and
        the index matches its hash chain."""
        problems: list[str] = []
        try:
            entries = self.entries()
        except ValueError as e:
            return [str(e)]
        problems.extend(self.verify_chain()[0])
        seen: set[str] = set()
        for e in entries:
            missing = {"id", "path", "sha256", "status", "commit", "created_at"} - set(e)
            if missing:
                problems.append(f"entry {e.get('path')!r}: missing fields {sorted(missing)}")
                continue
            rel = e["path"]
            if rel in seen:
                problems.append(f"{rel}: registered more than once")
            seen.add(rel)
            if e["status"] not in STATUSES:
                problems.append(f"{rel}: invalid status {e['status']!r}")
            target = (self.root / rel).resolve()
            if self.root not in target.parents:
                problems.append(f"{rel}: path escapes registry root")
                continue
            if not target.is_file():
                problems.append(f"{rel}: missing")
                continue
            actual = hashlib.sha256(target.read_bytes()).hexdigest()
            if actual != e["sha256"]:
                problems.append(f"{rel}: sha256 mismatch (recorded {e['sha256'][:16]}, actual {actual[:16]})")
            elif "note" not in e and not target.stem.endswith("-" + actual[:16]):
                problems.append(f"{rel}: file name does not embed its content hash")
        return problems

    def orphans(self) -> list[str]:
        """Run files on disk that no registry line references (reported, not fatal)."""
        listed = {e.get("path") for e in self.entries()}
        runs = self.root / RUNS
        if not runs.exists():
            return []
        return sorted(p.relative_to(self.root).as_posix() for p in runs.rglob("*.json")
                      if p.relative_to(self.root).as_posix() not in listed)


def _lines(path: Path) -> list[bytes]:
    """Index lines as raw bytes without their LF: the exact bytes the chain hashes."""
    if not path.exists():
        return []
    lines = path.read_bytes().split(b"\n")
    if lines and lines[-1] == b"":
        lines.pop()
    return lines


def _h(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def genesis_link(prefix: Sequence[bytes], created_at: str) -> dict[str, Any]:
    """First chain line: anchors the bytes of the index lines that predate the chain."""
    anchor = hashlib.sha256(b"".join(line + b"\n" for line in prefix)).hexdigest()
    n = len(prefix)
    return {"kind": "genesis", "schema": CHAIN_SCHEMA, "n": n, "anchor_sha256": anchor,
            "created_at": created_at, "chain": _h(f"{CHAIN_SCHEMA}|genesis|{n}|{anchor}")}


def next_link(prev: str, n: int, line: bytes) -> dict[str, Any]:
    """Link for index line ``n`` (1-based): chain = sha256(prev|n|sha256(line bytes))."""
    line_sha = hashlib.sha256(line).hexdigest()
    return {"kind": "link", "n": n, "line_sha256": line_sha, "prev": prev,
            "chain": _h(f"{prev}|{n}|{line_sha}")}


_default = Registry()


def run(experiment_id: str, **kwargs: Any):
    """Module-level shortcut: ``with registry.run(...) as run`` on the repository registry."""
    return _default.run(experiment_id, **kwargs)
