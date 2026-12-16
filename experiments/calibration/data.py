"""CIFAR-10 loading from the official python-pickle tarball, with checksum verification.

No torchvision: the tarball is read with ``tarfile`` + ``pickle`` directly. The tarball is
treated as untrusted input; only the six expected batch members are unpickled, and only after
its MD5 matches the value published at https://www.cs.toronto.edu/~kriz/cifar.html.
"""
from __future__ import annotations

import hashlib
import pickle
import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CIFAR10_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
CIFAR10_MD5 = "c58f30108f718f92721af3b95e74349a"
CIFAR10_FILENAME = "cifar-10-python.tar.gz"
TRAIN_MEMBERS = tuple(f"cifar-10-batches-py/data_batch_{i}" for i in range(1, 6))
TEST_MEMBER = "cifar-10-batches-py/test_batch"
CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")
# Per-channel statistics of the CIFAR-10 training set, used only for input normalisation.
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)


class ChecksumError(RuntimeError):
    """Raised when a downloaded file does not match its published checksum."""


def file_digest(path: Path, algorithm: str) -> str:
    h = hashlib.new(algorithm)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_md5(path: Path, expected: str = CIFAR10_MD5) -> str:
    """Return the file's sha256 if its MD5 equals ``expected``; raise ChecksumError otherwise."""
    got = file_digest(path, "md5")
    if got != expected:
        raise ChecksumError(f"{path}: md5 {got} != published {expected}")
    return file_digest(path, "sha256")


def ensure_tarball(cache_dir: Path, download: bool = True) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / CIFAR10_FILENAME
    if not path.exists():
        if not download:
            raise FileNotFoundError(path)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(CIFAR10_URL, tmp)  # noqa: S310 - fixed https URL
        tmp.replace(path)
    return path


@dataclass(frozen=True)
class Cifar10:
    x_train: np.ndarray  # uint8, (N, 32, 32, 3)
    y_train: np.ndarray  # int64, (N,)
    x_test: np.ndarray
    y_test: np.ndarray
    sha256: str
    md5: str


def _decode(blob: bytes) -> tuple[np.ndarray, np.ndarray]:
    d = pickle.loads(blob, encoding="bytes")  # noqa: S301 - md5-verified official tarball
    x = np.asarray(d[b"data"], dtype=np.uint8).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    y = np.asarray(d[b"labels"], dtype=np.int64)
    return np.ascontiguousarray(x), y


def load_cifar10(cache_dir: Path, download: bool = True) -> Cifar10:
    path = ensure_tarball(cache_dir, download)
    sha = verify_md5(path)
    parts: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    with tarfile.open(path, "r:gz") as tar:
        for name in (*TRAIN_MEMBERS, TEST_MEMBER):
            member = tar.getmember(name)
            f = tar.extractfile(member)
            if f is None:
                raise ChecksumError(f"missing member {name}")
            parts[name] = _decode(f.read())
    x_train = np.concatenate([parts[n][0] for n in TRAIN_MEMBERS])
    y_train = np.concatenate([parts[n][1] for n in TRAIN_MEMBERS])
    x_test, y_test = parts[TEST_MEMBER]
    if x_train.shape != (50000, 32, 32, 3) or x_test.shape != (10000, 32, 32, 3):
        raise ChecksumError("unexpected CIFAR-10 shapes")
    return Cifar10(x_train, y_train, x_test, y_test, sha, CIFAR10_MD5)


def split_train_val(n: int, n_val: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Fixed-seed permutation split; returns sorted (train_idx, val_idx)."""
    if not 0 < n_val < n:
        raise ValueError("n_val must be in (0, n)")
    perm = np.random.default_rng(seed).permutation(n)
    return np.sort(perm[n_val:]), np.sort(perm[:n_val])


def to_tensor_batch(x_uint8: np.ndarray):  # -> torch.Tensor (lazy import keeps module torch-free)
    import torch

    x = torch.from_numpy(x_uint8).permute(0, 3, 1, 2).float().div_(255.0)
    mean = torch.tensor(MEAN).view(1, 3, 1, 1)
    std = torch.tensor(STD).view(1, 3, 1, 1)
    return ((x - mean) / std).contiguous(memory_format=torch.channels_last)
