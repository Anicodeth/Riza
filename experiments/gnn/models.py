"""Pure-torch GNN models (no torch_geometric).

Every model's ``forward`` returns ``(logits, representation)`` where ``representation`` is the
node embedding fed to the final classification layer. EXP-005 measures collapse on it.
"""
from __future__ import annotations

import math

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .data import Graph


# --------------------------------------------------------------------------- graph operators
def row_normalize(x: np.ndarray) -> np.ndarray:
    """Kipf's ``preprocess_features``: divide each row by its sum (zero rows stay zero)."""
    s = x.sum(1, keepdims=True)
    inv = np.divide(1.0, s, out=np.zeros_like(s), where=s != 0)
    return (x * inv).astype(np.float32)


class SparseOp:
    """A constant sparse matrix used as ``A @ X`` inside autograd graphs.

    torch's CPU sparse kernels were 5-20x slower than scipy here (e.g. 90 ms vs 12 ms for the
    Pubmed feature matmul), so products are computed with scipy CSR in float32 and the
    backward pass uses a precomputed transpose (``grad_X = A^T @ grad``). ``with_values``
    reuses the sparsity pattern, which is how input-feature dropout is applied.
    """

    def __init__(self, m: sp.spmatrix):
        m = sp.csr_matrix(m, dtype=np.float32)
        m.sum_duplicates()
        m.sort_indices()
        self.shape = m.shape
        self.indptr, self.indices, self.data = m.indptr, m.indices, m.data
        order = sp.csr_matrix((np.arange(1, m.nnz + 1, dtype=np.int64), m.indices, m.indptr),
                              shape=m.shape).T.tocsr()
        order.sort_indices()
        self.t_indptr, self.t_indices = order.indptr, order.indices
        self.t_perm = order.data - 1

    def with_values(self, data: np.ndarray) -> "SparseOp":
        out = object.__new__(SparseOp)
        out.__dict__.update(self.__dict__)
        out.data = data.astype(np.float32, copy=False)
        return out

    def csr(self) -> sp.csr_matrix:
        return sp.csr_matrix((self.data, self.indices, self.indptr), shape=self.shape, copy=False)

    def csr_t(self) -> sp.csr_matrix:
        return sp.csr_matrix((self.data[self.t_perm], self.t_indices, self.t_indptr),
                             shape=self.shape[::-1], copy=False)

    def mm(self, x: Tensor) -> Tensor:
        return _SpMM.apply(x, self)

    def to_dense(self) -> np.ndarray:
        return self.csr().toarray()


class _SpMM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, op: SparseOp) -> Tensor:  # noqa: D102
        ctx.op = op
        return torch.from_numpy(np.ascontiguousarray(op.csr() @ x.detach().numpy()))

    @staticmethod
    def backward(ctx, grad: Tensor):  # noqa: D102
        gx = torch.from_numpy(np.ascontiguousarray(ctx.op.csr_t() @ grad.contiguous().numpy()))
        return gx, None


class EdgePattern:
    """CSR pattern of ``edge_index`` (rows = dst, cols = src) for attention aggregation.
    ``edge_index`` must be sorted by (dst, src) with no duplicates; see ``edges_with_self_loops``."""

    def __init__(self, edge_index: Tensor, n: int):
        src, dst = edge_index.numpy()
        if not np.all(np.diff(dst * n + src) > 0):
            raise ValueError("edge_index must be sorted by (dst, src) without duplicates")
        self.n, self.src, self.dst = n, src, dst
        self.indptr = np.concatenate([[0], np.cumsum(np.bincount(dst, minlength=n))])
        t = sp.csr_matrix((np.arange(1, len(src) + 1), src, self.indptr), shape=(n, n)).T.tocsr()
        t.sort_indices()
        self.t_indptr, self.t_indices, self.t_perm = t.indptr, t.indices, t.data - 1


class _EdgeSpMM(torch.autograd.Function):
    """out[i, k] = sum_{e: dst_e = i} alpha[e, k] * h[src_e, k]  with h of shape (n, H, o)."""

    @staticmethod
    def forward(ctx, alpha: Tensor, h: Tensor, pat: EdgePattern) -> Tensor:  # noqa: D102
        a, hv = alpha.detach().numpy(), h.detach().numpy()
        out = np.empty_like(hv)
        for k in range(a.shape[1]):
            m = sp.csr_matrix((a[:, k], pat.src, pat.indptr), shape=(pat.n, pat.n))
            out[:, k, :] = m @ hv[:, k, :]
        ctx.save_for_backward(alpha, h)
        ctx.pat = pat
        return torch.from_numpy(out)

    @staticmethod
    def backward(ctx, grad: Tensor):  # noqa: D102
        alpha, h = ctx.saved_tensors
        pat = ctx.pat
        a, hv, g = alpha.numpy(), h.numpy(), grad.contiguous().numpy()
        gh = np.empty_like(hv)
        for k in range(a.shape[1]):
            mt = sp.csr_matrix((a[pat.t_perm, k], pat.t_indices, pat.t_indptr), shape=(pat.n, pat.n))
            gh[:, k, :] = mt @ g[:, k, :]
        ga = np.einsum("eko,eko->ek", g[pat.dst], hv[pat.src])
        return torch.from_numpy(ga), torch.from_numpy(gh), None


def edge_spmm(alpha: Tensor, h: Tensor, pat: EdgePattern) -> Tensor:
    return _EdgeSpMM.apply(alpha.contiguous(), h.contiguous(), pat)


def features_op(x: np.ndarray) -> SparseOp:
    return SparseOp(sp.csr_matrix(x))


def gcn_adjacency(g: Graph, keep_raw_self_loops: bool = False) -> SparseOp:
    """D^-1/2 (A + I) D^-1/2. With ``keep_raw_self_loops`` a raw self loop counts as A_ii = 1
    (networkx adjacency, as in Kipf & Welling's code) before I is added."""
    n = g.num_nodes
    src, dst = g.edges
    diag = np.ones(n, dtype=np.float64)
    if keep_raw_self_loops and len(g.self_loop_nodes):
        diag[g.self_loop_nodes] += 1.0
    rows = np.concatenate([src, np.arange(n)])
    cols = np.concatenate([dst, np.arange(n)])
    vals = np.concatenate([np.ones(len(src)), diag])
    deg = np.bincount(rows, weights=vals, minlength=n)
    dinv = 1.0 / np.sqrt(deg)
    vals = dinv[rows] * vals * dinv[cols]
    return SparseOp(sp.csr_matrix((vals, (rows, cols)), shape=(n, n)))


def edges_with_self_loops(g: Graph) -> Tensor:
    """(2, E) [src; dst] with one self loop per node, sorted by (dst, src)."""
    n = g.num_nodes
    loops = np.arange(n)
    e = np.hstack([g.edges, np.vstack([loops, loops])])
    order = np.lexsort((e[0], e[1]))
    return torch.from_numpy(e[:, order])


def laplacian_pe(g: Graph, k: int = 8) -> np.ndarray:
    """First ``k`` non-trivial eigenvectors of the symmetric normalized Laplacian.

    Dense ``eigh`` (graphs here have <= 3.4k nodes). Eigenvectors are ordered by eigenvalue;
    index 0 (eigenvalue 0 of the largest component's stationary vector) is dropped. Graphs with
    several components have several zero eigenvalues; those (component-indicator) vectors are
    kept, as in the usual "k smallest" recipe. Signs are arbitrary and flipped at random during
    training.
    """
    n = g.num_nodes
    a = np.zeros((n, n))
    a[g.edges[0], g.edges[1]] = 1.0
    deg = a.sum(1)
    dinv = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    lap = np.eye(n) - dinv[:, None] * a * dinv[None, :]
    _, vecs = np.linalg.eigh(lap)
    pe = vecs[:, 1:k + 1]
    if pe.shape[1] < k:
        pe = np.pad(pe, ((0, 0), (0, k - pe.shape[1])))
    return pe.astype(np.float32)


def glorot(t: Tensor) -> Tensor:
    """Glorot/Xavier uniform. For a stacked (heads, fan_in, fan_out) tensor each head is
    initialized as its own (fan_in, fan_out) matrix, as in the per-head TF conv1d kernels of
    the original GAT (torch's xavier on a 3-D tensor would treat dims as conv fans)."""
    if t.dim() == 3:
        with torch.no_grad():
            for head in t:
                nn.init.xavier_uniform_(head)
        return t
    return nn.init.xavier_uniform_(t)


# Dropout masks come from a numpy PCG64 generator: torch's CPU mt19937 sampler was the
# bottleneck (~13 ns/element, single-threaded) and this is ~3x faster. Same Bernoulli(1-p)
# inverted-dropout distribution; seeded per run by ``seed_dropout``.
_RNG = np.random.default_rng(0)


def seed_dropout(seed: int) -> None:
    global _RNG
    _RNG = np.random.default_rng(seed)


def dropout(x, p: float, training: bool):
    """Inverted dropout. For a ``SparseOp`` input only stored values are dropped, which is
    exactly Kipf & Welling's ``sparse_dropout`` and distributionally identical to dense
    dropout of the same matrix (zeros stay zero)."""
    if not training or p == 0.0:
        return x
    if isinstance(x, SparseOp):
        keep = _RNG.random(x.data.shape, dtype=np.float32) >= p
        return x.with_values(x.data * keep / np.float32(1 - p))
    keep = torch.from_numpy(_RNG.random(tuple(x.shape), dtype=np.float32) >= p)
    return x * keep / (1 - p)


def matmul(x, w: Tensor) -> Tensor:
    return x.mm(w) if isinstance(x, SparseOp) else x @ w


class Linear(nn.Module):
    """Linear layer (Glorot init) that also accepts a ``SparseOp`` input."""

    def __init__(self, fin: int, fout: int, bias: bool = True):
        super().__init__()
        self.weight = nn.Parameter(glorot(torch.empty(fin, fout)))
        self.bias = nn.Parameter(torch.zeros(fout)) if bias else None

    def forward(self, x) -> Tensor:
        out = matmul(x, self.weight)
        return out + self.bias if self.bias is not None else out


# --------------------------------------------------------------------------- layers
class GCNLayer(nn.Module):
    """H' = Â H W (+ b). Kipf & Welling's layer has no bias by default."""

    def __init__(self, fin: int, fout: int, bias: bool = False):
        super().__init__()
        self.weight = nn.Parameter(glorot(torch.empty(fin, fout)))
        self.bias = nn.Parameter(torch.zeros(fout)) if bias else None

    def forward(self, x, adj: SparseOp) -> Tensor:
        out = adj.mm(matmul(x, self.weight))
        return out + self.bias if self.bias is not None else out


class GATLayer(nn.Module):
    """Multi-head graph attention (Velickovic et al. 2018), edge-list implementation.

    Matches the original ``attn_head``: dropout on the layer input, on the attention
    coefficients and on the projected features (rates ``in_drop``/``coef_drop``), LeakyReLU(0.2)
    logits, softmax over the neighbourhood (self loop included), additive bias.

    The two attention projections f_1 = h a_dst + b_dst and f_2 = h a_src + b_src carry
    trainable scalar biases (TF ``conv1d`` defaults: zero-initialized). They do NOT cancel:
    the score f_1[i] + f_2[j] passes through LeakyReLU before the softmax, so a shift changes
    the attention distribution whenever a neighbourhood's scores straddle zero.
    """

    def __init__(self, fin: int, fout: int, heads: int, concat: bool, in_drop: float,
                 coef_drop: float):
        super().__init__()
        self.heads, self.fout, self.concat = heads, fout, concat
        self.in_drop, self.coef_drop = in_drop, coef_drop
        self.weight = nn.Parameter(glorot(torch.empty(heads, fin, fout)))
        self.att_src = nn.Parameter(glorot(torch.empty(heads, fout, 1)))
        self.att_dst = nn.Parameter(glorot(torch.empty(heads, fout, 1)))
        self.att_src_bias = nn.Parameter(torch.zeros(heads))
        self.att_dst_bias = nn.Parameter(torch.zeros(heads))
        self.bias = nn.Parameter(torch.zeros(heads, fout))

    def project(self, x) -> Tensor:
        """Per-head input dropout and projection, (n, H, o).

        The reference builds each head with its own ``attn_head`` call, so every head draws an
        independent input-dropout mask; one shared mask would make all heads lose the same input
        features. In eval mode (no dropout) the heads share one fused matmul.
        """
        n = x.shape[0]
        if self.training and self.in_drop > 0.0:
            return torch.stack([matmul(dropout(x, self.in_drop, True), self.weight[k])
                                for k in range(self.heads)], dim=1)
        fin = self.weight.shape[1]
        w = self.weight.permute(1, 0, 2).reshape(fin, self.heads * self.fout)
        return matmul(x, w).view(n, self.heads, self.fout)

    def forward(self, x, edge_index: Tensor, pattern: EdgePattern | None = None) -> Tensor:
        n = x.shape[0]
        src, dst = edge_index  # message j=src -> i=dst
        pattern = pattern if pattern is not None else EdgePattern(edge_index, n)
        h = self.project(x)  # (n, H, o): node-major for fast scatter
        f_dst = (h * self.att_dst.squeeze(-1)).sum(-1) + self.att_dst_bias  # (n, H)
        f_src = (h * self.att_src.squeeze(-1)).sum(-1) + self.att_src_bias
        logits = F.leaky_relu(f_dst[dst] + f_src[src], 0.2)  # (E, H)
        mx = torch.full((n, self.heads), -torch.inf, dtype=logits.dtype)
        mx = mx.scatter_reduce(0, dst[:, None].expand(-1, self.heads), logits, "amax")
        e = torch.exp(logits - mx[dst])
        denom = torch.zeros(n, self.heads, dtype=e.dtype).index_add_(0, dst, e)
        alpha = dropout(e / denom[dst], self.coef_drop, self.training)
        h = dropout(h, self.in_drop, self.training)
        out = edge_spmm(alpha, h, pattern) + self.bias
        if self.concat:
            return out.reshape(n, self.heads * self.fout)
        return out.mean(1)


# --------------------------------------------------------------------------- EXP-003 models
class KipfGCN(nn.Module):
    """Two-layer GCN exactly as Kipf & Welling 2017 (no bias, dropout before each layer)."""

    def __init__(self, fin: int, hidden: int, classes: int, dropout: float = 0.5):
        super().__init__()
        self.layer1 = GCNLayer(fin, hidden)
        self.layer2 = GCNLayer(hidden, classes)
        self.dropout = dropout

    def forward(self, x, adj: SparseOp) -> tuple[Tensor, Tensor]:
        x = dropout(x, self.dropout, self.training)
        h = F.relu(self.layer1(x, adj))
        h_drop = dropout(h, self.dropout, self.training)
        return self.layer2(h_drop, adj), h


class PaperGAT(nn.Module):
    """Two-layer GAT as Velickovic et al. 2018 (8x8 ELU hidden heads, averaged output heads)."""

    def __init__(self, fin: int, classes: int, hidden: int = 8, heads: int = 8,
                 out_heads: int = 1, dropout: float = 0.6):
        super().__init__()
        self.layer1 = GATLayer(fin, hidden, heads, True, dropout, dropout)
        self.layer2 = GATLayer(hidden * heads, classes, out_heads, False, dropout, dropout)

    def forward(self, x, edge_index: Tensor) -> tuple[Tensor, Tensor]:
        h = F.elu(self.layer1(x, edge_index))
        return self.layer2(h, edge_index), h


# --------------------------------------------------------------------------- EXP-005 models
class DepthModel(nn.Module):
    """Depth-L family for EXP-005.

    ``depth`` counts layers that transform node states (graph propagations for GNNs, linear
    layers for MLP, transformer blocks for the transformer). See REPORT.md for the exact
    architecture table.
    """

    KINDS = ("mlp", "gcn", "gat", "gcn_res", "gcnii", "gcn_pairnorm", "transformer")

    def __init__(self, kind: str, fin: int, hidden: int, classes: int, depth: int,
                 dropout: float = 0.5, alpha: float = 0.1, lamda: float = 0.5,
                 pe_dim: int = 8, heads: int = 8):
        super().__init__()
        if kind not in self.KINDS:
            raise ValueError(kind)
        if depth < 2:
            raise ValueError("depth must be >= 2")
        self.kind, self.depth, self.dropout = kind, depth, dropout
        self.alpha, self.lamda = alpha, lamda
        if kind == "mlp":
            dims = [fin] + [hidden] * (depth - 1) + [classes]
            self.layers = nn.ModuleList(Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
        elif kind in ("gcn", "gcn_res", "gcn_pairnorm"):
            dims = [fin] + [hidden] * (depth - 1) + [classes]
            self.layers = nn.ModuleList(GCNLayer(a, b, bias=True) for a, b in zip(dims[:-1], dims[1:]))
        elif kind == "gat":
            per = hidden // heads
            mods = [GATLayer(fin, per, heads, True, dropout, dropout)]
            mods += [GATLayer(hidden, per, heads, True, dropout, dropout) for _ in range(depth - 2)]
            mods += [GATLayer(hidden, classes, 1, False, dropout, dropout)]
            self.layers = nn.ModuleList(mods)
        elif kind == "gcnii":
            self.fc_in = Linear(fin, hidden)
            self.weights = nn.ParameterList(
                nn.Parameter(glorot(torch.empty(hidden, hidden))) for _ in range(depth))
            self.fc_out = Linear(hidden, classes)
        else:  # transformer
            self.fc_in = Linear(fin, hidden)
            self.pe_in = Linear(pe_dim, hidden)
            self.blocks = nn.ModuleList(_TransformerBlock(hidden, heads, dropout) for _ in range(depth))
            self.norm = nn.LayerNorm(hidden)
            self.fc_out = Linear(hidden, classes)

    def forward(self, x, graph: dict) -> tuple[Tensor, Tensor]:
        k, p, tr = self.kind, self.dropout, self.training
        if k == "mlp":
            h = x
            for layer in self.layers[:-1]:
                h = F.relu(layer(dropout(h, p, tr)))
            return self.layers[-1](dropout(h, p, tr)), h
        if k in ("gcn", "gcn_res", "gcn_pairnorm"):
            adj = graph["adj"]
            h = x
            for i, layer in enumerate(self.layers[:-1]):
                z = layer(dropout(h, p, tr), adj)
                if k == "gcn_pairnorm":
                    z = pair_norm(z)
                z = F.relu(z)
                h = h + z if (k == "gcn_res" and i > 0) else z
            return self.layers[-1](dropout(h, p, tr), adj), h
        if k == "gat":
            ei = graph["edge_index"]
            h = x
            for layer in self.layers[:-1]:
                h = F.elu(layer(h, ei))
            return self.layers[-1](h, ei), h
        if k == "gcnii":
            adj = graph["adj"]
            h0 = F.relu(self.fc_in(dropout(x, p, tr)))
            h = h0
            for i, w in enumerate(self.weights, start=1):
                beta = math.log(self.lamda / i + 1)
                support = (1 - self.alpha) * adj.mm(dropout(h, p, tr)) + self.alpha * h0
                h = F.relu((1 - beta) * support + beta * (support @ w))
            return self.fc_out(dropout(h, p, tr)), h
        pe = graph["pe"]
        if tr:  # random eigenvector sign flips (Dwivedi & Bresson 2021)
            pe = pe * (torch.randint(0, 2, (1, pe.shape[1])) * 2 - 1).to(pe.dtype)
        h = self.fc_in(dropout(x, p, tr)) + self.pe_in(pe)
        for block in self.blocks:
            h = block(h)
        h = self.norm(h)
        return self.fc_out(dropout(h, p, tr)), h


class _TransformerBlock(nn.Module):
    """Pre-LN block: full self-attention over all nodes (no adjacency mask) + FFN."""

    def __init__(self, d: int, heads: int, dropout: float):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, h: Tensor) -> Tensor:
        n, d = h.shape
        q, k, v = self.qkv(self.ln1(h)).view(n, 3, self.heads, d // self.heads).permute(1, 2, 0, 3)
        # no dropout on the n x n attention matrix (too costly on CPU; see deviations)
        a = F.scaled_dot_product_attention(q, k, v)
        h = h + dropout(self.proj(a.transpose(0, 1).reshape(n, d)), self.dropout, self.training)
        return h + dropout(self.ff(self.ln2(h)), self.dropout, self.training)


def pair_norm(x: Tensor, scale: float = 1.0, eps: float = 1e-6) -> Tensor:
    """PairNorm 'PN' mode (Zhao & Akoglu 2020): center, then rescale to mean row-norm ``scale``."""
    x = x - x.mean(0, keepdim=True)
    return scale * x / torch.sqrt(eps + x.pow(2).sum(1).mean())
