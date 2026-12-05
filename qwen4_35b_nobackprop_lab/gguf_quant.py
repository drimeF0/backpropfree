"""Fast PyTorch GPU/CPU GGUF Quantized Storage & On-The-Fly Dequantization.

Supports F32, F16, BF16, Q8_0, Q5_0, Q4_K, Q6_K bit-exact with gguf.quants.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

QK_K = 256
GGML_TYPES: Dict[int, str] = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    9: "Q8_1",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    15: "Q8_K",
    30: "BF16",
}

# (block_elements, block_bytes)
QUANT_BLOCK_INFO: Dict[str, Tuple[int, int]] = {
    "F32": (1, 4),
    "F16": (1, 2),
    "BF16": (1, 2),
    "Q4_0": (32, 18),
    "Q5_0": (32, 22),
    "Q8_0": (32, 34),
    "Q4_K": (256, 144),
    "Q6_K": (256, 210),
}


@dataclass
class GGUFTensorMeta:
    name: str
    gguf_dims: List[int]  # GGML order (innermost/cols first)
    torch_shape: Tuple[int, ...]  # PyTorch order (reversed from GGML)
    qtype: str
    data_offset: int  # Absolute byte offset in file
    n_bytes: int


def parse_gguf_header(path: str) -> Tuple[Dict[str, object], Dict[str, GGUFTensorMeta]]:
    """Fast pure-Python struct parser for GGUF v2/v3 headers (<0.1s even with 248k vocab)."""
    with open(path, "rb") as f:
        # Read 32 MiB chunk (headers with 248k vocab + merges are typically 10-16 MiB)
        buf = f.read(32 * 1024 * 1024)
    if buf[:4] != b"GGUF":
        raise ValueError(f"Not a GGUF file: {buf[:4]!r}")
    pos = 4
    ver, n_tensors, n_kv = struct.unpack_from("<IQQ", buf, pos)
    pos += 20

    scalar_fmts = {
        0: ("B", 1),
        1: ("b", 1),
        2: ("H", 2),
        3: ("h", 2),
        4: ("I", 4),
        5: ("i", 4),
        6: ("f", 4),
        7: ("?", 1),
        10: ("Q", 8),
        11: ("q", 8),
        12: ("d", 8),
    }

    def read_str() -> str:
        nonlocal pos
        n = struct.unpack_from("<Q", buf, pos)[0]
        pos += 8
        s = buf[pos : pos + n].decode("utf-8", errors="replace")
        pos += n
        return s

    def skip_val(vt: int) -> None:
        nonlocal pos
        if vt == 8:
            n = struct.unpack_from("<Q", buf, pos)[0]
            pos += 8 + n
        elif vt == 9:
            et, cnt = struct.unpack_from("<IQ", buf, pos)
            pos += 12
            if et in scalar_fmts:
                pos += scalar_fmts[et][1] * cnt
            elif et == 8:
                for _ in range(cnt):
                    n = struct.unpack_from("<Q", buf, pos)[0]
                    pos += 8 + n
            else:
                for _ in range(cnt):
                    skip_val(et)
        else:
            pos += scalar_fmts[vt][1]

    def read_val(vt: int, max_array: int = 256):
        nonlocal pos
        if vt == 8:
            return read_str()
        if vt == 9:
            et, cnt = struct.unpack_from("<IQ", buf, pos)
            pos += 12
            if cnt > max_array:
                if et in scalar_fmts:
                    pos += scalar_fmts[et][1] * cnt
                elif et == 8:
                    for _ in range(cnt):
                        n = struct.unpack_from("<Q", buf, pos)[0]
                        pos += 8 + n
                else:
                    for _ in range(cnt):
                        skip_val(et)
                return None
            return [read_val(et, max_array=max_array) for _ in range(cnt)]
        fmt, sz = scalar_fmts[vt]
        val = struct.unpack_from("<" + fmt, buf, pos)[0]
        pos += sz
        return val

    kv: Dict[str, object] = {}
    for _ in range(n_kv):
        key = read_str()
        vt = struct.unpack_from("<I", buf, pos)[0]
        pos += 4
        if key.startswith("tokenizer.ggml.") and vt == 9:
            skip_val(vt)
            continue
        val = read_val(vt, max_array=1024)
        if val is not None:
            kv[key] = val

    alignment = int(kv.get("general.alignment", 32))
    raw_tensors = []
    for _ in range(n_tensors):
        name = read_str()
        ndims = struct.unpack_from("<I", buf, pos)[0]
        pos += 4
        dims = list(struct.unpack_from(f"<{ndims}Q", buf, pos))
        pos += 8 * ndims
        ttype_id, rel_off = struct.unpack_from("<IQ", buf, pos)
        pos += 12
        qtype = GGML_TYPES.get(ttype_id, f"UNKNOWN_{ttype_id}")
        raw_tensors.append((name, dims, qtype, rel_off))

    data_start = ((pos + alignment - 1) // alignment) * alignment

    tensors: Dict[str, GGUFTensorMeta] = {}
    for name, dims, qtype, rel_off in raw_tensors:
        if qtype not in QUANT_BLOCK_INFO:
            raise ValueError(f"Unsupported GGUF quant type {qtype} on {name}")
        blk_elems, blk_bytes = QUANT_BLOCK_INFO[qtype]
        n_elems = 1
        for d in dims:
            n_elems *= d
        assert n_elems % blk_elems == 0, f"{name}: n_elems={n_elems} not divisible by {blk_elems}"
        n_bytes = (n_elems // blk_elems) * blk_bytes
        tensors[name] = GGUFTensorMeta(
            name=name,
            gguf_dims=dims,
            torch_shape=tuple(reversed(dims)),
            qtype=qtype,
            data_offset=data_start + rel_off,
            n_bytes=n_bytes,
        )
    return kv, tensors


def dequantize_q4_k_torch(raw: torch.Tensor, out_dtype: torch.dtype = torch.float16) -> torch.Tensor:
    """Dequantize Q4_K blocks [..., 144] uint8 -> [..., 256] out_dtype."""
    orig_prefix = raw.shape[:-1]
    blocks = raw.reshape(-1, 144)
    n_blocks = blocks.shape[0]

    d = blocks[:, 0:2].contiguous().view(torch.float16).float()        # [N, 1]
    dmin = blocks[:, 2:4].contiguous().view(torch.float16).float()     # [N, 1]
    scales = blocks[:, 4:16].reshape(n_blocks, 3, 4)                   # [N, 3, 4]

    d_part = scales[:, 0, :]
    m_part = scales[:, 1, :]
    md_part = scales[:, 2, :]

    sc = torch.cat([d_part & 0x3F, (md_part & 0x0F) | ((d_part >> 2) & 0x30)], dim=-1).float()  # [N, 8]
    mn = torch.cat([m_part & 0x3F, (md_part >> 4) | ((m_part >> 2) & 0x30)], dim=-1).float()     # [N, 8]

    d_scaled = (d * sc).unsqueeze(-1)     # [N, 8, 1]
    dm_scaled = (dmin * mn).unsqueeze(-1) # [N, 8, 1]

    qs = blocks[:, 16:144].reshape(n_blocks, 4, 1, 32)
    shifts = torch.tensor([0, 4], dtype=torch.uint8, device=raw.device).view(1, 1, 2, 1)
    q_nibbles = ((qs >> shifts) & 0x0F).reshape(n_blocks, 8, 32).float()

    out = (d_scaled * q_nibbles - dm_scaled).reshape(*orig_prefix, 256)
    return out.to(out_dtype)


def dequantize_q6_k_torch(raw: torch.Tensor, out_dtype: torch.dtype = torch.float16) -> torch.Tensor:
    """Dequantize Q6_K blocks [..., 210] uint8 -> [..., 256] out_dtype."""
    orig_prefix = raw.shape[:-1]
    blocks = raw.reshape(-1, 210)
    n_blocks = blocks.shape[0]

    ql = blocks[:, 0:128].reshape(n_blocks, 2, 1, 64)
    qh = blocks[:, 128:192].reshape(n_blocks, 2, 1, 32)
    scales = blocks[:, 192:208].contiguous().view(torch.int8).float()  # [N, 16]
    d = blocks[:, 208:210].contiguous().view(torch.float16).float()    # [N, 1]

    d_scaled = (d * scales).unsqueeze(-1)  # [N, 16, 1]

    shifts_l = torch.tensor([0, 4], dtype=torch.uint8, device=raw.device).view(1, 1, 2, 1)
    shifts_h = torch.tensor([0, 2, 4, 6], dtype=torch.uint8, device=raw.device).view(1, 1, 4, 1)
    ql_unpacked = ((ql >> shifts_l) & 0x0F).reshape(n_blocks, -1, 32)
    qh_unpacked = ((qh >> shifts_h) & 0x03).reshape(n_blocks, -1, 32)

    q = (ql_unpacked | (qh_unpacked << 4)).to(torch.int8) - 32
    q = q.reshape(n_blocks, 16, 16).float()

    out = (d_scaled * q).reshape(*orig_prefix, 256)
    return out.to(out_dtype)


def dequantize_q5_0_torch(raw: torch.Tensor, out_dtype: torch.dtype = torch.float16) -> torch.Tensor:
    """Dequantize Q5_0 blocks [..., 22] uint8 -> [..., 32] out_dtype."""
    orig_prefix = raw.shape[:-1]
    blocks = raw.reshape(-1, 22)
    n_blocks = blocks.shape[0]

    d = blocks[:, 0:2].contiguous().view(torch.float16).float()        # [N, 1]
    qh_u32 = blocks[:, 2:6].contiguous().view(torch.int32).reshape(n_blocks, 1)
    qs = blocks[:, 6:22].reshape(n_blocks, 1, 16)

    bit_pos = torch.arange(32, dtype=torch.int32, device=raw.device).view(1, 32)
    qh_bits = ((qh_u32 >> bit_pos) & 1).to(torch.uint8)  # [N, 32]

    shifts = torch.tensor([0, 4], dtype=torch.uint8, device=raw.device).view(1, 2, 1)
    ql = ((qs >> shifts) & 0x0F).reshape(n_blocks, 32)

    q = (ql | (qh_bits << 4)).to(torch.int8) - 16
    out = (d * q.float()).reshape(*orig_prefix, 32)
    return out.to(out_dtype)


def dequantize_q8_0_torch(raw: torch.Tensor, out_dtype: torch.dtype = torch.float16) -> torch.Tensor:
    """Dequantize Q8_0 blocks [..., 34] uint8 -> [..., 32] out_dtype."""
    orig_prefix = raw.shape[:-1]
    blocks = raw.reshape(-1, 34)
    d = blocks[:, 0:2].contiguous().view(torch.float16).float()
    qs = blocks[:, 2:34].contiguous().view(torch.int8).float()
    return (d * qs).reshape(*orig_prefix, 32).to(out_dtype)


_CUDA_EXT_TRIED = False
_CUDA_EXT = None


def _get_fast_cuda_ext():
    global _CUDA_EXT_TRIED, _CUDA_EXT
    if not _CUDA_EXT_TRIED:
        _CUDA_EXT_TRIED = True
        try:
            from cuda_dequant import get_cuda_dequant_ext
            _CUDA_EXT = get_cuda_dequant_ext()
        except Exception:
            _CUDA_EXT = None
    return _CUDA_EXT


def dequantize_raw_tensor(
    raw: torch.Tensor,
    qtype: str,
    shape: Tuple[int, ...],
    out_dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """Dequantize a packed uint8 raw buffer into `shape` with `out_dtype`."""
    if qtype == "F32":
        return raw.view(torch.float32).reshape(shape).to(out_dtype)
    if qtype == "F16":
        return raw.view(torch.float16).reshape(shape).to(out_dtype)
    if qtype == "BF16":
        return raw.view(torch.bfloat16).reshape(shape).to(out_dtype)

    if raw.is_cuda and out_dtype == torch.float16 and qtype in ("Q4_K", "Q6_K"):
        ext = _get_fast_cuda_ext()
        if ext is not None:
            raw_c = raw.contiguous()
            out = ext.dequant_q4_k_cuda(raw_c) if qtype == "Q4_K" else ext.dequant_q6_k_cuda(raw_c)
            return out.reshape(shape)

    blk_elems, blk_bytes = QUANT_BLOCK_INFO[qtype]
    last_dim = shape[-1]
    assert last_dim % blk_elems == 0, f"shape {shape} last dim not divisible by {blk_elems}"
    blocks_per_row = last_dim // blk_elems
    prefix = shape[:-1]
    packed = raw.reshape(*prefix, blocks_per_row, blk_bytes)

    if qtype == "Q4_K":
        return dequantize_q4_k_torch(packed, out_dtype).reshape(shape)
    if qtype == "Q6_K":
        return dequantize_q6_k_torch(packed, out_dtype).reshape(shape)
    if qtype == "Q5_0":
        return dequantize_q5_0_torch(packed, out_dtype).reshape(shape)
    if qtype == "Q8_0":
        return dequantize_q8_0_torch(packed, out_dtype).reshape(shape)
    raise ValueError(f"Unsupported qtype {qtype}")


class GGUFQuantLinear(nn.Module):
    """Memory-compact quantized Linear storing packed GGUF blocks in VRAM (or CPU mmap) and dequantizing on demand."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        qtype: str,
        raw_bytes: torch.Tensor | np.ndarray,
        compute_dtype: torch.dtype = torch.float16,
        device: Optional[torch.device | str] = None,
        row_chunk: int = 0,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.qtype = str(qtype)
        self.compute_dtype = compute_dtype
        self.row_chunk = int(row_chunk)

        blk_elems, blk_bytes = QUANT_BLOCK_INFO[self.qtype]
        assert self.in_features % blk_elems == 0
        self.row_bytes = (self.in_features // blk_elems) * blk_bytes

        if isinstance(raw_bytes, np.ndarray):
            self._mmap_arr = raw_bytes.reshape(self.out_features, self.row_bytes)
            self.register_buffer("raw_weight", None)
        else:
            self._mmap_arr = None
            t = raw_bytes.reshape(self.out_features, self.row_bytes)
            if device is not None:
                t = t.to(device=device)
            self.register_buffer("raw_weight", t)

    @property
    def weight_device(self) -> torch.device:
        if self.raw_weight is not None:
            return self.raw_weight.device
        return torch.device("cpu")

    def dequantize(self, row_slice: Optional[slice] = None, target_device: Optional[torch.device] = None) -> torch.Tensor:
        if row_slice is None:
            rows = self.out_features
            if self.raw_weight is not None:
                buf = self.raw_weight
            else:
                buf = torch.from_numpy(np.array(self._mmap_arr, copy=True))
                if target_device is not None:
                    buf = buf.to(target_device)
        else:
            start, stop, _ = row_slice.indices(self.out_features)
            rows = stop - start
            if self.raw_weight is not None:
                buf = self.raw_weight[start:stop]
            else:
                buf = torch.from_numpy(np.array(self._mmap_arr[start:stop], copy=True))
                if target_device is not None:
                    buf = buf.to(target_device)
        return dequantize_raw_tensor(buf, self.qtype, (rows, self.in_features), out_dtype=self.compute_dtype)

    def dequantize_rows(self, row_indices: torch.Tensor, target_device: Optional[torch.device] = None) -> torch.Tensor:
        if self.raw_weight is not None:
            buf = self.raw_weight[row_indices]
        else:
            idx_np = row_indices.detach().cpu().numpy()
            buf = torch.from_numpy(np.array(self._mmap_arr[idx_np], copy=True))
            if target_device is not None:
                buf = buf.to(target_device)
        return dequantize_raw_tensor(buf, self.qtype, (len(row_indices), self.in_features), out_dtype=torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_cast = x.to(self.compute_dtype)
        if self.row_chunk <= 0 or self.out_features <= self.row_chunk:
            w = self.dequantize(target_device=x.device)
            return F.linear(x_cast, w)
        if torch.is_grad_enabled() and x_cast.requires_grad:
            return _ChunkedQuantLinearFn.apply(x_cast, self)
        # No-grad chunked projection (writes into pre-allocated output -> zero torch.cat overhead)
        orig_shape = x_cast.shape
        x_2d = x_cast.reshape(-1, self.in_features)
        out = torch.empty((x_2d.shape[0], self.out_features), dtype=x_cast.dtype, device=x_2d.device)
        for s in range(0, self.out_features, self.row_chunk):
            e = min(self.out_features, s + self.row_chunk)
            w_c = self.dequantize(slice(s, e), target_device=x_2d.device)
            torch.matmul(x_2d, w_c.t(), out=out[:, s:e])
            del w_c
        return out.reshape(*orig_shape[:-1], self.out_features)


class _ChunkedQuantLinearFn(torch.autograd.Function):
    """Stream chunked dequantize+matmul in forward and backward without retaining W chunks in autograd."""

    @staticmethod
    def forward(ctx, x_cast: torch.Tensor, lin: "GGUFQuantLinear") -> torch.Tensor:
        ctx.lin = lin
        ctx.orig_shape = x_cast.shape
        x_2d = x_cast.reshape(-1, lin.in_features)
        out = torch.empty((x_2d.shape[0], lin.out_features), dtype=x_cast.dtype, device=x_2d.device)
        with torch.no_grad():
            for s in range(0, lin.out_features, lin.row_chunk):
                e = min(lin.out_features, s + lin.row_chunk)
                w_c = lin.dequantize(slice(s, e), target_device=x_2d.device)
                torch.matmul(x_2d, w_c.t(), out=out[:, s:e])
                del w_c
        return out.reshape(*ctx.orig_shape[:-1], lin.out_features)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        lin = ctx.lin
        g_2d = grad_out.reshape(-1, lin.out_features).to(lin.compute_dtype)
        dx = torch.zeros((g_2d.shape[0], lin.in_features), dtype=lin.compute_dtype, device=g_2d.device)
        with torch.no_grad():
            for s in range(0, lin.out_features, lin.row_chunk):
                e = min(lin.out_features, s + lin.row_chunk)
                w_c = lin.dequantize(slice(s, e), target_device=g_2d.device)
                dx.addmm_(g_2d[:, s:e], w_c)
                del w_c
        return dx.reshape(*ctx.orig_shape), None


class _WeightDeviceProxy:
    def __init__(self, device: torch.device) -> None:
        self.device = device


class GGUFQuantEmbedding(nn.Module):
    """Quantized Embedding supporting VRAM or disk-mmap lookup with row-only dequantization."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        qtype: str,
        raw_bytes: torch.Tensor | np.ndarray,
        compute_dtype: torch.dtype = torch.float16,
    ) -> None:
        super().__init__()
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.qtype = str(qtype)
        self.compute_dtype = compute_dtype
        blk_elems, blk_bytes = QUANT_BLOCK_INFO[self.qtype]
        assert self.embedding_dim % blk_elems == 0
        self.row_bytes = (self.embedding_dim // blk_elems) * blk_bytes

        if isinstance(raw_bytes, np.ndarray):
            self._mmap_arr = raw_bytes.reshape(self.num_embeddings, self.row_bytes)
            self.register_buffer("raw_weight", None)
        else:
            self._mmap_arr = None
            self.register_buffer("raw_weight", raw_bytes.reshape(self.num_embeddings, self.row_bytes))

    @property
    def weight(self) -> _WeightDeviceProxy:
        dev = self.raw_weight.device if self.raw_weight is not None else torch.device("cpu")
        return _WeightDeviceProxy(dev)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        orig_shape = input_ids.shape
        flat_ids = input_ids.reshape(-1)
        if self.raw_weight is not None:
            rows = self.raw_weight[flat_ids.to(self.raw_weight.device)].to(input_ids.device)
        else:
            idx_np = flat_ids.detach().cpu().numpy()
            rows = torch.from_numpy(np.array(self._mmap_arr[idx_np], copy=True)).to(input_ids.device)
        deq = dequantize_raw_tensor(rows, self.qtype, (flat_ids.shape[0], self.embedding_dim), out_dtype=self.compute_dtype)
        return deq.reshape(*orig_shape, self.embedding_dim)


class GGUFQuantExperts(nn.Module):
    """256-expert MoE block storing packed Q4_K/Q6_K blocks and dequantizing ONLY hit experts."""

    def __init__(
        self,
        num_experts: int,
        hidden_dim: int,
        intermediate_dim: int,
        gate_qtype: str,
        up_qtype: str,
        down_qtype: str,
        gate_raw: torch.Tensor | np.ndarray,
        up_raw: torch.Tensor | np.ndarray,
        down_raw: torch.Tensor | np.ndarray,
        act_fn,
        compute_dtype: torch.dtype = torch.float16,
    ) -> None:
        super().__init__()
        self.num_experts = int(num_experts)
        self.hidden_dim = int(hidden_dim)
        self.intermediate_dim = int(intermediate_dim)
        self.gate_qtype = str(gate_qtype)
        self.up_qtype = str(up_qtype)
        self.down_qtype = str(down_qtype)
        self.act_fn = act_fn
        self.compute_dtype = compute_dtype

        def _row_bytes(in_d: int, qt: str) -> int:
            be, bb = QUANT_BLOCK_INFO[qt]
            return (in_d // be) * bb

        g_rb = _row_bytes(self.hidden_dim, self.gate_qtype)
        u_rb = _row_bytes(self.hidden_dim, self.up_qtype)
        d_rb = _row_bytes(self.intermediate_dim, self.down_qtype)

        def _store(name: str, arr, shape):
            if isinstance(arr, np.ndarray):
                setattr(self, f"_{name}_mmap", arr.reshape(shape))
                self.register_buffer(name, None)
            else:
                setattr(self, f"_{name}_mmap", None)
                self.register_buffer(name, arr.reshape(shape))

        _store("gate_raw", gate_raw, (self.num_experts, self.intermediate_dim, g_rb))
        _store("up_raw", up_raw, (self.num_experts, self.intermediate_dim, u_rb))
        _store("down_raw", down_raw, (self.num_experts, self.hidden_dim, d_rb))

    def _get_experts_batch(self, name: str, idx_t: torch.Tensor, qtype: str, shape: Tuple[int, int], dev: torch.device) -> torch.Tensor:
        buf = getattr(self, name)
        k = idx_t.shape[0]
        if buf is not None:
            raw = buf[idx_t.to(buf.device)].to(dev)
        else:
            mm = getattr(self, f"_{name}_mmap")
            idx_np = idx_t.detach().cpu().numpy()
            raw = torch.from_numpy(np.array(mm[idx_np], copy=True)).to(dev)
        return dequantize_raw_tensor(raw, qtype, (k, shape[0], shape[1]), out_dtype=self.compute_dtype)

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        dev = hidden_states.device
        x_in = hidden_states.to(self.compute_dtype)

        # Ultra-fast batched path for single-token decode (N == 1): zero Python loops, zero syncs
        if x_in.shape[0] == 1:
            idx = top_k_index[0]
            w_g = self._get_experts_batch("gate_raw", idx, self.gate_qtype, (self.intermediate_dim, self.hidden_dim), dev)
            w_u = self._get_experts_batch("up_raw", idx, self.up_qtype, (self.intermediate_dim, self.hidden_dim), dev)
            w_d = self._get_experts_batch("down_raw", idx, self.down_qtype, (self.hidden_dim, self.intermediate_dim), dev)
            x_exp = x_in.view(1, self.hidden_dim, 1).expand(idx.shape[0], self.hidden_dim, 1)
            gate_out = torch.bmm(w_g, x_exp).squeeze(-1)
            up_out = torch.bmm(w_u, x_exp).squeeze(-1)
            act = (self.act_fn(gate_out) * up_out).unsqueeze(-1)
            out = torch.bmm(w_d, act).squeeze(-1)  # [K, H]
            w_top = top_k_weights[0].to(self.compute_dtype).unsqueeze(-1)
            return (out * w_top).sum(dim=0, keepdim=True)

        N, H_dim = x_in.shape
        K_dim = top_k_index.shape[1]
        flat_idx = top_k_index.reshape(-1)
        e_hit, inv = torch.unique(flat_idx, return_inverse=True)
        tok_ids = None
        wts_flat = None
        if e_hit.numel() == 0:
            return torch.zeros_like(x_in)
        if bool((e_hit >= self.num_experts).any()):
            valid_tok_e = flat_idx < self.num_experts
            if not bool(valid_tok_e.any()):
                return torch.zeros_like(x_in)
            flat_idx = flat_idx[valid_tok_e]
            tok_ids = torch.arange(N, device=dev).repeat_interleave(K_dim)[valid_tok_e]
            wts_flat = top_k_weights.reshape(-1)[valid_tok_e].to(self.compute_dtype)
            e_hit, inv = torch.unique(flat_idx, return_inverse=True)

        # Vectorized bmm fastpath for small decode batches (N <= 8): zero Python loops or torch.where syncs
        if tok_ids is None and N <= 8:
            x_exp = x_in.unsqueeze(1).expand(N, K_dim, H_dim).reshape(N * K_dim, H_dim, 1)
            w_g = self._get_experts_batch("gate_raw", e_hit, self.gate_qtype, (self.intermediate_dim, self.hidden_dim), dev)
            g = torch.bmm(w_g[inv], x_exp).squeeze(-1)
            del w_g
            w_u = self._get_experts_batch("up_raw", e_hit, self.up_qtype, (self.intermediate_dim, self.hidden_dim), dev)
            u = torch.bmm(w_u[inv], x_exp).squeeze(-1)
            del w_u
            act = (self.act_fn(g) * u).unsqueeze(-1)
            w_d = self._get_experts_batch("down_raw", e_hit, self.down_qtype, (self.hidden_dim, self.intermediate_dim), dev)
            out = torch.bmm(w_d[inv], act).squeeze(-1).view(N, K_dim, H_dim)
            del w_d
            return (out * top_k_weights.to(self.compute_dtype).unsqueeze(-1)).sum(dim=1)

        # Prefill / large batch: group tokens by expert with argsort+bincount (single sync, zero torch.where)
        w_gates = self._get_experts_batch("gate_raw", e_hit, self.gate_qtype, (self.intermediate_dim, self.hidden_dim), dev)
        w_ups = self._get_experts_batch("up_raw", e_hit, self.up_qtype, (self.intermediate_dim, self.hidden_dim), dev)
        w_downs = self._get_experts_batch("down_raw", e_hit, self.down_qtype, (self.hidden_dim, self.intermediate_dim), dev)

        if tok_ids is None:
            tok_ids = torch.arange(N, device=dev).repeat_interleave(K_dim)
            wts_flat = top_k_weights.reshape(-1).to(self.compute_dtype)

        order = torch.argsort(inv)
        tok_sorted = tok_ids[order]
        wt_sorted = wts_flat[order]
        counts = torch.bincount(inv, minlength=e_hit.shape[0]).tolist()

        final_hidden_states = torch.zeros_like(x_in)
        pos = 0
        for local_i, cnt in enumerate(counts):
            if cnt == 0:
                continue
            t_slice = tok_sorted[pos : pos + cnt]
            w_slice = wt_sorted[pos : pos + cnt]
            pos += cnt
            current_state = x_in[t_slice]
            gate_out = F.linear(current_state, w_gates[local_i])
            up_out = F.linear(current_state, w_ups[local_i])
            act = self.act_fn(gate_out) * up_out
            out = F.linear(act, w_downs[local_i]) * w_slice.unsqueeze(-1)
            final_hidden_states.index_add_(0, t_slice, out.to(final_hidden_states.dtype))

        return final_hidden_states
