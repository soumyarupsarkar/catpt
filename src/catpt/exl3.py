"""Fast PyTorch EXL3 dequantization and multi-shard safetensors reader.

Implements ExLlamaV3's trellis quantization bit-exactly for the ``mul1``,
``mcg``, and ``3inst`` codebooks across integer and half-bit widths (1..8 bpw),
plus the 128x128 Sylvester Hadamard rotations and ``suh``/``svh`` scales:

    W = diag(suh) @ H_K @ W_q @ H_N @ diag(svh)

Supports optional narrow safetensors overlays (e.g., Keys ``wo_b`` replacements)
without mutating base checkpoint files.
"""

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import numpy as np
import torch

CODEBOOKS = ("3inst", "mcg", "mul1")
INST3_MUL, INST3_ADD = 89226354, 64248484
MCG_MUL, MUL1_MUL = 0xCBAC1FED, 0x83DCD12D
MASK, FLIP = 0x8FFF8FFF, 0x3B603B60
MUL1_SCALE, MUL1_BIAS = 0x1EEE, 0xC931
HAD = 128
VALID_BITS = (1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8)

_DT_MAP = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
    "I16": torch.int16,
    "I32": torch.int32,
    "I64": torch.int64,
    "U8": torch.uint8,
    "F8_E4M3": torch.float8_e4m3fn,
}


def _fp16_from_u16_bits(bits: np.ndarray) -> np.ndarray:
    return bits.astype(np.uint16).view(np.float16).astype(np.float64)


@lru_cache(maxsize=3)
def codebook_np(name: str) -> np.ndarray:
    """Return the exact fp16 value for all 65,536 16-bit states (shape [65536])."""
    s = np.arange(65536, dtype=np.uint64)
    if name == "mul1":
        x = (s * MUL1_MUL) & 0xFFFFFFFF
        h = 1024 + (x & 255) + ((x >> 8) & 255) + ((x >> 16) & 255) + ((x >> 24) & 255)
        scale = _fp16_from_u16_bits(np.array(MUL1_SCALE))
        bias = _fp16_from_u16_bits(np.array(MUL1_BIAS))
        return (h.astype(np.float64) * scale + bias).astype(np.float16)
    if name == "mcg":
        x = (s * MCG_MUL) & 0xFFFFFFFF
    elif name == "3inst":
        x = (s * INST3_MUL + INST3_ADD) & 0xFFFFFFFF
    else:
        raise ValueError(f"Unknown EXL3 codebook {name!r}; expected one of {CODEBOOKS}")
    x = (x & MASK) ^ FLIP
    return (_fp16_from_u16_bits(x & 0xFFFF) + _fp16_from_u16_bits(x >> 16)).astype(np.float16)


_CODEBOOK_TORCH_CACHE: dict[tuple[str, str], torch.Tensor] = {}
_HAD_TORCH_CACHE: dict[tuple[str, torch.dtype], torch.Tensor] = {}
_STREAM_META_CACHE: dict[tuple[float, str], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_TILE_INV_PERM_CACHE: dict[str, torch.Tensor] = {}
_TRITON_META_CACHE: dict[tuple[float, str], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

try:
    import triton
    import triton.language as tl

    @triton.jit
    def _unpack_trellis_kernel(
        tr_ptr,
        cb_ptr,
        i0_ptr,
        i1_ptr,
        sh_ptr,
        out_ptr,
        tk: tl.constexpr,
        tn: tl.constexpr,
        nw: tl.constexpr,
    ):
        pid = tl.program_id(0)
        tiles_per_mat = tk * tn
        b = pid // tiles_per_mat
        rem = pid % tiles_per_mat
        ki = rem // tn
        ni = rem % tn

        p = tl.arange(0, 256)
        idx0 = tl.load(i0_ptr + p)
        idx1 = tl.load(i1_ptr + p)
        sh = tl.load(sh_ptr + p).to(tl.uint64)

        base = pid.to(tl.int64) * nw
        w0 = tl.load(tr_ptr + base + idx0).to(tl.uint64)
        w1 = tl.load(tr_ptr + base + idx1).to(tl.uint64)
        pair = (w0 << 32) | w1
        state = ((pair >> sh) & 0xFFFF).to(tl.int32)
        val = tl.load(cb_ptr + state)

        r = p // 16
        c = p % 16
        out_idx = (b.to(tl.int64) * (tk * 16) + ki * 16 + r) * (tn * 16) + ni * 16 + c
        tl.store(out_ptr + out_idx, val)

    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False


def _triton_stream_meta(bits: float, device: torch.device | str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (bits, str(device))
    cached = _TRITON_META_CACHE.get(key)
    if cached is not None:
        return cached
    with torch.inference_mode(False), torch.no_grad():
        i0, i1, shift = _stream_meta(bits, device)
        gidx = _tile_gather_index(device)
        t_i0 = i0.index_select(0, gidx).to(torch.int32).contiguous()
        t_i1 = i1.index_select(0, gidx).to(torch.int32).contiguous()
        t_sh = shift.index_select(0, gidx).to(torch.int32).contiguous()
    _TRITON_META_CACHE[key] = (t_i0, t_i1, t_sh)
    return t_i0, t_i1, t_sh


def codebook_torch(name: str, device: torch.device | str) -> torch.Tensor:
    key = (name, str(device))
    t = _CODEBOOK_TORCH_CACHE.get(key)
    if t is None:
        with torch.inference_mode(False), torch.no_grad():
            t = torch.from_numpy(codebook_np(name).copy()).to(device=device, dtype=torch.float16)
        _CODEBOOK_TORCH_CACHE[key] = t
    return t


def hadamard_128(device: torch.device | str, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    key = (str(device), dtype)
    h = _HAD_TORCH_CACHE.get(key)
    if h is None:
        with torch.inference_mode(False), torch.no_grad():
            i = torch.arange(HAD, dtype=torch.int64)
            b = i[:, None] & i[None, :]
            par = torch.zeros_like(b)
            for bit in range(7):
                par ^= (b >> bit) & 1
            h = ((1.0 - 2.0 * par.float()) / math.sqrt(HAD)).to(device=device, dtype=dtype)
        _HAD_TORCH_CACHE[key] = h
    return h


def bits_from_trellis_shape(shape: Iterable[int]) -> float:
    last = int(tuple(shape)[-1])
    if last % 8 != 0:
        raise ValueError(f"Invalid EXL3 trellis last dimension {last}")
    b = last / 16.0
    b_val: float = int(b) if b.is_integer() else b
    if b_val not in VALID_BITS:
        raise ValueError(f"Unsupported EXL3 bit width {b_val} from shape {tuple(shape)}")
    return float(b_val)


def _stream_meta(bits: float, device: torch.device | str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (float(bits), str(device))
    cached = _STREAM_META_CACHE.get(key)
    if cached is not None:
        return cached
    nw16 = int(16 * bits)
    nw = nw16 // 2
    ring = 32 * nw
    p1 = np.arange(1, 257, dtype=np.int64)
    if float(bits).is_integer():
        ends = p1 * int(bits)
    else:
        k2 = int(2 * bits)
        ends = (p1 * k2 - (p1 % 2)) // 2
    first = ends - 16 + ring
    with torch.inference_mode(False), torch.no_grad():
        i0 = torch.from_numpy(((first // 32) % nw).astype(np.int64)).to(device)
        i1 = torch.from_numpy((((first // 32) + 1) % nw).astype(np.int64)).to(device)
        shift = torch.from_numpy((48 - (first % 32)).astype(np.int64)).to(device)
    _STREAM_META_CACHE[key] = (i0, i1, shift)
    return i0, i1, shift


def _tile_gather_index(device: torch.device | str) -> torch.Tensor:
    key = str(device)
    idx = _TILE_INV_PERM_CACHE.get(key)
    if idx is None:
        p = np.arange(256, dtype=np.int64)
        lane, j = p // 8, p % 8
        rows = 2 * (lane % 4) + (j & 1) + 8 * ((j >> 1) & 1)
        cols = lane // 4 + 8 * (j >> 2)
        grid = np.empty((16, 16), dtype=np.int64)
        grid[rows, cols] = p
        with torch.inference_mode(False), torch.no_grad():
            idx = torch.from_numpy(grid.reshape(256)).to(device)
        _TILE_INV_PERM_CACHE[key] = idx
    return idx


def unpack_trellis(trellis: torch.Tensor, codebook_name: str = "mul1") -> torch.Tensor:
    """Decode EXL3 trellis int16 [..., K/16, N/16, 16*bits] -> W_q fp16 [..., K, N].

    Supports arbitrary leading batch dimensions (e.g., [E, K/16, N/16, words])
    so multiple active MoE experts can be decoded in a single vectorized GPU call.
    """
    if trellis.dtype != torch.int16:
        raise ValueError(f"Expected int16 trellis, got {trellis.dtype}")
    bits = bits_from_trellis_shape(trellis.shape)
    dev = trellis.device
    lead = trellis.shape[:-3]
    tk, tn, w16 = trellis.shape[-3:]
    if _HAS_TRITON and dev.type == "cuda" and (w16 % 2 == 0):
        cb = codebook_torch(codebook_name, dev)
        t_i0, t_i1, t_sh = _triton_stream_meta(bits, dev)
        nw = w16 // 2
        b_total = 1
        for d_sz in lead:
            b_total *= int(d_sz)
        tr_u32 = trellis.contiguous().view(torch.uint32)
        out = torch.empty((*lead, tk * 16, tn * 16), dtype=torch.float16, device=dev)
        grid = (b_total * tk * tn,)
        _unpack_trellis_kernel[grid](
            tr_u32, cb, t_i0, t_i1, t_sh, out, tk=tk, tn=tn, nw=nw, num_warps=4
        )
        return out
    i0, i1, shift = _stream_meta(bits, dev)
    cb = codebook_torch(codebook_name, dev)
    gather_idx = _tile_gather_index(dev)

    # Convert signed int16 -> unsigned 16-bit values in int64, pack little-endian pairs -> uint32 in int64.
    u16 = trellis.to(torch.int64) & 0xFFFF
    words = u16[..., 0::2] | (u16[..., 1::2] << 16)  # [..., tk, tn, nw]
    pair = (words.index_select(-1, i0) << 32) | words.index_select(-1, i1)  # [..., tk, tn, 256]
    states = (pair >> shift) & 0xFFFF
    # Reorder from stream order p=0..255 into row-major [16, 16] tiles
    tile_states = states.index_select(-1, gather_idx)  # [..., tk, tn, 256]
    vals = cb[tile_states]  # fp16 [..., tk, tn, 256]
    vals = vals.view(*lead, tk, tn, 16, 16).movedim(-3, -2).reshape(*lead, tk * 16, tn * 16)
    return vals


def dequant_exl3(
    trellis: torch.Tensor,
    suh: torch.Tensor,
    svh: torch.Tensor,
    codebook_name: str = "mul1",
    *,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize EXL3 weight(s) to [..., K, N] in ``out_dtype``.

    Computes W = diag(suh) @ H_K @ W_q @ H_N @ diag(svh) in fp32 before casting
    to ``out_dtype``, matching TensorFold's reference ``dequant_fp32``.
    """
    wq = unpack_trellis(trellis, codebook_name=codebook_name).float()
    lead = wq.shape[:-2]
    k, n = wq.shape[-2:]
    if k % HAD != 0 or n % HAD != 0:
        raise ValueError(f"EXL3 dimensions ({k}, {n}) must be multiples of {HAD}")
    h = hadamard_128(wq.device, torch.float32)

    # Left Hadamard along K (blocks of 128), then scale by suh [..., K]
    w = wq.reshape(*lead, k // HAD, HAD, n)
    w = torch.einsum("...bin,ij->...bjn", w, h).reshape(*lead, k, n)
    w = w * suh.float().unsqueeze(-1)

    # Right Hadamard along N (blocks of 128), then scale by svh [..., N]
    w = w.reshape(*lead, k, n // HAD, HAD)
    w = torch.einsum("...kci,ij->...kcj", w, h).reshape(*lead, k, n)
    w = w * svh.float().unsqueeze(-2)
    return w.to(out_dtype)


def hadamard_rows(x: torch.Tensor) -> torch.Tensor:
    """Apply symmetric orthogonal 128-block Hadamard transform along the last dim of ``x``."""
    h = hadamard_128(x.device, x.dtype)
    return torch.matmul(x.unflatten(-1, (-1, HAD)), h).flatten(-2)


def exl3_matmul_from_wq(
    x: torch.Tensor, wq: torch.Tensor, suh: torch.Tensor, svh: torch.Tensor
) -> torch.Tensor:
    """Differentiable EXL3 matmul applying Hadamards on activations instead of weights.

    Computes ``((x * suh) @ H_K) @ wq @ H_N * svh`` in FP32 output, mathematically identical
    to ``x @ dequant_exl3(trellis, suh, svh)`` while avoiding O(K*N) weight Hadamards and
    matching TensorFold's native FP16 input-rotation rounding order.
    """
    x_rot = hadamard_rows(x.to(torch.float16) * suh.to(torch.float16))
    y_rot = torch.matmul(x_rot, wq)
    return hadamard_rows(y_rot.to(torch.float32)) * svh.to(torch.float32)


@dataclass
class Exl3TensorSpec:
    prefix: str
    k: int
    n: int
    bits: float
    codebook: str


class SafetensorsShardReader:
    """Zero-copy header-indexed reader over multi-shard safetensors + optional overlay file."""

    def __init__(self, model_dir: str | Path, overlay_file: str | Path | None = None) -> None:
        self.model_dir = Path(model_dir)
        self.entries: dict[str, tuple[Path, int, dict]] = {}
        for path in sorted(self.model_dir.glob("*.safetensors")):
            self._index_file(path)
        self.overlay_keys: set[str] = set()
        if overlay_file is not None:
            ov_path = Path(overlay_file)
            if not ov_path.is_file():
                raise FileNotFoundError(f"Overlay safetensors not found: {ov_path}")
            self._index_file(ov_path, is_overlay=True)
        self._handles: dict[Path, object] = {}

    def _index_file(self, path: Path, *, is_overlay: bool = False) -> None:
        with path.open("rb") as fh:
            hdr_len = struct.unpack("<Q", fh.read(8))[0]
            header = json.loads(fh.read(hdr_len))
        header.pop("__metadata__", None)
        base_off = 8 + hdr_len
        if is_overlay:
            # Clear superseded base codebook markers (.mul1 / .mcg) for any EXL3 tensor
            # prefix replaced by this overlay so codebook() reflects the overlay's encoding
            # (including implicit 3inst overlays that carry neither .mul1 nor .mcg).
            replaced_prefixes: set[str] = set()
            for name in header:
                if name.endswith(".trellis"):
                    replaced_prefixes.add(name[: -len(".trellis")])
                elif name.endswith(".mul1"):
                    replaced_prefixes.add(name[: -len(".mul1")])
                elif name.endswith(".mcg"):
                    replaced_prefixes.add(name[: -len(".mcg")])
            for prefix in replaced_prefixes:
                self.entries.pop(f"{prefix}.mul1", None)
                self.entries.pop(f"{prefix}.mcg", None)
        for name, meta in header.items():
            self.entries[name] = (path, base_off, meta)
            if is_overlay:
                self.overlay_keys.add(name)

    def __contains__(self, name: str) -> bool:
        return name in self.entries

    def _fh(self, path: Path):
        fh = self._handles.get(path)
        if fh is None:
            fh = path.open("rb", buffering=0)
            self._handles[path] = fh
        return fh

    def get(self, name: str, *, dtype: torch.dtype | None = None) -> torch.Tensor:
        if name not in self.entries:
            raise KeyError(f"Tensor {name!r} not found in {self.model_dir}")
        path, base_off, meta = self.entries[name]
        shape = list(meta["shape"])
        dt = _DT_MAP[meta["dtype"]]
        lo, hi = meta["data_offsets"]
        size = hi - lo
        buf = bytearray(size)
        if size > 0:
            fh = self._fh(path)
            fh.seek(base_off + lo)
            view = memoryview(buf)
            got = 0
            while got < size:
                n = fh.readinto(view[got:])
                if not n:
                    raise OSError(f"Short read for tensor {name} in {path}")
                got += n
            t = torch.frombuffer(buf, dtype=dt).reshape(shape).clone()
        else:
            t = torch.empty(shape, dtype=dt)
        return t.to(dtype) if dtype is not None else t

    def codebook(self, prefix: str) -> str:
        has_mul1 = f"{prefix}.mul1" in self.entries
        has_mcg = f"{prefix}.mcg" in self.entries
        if has_mul1 and has_mcg:
            raise ValueError(f"Ambiguous EXL3 codebook markers for {prefix!r}: both .mul1 and .mcg are present")
        if has_mul1:
            return "mul1"
        if has_mcg:
            return "mcg"
        return "3inst"

    def exl3_parts(
        self, prefix: str, *, device: torch.device | str = "cpu"
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]:
        tr = self.get(f"{prefix}.trellis").contiguous().to(device)
        suh = self.get(f"{prefix}.suh").contiguous().to(device)
        svh = self.get(f"{prefix}.svh").contiguous().to(device)
        cb = self.codebook(prefix)
        return tr, suh, svh, cb

    def dequant_linear(
        self,
        prefix: str,
        *,
        device: torch.device | str = "cuda",
        out_dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        """Load EXL3 linear ``prefix`` and return dequantized [K, N] tensor in ``out_dtype``."""
        tr, suh, svh, cb = self.exl3_parts(prefix, device=device)
        return dequant_exl3(tr, suh, svh, codebook_name=cb, out_dtype=out_dtype)

    def load_linear(
        self,
        prefix: str,
        *,
        device: torch.device | str = "cuda",
        out_dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        """Load EXL3 linear (``prefix.trellis``) or plain linear (``prefix.weight`` [N, K]) as [K, N].

        Plain weights are rounded via BF16 before casting to ``out_dtype`` to match
        TensorFold's ``named.zig`` ``f32_via_bf16`` plain-projection loader.
        """
        if f"{prefix}.trellis" in self.entries:
            return self.dequant_linear(prefix, device=device, out_dtype=out_dtype)
        if f"{prefix}.weight" in self.entries:
            w = self.get(f"{prefix}.weight", dtype=torch.bfloat16)
            return w.t().contiguous().to(device=device, dtype=out_dtype)
        raise KeyError(
            f"Neither EXL3 '{prefix}.trellis' nor plain '{prefix}.weight' found in {self.model_dir}"
        )

    def close(self) -> None:
        for fh in self._handles.values():
            fh.close()
        self._handles.clear()

    def __enter__(self) -> "SafetensorsShardReader":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
