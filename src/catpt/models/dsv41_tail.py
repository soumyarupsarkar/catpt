"""Differentiable PyTorch tail model for DeepSeek-V4.1-Flash-1017 (EXL3 + Keys).

Implements exact layers ``cut_layer .. 39`` + final collapse RMSNorm + LM head
matching TensorFold's native ``dsv41`` forward pass, with:
- EXL3-resident frozen routed MoE experts decoded on the fly in bounded chunks
  (~2.2 GB transient workspace, so 8 tail layers fit comfortably on one 128 GB
  DGX Spark with activation checkpointing).
- Trainable BF16 CAT-LoRA adapters on configurable attention projections
  (``wq_a``, ``wq_b``, ``wkv``, ``wo_a``, ``wo_b``) with zero-copy
  ``disable_adapter()`` for frozen reference KL/DPO passes.
- Direct safetensors export of CAT-LoRA weights for runtime Zig serving.
"""

from __future__ import annotations

import contextlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from ..exl3 import SafetensorsShardReader, bits_from_trellis_shape, exl3_matmul_from_wq, hadamard_rows, unpack_trellis

BF16 = torch.bfloat16
F32 = torch.float32


@dataclass(frozen=True)
class DeepSeekV41Config:
    layers: int = 40
    hidden: int = 5120
    vocab: int = 129280
    heads: int = 64
    head_dim: int = 512
    rope_dim: int = 64
    q_lora: int = 1280
    o_lora: int = 1024
    o_groups: int = 8
    window: int = 128
    experts: int = 384
    top_k: int = 6
    expert_width: int = 2304
    routed_scaling: float = 1.5
    swiglu_limit: float = 10.0
    eps: float = 1e-20
    hc: int = 4
    hc_iters: int = 20
    hc_eps: float = 1e-6
    index_heads: int = 32
    index_head_dim: int = 128
    index_topk: int = 512
    index_sources: tuple[int, ...] = (2, 8, 14, 20, 24, 28, 32, 36)
    kv_sources: tuple[int, ...] = (2, 8, 14, 20)
    compress_rope_theta: float = 160000.0
    rope_factor: float = 16.0
    beta_fast: float = 32.0
    beta_slow: float = 1.0
    orig_len: int = 65536

    @classmethod
    def from_model_dir(cls, model_dir: str | Path) -> "DeepSeekV41Config":
        raw = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
        tc = raw.get("text_config", raw)
        rs = tc["rope_scaling"]
        return cls(
            layers=int(tc["num_hidden_layers"]),
            hidden=int(tc["hidden_size"]),
            vocab=int(tc["vocab_size"]),
            heads=int(tc["num_attention_heads"]),
            head_dim=int(tc["head_dim"]),
            rope_dim=int(tc["qk_rope_head_dim"]),
            q_lora=int(tc["q_lora_rank"]),
            o_lora=int(tc["o_lora_rank"]),
            o_groups=int(tc["o_groups"]),
            window=int(tc["sliding_window"]),
            experts=int(tc["n_routed_experts"]),
            top_k=int(tc["num_experts_per_tok"]),
            expert_width=int(tc["moe_intermediate_size"]),
            routed_scaling=float(tc["routed_scaling_factor"]),
            swiglu_limit=float(tc["swiglu_limit"]),
            eps=float(tc["rms_norm_eps"]),
            hc=int(tc["hc_mult"]),
            hc_iters=int(tc["hc_sinkhorn_iters"]),
            hc_eps=float(tc["hc_eps"]),
            index_heads=int(tc["index_n_heads"]),
            index_head_dim=int(tc["index_head_dim"]),
            index_topk=int(tc["index_topk"]),
            index_sources=tuple(int(x) for x in tc["index_source_layer_ids"]),
            kv_sources=tuple(int(x) for x in tc["kv_source_layer_ids"]),
            compress_rope_theta=float(tc["compress_rope_theta"]),
            rope_factor=float(rs["factor"]),
            beta_fast=float(rs["beta_fast"]),
            beta_slow=float(rs["beta_slow"]),
            orig_len=int(rs["original_max_position_embeddings"]),
        )


# ---------------------------------------------------------------------------
# Differentiable primitive ops (exact match to TensorFold ops.py / model.py)
# ---------------------------------------------------------------------------


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    dt = x.dtype
    xf = x.to(F32)
    xf = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    return (w.to(F32) * xf).to(dt)


def build_compressed_rope_cs(
    cfg: DeepSeekV41Config, max_pos: int, device: torch.device | str
) -> tuple[torch.Tensor, torch.Tensor]:
    """YaRN compressed RoPE (cos, sin) fp32 [max_pos, rope_dim/2] matching ops.py."""
    dim = cfg.rope_dim
    base = cfg.compress_rope_theta
    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=F32) / dim))

    def corr(rot: float) -> float:
        return dim * math.log(cfg.orig_len / (rot * 2.0 * math.pi)) / (2.0 * math.log(base))

    low = max(math.floor(corr(cfg.beta_fast)), 0)
    high = min(math.ceil(corr(cfg.beta_slow)), dim - 1)
    ramp = ((torch.arange(dim // 2, dtype=F32) - low) / max(high - low, 1e-3)).clamp(0.0, 1.0)
    smooth = 1.0 - ramp
    freqs = freqs / cfg.rope_factor * (1.0 - smooth) + freqs * smooth
    ang = torch.outer(torch.arange(max_pos, dtype=F32), freqs)
    f = torch.polar(torch.ones_like(ang), ang)
    return f.real.to(device=device, dtype=F32), f.imag.to(device=device, dtype=F32)


def apply_rope_tail(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rope_dim: int, *, inverse: bool = False
) -> torch.Tensor:
    """Out-of-place differentiable RoPE on the last ``rope_dim`` dims of ``x`` [T, ..., D]."""
    prefix = x[..., :-rope_dim]
    rot = x[..., -rope_dim:].to(F32).unflatten(-1, (-1, 2))
    x0, x1 = rot[..., 0], rot[..., 1]
    view_shape = [cos.shape[0]] + [1] * (x.ndim - 2) + [cos.shape[1]]
    c = cos.view(view_shape)
    s = (-sin if inverse else sin).view(view_shape)
    y0 = x0 * c - x1 * s
    y1 = x0 * s + x1 * c
    y = torch.stack((y0, y1), dim=-1).flatten(-2).to(x.dtype)
    return torch.cat((prefix, y), dim=-1)


def _pow2_ceil(v: torch.Tensor) -> torch.Tensor:
    bits = v.view(torch.int32)
    exp = ((bits >> 23) & 0xFF) - 127 + ((bits & 0x7FFFFF) != 0).to(torch.int32)
    return torch.ldexp(torch.ones_like(v), exp)


@torch.no_grad()
def fp8_qd_nograd(x: torch.Tensor, block: int = 32) -> torch.Tensor:
    shape, dt = x.shape, x.dtype
    v = x.detach().to(F32).reshape(-1, block)
    amax = v.abs().amax(-1, keepdim=True).clamp_min(1e-4)
    s = _pow2_ceil(amax / 448.0)
    q = (v / s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).to(F32) * s
    return q.reshape(shape).to(dt)


def fp8_qd_ste(x: torch.Tensor, block: int = 32) -> torch.Tensor:
    """Bit-exact FP8 E4M3 forward Q/D with straight-through gradient estimator."""
    q = fp8_qd_nograd(x, block=block)
    return x + (q - x).detach()


_E2M1_CPU = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=F32)
_E2M1_CACHE: dict[str, torch.Tensor] = {}


@torch.no_grad()
def fp4_qd_nograd(x: torch.Tensor, block: int, e4m3_scale: bool) -> torch.Tensor:
    dev = str(x.device)
    grid = _E2M1_CACHE.get(dev)
    if grid is None:
        grid = _E2M1_CACHE[dev] = _E2M1_CPU.to(x.device)
    shape, dt = x.shape, x.dtype
    v = x.detach().to(F32).reshape(-1, block)
    amax = v.abs().amax(-1, keepdim=True)
    if e4m3_scale:
        s = (amax.clamp_min(6.0 * 2.0**-9) / 6.0).to(torch.float8_e4m3fn).to(F32)
    else:
        s = _pow2_ceil(amax.clamp_min(6.0 * 2.0**-126) / 6.0)
    scaled = (v / s).clamp(-6.0, 6.0)
    a = scaled.abs()
    mids = (grid[1:] + grid[:-1]) / 2.0
    idx = torch.bucketize(a, mids)
    tie = (idx < len(mids)) & (a == mids[idx.clamp(max=len(mids) - 1)])
    idx = torch.where(tie & (idx % 2 == 1), idx + 1, idx)
    q = torch.copysign(grid[idx], scaled) * s
    return q.reshape(shape).to(dt)


@torch.no_grad()
def fp4_unpack(codes: torch.Tensor, scales: torch.Tensor, block: int, e4m3_scale: bool) -> torch.Tensor:
    """Inverse of TensorFold's ``fp4_pack``: unpack packed FP4 cache rows to bf16."""
    dev = str(codes.device)
    grid = _E2M1_CACHE.get(dev)
    if grid is None:
        grid = _E2M1_CACHE[dev] = _E2M1_CPU.to(codes.device)
    rows, half = codes.shape
    d = 2 * half
    code = torch.cat((codes & 15, codes >> 4), dim=1).long()
    mag = grid[code & 7]
    val = torch.where((code & 8) != 0, -mag, mag)
    if e4m3_scale:
        s = scales.view(torch.float8_e4m3fn).to(F32)
    else:
        s = torch.ldexp(torch.ones(scales.shape, device=codes.device, dtype=F32), scales.to(torch.int32) - 127)
    return (val.view(rows, d // block, block) * s[..., None]).view(rows, d).to(BF16)


def hc_mixes(
    h: torch.Tensor, fn: torch.Tensor, scale: torch.Tensor, base: torch.Tensor, cfg: DeepSeekV41Config
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    xf = h.flatten(1).to(F32)
    rs = torch.rsqrt(xf.square().mean(-1, keepdim=True) + cfg.eps)
    mixes = (xf @ fn.t()) * rs
    hc = cfg.hc
    pre = torch.sigmoid(mixes[:, :hc] * scale[0] + base[:hc]) + cfg.hc_eps
    post = 2.0 * torch.sigmoid(mixes[:, hc : 2 * hc] * scale[1] + base[hc : 2 * hc])
    comb = (mixes[:, 2 * hc :] * scale[2] + base[2 * hc :]).view(-1, hc, hc)
    comb = torch.softmax(comb, dim=-1) + cfg.hc_eps
    comb = comb / (comb.sum(-2, keepdim=True) + cfg.hc_eps)
    for _ in range(cfg.hc_iters - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + cfg.hc_eps)
        comb = comb / (comb.sum(-2, keepdim=True) + cfg.hc_eps)
    return pre, post, comb


def hc_pre(h: torch.Tensor, pre: torch.Tensor) -> torch.Tensor:
    return (pre[..., None] * h.to(F32)).sum(1).to(h.dtype)


def hc_post(y: torch.Tensor, res: torch.Tensor, post: torch.Tensor, comb: torch.Tensor) -> torch.Tensor:
    yb = y.to(res.dtype).to(F32)
    out = post[..., None] * yb[:, None, :] + (comb[..., None] * res.to(F32)[:, :, None, :]).sum(1)
    return out.to(res.dtype)


def sparse_attn_chunked(
    q: torch.Tensor,
    keys: torch.Tensor,
    sink: torch.Tensor,
    idx: torch.Tensor,
    scale: float,
    *,
    q_block: int = 256,
) -> torch.Tensor:
    """Query-chunked exact fp32 sparse attention with attention sink (q [T, H, D])."""
    t = q.shape[0]
    outs = []
    kf = keys.to(F32)
    sink_f = sink.to(F32)[None, :]
    for s0 in range(0, t, q_block):
        s1 = min(t, s0 + q_block)
        qb = q[s0:s1].to(F32)  # [B, H, D]
        ib = idx[s0:s1]  # [B, K]
        valid = ib >= 0
        g = kf[ib.clamp_min(0)]  # [B, K, D]
        sc = torch.einsum("bhd,bkd->bhk", qb, g) * scale
        sc = sc.masked_fill(~valid[:, None, :], float("-inf"))
        m = torch.maximum(sc.amax(-1), sink_f)
        m = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
        p = torch.exp(sc - m[..., None])
        den = p.sum(-1) + torch.exp(sink_f - m)
        ob = torch.einsum("bhk,bkd->bhd", p, g) / den[..., None]
        outs.append(ob.to(q.dtype))
    return torch.cat(outs, dim=0)


# ---------------------------------------------------------------------------
# CAT-LoRA linear & EXL3-resident frozen routed MoE bank
# ---------------------------------------------------------------------------


class CATLoRALinear(nn.Module):
    """Frozen BF16 base weight [K, N] + optional trainable BF16 LoRA (A [r, K], B [N, r])."""

    def __init__(
        self,
        weight: torch.Tensor,
        *,
        adapter_state: dict[str, bool],
        lora_r: int = 0,
        lora_alpha: float = 0.0,
    ) -> None:
        super().__init__()
        self.register_buffer("weight", weight.contiguous(), persistent=False)
        self._adapter_state = adapter_state
        self.in_features = int(weight.shape[0])
        self.out_features = int(weight.shape[1])
        self.lora_r = int(lora_r)
        self.lora_alpha = float(lora_alpha)
        self.scale = (self.lora_alpha / self.lora_r) if self.lora_r > 0 else 0.0
        if self.lora_r > 0:
            self.lora_A = nn.Parameter(
                torch.empty((self.lora_r, self.in_features), dtype=BF16, device=weight.device)
            )
            self.lora_B = nn.Parameter(
                torch.zeros((self.out_features, self.lora_r), dtype=BF16, device=weight.device)
            )
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))
        else:
            self.register_parameter("lora_A", None)
            self.register_parameter("lora_B", None)

    def forward(self, x: torch.Tensor, *, out_dtype: torch.dtype = BF16) -> torch.Tensor:
        xb = x.to(self.weight.dtype)
        y = xb @ self.weight
        if self.lora_r > 0 and self._adapter_state["enabled"]:
            h = xb @ self.lora_A.t()
            delta = (h @ self.lora_B.t()) * self.scale
            if out_dtype == F32:
                return y.to(F32) + delta.to(F32)
            return (y + delta.to(y.dtype)).to(out_dtype)
        return y.to(out_dtype)


class Exl3RoutedExperts(nn.Module):
    """Frozen 384 routed EXL3 experts (resident compressed) + 1 BF16 shared expert."""

    def __init__(
        self,
        *,
        reader: SafetensorsShardReader,
        layer_prefix: str,
        n_experts: int,
        device: torch.device | str,
        chunk_size: int = 32,
    ) -> None:
        super().__init__()
        if int(chunk_size) <= 0:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}")
        self.n_experts = n_experts
        self.chunk_size = int(chunk_size)
        self.codebook = "mul1"

        # Dequantize the single shared expert once to BF16 (~70 MB per layer).
        sp = f"{layer_prefix}.ffn.shared_experts"
        self.register_buffer("shared_w1", reader.dequant_linear(f"{sp}.w1", device=device, out_dtype=BF16), persistent=False)
        self.register_buffer("shared_w3", reader.dequant_linear(f"{sp}.w3", device=device, out_dtype=BF16), persistent=False)
        self.register_buffer("shared_w2", reader.dequant_linear(f"{sp}.w2", device=device, out_dtype=BF16), persistent=False)

        # Group routed experts by (w1_bits, w3_bits, w2_bits, w1_cb, w3_cb, w2_cb) so same-width/codebook experts stack cleanly.
        buckets_raw: dict[tuple[float, float, float, str, str, str], list[int]] = {}
        parts_tmp: dict[int, tuple[tuple, tuple, tuple]] = {}
        for e in range(n_experts):
            ep = f"{layer_prefix}.ffn.experts.{e}"
            p1 = reader.exl3_parts(f"{ep}.w1", device="cpu")
            p3 = reader.exl3_parts(f"{ep}.w3", device="cpu")
            p2 = reader.exl3_parts(f"{ep}.w2", device="cpu")
            self.codebook = p1[3]
            key = (
                bits_from_trellis_shape(p1[0].shape),
                bits_from_trellis_shape(p3[0].shape),
                bits_from_trellis_shape(p2[0].shape),
                p1[3],
                p3[3],
                p2[3],
            )
            buckets_raw.setdefault(key, []).append(e)
            parts_tmp[e] = (p1[:3], p3[:3], p2[:3])

        self._bucket_keys: list[tuple[float, float, float, str, str, str]] = sorted(buckets_raw.keys())
        self._bucket_codebooks: list[tuple[str, str, str]] = [(k[3], k[4], k[5]) for k in self._bucket_keys]
        self._expert_to_bucket: dict[int, tuple[int, int]] = {}
        for bi, bkey in enumerate(self._bucket_keys):
            eids = buckets_raw[bkey]
            for pos, eid in enumerate(eids):
                self._expert_to_bucket[eid] = (bi, pos)
            w1_tr = torch.stack([parts_tmp[e][0][0] for e in eids], dim=0).to(device)
            w1_suh = torch.stack([parts_tmp[e][0][1] for e in eids], dim=0).to(device)
            w1_svh = torch.stack([parts_tmp[e][0][2] for e in eids], dim=0).to(device)
            w3_tr = torch.stack([parts_tmp[e][1][0] for e in eids], dim=0).to(device)
            w3_suh = torch.stack([parts_tmp[e][1][1] for e in eids], dim=0).to(device)
            w3_svh = torch.stack([parts_tmp[e][1][2] for e in eids], dim=0).to(device)
            w2_tr = torch.stack([parts_tmp[e][2][0] for e in eids], dim=0).to(device)
            w2_suh = torch.stack([parts_tmp[e][2][1] for e in eids], dim=0).to(device)
            w2_svh = torch.stack([parts_tmp[e][2][2] for e in eids], dim=0).to(device)
            self.register_buffer(f"b{bi}_w1_tr", w1_tr, persistent=False)
            self.register_buffer(f"b{bi}_w1_suh", w1_suh, persistent=False)
            self.register_buffer(f"b{bi}_w1_svh", w1_svh, persistent=False)
            self.register_buffer(f"b{bi}_w3_tr", w3_tr, persistent=False)
            self.register_buffer(f"b{bi}_w3_suh", w3_suh, persistent=False)
            self.register_buffer(f"b{bi}_w3_svh", w3_svh, persistent=False)
            self.register_buffer(f"b{bi}_w2_tr", w2_tr, persistent=False)
            self.register_buffer(f"b{bi}_w2_suh", w2_suh, persistent=False)
            self.register_buffer(f"b{bi}_w2_svh", w2_svh, persistent=False)

    def _run_expert_chunk(
        self,
        xb: torch.Tensor,
        wts_flat: torch.Tensor,
        chunk_rows: torch.Tensor,
        chunk_flat_idx: torch.Tensor,
        dst_idx: torch.Tensor,
        pos_t: torch.Tensor,
        bi: int,
        c_cnt: int,
        m_max: int,
        swiglu_limit: float,
    ) -> torch.Tensor:
        with torch.no_grad():
            w1_tr_c = getattr(self, f"b{bi}_w1_tr").index_select(0, pos_t)
            w1_suh_c = getattr(self, f"b{bi}_w1_suh").index_select(0, pos_t)
            w1_svh_c = getattr(self, f"b{bi}_w1_svh").index_select(0, pos_t)
            w3_tr_c = getattr(self, f"b{bi}_w3_tr").index_select(0, pos_t)
            w3_suh_c = getattr(self, f"b{bi}_w3_suh").index_select(0, pos_t)
            w3_svh_c = getattr(self, f"b{bi}_w3_svh").index_select(0, pos_t)
            w2_tr_c = getattr(self, f"b{bi}_w2_tr").index_select(0, pos_t)
            w2_suh_c = getattr(self, f"b{bi}_w2_suh").index_select(0, pos_t)
            w2_svh_c = getattr(self, f"b{bi}_w2_svh").index_select(0, pos_t)
            if hasattr(self, "_bucket_codebooks") and bi < len(self._bucket_codebooks):
                cb1, cb3, cb2 = self._bucket_codebooks[bi]
            else:
                cb1 = cb3 = cb2 = self.codebook
            w1_q = unpack_trellis(w1_tr_c, codebook_name=cb1)
            w3_q = unpack_trellis(w3_tr_c, codebook_name=cb3)
            w2_q = unpack_trellis(w2_tr_c, codebook_name=cb2)
        chunk_xs = xb.index_select(0, chunk_rows)
        chunk_wts = wts_flat.index_select(0, chunk_flat_idx)
        d_in = chunk_xs.shape[-1]
        x_pad = torch.zeros((c_cnt * m_max, d_in), dtype=torch.float16, device=chunk_xs.device)
        x_pad = x_pad.index_copy(0, dst_idx, chunk_xs.to(torch.float16)).view(c_cnt, m_max, d_in)

        x1 = hadamard_rows(x_pad * w1_suh_c[:, None, :].to(torch.float16))
        g = (hadamard_rows(torch.bmm(x1, w1_q).to(F32)) * w1_svh_c[:, None, :].to(F32)).clamp(max=swiglu_limit)

        x3 = hadamard_rows(x_pad * w3_suh_c[:, None, :].to(torch.float16))
        u = (hadamard_rows(torch.bmm(x3, w3_q).to(F32)) * w3_svh_c[:, None, :].to(F32)).clamp(
            -swiglu_limit, swiglu_limit
        )

        hh = (F.silu(g) * u).to(torch.float16)
        x2 = hadamard_rows(hh * w2_suh_c[:, None, :].to(torch.float16))
        y_pad = hadamard_rows(torch.bmm(x2, w2_q).to(F32)) * w2_svh_c[:, None, :].to(F32)
        return y_pad.reshape(c_cnt * m_max, d_in).index_select(0, dst_idx) * chunk_wts.unsqueeze(-1)

    def forward(
        self, x: torch.Tensor, pick: torch.Tensor, wts: torch.Tensor, *, swiglu_limit: float = 10.0
    ) -> torch.Tensor:
        """Compute routed + shared MoE output [T, D] in fp32 with bounded transient forward+backward VRAM."""
        xb = x.to(BF16)
        # 1. Shared expert (weight 1.0 for every token)
        sg = (xb @ self.shared_w1).to(F32).clamp(max=swiglu_limit)
        su = (xb @ self.shared_w3).to(F32).clamp(-swiglu_limit, swiglu_limit)
        shh = (F.silu(sg) * su).to(BF16)
        y = (shh @ self.shared_w2).to(F32)

        # 2. Routed experts grouped by bucket & sorted by token count so batched bmm chunks
        #    minimize padding and eliminate per-expert torch.where() GPU syncs.
        top_k = pick.shape[1]
        flat_pick = pick.reshape(-1)
        order = torch.argsort(flat_pick, stable=True)
        sorted_eids = flat_pick.index_select(0, order)
        counts_cpu = torch.bincount(sorted_eids, minlength=self.n_experts).tolist()
        offsets = [0] * (self.n_experts + 1)
        acc = 0
        for eid, cnt in enumerate(counts_cpu):
            acc += cnt
            offsets[eid + 1] = acc

        sorted_rows = order // top_k
        wts_flat = wts.reshape(-1)

        by_bucket: dict[int, list[tuple[int, int]]] = {}
        for eid, cnt in enumerate(counts_cpu):
            if cnt > 0:
                bi, pos = self._expert_to_bucket[eid]
                by_bucket.setdefault(bi, []).append((eid, pos))

        if int(self.chunk_size) <= 0:
            raise ValueError(f"chunk_size must be positive, got {self.chunk_size}")
        for bi, pairs in by_bucket.items():
            # Sort experts in this bucket by load ascending so chunks have tight M_max
            pairs.sort(key=lambda ep: counts_cpu[ep[0]])
            for c0 in range(0, len(pairs), self.chunk_size):
                chunk = pairs[c0 : c0 + self.chunk_size]
                c_cnt = len(chunk)
                m_max = max(counts_cpu[eid] for eid, _ in chunk)
                src_parts: list[int] = []
                dst_parts: list[int] = []
                for ci, (eid, _) in enumerate(chunk):
                    s0, s1 = offsets[eid], offsets[eid + 1]
                    src_parts.extend(range(s0, s1))
                    base = ci * m_max
                    dst_parts.extend(range(base, base + (s1 - s0)))
                pos_t = torch.tensor([p for _, p in chunk], dtype=torch.long, device=x.device)
                src_idx = torch.tensor(src_parts, dtype=torch.long, device=x.device)
                dst_idx = torch.tensor(dst_parts, dtype=torch.long, device=x.device)
                chunk_rows = sorted_rows.index_select(0, src_idx)
                chunk_flat_idx = order.index_select(0, src_idx)
                args = (xb, wts_flat, chunk_rows, chunk_flat_idx, dst_idx, pos_t)
                if torch.is_grad_enabled() and (xb.requires_grad or wts_flat.requires_grad):
                    y_valid = grad_checkpoint(
                        lambda *a, _bi=bi, _c=c_cnt, _m=m_max, _lim=swiglu_limit: self._run_expert_chunk(
                            *a, _bi, _c, _m, _lim
                        ),
                        *args,
                        use_reentrant=False,
                    )
                else:
                    y_valid = self._run_expert_chunk(*args, bi, c_cnt, m_max, swiglu_limit)
                y = y.index_add(0, chunk_rows, y_valid)
        return y


# ---------------------------------------------------------------------------
# Tail transformer block & full tail model
# ---------------------------------------------------------------------------


class DeepSeekV41TailLayer(nn.Module):
    """Single DeepSeek-V4.1-Flash layer (for layer_idx >= 21, ratio=1)."""

    def __init__(
        self,
        *,
        layer_idx: int,
        cfg: DeepSeekV41Config,
        reader: SafetensorsShardReader,
        adapter_state: dict[str, bool],
        target_projections: set[str],
        lora_r: int,
        lora_alpha: float,
        device: torch.device | str,
        fp8_wo_a: bool = False,
        expert_chunk_size: int = 32,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.cfg = cfg
        self.fp8_wo_a = fp8_wo_a
        p = f"layers.{layer_idx}"

        def plain(name: str, dtype: torch.dtype | None = None) -> torch.Tensor:
            return reader.get(name, dtype=dtype).contiguous().to(device)

        def make_lin(sub: str, proj_name: str) -> CATLoRALinear:
            w = reader.dequant_linear(f"{p}.{sub}", device=device, out_dtype=BF16)
            use_lora = proj_name in target_projections and lora_r > 0
            return CATLoRALinear(
                w,
                adapter_state=adapter_state,
                lora_r=lora_r if use_lora else 0,
                lora_alpha=lora_alpha if use_lora else 0.0,
            )

        self.register_buffer("hc_attn_fn", plain(f"{p}.hc_attn_fn", F32), persistent=False)
        self.register_buffer("hc_attn_scale", plain(f"{p}.hc_attn_scale", F32), persistent=False)
        self.register_buffer("hc_attn_base", plain(f"{p}.hc_attn_base", F32), persistent=False)
        self.register_buffer("hc_ffn_fn", plain(f"{p}.hc_ffn_fn", F32), persistent=False)
        self.register_buffer("hc_ffn_scale", plain(f"{p}.hc_ffn_scale", F32), persistent=False)
        self.register_buffer("hc_ffn_base", plain(f"{p}.hc_ffn_base", F32), persistent=False)

        self.register_buffer("attn_norm", plain(f"{p}.attn_norm.weight"), persistent=False)
        self.register_buffer("ffn_norm", plain(f"{p}.ffn_norm.weight"), persistent=False)
        self.register_buffer("q_norm", plain(f"{p}.attn.q_norm.weight"), persistent=False)
        self.register_buffer("kv_norm", plain(f"{p}.attn.kv_norm.weight"), persistent=False)
        self.register_buffer("attn_sink", plain(f"{p}.attn.attn_sink", F32), persistent=False)

        self.wq_a = make_lin("attn.wq_a", "wq_a")
        self.wq_b = make_lin("attn.wq_b", "wq_b")
        self.wkv = make_lin("attn.wkv", "wkv")
        self.wo_a = nn.ModuleList(
            [make_lin(f"attn.wo_a.slice.{g}", "wo_a") for g in range(cfg.o_groups)]
        )
        self.wo_b = make_lin("attn.wo_b", "wo_b")

        self.is_index_source = layer_idx in cfg.index_sources
        if self.is_index_source:
            self.register_buffer(
                "idx_wq_b",
                reader.dequant_linear(f"{p}.attn.indexer.wq_b", device=device, out_dtype=BF16),
                persistent=False,
            )
            self.register_buffer(
                "idx_proj",
                plain(f"{p}.attn.indexer.weights_proj.weight", F32),
                persistent=False,
            )
        else:
            self.register_buffer("idx_wq_b", None, persistent=False)
            self.register_buffer("idx_proj", None, persistent=False)

        self.register_buffer("gate_w", plain(f"{p}.ffn.gate.weight", torch.float16), persistent=False)
        self.register_buffer("gate_b", plain(f"{p}.ffn.gate.bias", F32), persistent=False)
        self.experts = Exl3RoutedExperts(
            reader=reader,
            layer_prefix=p,
            n_experts=cfg.experts,
            device=device,
            chunk_size=expert_chunk_size,
        )

    @torch.no_grad()
    def _compute_indexer_topk(
        self,
        x: torch.Tensor,
        qr: torch.Tensor,
        idx_k_20: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        pos: torch.Tensor,
    ) -> torch.Tensor:
        c = self.cfg
        n = x.shape[0]
        n_comp = idx_k_20.shape[0]
        iq = (qr.to(BF16) @ self.idx_wq_b).view(n, c.index_heads, c.index_head_dim)
        iq = apply_rope_tail(iq, cos, sin, c.rope_dim, inverse=False)
        iq = fp4_qd_nograd(iq, 32, e4m3_scale=False)
        scale = float(c.index_head_dim**-0.5 * c.index_heads**-0.5)
        wts = ((x.to(F32) @ self.idx_proj.t()).to(BF16) * scale).to(F32)
        ik = idx_k_20.to(F32)
        iqf = iq.to(F32)
        score = torch.zeros((n, n_comp), dtype=F32, device=x.device)
        for h_idx in range(c.index_heads):
            score += (iqf[:, h_idx] @ ik.t()).relu_() * wts[:, h_idx : h_idx + 1]
        vis = (pos + 1).unsqueeze(-1)
        tpos = torch.arange(n_comp, device=x.device).unsqueeze(0)
        score.masked_fill_(tpos >= vis, float("-inf"))
        kk = min(c.index_topk, n_comp)
        _, order = torch.sort(score, dim=-1, descending=True, stable=True)
        top = order[:, :kk].sort(dim=-1).values
        return torch.where(top < vis, top, -1)

    def _attention(
        self,
        x: torch.Tensor,
        comp_kv_20: torch.Tensor,
        idx_k_20: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        pos: torch.Tensor,
        cidx: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        c = self.cfg
        n = x.shape[0]
        qa = self.wq_a(x, out_dtype=BF16)
        qr = rms_norm(qa, self.q_norm, c.eps)
        q = self.wq_b(qr, out_dtype=BF16).view(n, c.heads, c.head_dim)
        q = apply_rope_tail(q, cos, sin, c.rope_dim, inverse=False)

        kv = rms_norm(self.wkv(x, out_dtype=BF16), self.kv_norm, c.eps)
        kv = apply_rope_tail(kv, cos, sin, c.rope_dim, inverse=False)
        kv = fp8_qd_ste(kv, 32)

        # Sliding window indices for positions 0..n-1
        wpos = (pos[:, None] - (c.window - 1)).clamp_min(0) + torch.arange(c.window, device=x.device)[None, :]
        widx = torch.where(wpos <= pos[:, None], wpos, -1)

        if self.is_index_source:
            cidx = self._compute_indexer_topk(x, qr, idx_k_20, cos, sin, pos)
        if cidx is None:
            raise RuntimeError(f"Layer {self.layer_idx} expected cidx from an earlier index_source layer")

        keys = torch.cat((kv, comp_kv_20.to(BF16)), dim=0)
        off = n
        full_idx = torch.cat((widx, torch.where(cidx >= 0, cidx + off, -1)), dim=-1)

        o = sparse_attn_chunked(q, keys, self.attn_sink, full_idx, c.head_dim**-0.5)
        o = apply_rope_tail(o, cos, sin, c.rope_dim, inverse=True)
        if self.fp8_wo_a:
            o = fp8_qd_ste(o, 32)

        og = o.view(n, c.o_groups, -1)
        u = torch.cat([self.wo_a[g](og[:, g], out_dtype=BF16) for g in range(c.o_groups)], dim=-1)
        y = self.wo_b(u, out_dtype=F32)
        return y, cidx

    def _moe(self, x: torch.Tensor) -> torch.Tensor:
        c = self.cfg
        logits = x.to(F32) @ self.gate_w.to(F32).t()
        with torch.no_grad():
            sp_ng = torch.where(logits > 20.0, logits, F.softplus(logits))
            sc_ng = sp_ng.clamp_min(0.0).sqrt()
            sel = sc_ng + self.gate_b
            _, order = torch.sort(sel, dim=-1, descending=True, stable=True)
            ind = order[:, : c.top_k]
        logits_sel = logits.gather(1, ind)
        sp_sel = torch.where(logits_sel > 20.0, logits_sel, F.softplus(logits_sel))
        wts = sp_sel.clamp_min(1e-24).sqrt()
        if c.top_k > 1:
            wts = wts / (wts.sum(-1, keepdim=True) + 1e-20)
        wts = wts * c.routed_scaling
        return self.experts(x, ind, wts, swiglu_limit=c.swiglu_limit)

    def _attn_step(
        self,
        h: torch.Tensor,
        pre: torch.Tensor,
        comp_kv_20: torch.Tensor,
        idx_k_20: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        pos: torch.Tensor,
        cidx: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        res = h
        a_pre, a_post, a_comb = hc_mixes(h, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base, self.cfg)
        x = rms_norm(hc_pre(h, pre), self.attn_norm, self.cfg.eps)
        y_attn, cidx_out = self._attention(x, comp_kv_20, idx_k_20, cos, sin, pos, cidx)
        h_mid = hc_post(y_attn, res, a_post, a_comb)
        return h_mid, a_pre, cidx_out

    def _ffn_step(self, h: torch.Tensor, a_pre: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        res = h
        f_pre, f_post, f_comb = hc_mixes(h, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base, self.cfg)
        x = rms_norm(hc_pre(h, a_pre), self.ffn_norm, self.cfg.eps)
        y_moe = self._moe(x)
        h_out = hc_post(y_moe, res, f_post, f_comb)
        return h_out, f_pre

    def forward(
        self,
        h: torch.Tensor,
        pre: torch.Tensor,
        comp_kv_20: torch.Tensor,
        idx_k_20: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        pos: torch.Tensor,
        cidx: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h_mid, a_pre, cidx_out = self._attn_step(h, pre, comp_kv_20, idx_k_20, cos, sin, pos, cidx)
        h_out, f_pre = self._ffn_step(h_mid, a_pre)
        return h_out, f_pre, cidx_out


SUPPORTED_SERVING_PROJECTIONS = frozenset({"wq_a", "wq_b", "wkv", "wo_b"})
SUPPORTED_PROJECTIONS = frozenset({"wq_a", "wq_b", "wkv", "wo_a", "wo_b"})


class DeepSeekV41Tail(nn.Module):
    """Differentiable DeepSeek-V4.1-Flash tail (layers ``cut_layer..39`` + norm + head)."""

    def __init__(
        self,
        *,
        cfg: DeepSeekV41Config,
        cut_layer: int,
        reader: SafetensorsShardReader,
        target_projections: Sequence[str] = ("wq_a", "wq_b", "wkv", "wo_b"),
        lora_r: int = 32,
        lora_alpha: float = 64.0,
        device: torch.device | str = "cuda",
        max_seq_len: int = 4096,
        fp8_wo_a: bool = True,
        grad_checkpointing: bool = True,
        expert_chunk_size: int = 16,
    ) -> None:
        super().__init__()
        if cut_layer not in cfg.index_sources or cut_layer <= max(cfg.kv_sources):
            raise ValueError(
                f"cut_layer={cut_layer} must be an index_source > {max(cfg.kv_sources)} "
                f"(valid: {[i for i in cfg.index_sources if i > max(cfg.kv_sources)]})"
            )
        if int(expert_chunk_size) <= 0:
            raise ValueError(f"expert_chunk_size must be positive, got {expert_chunk_size}")
        unknown_projs = sorted(set(target_projections) - SUPPORTED_PROJECTIONS)
        if unknown_projs:
            raise ValueError(
                f"Unsupported target_projections {unknown_projs}; valid: {sorted(SUPPORTED_PROJECTIONS)}"
            )
        self.cfg = cfg
        self.cut_layer = int(cut_layer)
        self.lora_r = int(lora_r)
        self.lora_alpha = float(lora_alpha)
        self.target_projections = tuple(target_projections)
        self.grad_checkpointing = bool(grad_checkpointing)
        self._adapter_state: dict[str, bool] = {"enabled": True}

        target_set = set(target_projections)
        self.layers = nn.ModuleList(
            [
                DeepSeekV41TailLayer(
                    layer_idx=li,
                    cfg=cfg,
                    reader=reader,
                    adapter_state=self._adapter_state,
                    target_projections=target_set,
                    lora_r=lora_r,
                    lora_alpha=lora_alpha,
                    device=device,
                    fp8_wo_a=fp8_wo_a,
                    expert_chunk_size=expert_chunk_size,
                )
                for li in range(cut_layer, cfg.layers)
            ]
        )
        self.register_buffer("norm_weight", reader.get("norm.weight").contiguous().to(device), persistent=False)
        self.register_buffer(
            "head_weight",
            reader.dequant_linear("head", device=device, out_dtype=BF16),
            persistent=False,
        )
        cos, sin = build_compressed_rope_cs(cfg, max_seq_len, device=device)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    @classmethod
    def from_checkpoint(
        cls,
        model_dir: str | Path,
        *,
        cut_layer: int = 32,
        overlay_file: str | Path | None = None,
        target_projections: Sequence[str] = ("wq_a", "wq_b", "wkv", "wo_b"),
        lora_r: int = 32,
        lora_alpha: float = 64.0,
        device: torch.device | str = "cuda",
        max_seq_len: int = 4096,
        fp8_wo_a: bool = True,
        grad_checkpointing: bool = True,
        expert_chunk_size: int = 16,
    ) -> "DeepSeekV41Tail":
        cfg = DeepSeekV41Config.from_model_dir(model_dir)
        with SafetensorsShardReader(model_dir, overlay_file=overlay_file) as reader:
            return cls(
                cfg=cfg,
                cut_layer=cut_layer,
                reader=reader,
                target_projections=target_projections,
                lora_r=lora_r,
                lora_alpha=lora_alpha,
                device=device,
                max_seq_len=max_seq_len,
                fp8_wo_a=fp8_wo_a,
                grad_checkpointing=grad_checkpointing,
                expert_chunk_size=expert_chunk_size,
            )

    @contextlib.contextmanager
    def disable_adapter(self) -> Iterator[None]:
        prev = self._adapter_state["enabled"]
        self._adapter_state["enabled"] = False
        try:
            yield
        finally:
            self._adapter_state["enabled"] = prev

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def forward(
        self,
        h: torch.Tensor,
        pre: torch.Tensor,
        comp_kv_20: torch.Tensor,
        idx_k_20: torch.Tensor,
        *,
        all_logits: bool = True,
        logit_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run layers ``cut_layer..39`` + collapse norm + LM head.

        Args:
            h: ``bf16 [T, 4, 5120]`` hyper-connection streams entering ``cut_layer``.
            pre: ``fp32 [T, 4]`` pre-mix weights carried from ``cut_layer - 1``.
            comp_kv_20: ``bf16 [T, 512]`` compressed KV latents from layer 20.
            idx_k_20: ``bf16 [T, 128]`` index keys from layer 20.
            all_logits: If False (and ``logit_indices`` is None), compute head only on last token.
            logit_indices: Optional 1D int64 positions for which to compute logits (saves LM-head
                memory/compute during preference training by only projecting response positions!).
        """
        t = h.shape[0]
        if t > self.rope_cos.shape[0]:
            raise ValueError(f"Sequence length {t} exceeds rope cache {self.rope_cos.shape[0]}")
        pos = torch.arange(t, dtype=torch.long, device=h.device)
        cos = self.rope_cos[:t]
        sin = self.rope_sin[:t]

        cidx: torch.Tensor | None = None
        cur_h = h.to(BF16)
        cur_pre = pre.to(F32)
        if torch.is_grad_enabled() and not cur_h.requires_grad:
            cur_h = cur_h.detach().requires_grad_(True)

        for layer in self.layers:
            if self.grad_checkpointing and torch.is_grad_enabled():
                # Checkpoint ONLY the attention sub-block; Exl3RoutedExperts already checkpoints
                # each routed-expert chunk individually, avoiding 3x nested MoE recomputation!
                if cidx is None:
                    dummy_cidx = torch.empty((t, 0), dtype=torch.long, device=h.device)
                    cur_h, a_pre, cidx = grad_checkpoint(
                        lambda hh, pp, ck, ik, cs, sn, ps, _d, ly=layer: ly._attn_step(hh, pp, ck, ik, cs, sn, ps, None),
                        cur_h,
                        cur_pre,
                        comp_kv_20,
                        idx_k_20,
                        cos,
                        sin,
                        pos,
                        dummy_cidx,
                        use_reentrant=False,
                    )
                else:
                    cur_h, a_pre, cidx = grad_checkpoint(
                        layer._attn_step,
                        cur_h,
                        cur_pre,
                        comp_kv_20,
                        idx_k_20,
                        cos,
                        sin,
                        pos,
                        cidx,
                        use_reentrant=False,
                    )
                cur_h, cur_pre = layer._ffn_step(cur_h, a_pre)
            else:
                cur_h, cur_pre, cidx = layer(cur_h, cur_pre, comp_kv_20, idx_k_20, cos, sin, pos, cidx)

        if logit_indices is not None:
            cur_h = cur_h.index_select(0, logit_indices)
            cur_pre = cur_pre.index_select(0, logit_indices)
        elif not all_logits:
            cur_h = cur_h[-1:]
            cur_pre = cur_pre[-1:]

        x_out = rms_norm(hc_pre(cur_h, cur_pre), self.norm_weight, self.cfg.eps).to(F32)
        v = self.head_weight.shape[1]
        chunks = [x_out @ self.head_weight[:, c0 : c0 + 32768].to(F32) for c0 in range(0, v, 32768)]
        return torch.cat(chunks, dim=-1)

    def lora_state_dict(self) -> dict[str, torch.Tensor]:
        """Return canonical tensor dict keyed by checkpoint prefix (e.g. ``layers.32.attn.wo_b.lora_A``)."""
        out: dict[str, torch.Tensor] = {}
        for layer in self.layers:
            li = layer.layer_idx
            for name, mod in (
                ("wq_a", layer.wq_a),
                ("wq_b", layer.wq_b),
                ("wkv", layer.wkv),
                ("wo_b", layer.wo_b),
            ):
                if mod.lora_r > 0:
                    out[f"layers.{li}.attn.{name}.lora_A"] = mod.lora_A.detach().to(BF16).cpu().contiguous()
                    out[f"layers.{li}.attn.{name}.lora_B"] = mod.lora_B.detach().to(BF16).cpu().contiguous()
            for g, mod in enumerate(layer.wo_a):
                if mod.lora_r > 0:
                    out[f"layers.{li}.attn.wo_a.slice.{g}.lora_A"] = mod.lora_A.detach().to(BF16).cpu().contiguous()
                    out[f"layers.{li}.attn.wo_a.slice.{g}.lora_B"] = mod.lora_B.detach().to(BF16).cpu().contiguous()
        return out

    def export_lora_safetensors(
        self,
        out_path: str | Path,
        *,
        extra_metadata: dict[str, Any] | None = None,
        allow_non_serving: bool = False,
    ) -> Path:
        out_path = Path(out_path)
        tensors = self.lora_state_dict()
        if not allow_non_serving:
            unsupported = [k for k in tensors if ".attn.wo_a.slice." in k]
            if unsupported:
                raise ValueError(
                    f"wo_a.slice.* LoRA tensors ({unsupported[0]}, ...) are rejected by TensorFold "
                    "TF_DS_LORA_OVERLAY; target only ('wq_a', 'wq_b', 'wkv', 'wo_b') or pass "
                    "allow_non_serving=True for PyTorch-only export"
                )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "format": "catpt-dsv41-lora-v1",
            "cut_layer": str(self.cut_layer),
            "lora_r": str(self.lora_r),
            "lora_alpha": str(self.lora_alpha),
            "lora_scale": str(self.lora_alpha / self.lora_r if self.lora_r > 0 else 0.0),
            "target_projections": ",".join(self.target_projections),
        }
        if extra_metadata:
            for k, v in extra_metadata.items():
                meta[str(k)] = v if isinstance(v, str) else json.dumps(v)
        save_file(tensors, str(out_path), metadata=meta)
        return out_path

    def load_lora_safetensors(self, path: str | Path) -> None:
        from safetensors import safe_open

        with safe_open(str(path), framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            tensors = {k: f.get_tensor(k) for k in f.keys()}

        if "cut_layer" in meta and int(meta["cut_layer"]) != int(self.cut_layer):
            raise ValueError(
                f"LoRA cut_layer mismatch in {path}: got {int(meta['cut_layer'])}, expected {self.cut_layer}"
            )
        if "lora_r" in meta and int(meta["lora_r"]) != int(self.lora_r):
            raise ValueError(
                f"LoRA rank mismatch in {path}: got {int(meta['lora_r'])}, expected {self.lora_r}"
            )

        saved_scale = float(meta["lora_scale"]) if "lora_scale" in meta else None
        saved_alpha = float(meta["lora_alpha"]) if "lora_alpha" in meta else None
        if saved_scale is not None and saved_alpha is not None and self.lora_r > 0:
            if abs((saved_alpha / self.lora_r) - saved_scale) > 1e-5:
                raise ValueError(
                    f"Inconsistent LoRA metadata in {path}: lora_alpha={saved_alpha}, "
                    f"lora_r={self.lora_r}, lora_scale={saved_scale}"
                )

        # Validate all keys and exact tensor shapes BEFORE mutating any parameter.
        pairs: list[tuple[CATLoRALinear, str, str]] = []
        expected_keys: set[str] = set()
        for layer in self.layers:
            li = layer.layer_idx
            for name, mod in (
                ("wq_a", layer.wq_a),
                ("wq_b", layer.wq_b),
                ("wkv", layer.wkv),
                ("wo_b", layer.wo_b),
            ):
                if mod.lora_r <= 0:
                    continue
                ka = f"layers.{li}.attn.{name}.lora_A"
                kb = f"layers.{li}.attn.{name}.lora_B"
                expected_keys.update((ka, kb))
                pairs.append((mod, ka, kb))
            for g, mod in enumerate(layer.wo_a):
                if mod.lora_r <= 0:
                    continue
                ka = f"layers.{li}.attn.wo_a.slice.{g}.lora_A"
                kb = f"layers.{li}.attn.wo_a.slice.{g}.lora_B"
                expected_keys.update((ka, kb))
                pairs.append((mod, ka, kb))

        extra = set(tensors.keys()) - expected_keys
        if extra:
            raise ValueError(f"Unexpected LoRA tensors in {path}: {sorted(extra)[:5]}")
        for mod, ka, kb in pairs:
            if ka not in tensors or kb not in tensors:
                raise ValueError(f"Missing LoRA pair ({ka}, {kb}) in {path}")
            if tuple(tensors[ka].shape) != tuple(mod.lora_A.shape):
                raise ValueError(
                    f"LoRA shape mismatch for {ka} in {path}: got {tuple(tensors[ka].shape)}, "
                    f"expected {tuple(mod.lora_A.shape)}"
                )
            if tuple(tensors[kb].shape) != tuple(mod.lora_B.shape):
                raise ValueError(
                    f"LoRA shape mismatch for {kb} in {path}: got {tuple(tensors[kb].shape)}, "
                    f"expected {tuple(mod.lora_B.shape)}"
                )

        new_scale = saved_scale
        new_alpha = saved_alpha
        if new_scale is None and new_alpha is not None and self.lora_r > 0:
            new_scale = new_alpha / self.lora_r
        elif new_alpha is None and new_scale is not None and self.lora_r > 0:
            new_alpha = new_scale * self.lora_r

        with torch.no_grad():
            for mod, ka, kb in pairs:
                mod.lora_A.copy_(tensors[ka].to(mod.lora_A.device, dtype=mod.lora_A.dtype))
                mod.lora_B.copy_(tensors[kb].to(mod.lora_B.device, dtype=mod.lora_B.dtype))
                if new_scale is not None:
                    mod.scale = new_scale
                if new_alpha is not None:
                    mod.lora_alpha = new_alpha
            if new_alpha is not None:
                self.lora_alpha = new_alpha
