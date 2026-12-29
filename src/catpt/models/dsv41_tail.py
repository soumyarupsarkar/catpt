"""Differentiable PyTorch tail model for DeepSeek-V4.1-Flash (EXL3 checkpoints).

Implements exact layers ``cut_layer .. 39`` + final collapse RMSNorm + LM head
matching TensorFold's native ``dsv41`` forward pass, with:
- EXL3-resident frozen routed MoE experts decoded on the fly in bounded chunks
  (with optional All-to-All Expert Parallelism across ranks).
- Trainable BF16 CAT-LoRA adapters on configurable attention projections
  (``wq_a``, ``wq_b``, ``wkv``, ``wo_a``, ``wo_b``) with zero-copy
  ``disable_adapter()`` for frozen reference KL/DPO passes.
- Standard PEFT LoRA directory export (``adapter_model.safetensors`` +
  ``adapter_config.json`` + optional ``catpt_config.json``) for runtime Zig
  serving, Hugging Face PEFT, and vLLM.
"""

from __future__ import annotations

import contextlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from .. import __version__
from ..adapter import DEEPSEEK_V41_PROFILE
from ..exl3 import SafetensorsShardReader, bits_from_trellis_shape, exl3_matmul_from_wq, hadamard_rows, unpack_trellis
from ..registry import resolve_model_dir
from ..spec import BoundarySample, BoundarySpec, PlanReport, TensorSpec

BF16 = torch.bfloat16
F32 = torch.float32

DSV41_PACKED_KV_SCHEMA = "catpt.deepseek_v41.packed_kv_v1"
DSV41_RATIO2_REUSE_SCHEMA = "catpt.deepseek_v41.ratio2_reuse_v1"
DSV41_DECODED_KV_SCHEMA = "catpt.deepseek_v41.decoded_kv_v1"
DSV41_RATIO2_DECODED_SCHEMA = "catpt.deepseek_v41.ratio2_decoded_v1"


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
    engram_layers: tuple[int, ...] = (1, 14)
    compress_ratios: tuple[int, ...] | None = None
    compress_rope_theta: float = 160000.0
    rope_factor: float = 16.0
    beta_fast: float = 32.0
    beta_slow: float = 1.0
    orig_len: int = 65536

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "DeepSeekV41Config":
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
            engram_layers=(
                tuple(int(x) for x in tc["engram_layer_ids"])
                if tc.get("engram_layer_ids") is not None
                else ()
            ),
            compress_ratios=(
                tuple(int(x) for x in tc["compress_ratios"])
                if tc.get("compress_ratios") is not None
                else None
            ),
            compress_rope_theta=float(tc["compress_rope_theta"]),
            rope_factor=float(rs["factor"]),
            beta_fast=float(rs["beta_fast"]),
            beta_slow=float(rs["beta_slow"]),
            orig_len=int(rs["original_max_position_embeddings"]),
        )

    @classmethod
    def from_model_dir(cls, model_dir: str | Path) -> "DeepSeekV41Config":
        resolved = resolve_model_dir(model_dir, config_only=True)
        raw = json.loads((resolved / "config.json").read_text(encoding="utf-8"))
        return cls.from_dict(raw)


def dsv41_packed_row_widths(head_dim: int, rope_dim: int, index_dim: int) -> tuple[int, int, int]:
    """Return ``(comp_v_bytes, comp_s_bytes, idx_k_bytes)`` matching TensorFold's fp8_bf16 layout."""
    if head_dim <= rope_dim or (head_dim - rope_dim) % 64 != 0:
        raise ValueError(f"Unsupported DeepSeek-V4.1 head_dim={head_dim}, rope_dim={rope_dim}")
    nope = head_dim - rope_dim
    n_tiles = nope // 64
    v_bytes = nope + rope_dim * 2
    s_bytes = ((n_tiles + 7) // 8) * 8
    ik_bytes = index_dim + 4
    return v_bytes, s_bytes, ik_bytes


def dsv41_valid_cut_layers(cfg: DeepSeekV41Config) -> list[int]:
    """Return all prefix-invariant valid cut layers for a DeepSeek-V4.1 checkpoint."""
    max_kv = max(cfg.kv_sources)
    max_engram = max(cfg.engram_layers) if cfg.engram_layers else -1
    valid: list[int] = []
    # Post-Engram ratio-2 reuse zone (e.g. 15..19 feeding live Layer 20 compressor)
    if (
        cfg.compress_ratios is not None
        and len(cfg.compress_ratios) >= cfg.layers
        and max_kv in cfg.index_sources
        and all(cfg.compress_ratios[li] == 1 for li in range(max_kv, cfg.layers))
    ):
        for cut in range(max(1, max_engram + 1), max_kv):
            prev_kvs = [ks for ks in cfg.kv_sources if ks < cut]
            prev_ixs = [ixs for ixs in cfg.index_sources if ixs < cut]
            if (
                prev_kvs
                and prev_ixs
                and cfg.compress_ratios[max(prev_kvs)] == 2
                and all(
                    cfg.compress_ratios[li] == 2
                    and li not in cfg.kv_sources
                    and li not in cfg.index_sources
                    for li in range(cut, max_kv)
                )
            ):
                valid.append(cut)
    # Post-max_kv index_source layers (e.g. 20, 24, 28, 32, 36)
    for cut in sorted(cfg.index_sources):
        if cut >= max_kv and cut > max_engram and 0 < cut < cfg.layers:
            if cfg.compress_ratios is None or all(
                cfg.compress_ratios[li] == 1 for li in range(cut, cfg.layers)
            ):
                valid.append(cut)
    return sorted(set(valid))


def build_dsv41_boundary_spec(
    cfg: DeepSeekV41Config,
    cut_layer: int,
    *,
    kv_format: str = "fp8_bf16",
    decoded: bool = False,
) -> BoundarySpec:
    """Build the versioned ``BoundarySpec`` for a DeepSeek-V4.1 cut layer."""
    if kv_format not in ("fp8_bf16", "fp4"):
        raise ValueError(f"Unsupported kv_format={kv_format!r}; expected 'fp8_bf16' or 'fp4'")
    valid = dsv41_valid_cut_layers(cfg)
    if int(cut_layer) not in valid:
        raise ValueError(
            f"cut_layer={cut_layer} is not a valid DeepSeek-V4.1 cut layer (valid: {valid})"
        )
    max_kv = max(cfg.kv_sources)
    v_b, s_b, ik_b = dsv41_packed_row_widths(cfg.head_dim, cfg.rope_dim, cfg.index_head_dim)
    is_ratio2 = int(cut_layer) < max_kv

    if is_ratio2:
        prev_kv = max(ks for ks in cfg.kv_sources if ks < cut_layer)
        prev_idx = max(ixs for ixs in cfg.index_sources if ixs < cut_layer)
        num_prof = {
            "dtype": "BF16",
            "kv_format": kv_format,
            "compress_ratio": 2,
            "kv_source_layer": int(prev_kv),
            "index_source_layer": int(prev_idx),
            "live_kv_source_layer": int(max_kv),
            "rope_dim": int(cfg.rope_dim),
            "fp8_nope_block": 64,
            "cidx_sentinel": -1,
            "representation": "decoded_bf16" if decoded else "packed_fp8_bf16",
        }
        if decoded:
            tensors = {
                "input_ids": TensorSpec("I32", 1, ("T",)),
                "h": TensorSpec("BF16", 3, ("T", cfg.hc, cfg.hidden)),
                "pre": TensorSpec("F32", 2, ("T", cfg.hc)),
                "comp_kv_prev": TensorSpec("BF16", 2, ("T//2", cfg.head_dim)),
                "cidx_prev": TensorSpec("I32", 2, ("T", cfg.index_topk), encoding="causal_ratio2_topk"),
            }
            schema_id = DSV41_RATIO2_DECODED_SCHEMA
        else:
            tensors = {
                "input_ids": TensorSpec("I32", 1, ("T",)),
                "h": TensorSpec("BF16", 3, ("T", cfg.hc, cfg.hidden)),
                "pre": TensorSpec("F32", 2, ("T", cfg.hc)),
                "comp_v_prev": TensorSpec("U8", 2, ("T//2", v_b), encoding="dsv41_fp8_bf16_v"),
                "comp_s_prev": TensorSpec("U8", 2, ("T//2", s_b), encoding="dsv41_ue8m0_s"),
                "cidx_prev": TensorSpec("I32", 2, ("T", cfg.index_topk), encoding="causal_ratio2_topk"),
            }
            schema_id = DSV41_RATIO2_REUSE_SCHEMA
    else:
        num_prof = {
            "dtype": "BF16",
            "kv_format": kv_format,
            "compress_ratio": 1,
            "kv_source_layer": int(max_kv),
            "index_source_layer": int(cut_layer),
            "rope_dim": int(cfg.rope_dim),
            "fp8_nope_block": 64,
            "representation": "decoded_bf16" if decoded else "packed_fp8_bf16",
        }
        if decoded:
            tensors = {
                "input_ids": TensorSpec("I32", 1, ("T",)),
                "h": TensorSpec("BF16", 3, ("T", cfg.hc, cfg.hidden)),
                "pre": TensorSpec("F32", 2, ("T", cfg.hc)),
                "comp_kv_20": TensorSpec("BF16", 2, ("T", cfg.head_dim)),
                "idx_k_20": TensorSpec("BF16", 2, ("T", cfg.index_head_dim)),
            }
            schema_id = DSV41_DECODED_KV_SCHEMA
        else:
            tensors = {
                "input_ids": TensorSpec("I32", 1, ("T",)),
                "h": TensorSpec("BF16", 3, ("T", cfg.hc, cfg.hidden)),
                "pre": TensorSpec("F32", 2, ("T", cfg.hc)),
                "comp_v_20": TensorSpec("U8", 2, ("T", v_b), encoding="dsv41_fp8_bf16_v"),
                "comp_s_20": TensorSpec("U8", 2, ("T", s_b), encoding="dsv41_ue8m0_s"),
                "idx_k_20": TensorSpec("U8", 2, ("T", ik_b), encoding="dsv41_fp8_idx_k"),
            }
            schema_id = DSV41_PACKED_KV_SCHEMA

    return BoundarySpec(
        schema_id=schema_id,
        schema_version=1,
        model_family="deepseek_v41",
        cut_layer=int(cut_layer),
        execution_site=f"layer:{int(cut_layer)}:input",
        numerical_profile=num_prof,
        tensors=tensors,
        prefix_invariant=True,
    )


@torch.no_grad()
def decode_dsv41_fp8_bf16_kv(
    comp_v: torch.Tensor,
    comp_s: torch.Tensor,
    *,
    head_dim: int = 512,
    rope_dim: int = 64,
) -> torch.Tensor:
    """Decode TensorFold packed fp8_bf16 KV rows ``(comp_v [N, v_b], comp_s [N, s_b])`` -> ``bf16 [N, head_dim]``."""
    n = int(comp_v.shape[0])
    nope = head_dim - rope_dim
    n_tiles = nope // 64
    if n == 0:
        return torch.empty((0, head_dim), dtype=BF16, device=comp_v.device)
    nope_fp8 = comp_v[:, :nope].contiguous().view(torch.float8_e4m3fn).to(F32).view(n, n_tiles, 64)
    exp = comp_s[:, :n_tiles].to(torch.int32) - 127
    scales = torch.ldexp(torch.ones((n, n_tiles), dtype=F32, device=comp_v.device), exp)
    nope_bf16 = (nope_fp8 * scales.unsqueeze(-1)).reshape(n, nope).to(BF16)
    rope_bf16 = comp_v[:, nope : nope + rope_dim * 2].contiguous().view(torch.bfloat16).view(n, rope_dim)
    return torch.cat((nope_bf16, rope_bf16), dim=-1)


@torch.no_grad()
def decode_dsv41_fp8_idx_k(idx_k_packed: torch.Tensor, *, index_dim: int = 128) -> torch.Tensor:
    """Decode TensorFold packed FP8 index keys ``u8 [T, index_dim + 4]`` -> ``bf16 [T, index_dim]``."""
    t = int(idx_k_packed.shape[0])
    if t == 0:
        return torch.empty((0, index_dim), dtype=BF16, device=idx_k_packed.device)
    vals = idx_k_packed[:, :index_dim].contiguous().view(torch.float8_e4m3fn).to(F32)
    scale = idx_k_packed[:, index_dim : index_dim + 4].contiguous().view(torch.float32).view(t, 1)
    return (vals * scale).to(BF16)


def validate_dsv41_boundary_tensors(
    tensors: dict[str, torch.Tensor],
    spec: BoundarySpec,
    source: str = "<memory>",
) -> None:
    """DeepSeek-V4.1 semantic validator independent of container format.

    Enforces exact sequence-length coupling across tensors and strict per-row
    causality on ``cidx_prev`` (every entry in row ``r`` must be ``-1`` or in
    ``[0, (r + 1) // 2)``; for ``T=1``, ``n_comp=0`` and all entries must be ``-1``).
    """
    spec.validate_tensors(tensors, source=source)
    ids = tensors["input_ids"]
    t = int(ids.numel())
    if t <= 0:
        raise ValueError(f"Empty DeepSeek-V4.1 boundary sequence in {source}")
    if int(tensors["h"].shape[0]) != t or int(tensors["pre"].shape[0]) != t:
        raise ValueError(
            f"Sequence length mismatch in {source}: input_ids={t}, "
            f"h={tuple(tensors['h'].shape)}, pre={tuple(tensors['pre'].shape)}"
        )

    if spec.schema_id in (DSV41_RATIO2_REUSE_SCHEMA, DSV41_RATIO2_DECODED_SCHEMA):
        n_comp = t // 2
        if spec.schema_id == DSV41_RATIO2_REUSE_SCHEMA:
            if int(tensors["comp_v_prev"].shape[0]) != n_comp or int(tensors["comp_s_prev"].shape[0]) != n_comp:
                raise ValueError(
                    f"Ratio-2 compressed KV row count mismatch in {source}: expected T//2={n_comp}, "
                    f"got comp_v_prev={tuple(tensors['comp_v_prev'].shape)}, comp_s_prev={tuple(tensors['comp_s_prev'].shape)}"
                )
        else:
            if int(tensors["comp_kv_prev"].shape[0]) != n_comp:
                raise ValueError(
                    f"Ratio-2 decoded comp_kv_prev row count mismatch in {source}: expected {n_comp}, "
                    f"got {tuple(tensors['comp_kv_prev'].shape)}"
                )
        cidx = tensors["cidx_prev"]
        if int(cidx.shape[0]) != t:
            raise ValueError(f"cidx_prev row count {cidx.shape[0]} != T={t} in {source}")
        cidx_i64 = cidx.to(torch.int64)
        min_v = int(cidx_i64.min().item()) if cidx_i64.numel() > 0 else -1
        max_v = int(cidx_i64.max().item()) if cidx_i64.numel() > 0 else -1
        if min_v < -1 or (n_comp == 0 and max_v != -1) or (n_comp > 0 and max_v >= n_comp):
            raise ValueError(
                f"Out-of-range DeepSeek-V4.1 cidx_prev in {source}: min={min_v}, max={max_v}, n_comp={n_comp}"
            )
        # Strict per-row causal check: row r may only reference compressed blocks in [0, (r + 1) // 2)
        max_vis = ((torch.arange(t, device=cidx_i64.device, dtype=torch.int64) + 1) // 2).unsqueeze(-1)
        non_causal = (cidx_i64 >= 0) & (cidx_i64 >= max_vis)
        if bool(non_causal.any().item()):
            bad_rows = torch.where(non_causal.any(dim=-1))[0][:4].tolist()
            raise ValueError(
                f"Non-causal DeepSeek-V4.1 cidx_prev in {source}: row(s) {bad_rows} reference compressed blocks >= (r+1)//2"
            )
    elif spec.schema_id == DSV41_PACKED_KV_SCHEMA:
        for k in ("comp_v_20", "comp_s_20", "idx_k_20"):
            if int(tensors[k].shape[0]) != t:
                raise ValueError(f"Tensor {k!r} row count {tensors[k].shape[0]} != T={t} in {source}")
    elif spec.schema_id == DSV41_DECODED_KV_SCHEMA:
        for k in ("comp_kv_20", "idx_k_20"):
            if int(tensors[k].shape[0]) != t:
                raise ValueError(f"Tensor {k!r} row count {tensors[k].shape[0]} != T={t} in {source}")
    else:
        raise ValueError(f"Unknown DeepSeek-V4.1 boundary schema_id {spec.schema_id!r} in {source}")


def decode_dsv41_sample(
    sample: BoundarySample,
    cfg: DeepSeekV41Config,
    *,
    expected_spec: BoundarySpec | None = None,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Validate and decode a DeepSeek-V4.1 ``BoundarySample`` into ``(h, pre, comp_kv, idx_k, cidx_init)``."""
    spec = sample.spec or expected_spec
    if spec is None:
        raise ValueError(
            f"BoundarySample {sample.sample_id!r} has no BoundarySpec; "
            "DeepSeek-V4.1 decoding requires an explicit BoundarySpec"
        )
    if expected_spec is not None and spec.spec_sha256() != expected_spec.spec_sha256():
        # Allow decoded/packed equivalence ONLY if cut_layer and kv_format match? No: enforce exact spec match!
        raise ValueError(
            f"DeepSeek-V4.1 sample {sample.sample_id!r} spec mismatch: "
            f"got {spec.schema_id} ({spec.spec_sha256()[:12]}), "
            f"expected {expected_spec.schema_id} ({expected_spec.spec_sha256()[:12]})"
        )
    all_t = sample.all_boundary_tensors()
    validate_dsv41_boundary_tensors(all_t, spec, source=f"sample:{sample.sample_id}")

    dev = torch.device(device) if device is not None else sample.input_ids.device
    h = sample.tensors["h"].to(device=dev, dtype=BF16)
    pre = sample.tensors["pre"].to(device=dev, dtype=F32)

    if spec.schema_id == DSV41_RATIO2_REUSE_SCHEMA:
        comp_kv = decode_dsv41_fp8_bf16_kv(
            sample.tensors["comp_v_prev"].to(device=dev),
            sample.tensors["comp_s_prev"].to(device=dev),
            head_dim=cfg.head_dim,
            rope_dim=cfg.rope_dim,
        )
        cidx = sample.tensors["cidx_prev"].to(device=dev, dtype=torch.long)
        return h, pre, comp_kv, None, cidx
    if spec.schema_id == DSV41_RATIO2_DECODED_SCHEMA:
        comp_kv = sample.tensors["comp_kv_prev"].to(device=dev, dtype=BF16)
        cidx = sample.tensors["cidx_prev"].to(device=dev, dtype=torch.long)
        return h, pre, comp_kv, None, cidx
    if spec.schema_id == DSV41_PACKED_KV_SCHEMA:
        comp_kv = decode_dsv41_fp8_bf16_kv(
            sample.tensors["comp_v_20"].to(device=dev),
            sample.tensors["comp_s_20"].to(device=dev),
            head_dim=cfg.head_dim,
            rope_dim=cfg.rope_dim,
        )
        idx_k = decode_dsv41_fp8_idx_k(
            sample.tensors["idx_k_20"].to(device=dev), index_dim=cfg.index_head_dim
        )
        return h, pre, comp_kv, idx_k, None
    if spec.schema_id == DSV41_DECODED_KV_SCHEMA:
        comp_kv = sample.tensors["comp_kv_20"].to(device=dev, dtype=BF16)
        idx_k = sample.tensors["idx_k_20"].to(device=dev, dtype=BF16)
        return h, pre, comp_kv, idx_k, None
    raise ValueError(f"Unsupported DeepSeek-V4.1 schema_id {spec.schema_id!r}")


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


class _AllToAll(torch.autograd.Function):
    """Differentiable variable-split ``all_to_all_single`` for Expert Parallelism."""

    @staticmethod
    def forward(
        ctx: Any,
        inp: torch.Tensor,
        out_splits: tuple[int, ...],
        in_splits: tuple[int, ...],
        group: Any,
    ) -> torch.Tensor:
        ctx.out_splits = out_splits
        ctx.in_splits = in_splits
        ctx.group = group
        out_rows = sum(out_splits)
        out = torch.empty((out_rows, *inp.shape[1:]), dtype=inp.dtype, device=inp.device)
        dist.all_to_all_single(
            out,
            inp.contiguous(),
            output_split_sizes=list(out_splits),
            input_split_sizes=list(in_splits),
            group=group,
        )
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, None, None, None]:
        in_rows = sum(ctx.in_splits)
        grad_in = torch.empty((in_rows, *grad_out.shape[1:]), dtype=grad_out.dtype, device=grad_out.device)
        dist.all_to_all_single(
            grad_in,
            grad_out.contiguous(),
            output_split_sizes=list(ctx.in_splits),
            input_split_sizes=list(ctx.out_splits),
            group=ctx.group,
        )
        return grad_in, None, None, None


class Exl3RoutedExperts(nn.Module):
    """Frozen 384 routed EXL3 experts (resident compressed, optionally EP-sharded) + 1 BF16 shared expert."""

    def __init__(
        self,
        *,
        reader: SafetensorsShardReader,
        layer_prefix: str,
        n_experts: int,
        device: torch.device | str,
        chunk_size: int = 32,
        ep_group: Any | None = None,
        ep_rank: int | None = None,
        ep_size: int | None = None,
    ) -> None:
        super().__init__()
        if int(chunk_size) <= 0:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}")
        if ep_group is not None:
            pg_size = int(dist.get_world_size(ep_group))
            pg_rank = int(dist.get_rank(ep_group))
            if ep_size is not None and int(ep_size) != pg_size:
                raise ValueError(f"Explicit ep_size={ep_size} disagrees with ep_group world_size={pg_size}")
            if ep_rank is not None and int(ep_rank) != pg_rank:
                raise ValueError(f"Explicit ep_rank={ep_rank} disagrees with ep_group rank={pg_rank}")
            resolved_size = pg_size
            resolved_rank = pg_rank
        else:
            resolved_size = 1 if ep_size is None else int(ep_size)
            resolved_rank = 0 if ep_rank is None else int(ep_rank)
        if resolved_size <= 0:
            raise ValueError(f"ep_size must be positive, got {resolved_size}")
        if not (0 <= resolved_rank < resolved_size):
            raise ValueError(f"ep_rank={resolved_rank} out of range for ep_size={resolved_size}")
        if resolved_size > 1 and ep_group is None:
            raise ValueError("ep_size > 1 requires a valid distributed ep_group")
        if n_experts % resolved_size != 0:
            raise ValueError(f"n_experts={n_experts} must be divisible by ep_size={resolved_size}")

        self.n_experts = n_experts
        self.chunk_size = int(chunk_size)
        self.ep_group = ep_group if resolved_size > 1 else None
        self.ep_size = resolved_size
        self.ep_rank = resolved_rank
        self.n_local_experts = n_experts // resolved_size
        self.expert_start = resolved_rank * self.n_local_experts
        self.expert_end = self.expert_start + self.n_local_experts
        self.codebook = "mul1"

        # Dequantize the single shared expert once to BF16 (~70 MB per layer).
        sp = f"{layer_prefix}.ffn.shared_experts"
        self.register_buffer("shared_w1", reader.dequant_linear(f"{sp}.w1", device=device, out_dtype=BF16), persistent=False)
        self.register_buffer("shared_w3", reader.dequant_linear(f"{sp}.w3", device=device, out_dtype=BF16), persistent=False)
        self.register_buffer("shared_w2", reader.dequant_linear(f"{sp}.w2", device=device, out_dtype=BF16), persistent=False)

        # Group local routed experts by (w1_bits, w3_bits, w2_bits, w1_cb, w3_cb, w2_cb) so same-width/codebook experts stack cleanly.
        buckets_raw: dict[tuple[float, float, float, str, str, str], list[int]] = {}
        parts_tmp: dict[int, tuple[tuple, tuple, tuple]] = {}
        for local_eid in range(self.n_local_experts):
            global_eid = self.expert_start + local_eid
            ep = f"{layer_prefix}.ffn.experts.{global_eid}"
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
            buckets_raw.setdefault(key, []).append(local_eid)
            parts_tmp[local_eid] = (p1[:3], p3[:3], p2[:3])

        self._bucket_keys: list[tuple[float, float, float, str, str, str]] = sorted(buckets_raw.keys())
        self._bucket_codebooks: list[tuple[str, str, str]] = [(k[3], k[4], k[5]) for k in self._bucket_keys]
        self._expert_to_bucket: dict[int, tuple[int, int]] = {}
        for bi, bkey in enumerate(self._bucket_keys):
            eids = buckets_raw[bkey]
            for pos, leid in enumerate(eids):
                self._expert_to_bucket[leid] = (bi, pos)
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
        wts_flat: torch.Tensor | None,
        chunk_rows: torch.Tensor,
        chunk_flat_idx: torch.Tensor | None,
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
        y_out = y_pad.reshape(c_cnt * m_max, d_in).index_select(0, dst_idx)
        if wts_flat is not None:
            assert chunk_flat_idx is not None
            chunk_wts = wts_flat.index_select(0, chunk_flat_idx)
            y_out = y_out * chunk_wts.unsqueeze(-1)
        return y_out

    def _shared_forward(self, xb: torch.Tensor, swiglu_limit: float) -> torch.Tensor:
        sg = (xb @ self.shared_w1).to(F32).clamp(max=swiglu_limit)
        su = (xb @ self.shared_w3).to(F32).clamp(-swiglu_limit, swiglu_limit)
        shh = (F.silu(sg) * su).to(BF16)
        return (shh @ self.shared_w2).to(F32)

    def _forward_ep(
        self, xb: torch.Tensor, pick: torch.Tensor, wts: torch.Tensor, *, swiglu_limit: float
    ) -> torch.Tensor:
        """All-to-All Expert Parallel MoE forward (supports T=0 idle peer & N_recv=0 cleanly)."""
        t = xb.shape[0]
        d_in = xb.shape[-1]
        dev = xb.device

        if t > 0:
            if torch.is_grad_enabled() and xb.requires_grad:
                y_shared = grad_checkpoint(
                    lambda x_in, _lim=swiglu_limit: self._shared_forward(x_in, _lim),
                    xb,
                    use_reentrant=False,
                )
            else:
                y_shared = self._shared_forward(xb, swiglu_limit)

            top_k = pick.shape[1]
            flat_pick = pick.reshape(-1)
            dst_rank = torch.div(flat_pick, self.n_local_experts, rounding_mode="floor")
            rank_order = torch.argsort(dst_rank, stable=True)
            send_tok_idx = torch.div(rank_order, top_k, rounding_mode="floor")
            send_eids_global = flat_pick.index_select(0, rank_order)
            send_dst = dst_rank.index_select(0, rank_order)
            send_local_eids = send_eids_global - send_dst * self.n_local_experts
            send_wts = wts.reshape(-1).index_select(0, rank_order)
            x_send = xb.index_select(0, send_tok_idx)
            in_counts = torch.bincount(dst_rank, minlength=self.ep_size).to(dtype=torch.int64, device=dev)
        else:
            y_shared = None
            send_tok_idx = torch.empty((0,), dtype=torch.long, device=dev)
            send_local_eids = torch.empty((0,), dtype=torch.int64, device=dev)
            send_wts = torch.empty((0,), dtype=F32, device=dev)
            x_send = xb
            if torch.is_grad_enabled() and not x_send.requires_grad:
                x_send = x_send.detach().requires_grad_(True)
            in_counts = torch.zeros((self.ep_size,), dtype=torch.int64, device=dev)

        all_counts_flat = torch.empty((self.ep_size * self.ep_size,), dtype=torch.int64, device=dev)
        all_gather_fn = getattr(dist, "all_gather_single", dist.all_gather_into_tensor)
        all_gather_fn(all_counts_flat, in_counts.contiguous(), group=self.ep_group)
        all_counts_cpu = all_counts_flat.view(self.ep_size, self.ep_size).cpu().tolist()
        in_splits = tuple(int(v) for v in all_counts_cpu[self.ep_rank])
        out_splits = tuple(int(all_counts_cpu[r][self.ep_rank]) for r in range(self.ep_size))
        n_recv = sum(out_splits)
        any_remote = any(
            all_counts_cpu[r][c] > 0 for r in range(self.ep_size) for c in range(self.ep_size) if r != c
        )

        if any_remote:
            recv_local_eids = torch.empty((n_recv,), dtype=torch.int64, device=dev)
            dist.all_to_all_single(
                recv_local_eids,
                send_local_eids.contiguous(),
                output_split_sizes=list(out_splits),
                input_split_sizes=list(in_splits),
                group=self.ep_group,
            )
            x_recv = _AllToAll.apply(x_send, out_splits, in_splits, self.ep_group)
        else:
            recv_local_eids = send_local_eids
            x_recv = x_send

        if n_recv == 0:
            # Keep autograd link to x_recv intact so dispatch backward always fires in lockstep.
            y_recv = x_recv.to(F32)
        else:
            order = torch.argsort(recv_local_eids, stable=True)
            sorted_leids = recv_local_eids.index_select(0, order)
            counts_cpu = torch.bincount(sorted_leids, minlength=self.n_local_experts).tolist()
            offsets = [0] * (self.n_local_experts + 1)
            acc = 0
            for leid, cnt in enumerate(counts_cpu):
                acc += cnt
                offsets[leid + 1] = acc

            by_bucket: dict[int, list[tuple[int, int]]] = {}
            for leid, cnt in enumerate(counts_cpu):
                if cnt > 0:
                    bi, pos = self._expert_to_bucket[leid]
                    by_bucket.setdefault(bi, []).append((leid, pos))

            y_parts: list[torch.Tensor] = []
            idx_parts: list[torch.Tensor] = []
            for bi, pairs in by_bucket.items():
                pairs.sort(key=lambda ep: counts_cpu[ep[0]])
                for c0 in range(0, len(pairs), self.chunk_size):
                    chunk = pairs[c0 : c0 + self.chunk_size]
                    c_cnt = len(chunk)
                    m_max = max(counts_cpu[leid] for leid, _ in chunk)
                    src_parts: list[int] = []
                    dst_parts: list[int] = []
                    for ci, (leid, _) in enumerate(chunk):
                        s0, s1 = offsets[leid], offsets[leid + 1]
                        src_parts.extend(range(s0, s1))
                        base = ci * m_max
                        dst_parts.extend(range(base, base + (s1 - s0)))
                    pos_t = torch.tensor([p for _, p in chunk], dtype=torch.long, device=dev)
                    src_idx = torch.tensor(src_parts, dtype=torch.long, device=dev)
                    dst_idx = torch.tensor(dst_parts, dtype=torch.long, device=dev)
                    chunk_rows = order.index_select(0, src_idx)
                    if torch.is_grad_enabled() and x_recv.requires_grad:
                        y_valid = grad_checkpoint(
                            lambda x_in, rows, d_idx, p_t, _bi=bi, _c=c_cnt, _m=m_max, _lim=swiglu_limit: (
                                self._run_expert_chunk(x_in, None, rows, None, d_idx, p_t, _bi, _c, _m, _lim)
                            ),
                            x_recv,
                            chunk_rows,
                            dst_idx,
                            pos_t,
                            use_reentrant=False,
                        )
                    else:
                        y_valid = self._run_expert_chunk(
                            x_recv, None, chunk_rows, None, dst_idx, pos_t, bi, c_cnt, m_max, swiglu_limit
                        )
                    y_parts.append(y_valid)
                    idx_parts.append(chunk_rows)
            # Single concat + inverse permutation avoids O(n_chunks) full-buffer index_add copies.
            y_cat = torch.cat(y_parts, dim=0)
            all_rows = torch.cat(idx_parts, dim=0)
            inv = torch.empty_like(all_rows)
            inv[all_rows] = torch.arange(n_recv, dtype=torch.long, device=dev)
            y_recv = y_cat.index_select(0, inv)

        if any_remote:
            y_send = _AllToAll.apply(y_recv, in_splits, out_splits, self.ep_group)
        else:
            y_send = y_recv

        if t > 0:
            assert y_shared is not None
            return y_shared.index_add(0, send_tok_idx, y_send * send_wts.unsqueeze(-1))
        return y_send

    def forward(
        self, x: torch.Tensor, pick: torch.Tensor, wts: torch.Tensor, *, swiglu_limit: float = 10.0
    ) -> torch.Tensor:
        """Compute routed + shared MoE output [T, D] in fp32 with bounded transient forward+backward VRAM."""
        xb = x.to(BF16)
        if int(self.chunk_size) <= 0:
            raise ValueError(f"chunk_size must be positive, got {self.chunk_size}")
        if getattr(self, "ep_size", 1) > 1:
            return self._forward_ep(xb, pick, wts, swiglu_limit=swiglu_limit)

        # 1. Shared expert (weight 1.0 for every token)
        if torch.is_grad_enabled() and xb.requires_grad:
            y = grad_checkpoint(
                lambda x_in, _lim=swiglu_limit: self._shared_forward(x_in, _lim),
                xb,
                use_reentrant=False,
            )
        else:
            y = self._shared_forward(xb, swiglu_limit)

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
    """Single DeepSeek-V4.1-Flash tail layer (ratio-2 reuse 15..19, ratio-1 source 20, or upper 21..39)."""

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
        kv_format: str = "fp4",
        load_compressor: bool = False,
        ep_group: Any | None = None,
        ep_rank: int | None = None,
        ep_size: int | None = None,
    ) -> None:
        super().__init__()
        if kv_format not in ("fp4", "fp8_bf16"):
            raise ValueError(f"Unsupported kv_format={kv_format!r}; expected 'fp4' or 'fp8_bf16'")
        self.layer_idx = layer_idx
        self.cfg = cfg
        self.fp8_wo_a = fp8_wo_a
        self.kv_format = kv_format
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
                reader.load_linear(f"{p}.attn.indexer.wq_b", device=device, out_dtype=BF16),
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

        self.load_compressor = bool(load_compressor)
        if self.load_compressor:
            if cfg.compress_ratios is not None and cfg.compress_ratios[layer_idx] != 1:
                raise ValueError(
                    f"Live tail compressor on layer {layer_idx} requires compress_ratio == 1 "
                    f"(got {cfg.compress_ratios[layer_idx]})"
                )
            self.register_buffer(
                "comp_wkv",
                reader.load_linear(f"{p}.attn.compressor.wkv", device=device, out_dtype=BF16),
                persistent=False,
            )
            self.register_buffer(
                "comp_norm",
                plain(f"{p}.attn.compressor.norm.weight"),
                persistent=False,
            )
            self.register_buffer(
                "ix_wk",
                reader.load_linear(f"{p}.attn.indexer.wk", device=device, out_dtype=BF16),
                persistent=False,
            )
            self.register_buffer(
                "ix_knorm",
                plain(f"{p}.attn.indexer.k_norm.weight"),
                persistent=False,
            )
        else:
            self.register_buffer("comp_wkv", None, persistent=False)
            self.register_buffer("comp_norm", None, persistent=False)
            self.register_buffer("ix_wk", None, persistent=False)
            self.register_buffer("ix_knorm", None, persistent=False)

        self.register_buffer("gate_w", plain(f"{p}.ffn.gate.weight", torch.float16), persistent=False)
        self.register_buffer("gate_b", plain(f"{p}.ffn.gate.bias", F32), persistent=False)
        self.experts = Exl3RoutedExperts(
            reader=reader,
            layer_prefix=p,
            n_experts=cfg.experts,
            device=device,
            chunk_size=expert_chunk_size,
            ep_group=ep_group,
            ep_rank=ep_rank,
            ep_size=ep_size,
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
        if self.kv_format == "fp4":
            iq = fp4_qd_nograd(iq, 32, e4m3_scale=False)
        scale = float(c.index_head_dim**-0.5 * c.index_heads**-0.5)
        if self.kv_format == "fp8_bf16":
            wts = (x.to(F32) @ self.idx_proj.t()) * scale
        else:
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

    def compute_compressed_kv(
        self,
        h: torch.Tensor,
        pre: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute differentiable ratio-1 compressed KV & detached FP8/FP4 index keys (e.g. Layer 20)."""
        if not self.load_compressor:
            raise RuntimeError(f"Layer {self.layer_idx} does not own a loaded live compressor")
        c = self.cfg
        x = rms_norm(hc_pre(h, pre), self.attn_norm, c.eps)
        cw = x.to(BF16) @ self.comp_wkv
        lat = rms_norm(cw, self.comp_norm, c.eps)
        lat_rot = apply_rope_tail(lat, cos, sin, c.rope_dim, inverse=False)
        if self.kv_format == "fp8_bf16":
            comp_nope = fp8_qd_ste(lat_rot[..., :-c.rope_dim], 64)
            comp_kv = torch.cat((comp_nope, lat_rot[..., -c.rope_dim:]), dim=-1)
        else:
            comp_q = fp4_qd_nograd(lat_rot, block=16, e4m3_scale=True)
            comp_kv = lat_rot + (comp_q - lat_rot).detach()
        with torch.no_grad():
            kp = lat.detach().to(BF16) @ self.ix_wk
            kn = rms_norm(kp, self.ix_knorm, c.eps)
            kn = apply_rope_tail(kn, cos, sin, c.rope_dim, inverse=False)
            if self.kv_format == "fp8_bf16":
                idx_k = fp8_qd_nograd(kn, c.index_head_dim)
            else:
                idx_k = fp4_qd_nograd(kn, block=32, e4m3_scale=False)
        return comp_kv, idx_k

    def _attention(
        self,
        x: torch.Tensor,
        comp_kv_20: torch.Tensor,
        idx_k_20: torch.Tensor | None,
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
        if self.kv_format == "fp8_bf16":
            kv_nope = fp8_qd_ste(kv[..., :-c.rope_dim], 64)
            kv = torch.cat((kv_nope, kv[..., -c.rope_dim:]), dim=-1)
        else:
            kv = fp8_qd_ste(kv, 32)

        # Sliding window indices for positions 0..n-1
        wpos = (pos[:, None] - (c.window - 1)).clamp_min(0) + torch.arange(c.window, device=x.device)[None, :]
        widx = torch.where(wpos <= pos[:, None], wpos, -1)

        if self.is_index_source:
            if idx_k_20 is None:
                raise RuntimeError(f"Layer {self.layer_idx} is an index_source and requires idx_k")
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
        idx_k_20: torch.Tensor | None,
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

    def _ffn_pre(
        self, h: torch.Tensor, a_pre: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        f_pre, f_post, f_comb = hc_mixes(h, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base, self.cfg)
        x = rms_norm(hc_pre(h, a_pre), self.ffn_norm, self.cfg.eps)
        return x, f_pre, f_post, f_comb

    def _ffn_step(
        self, h: torch.Tensor, a_pre: torch.Tensor, *, checkpoint_local: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        res = h
        if checkpoint_local and torch.is_grad_enabled() and (h.requires_grad or a_pre.requires_grad):
            x, f_pre, f_post, f_comb = grad_checkpoint(self._ffn_pre, h, a_pre, use_reentrant=False)
        else:
            x, f_pre, f_post, f_comb = self._ffn_pre(h, a_pre)
        y_moe = self._moe(x)
        if checkpoint_local and torch.is_grad_enabled() and (y_moe.requires_grad or res.requires_grad):
            h_out = grad_checkpoint(hc_post, y_moe, res, f_post, f_comb, use_reentrant=False)
        else:
            h_out = hc_post(y_moe, res, f_post, f_comb)
        return h_out, f_pre

    def _ffn_step_empty(self, h: torch.Tensor, a_pre: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Zero-token EP participation step preserving a strict linear autograd chain across layers."""
        x_empty = h[:, 0, :]
        pick_empty = torch.empty((0, self.cfg.top_k), dtype=torch.long, device=h.device)
        wts_empty = torch.empty((0, self.cfg.top_k), dtype=F32, device=h.device)
        y_moe = self.experts(x_empty, pick_empty, wts_empty, swiglu_limit=self.cfg.swiglu_limit)
        h_out = y_moe.to(h.dtype).unsqueeze(1).expand(-1, self.cfg.hc, -1)
        return h_out, a_pre

    def forward(
        self,
        h: torch.Tensor,
        pre: torch.Tensor,
        comp_kv_20: torch.Tensor,
        idx_k_20: torch.Tensor | None,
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
        kv_format: str = "fp4",
        ep_group: Any | None = None,
        ep_rank: int | None = None,
        ep_size: int | None = None,
        target_modules: Sequence[str] | None = None,
    ) -> None:
        super().__init__()
        max_kv = max(cfg.kv_sources)
        max_engram = max(cfg.engram_layers) if cfg.engram_layers else -1
        if cut_layer <= 0 or cut_layer >= cfg.layers:
            raise ValueError(f"cut_layer={cut_layer} out of valid range (0, {cfg.layers})")
        if cut_layer <= max_engram:
            raise ValueError(
                f"cut_layer={cut_layer} must be strictly after the last Engram layer ({max_engram})"
            )
        if cut_layer >= max_kv:
            if cut_layer not in cfg.index_sources:
                raise ValueError(
                    f"cut_layer={cut_layer} must be an index_source >= {max_kv} "
                    f"(valid: {[i for i in cfg.index_sources if i >= max_kv]})"
                )
            if cfg.compress_ratios is not None:
                if len(cfg.compress_ratios) < cfg.layers or any(
                    cfg.compress_ratios[li] != 1 for li in range(cut_layer, cfg.layers)
                ):
                    raise ValueError(
                        f"cut_layer={cut_layer} requires compress_ratios[{cut_layer}:{cfg.layers}] == 1"
                    )
            self.expects_prev_reuse = False
        else:
            # Post-Engram ratio-2 reuse zone (e.g. cut_layer=15..19 feeding live Layer 20 compressor):
            # layers [cut_layer, max_kv) must be pure ratio-2 reuse layers backed by an earlier ratio-2
            # kv_source/index_source (e.g. layer 14), and layers [max_kv, layers) must be ratio-1 with
            # max_kv also an index_source.
            if cfg.compress_ratios is None or len(cfg.compress_ratios) < cfg.layers:
                raise ValueError(
                    f"cut_layer={cut_layer} < max(kv_sources)={max_kv} requires compress_ratios in config"
                )
            if any(cfg.compress_ratios[li] != 2 for li in range(cut_layer, max_kv)):
                raise ValueError(
                    f"cut_layer={cut_layer} requires compress_ratios[{cut_layer}:{max_kv}] == 2"
                )
            if any(cfg.compress_ratios[li] != 1 for li in range(max_kv, cfg.layers)):
                raise ValueError(
                    f"cut_layer={cut_layer} requires compress_ratios[{max_kv}:{cfg.layers}] == 1"
                )
            if any(li in cfg.kv_sources or li in cfg.index_sources for li in range(cut_layer, max_kv)):
                raise ValueError(
                    f"cut_layer={cut_layer} requires layers [{cut_layer}, {max_kv}) to be reuse-only "
                    f"(no intermediate kv_source/index_source)"
                )
            if max_kv not in cfg.index_sources:
                raise ValueError(f"cut_layer={cut_layer} requires max(kv_sources)={max_kv} to be an index_source")
            prev_kvs = [ks for ks in cfg.kv_sources if ks < cut_layer]
            prev_ixs = [ixs for ixs in cfg.index_sources if ixs < cut_layer]
            if not prev_kvs or cfg.compress_ratios[max(prev_kvs)] != 2 or not prev_ixs:
                raise ValueError(
                    f"cut_layer={cut_layer} requires an earlier ratio-2 kv_source and index_source"
                )
            self.expects_prev_reuse = True
        self.live_kv_source_layer: int | None = max_kv if self.expects_prev_reuse else None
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
        self.kv_format = str(kv_format)
        self.supports_ep: bool = True
        self.adapter_profile = DEEPSEEK_V41_PROFILE
        self.spec: BoundarySpec = build_dsv41_boundary_spec(cfg, cut_layer, kv_format=self.kv_format, decoded=False)
        self._decoded_spec: BoundarySpec = build_dsv41_boundary_spec(cfg, cut_layer, kv_format=self.kv_format, decoded=True)
        if ep_group is not None:
            pg_size = int(dist.get_world_size(ep_group))
            pg_rank = int(dist.get_rank(ep_group))
            if ep_size is not None and int(ep_size) != pg_size:
                raise ValueError(f"Explicit ep_size={ep_size} disagrees with ep_group world_size={pg_size}")
            if ep_rank is not None and int(ep_rank) != pg_rank:
                raise ValueError(f"Explicit ep_rank={ep_rank} disagrees with ep_group rank={pg_rank}")
            resolved_ep_size = pg_size
            resolved_ep_rank = pg_rank
        else:
            resolved_ep_size = 1 if ep_size is None else int(ep_size)
            resolved_ep_rank = 0 if ep_rank is None else int(ep_rank)
        if resolved_ep_size <= 0:
            raise ValueError(f"ep_size must be positive, got {resolved_ep_size}")
        if not (0 <= resolved_ep_rank < resolved_ep_size):
            raise ValueError(f"ep_rank={resolved_ep_rank} out of range for ep_size={resolved_ep_size}")
        if resolved_ep_size > 1 and ep_group is None:
            raise ValueError("ep_size > 1 requires a valid distributed ep_group")
        if cfg.experts % resolved_ep_size != 0:
            raise ValueError(f"cfg.experts={cfg.experts} must be divisible by ep_size={resolved_ep_size}")
        self.ep_group = ep_group if resolved_ep_size > 1 else None
        self.ep_size = resolved_ep_size
        self.ep_rank = resolved_ep_rank
        self._adapter_state: dict[str, bool] = {"enabled": True}

        target_set = set(target_projections)
        explicit_by_layer: dict[int, set[str]] | None = None
        if target_modules is not None:
            explicit_by_layer = {}
            wo_a_slices_by_layer: dict[int, set[int]] = {}
            for tm in target_modules:
                parts = str(tm).split(".")
                if len(parts) == 4 and parts[0] == "layers" and parts[2] == "attn" and parts[3] in ("wq_a", "wq_b", "wkv", "wo_b"):
                    li = int(parts[1])
                    if not (self.cut_layer <= li < cfg.layers):
                        raise ValueError(f"target_modules entry {tm!r} outside tail layers [{self.cut_layer}, {cfg.layers})")
                    explicit_by_layer.setdefault(li, set()).add(parts[3])
                elif len(parts) == 6 and parts[0] == "layers" and parts[2] == "attn" and parts[3] == "wo_a" and parts[4] == "slice":
                    li = int(parts[1])
                    if not (self.cut_layer <= li < cfg.layers):
                        raise ValueError(f"target_modules entry {tm!r} outside tail layers [{self.cut_layer}, {cfg.layers})")
                    wo_a_slices_by_layer.setdefault(li, set()).add(int(parts[5]))
                else:
                    raise ValueError(f"Unsupported target_modules entry {tm!r} for DeepSeekV41Tail")
            for li, slices in wo_a_slices_by_layer.items():
                if slices != set(range(cfg.o_groups)):
                    raise ValueError(
                        f"Partial wo_a slice targets on layer {li} are unsupported (got {sorted(slices)}, need 0..{cfg.o_groups - 1})"
                    )
                explicit_by_layer.setdefault(li, set()).add("wo_a")

        self.layers = nn.ModuleList(
            [
                DeepSeekV41TailLayer(
                    layer_idx=li,
                    cfg=cfg,
                    reader=reader,
                    adapter_state=self._adapter_state,
                    target_projections=(explicit_by_layer.get(li, set()) if explicit_by_layer is not None else target_set),
                    lora_r=lora_r,
                    lora_alpha=lora_alpha,
                    device=device,
                    fp8_wo_a=fp8_wo_a,
                    expert_chunk_size=expert_chunk_size,
                    kv_format=kv_format,
                    load_compressor=(self.live_kv_source_layer == li),
                    ep_group=self.ep_group,
                    ep_rank=self.ep_rank,
                    ep_size=self.ep_size,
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
        kv_format: str = "fp4",
        ep_group: Any | None = None,
        ep_rank: int | None = None,
        ep_size: int | None = None,
        target_modules: Sequence[str] | None = None,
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
                kv_format=kv_format,
                ep_group=ep_group,
                ep_rank=ep_rank,
                ep_size=ep_size,
                target_modules=target_modules,
            )

    def is_adapter_enabled(self) -> bool:
        return bool(self._adapter_state["enabled"])

    def set_adapter_enabled(self, enabled: bool) -> None:
        self._adapter_state["enabled"] = bool(enabled)

    @contextlib.contextmanager
    def disable_adapter(self) -> Iterator[None]:
        prev = self._adapter_state["enabled"]
        self._adapter_state["enabled"] = False
        try:
            yield
        finally:
            self._adapter_state["enabled"] = prev

    def forward_sample(
        self,
        sample: BoundarySample,
        *,
        logit_indices: torch.Tensor | None = None,
        all_logits: bool = True,
    ) -> torch.Tensor:
        """Protocol-compliant entry point consuming a validated ``BoundarySample``."""
        dev = self.norm_weight.device
        if sample.spec is None:
            raise ValueError(
                f"DeepSeekV41Tail.forward_sample requires an explicit BoundarySpec on sample {sample.sample_id!r}"
            )
        sample_sha = sample.spec.spec_sha256()
        if sample_sha == self.spec.spec_sha256():
            canonical_spec = self.spec
        elif sample_sha == self._decoded_spec.spec_sha256():
            canonical_spec = self._decoded_spec
        else:
            raise ValueError(
                f"Sample {sample.sample_id!r} BoundarySpec does not match canonical DeepSeek-V4.1 "
                f"packed or decoded spec for cut_layer={self.cut_layer}, kv_format={self.kv_format!r}: "
                f"got schema={sample.spec.schema_id!r}, profile={sample.spec.numerical_profile!r}"
            )
        h, pre, comp_kv, idx_k, cidx_init = decode_dsv41_sample(
            sample, self.cfg, expected_spec=canonical_spec, device=dev
        )
        idx_dev = logit_indices.to(device=dev, dtype=torch.long) if logit_indices is not None else None
        return self.forward(
            h,
            pre,
            comp_kv,
            idx_k,
            cidx_init=cidx_init,
            all_logits=all_logits,
            logit_indices=idx_dev,
        )

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def forward_ep_empty(self, device: torch.device | str | None = None) -> torch.Tensor:
        """Participate in EP MoE collectives with 0 local tokens (no-grad or autograd)."""
        dev = torch.device(device) if device is not None else self.norm_weight.device
        h = torch.empty((0, self.cfg.hc, self.cfg.hidden), dtype=BF16, device=dev)
        pre = torch.empty((0, self.cfg.hc), dtype=F32, device=dev)
        comp_kv = torch.empty((0, self.cfg.head_dim), dtype=BF16, device=dev)
        if self.expects_prev_reuse:
            cidx_empty = torch.empty((0, self.cfg.index_topk), dtype=torch.long, device=dev)
            return self.forward(h, pre, comp_kv, None, cidx_init=cidx_empty, all_logits=False)
        idx_k = torch.empty((0, self.cfg.index_head_dim), dtype=BF16, device=dev)
        return self.forward(h, pre, comp_kv, idx_k, all_logits=False)

    def forward(
        self,
        h: torch.Tensor,
        pre: torch.Tensor,
        comp_kv_20: torch.Tensor,
        idx_k_20: torch.Tensor | None = None,
        *,
        cidx_init: torch.Tensor | None = None,
        all_logits: bool = True,
        logit_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run layers ``cut_layer..39`` + collapse norm + LM head.

        Args:
            h: ``bf16 [T, 4, 5120]`` hyper-connection streams entering ``cut_layer``.
            pre: ``fp32 [T, 4]`` pre-mix weights carried from ``cut_layer - 1``.
            comp_kv_20: For ``cut_layer >= 20`` (CATBIN01/02), ``bf16 [T, 512]`` compressed KV latents
                from layer 20. For ``cut_layer < 20`` (CATBIN03, e.g. ``cut_layer=15``), ``bf16 [T//2, 512]``
                ratio-2 compressed KV latents from layer 14; layer 20's ``comp_kv_20`` and ``idx_k_20`` are
                recomputed live and differentiably inside the tail.
            idx_k_20: ``bf16 [T, 128]`` index keys from layer 20 (required for ``cut_layer >= 20``;
                ``None`` for ``cut_layer < 20``).
            cidx_init: ``int64 [T, K]`` sanitized layer-14 selection indices (required for ``cut_layer < 20``).
            all_logits: If False (and ``logit_indices`` is None), compute head only on last token.
            logit_indices: Optional 1D int64 positions for which to compute logits (saves LM-head
                memory/compute during preference training by only projecting response positions!).
        """
        t = h.shape[0]
        if t > self.rope_cos.shape[0]:
            raise ValueError(f"Sequence length {t} exceeds rope cache {self.rope_cos.shape[0]}")

        cur_h = h.to(BF16)
        cur_pre = pre.to(F32)
        if torch.is_grad_enabled() and not cur_h.requires_grad:
            cur_h = cur_h.detach().requires_grad_(True)

        if t == 0:
            if self.ep_size > 1:
                for layer in self.layers:
                    cur_h, cur_pre = layer._ffn_step_empty(cur_h, cur_pre)
            x_out = cur_h[:, 0, :].to(F32)
            return (x_out @ self.head_weight[:, :1].to(F32)).expand(0, self.head_weight.shape[1])

        pos = torch.arange(t, dtype=torch.long, device=h.device)
        cos = self.rope_cos[:t]
        sin = self.rope_sin[:t]

        if self.expects_prev_reuse:
            if cidx_init is None:
                raise ValueError(f"cut_layer={self.cut_layer} requires cidx_init (CATBIN03 boundary)")
            if tuple(comp_kv_20.shape) != (t // 2, self.cfg.head_dim):
                raise ValueError(
                    f"cut_layer={self.cut_layer} expects comp_kv_prev shape {(t // 2, self.cfg.head_dim)}, "
                    f"got {tuple(comp_kv_20.shape)}"
                )
            if cidx_init.ndim != 2 or cidx_init.shape[0] != t or cidx_init.shape[1] > self.cfg.index_topk:
                raise ValueError(
                    f"cut_layer={self.cut_layer} expects cidx_init shape ({t}, <={self.cfg.index_topk}), "
                    f"got {tuple(cidx_init.shape)}"
                )
            cur_comp_kv = comp_kv_20
            cur_idx_k: torch.Tensor | None = None
            cidx: torch.Tensor | None = cidx_init.to(device=h.device, dtype=torch.long)
        else:
            if idx_k_20 is None:
                raise ValueError(f"cut_layer={self.cut_layer} requires idx_k_20")
            cur_comp_kv = comp_kv_20
            cur_idx_k = idx_k_20
            cidx = None

        for layer in self.layers:
            if layer.load_compressor:
                # Recompute Layer 20's compressed KV differentiably from cur_h/cur_pre so gradients
                # from ALL layers 20..39 backprop cleanly through comp_kv_20 into layers cut_layer..19.
                cur_comp_kv, cur_idx_k = layer.compute_compressed_kv(cur_h, cur_pre, cos, sin)
            if self.grad_checkpointing and torch.is_grad_enabled():
                # Checkpoint ONLY the attention sub-block; Exl3RoutedExperts already checkpoints
                # each routed-expert chunk individually, avoiding 3x nested MoE recomputation!
                if cur_idx_k is None:
                    assert cidx is not None
                    dummy_ik = torch.empty((0, self.cfg.index_head_dim), dtype=BF16, device=h.device)
                    cur_h, a_pre, cidx = grad_checkpoint(
                        lambda hh, pp, ck, _ik, cs, sn, ps, ci, ly=layer: ly._attn_step(hh, pp, ck, None, cs, sn, ps, ci),
                        cur_h,
                        cur_pre,
                        cur_comp_kv,
                        dummy_ik,
                        cos,
                        sin,
                        pos,
                        cidx,
                        use_reentrant=False,
                    )
                elif cidx is None:
                    dummy_cidx = torch.empty((t, 0), dtype=torch.long, device=h.device)
                    cur_h, a_pre, cidx = grad_checkpoint(
                        lambda hh, pp, ck, ik, cs, sn, ps, _d, ly=layer: ly._attn_step(hh, pp, ck, ik, cs, sn, ps, None),
                        cur_h,
                        cur_pre,
                        cur_comp_kv,
                        cur_idx_k,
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
                        cur_comp_kv,
                        cur_idx_k,
                        cos,
                        sin,
                        pos,
                        cidx,
                        use_reentrant=False,
                    )
                cur_h, cur_pre = layer._ffn_step(cur_h, a_pre, checkpoint_local=True)
            else:
                cur_h, cur_pre, cidx = layer(cur_h, cur_pre, cur_comp_kv, cur_idx_k, cos, sin, pos, cidx)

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

    def save_lora_peft(
        self,
        out_dir: str | Path,
        *,
        base_model_name_or_path: str | None = None,
        revision: str | None = None,
        catpt_metadata: dict[str, Any] | None = None,
        allow_non_serving: bool = False,
        overwrite: bool = False,
    ) -> Path:
        """Atomically export the tail's LoRA adapters as a standard PEFT directory."""
        from ..adapter import save_peft_adapter

        tensors = self.lora_state_dict()
        info = save_peft_adapter(
            out_dir,
            tensors,
            lora_r=self.lora_r,
            lora_alpha=self.lora_alpha,
            cut_layer=self.cut_layer,
            base_model_name_or_path=base_model_name_or_path,
            revision=revision,
            catpt_metadata=catpt_metadata,
            allow_non_serving=allow_non_serving,
            overwrite=overwrite,
        )
        return info.adapter_dir

    def load_lora_peft(
        self,
        adapter_dir: str | Path,
        *,
        allow_non_serving: bool = False,
    ) -> Any:
        """Validate and load a PEFT LoRA directory without partial mutation on error."""
        from ..adapter import load_peft_adapter

        info, tensors = load_peft_adapter(adapter_dir, allow_non_serving=allow_non_serving)

        if info.cut_layer != int(self.cut_layer):
            raise ValueError(
                f"LoRA cut_layer mismatch in {adapter_dir}: got {info.cut_layer}, expected {self.cut_layer}"
            )
        if info.r != int(self.lora_r):
            raise ValueError(
                f"LoRA rank mismatch in {adapter_dir}: got {info.r}, expected {self.lora_r}"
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
            raise ValueError(f"Unexpected LoRA tensors in {adapter_dir}: {sorted(extra)[:5]}")
        for mod, ka, kb in pairs:
            if ka not in tensors or kb not in tensors:
                raise ValueError(f"Missing LoRA pair ({ka}, {kb}) in {adapter_dir}")
            if tuple(tensors[ka].shape) != tuple(mod.lora_A.shape):
                raise ValueError(
                    f"LoRA shape mismatch for {ka} in {adapter_dir}: got {tuple(tensors[ka].shape)}, "
                    f"expected {tuple(mod.lora_A.shape)}"
                )
            if tuple(tensors[kb].shape) != tuple(mod.lora_B.shape):
                raise ValueError(
                    f"LoRA shape mismatch for {kb} in {adapter_dir}: got {tuple(tensors[kb].shape)}, "
                    f"expected {tuple(mod.lora_B.shape)}"
                )

        new_scale = float(info.scale)
        new_alpha = float(info.lora_alpha)

        with torch.no_grad():
            for mod, ka, kb in pairs:
                mod.lora_A.copy_(tensors[ka].to(mod.lora_A.device, dtype=mod.lora_A.dtype))
                mod.lora_B.copy_(tensors[kb].to(mod.lora_B.device, dtype=mod.lora_B.dtype))
                mod.scale = new_scale
                mod.lora_alpha = new_alpha
            self.lora_alpha = new_alpha
        return info

    # TailModel protocol aliases
    save_peft = save_lora_peft
    load_peft = load_lora_peft


class DeepSeekV41TailPlugin:
    """Built-in ``catpt.tails`` plugin for DeepSeek-V4.1-Flash (EXL3 checkpoints)."""

    name: str = "deepseek_v41"
    version: str = __version__

    def supports_config(self, config: dict[str, Any]) -> bool:
        tc = config.get("text_config", config)
        mt = str(config.get("model_type") or tc.get("model_type") or "").lower()
        archs = [str(a) for a in (config.get("architectures") or [])]
        if "deepseek_v41" in mt or any("DeepseekV41" in a or "DeepSeekV41" in a for a in archs):
            return True
        return "hc_mult" in tc and "index_source_layer_ids" in tc and "kv_source_layer_ids" in tc

    def plan(
        self,
        model_dir: str | Path,
        *,
        cut_layer: int,
        num_tokens: int = 0,
        kv_format: str = "fp8_bf16",
        ep_size: int = 1,
        decoded: bool = False,
        **kwargs: Any,
    ) -> PlanReport:
        cfg = DeepSeekV41Config.from_model_dir(model_dir)
        valid_cuts = dsv41_valid_cut_layers(cfg)
        if int(cut_layer) not in valid_cuts:
            return PlanReport(
                model_dir=str(model_dir),
                model_family="deepseek_v41",
                cut_layer=int(cut_layer),
                valid=False,
                valid_cut_layers=valid_cuts,
                reason=f"cut_layer={cut_layer} is not valid for DeepSeek-V4.1 (valid: {valid_cuts})",
                num_tokens=int(num_tokens),
            )
        spec = build_dsv41_boundary_spec(cfg, int(cut_layer), kv_format=kv_format, decoded=decoded)
        # Estimate exact bytes/token for packed or decoded boundary schema
        v_b, s_b, ik_b = dsv41_packed_row_widths(cfg.head_dim, cfg.rope_dim, cfg.index_head_dim)
        common_bpt = 4 + cfg.hc * cfg.hidden * 2 + cfg.hc * 4
        if int(cut_layer) < max(cfg.kv_sources):
            kv_bpt = (cfg.head_dim) if decoded else ((v_b + s_b) // 2)
            bpt = common_bpt + kv_bpt + cfg.index_topk * 4
        else:
            kv_bpt = (cfg.head_dim * 2 + cfg.index_head_dim * 2) if decoded else (v_b + s_b + ik_b)
            bpt = common_bpt + kv_bpt
        n_tail_layers = cfg.layers - int(cut_layer)
        # Rough resident EXL3 (~3 bpw) routed experts (EP-sharded) + BF16 attention + shared expert + LM head
        ep_div = max(1, int(ep_size))
        routed_bytes_per_layer = (cfg.experts / ep_div) * (3 * cfg.hidden * cfg.expert_width) * (3.0 / 8.0)
        attn_shared_bytes_per_layer = (
            cfg.hidden * cfg.q_lora
            + cfg.q_lora * cfg.heads * cfg.head_dim
            + cfg.hidden * cfg.head_dim
            + cfg.heads * cfg.head_dim * (cfg.o_lora / cfg.o_groups)
            + cfg.o_lora * cfg.hidden
            + 3 * cfg.hidden * cfg.expert_width
        ) * 2
        head_bytes = cfg.hidden * cfg.vocab * 2
        est_tail_gib = (n_tail_layers * (routed_bytes_per_layer + attn_shared_bytes_per_layer) + head_bytes) / (1024**3)
        est_cache_gib = (int(num_tokens) * bpt) / (1024**3)
        return PlanReport(
            model_dir=str(model_dir),
            model_family="deepseek_v41",
            cut_layer=int(cut_layer),
            valid=True,
            valid_cut_layers=valid_cuts,
            boundary_spec=spec,
            estimated_tail_weights_gib=est_tail_gib,
            estimated_bytes_per_token=int(bpt),
            estimated_cache_gib=est_cache_gib,
            num_tokens=int(num_tokens),
            extra={"ep_size": ep_div, "tail_layers": n_tail_layers, "kv_format": kv_format},
        )

    def validate_spec(self, spec: BoundarySpec, config: dict[str, Any]) -> None:
        if spec.model_family != "deepseek_v41":
            raise ValueError(f"DeepSeekV41TailPlugin cannot load spec with model_family={spec.model_family!r}")
        if not spec.prefix_invariant:
            raise ValueError("DeepSeekV41 BoundarySpec must satisfy prefix_invariant=True")
        kv_format = spec.numerical_profile.get("kv_format")
        if kv_format not in ("fp8_bf16", "fp4"):
            raise ValueError(
                f"DeepSeekV41 BoundarySpec missing explicit numerical_profile['kv_format'] "
                f"(got {kv_format!r}; expected 'fp8_bf16' or 'fp4')"
            )
        cfg = DeepSeekV41Config.from_dict(config)
        packed = build_dsv41_boundary_spec(cfg, spec.cut_layer, kv_format=kv_format, decoded=False)
        decoded = build_dsv41_boundary_spec(cfg, spec.cut_layer, kv_format=kv_format, decoded=True)
        got_sha = spec.spec_sha256()
        if got_sha not in (packed.spec_sha256(), decoded.spec_sha256()):
            raise ValueError(
                f"DeepSeekV41 BoundarySpec does not match canonical checkpoint spec for cut_layer={spec.cut_layer}, "
                f"kv_format={kv_format!r}: got schema={spec.schema_id!r}, profile={spec.numerical_profile!r}"
            )

    def load_tail(
        self,
        model_dir: str | Path,
        *,
        spec: BoundarySpec,
        **kwargs: Any,
    ) -> DeepSeekV41Tail:
        resolved = resolve_model_dir(model_dir)
        raw_cfg = json.loads((resolved / "config.json").read_text(encoding="utf-8"))
        self.validate_spec(spec, raw_cfg)
        kv_format = str(spec.numerical_profile["kv_format"])
        kwargs.pop("cut_layer", None)
        kwargs.pop("kv_format", None)
        kwargs.pop("trust_remote_code", None)
        if "gradient_checkpointing" in kwargs and "grad_checkpointing" not in kwargs:
            kwargs["grad_checkpointing"] = bool(kwargs.pop("gradient_checkpointing"))
        return DeepSeekV41Tail.from_checkpoint(
            resolved,
            cut_layer=spec.cut_layer,
            kv_format=kv_format,
            **kwargs,
        )
