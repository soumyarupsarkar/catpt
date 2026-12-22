"""Strict step-0 and post-export logit parity verification for CAT."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn.functional as F


@dataclass
class ParityReport:
    n_rows: int
    max_abs_diff: float
    mean_abs_diff: float
    rel_l2_diff: float
    cosine_sim_min: float
    cosine_sim_mean: float
    top1_agreement: float
    top5_overlap: float
    mean_kl_ref_to_test: float
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def verify_logit_parity(
    ref_logits: torch.Tensor,
    test_logits: torch.Tensor,
    *,
    min_top1_agreement: float = 0.99,
    max_mean_kl: float = 0.02,
    max_rel_l2: float = 0.05,
) -> ParityReport:
    """Compare reference engine logits against differentiable PyTorch tail logits.

    Expects shape ``[N, V]`` (or ``[V]``, auto-unsqueezed to ``[1, V]``).
    """
    ref = ref_logits.detach().float()
    tst = test_logits.detach().float().to(ref.device)
    if ref.ndim == 1:
        ref = ref.unsqueeze(0)
    if tst.ndim == 1:
        tst = tst.unsqueeze(0)
    if ref.shape != tst.shape:
        raise ValueError(f"Logit shape mismatch: ref={tuple(ref.shape)} vs test={tuple(tst.shape)}")

    diff = (ref - tst).abs()
    max_abs = float(diff.max().item())
    mean_abs = float(diff.mean().item())
    rel_l2 = float((diff.norm() / ref.norm().clamp_min(1e-12)).item())

    cos = F.cosine_similarity(ref, tst, dim=-1)
    cos_min = float(cos.min().item())
    cos_mean = float(cos.mean().item())

    top1_ref = ref.argmax(dim=-1)
    top1_tst = tst.argmax(dim=-1)
    top1_agree = float((top1_ref == top1_tst).double().mean().item())

    k = min(5, ref.shape[-1])
    t5_ref = ref.topk(k, dim=-1).indices
    t5_tst = tst.topk(k, dim=-1).indices
    overlap_sum = 0.0
    for i in range(ref.shape[0]):
        s_ref = set(t5_ref[i].tolist())
        s_tst = set(t5_tst[i].tolist())
        overlap_sum += len(s_ref & s_tst) / k
    top5_overlap = overlap_sum / max(1, ref.shape[0])

    log_p = F.log_softmax(ref, dim=-1)
    log_q = F.log_softmax(tst, dim=-1)
    p = log_p.exp()
    kl = float((p * (log_p - log_q)).sum(dim=-1).mean().item())

    passed = (
        top1_agree >= min_top1_agreement
        and kl <= max_mean_kl
        and rel_l2 <= max_rel_l2
    )
    return ParityReport(
        n_rows=int(ref.shape[0]),
        max_abs_diff=max_abs,
        mean_abs_diff=mean_abs,
        rel_l2_diff=rel_l2,
        cosine_sim_min=cos_min,
        cosine_sim_mean=cos_mean,
        top1_agreement=top1_agree,
        top5_overlap=top5_overlap,
        mean_kl_ref_to_test=kl,
        passed=passed,
    )


@dataclass
class DeltaParityReport:
    n_rows: int
    ref_delta_norm_mean: float
    test_delta_norm_mean: float
    delta_norm_ratio: float
    delta_rel_l2: float
    delta_cosine_min: float
    delta_cosine_mean: float
    max_abs_logprob_diff: float
    mean_abs_logprob_diff: float
    adapter_effect_detected: bool
    passed: bool
    salient_max_abs_logprob_diff: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def verify_adapter_delta_parity(
    ref_base_logits: torch.Tensor,
    ref_adapted_logits: torch.Tensor,
    test_base_logits: torch.Tensor,
    test_adapted_logits: torch.Tensor,
    *,
    target_ids: torch.Tensor | None = None,
    min_delta_norm: float = 1e-4,
    min_cosine_sim: float = 0.95,
    max_rel_l2: float = 0.25,
    max_abs_logprob_diff: float = 0.05,
    min_salient_prob: float = 1e-3,
) -> DeltaParityReport:
    """Compare centered adapter-on minus adapter-off logit deltas between two runtimes.

    Full-logit parity can appear high even when a LoRA adapter is disabled or missing a
    projection because base-model logits dominate the vector norm. Centering each row
    (removing softmax shift invariance) and comparing ``(adapted - base)`` directly
    isolates the adapter's exact effect on logits and log-probabilities.
    """
    rb = ref_base_logits.detach().float()
    ra = ref_adapted_logits.detach().float().to(rb.device)
    tb = test_base_logits.detach().float().to(rb.device)
    ta = test_adapted_logits.detach().float().to(rb.device)
    if rb.ndim == 1:
        rb = rb.unsqueeze(0)
        ra = ra.unsqueeze(0)
        tb = tb.unsqueeze(0)
        ta = ta.unsqueeze(0)
    if not (rb.shape == ra.shape == tb.shape == ta.shape):
        raise ValueError(
            "Adapter delta parity requires matching shapes; got "
            f"ref_base={tuple(rb.shape)}, ref_adapted={tuple(ra.shape)}, "
            f"test_base={tuple(tb.shape)}, test_adapted={tuple(ta.shape)}"
        )
    if rb.ndim > 2:
        vocab = rb.shape[-1]
        rb = rb.reshape(-1, vocab)
        ra = ra.reshape(-1, vocab)
        tb = tb.reshape(-1, vocab)
        ta = ta.reshape(-1, vocab)

    def _center(x: torch.Tensor) -> torch.Tensor:
        return x - x.mean(dim=-1, keepdim=True)

    ref_delta = _center(ra) - _center(rb)
    test_delta = _center(ta) - _center(tb)

    ref_norms = ref_delta.norm(dim=-1)
    test_norms = test_delta.norm(dim=-1)
    ref_norm_mean = float(ref_norms.mean().item())
    test_norm_mean = float(test_norms.mean().item())
    norm_ratio = test_norm_mean / max(ref_norm_mean, 1e-12)
    delta_rel_l2 = float(((ref_delta - test_delta).norm() / ref_delta.norm().clamp_min(1e-12)).item())

    # Compute row-wise cosine safely (zero vectors get cosine 0.0 instead of NaN)
    denom = (ref_norms * test_norms).clamp_min(1e-12)
    cos = (ref_delta * test_delta).sum(dim=-1) / denom
    zero_mask = (ref_norms < 1e-12) | (test_norms < 1e-12)
    cos = torch.where(zero_mask, torch.zeros_like(cos), cos)
    cos_min = float(cos.min().item())
    cos_mean = float(cos.mean().item())

    ref_lp_delta = F.log_softmax(ra, dim=-1) - F.log_softmax(rb, dim=-1)
    test_lp_delta = F.log_softmax(ta, dim=-1) - F.log_softmax(tb, dim=-1)
    if target_ids is not None:
        idx = target_ids.to(rb.device, dtype=torch.long).reshape(-1, 1)
        if idx.shape[0] != rb.shape[0]:
            raise ValueError(f"target_ids length {idx.shape[0]} != n_rows {rb.shape[0]}")
        ref_lp_delta = ref_lp_delta.gather(-1, idx)
        test_lp_delta = test_lp_delta.gather(-1, idx)
        lp_err = (ref_lp_delta - test_lp_delta).abs()
        max_lp_diff = float(lp_err.max().item())
        mean_lp_diff = float(lp_err.mean().item())
        salient_max_lp_diff = max_lp_diff
        lp_gate_ok = max_lp_diff <= max_abs_logprob_diff
    else:
        lp_err = (ref_lp_delta - test_lp_delta).abs()
        max_lp_diff = float(lp_err.max().item())
        mean_lp_diff = float(lp_err.mean().item())
        if min_salient_prob > 0.0:
            # Strict MAX over all salient tokens (p >= min_salient_prob under base or adapted
            # reference, plus always argmax(ra) and argmax(rb)) so 1e-20 dead tail tokens on
            # 129k vocabularies cannot false-fail under BF16/EXL3 scale jitter while ANY real
            # probability shift on active tokens fails immediately.
            p_ra = F.softmax(ra, dim=-1)
            p_rb = F.softmax(rb, dim=-1)
            salient_mask = (p_ra >= min_salient_prob) | (p_rb >= min_salient_prob)
            rows_ar = torch.arange(rb.shape[0], device=rb.device)
            salient_mask[rows_ar, ra.argmax(dim=-1)] = True
            salient_mask[rows_ar, rb.argmax(dim=-1)] = True
            salient_max_lp_diff = float(lp_err[salient_mask].max().item())
        else:
            salient_max_lp_diff = max_lp_diff
        lp_gate_ok = salient_max_lp_diff <= max_abs_logprob_diff

    effect_detected = ref_norm_mean >= min_delta_norm and test_norm_mean >= min_delta_norm
    passed = (
        effect_detected
        and cos_mean >= min_cosine_sim
        and delta_rel_l2 <= max_rel_l2
        and lp_gate_ok
    )
    return DeltaParityReport(
        n_rows=int(rb.shape[0]),
        ref_delta_norm_mean=ref_norm_mean,
        test_delta_norm_mean=test_norm_mean,
        delta_norm_ratio=norm_ratio,
        delta_rel_l2=delta_rel_l2,
        delta_cosine_min=cos_min,
        delta_cosine_mean=cos_mean,
        max_abs_logprob_diff=max_lp_diff,
        mean_abs_logprob_diff=mean_lp_diff,
        adapter_effect_detected=effect_detected,
        passed=passed,
        salient_max_abs_logprob_diff=salient_max_lp_diff,
    )
