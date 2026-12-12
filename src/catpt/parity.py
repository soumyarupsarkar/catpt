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
