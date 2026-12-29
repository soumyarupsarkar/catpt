"""Batched online RL primitives (Dr. GRPO, RLOO, GRPO, CISPO, Iterative Self-Play DPO) for cached-activation tails.

Because a frozen prefix-invariant trunk maps any generated trajectory ``(x, y)`` to
immutable boundary activations ``h_cut(x, y)``, rollout generation and tail optimization
can alternate cleanly on serving-class hardware without simultaneous runtime residency.

Key primitives:
  - Multi-turn assistant-span token logprob extraction (masks out system/user/tool tokens).
  - Group advantage estimators (`dr_grpo`, `rloo`, and `grpo`) with automatic zero-variance
    group filtering.
  - Self-play preference pair extraction directly from each prompt's own graded rollouts.
  - Clipped policy-gradient surrogate (`cispo` or `ppo`) + capped non-negative Schulman k3 KL
    penalty designed to pair with PyTorch-recomputed ``old_logprobs`` over cached boundaries
    (guaranteeing exact step-0 importance ratio ``rho == 1.0`` even when the rollout engine
    uses quantized or top-p MoE kernels).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from numbers import Integral
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from torch import Tensor


def _require_torch():
    import torch
    import torch.nn.functional as F

    return torch, F


@dataclass
class TrajectoryRecord:
    """One graded trajectory belonging to a prompt group."""

    sample_id: str
    group_id: str
    reward: float
    assistant_spans: list[tuple[int, int]]
    passed: bool = False
    seq_len: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class TrajectoryGroup:
    """All ``K`` sampled rollouts sharing one prompt/prefix."""

    group_id: str
    trajectories: list[TrajectoryRecord]
    prefix_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SelfPlayPair:
    """Preference pair extracted from a single prompt group's own rollouts."""

    pair_id: str
    group_id: str
    chosen: TrajectoryRecord
    rejected: TrajectoryRecord
    reward_gap: float


def compute_group_advantages(
    rewards: list[float] | Any,
    *,
    mode: Literal["rloo", "dr_grpo", "grpo"] = "rloo",
    eps: float = 1e-6,
    min_std: float = 1e-6,
) -> list[float]:
    """Compute per-rollout advantages for a prompt group.

    - ``rloo``: leave-one-out baseline ``r_i - mean(r_{-i})``.
    - ``dr_grpo``: unnormalized group-mean baseline ``r_i - mean(r)`` (Dr. GRPO, strictly K-invariant).
    - ``grpo``: z-scored group baseline ``(r_i - mean(r)) / (std(r) + eps)``.

    Returns all zeros when ``len(rewards) < 2`` or the group has zero reward variance.
    """
    if mode not in ("rloo", "dr_grpo", "grpo"):
        raise ValueError(f"Unsupported advantage mode {mode!r}; expected 'rloo', 'dr_grpo', or 'grpo'")
    if getattr(rewards, "ndim", 1) != 1:
        raise ValueError("Expected a 1D tensor of rollout rewards")
    raw = rewards.tolist() if hasattr(rewards, "tolist") else rewards
    vals = [float(r) for r in raw]
    k = len(vals)
    if k < 2:
        return [0.0] * k
    if max(vals) - min(vals) < min_std:
        return [0.0] * k

    if mode == "rloo":
        total = sum(vals)
        denom = float(k - 1)
        return [r - (total - r) / denom for r in vals]

    mean = sum(vals) / float(k)
    if mode == "dr_grpo":
        return [r - mean for r in vals]

    var = sum((r - mean) ** 2 for r in vals) / float(k)
    std = var**0.5
    if std < min_std:
        return [0.0] * k
    return [(r - mean) / (std + eps) for r in vals]


def select_self_play_pairs(
    group: TrajectoryGroup,
    *,
    min_reward_gap: float = 0.5,
    max_pairs_per_group: int = 2,
    prefer_shorter_winner: bool = True,
) -> list[SelfPlayPair]:
    """Extract high-contrast ``(chosen, rejected)`` preference pairs from a group's own rollouts."""
    if max_pairs_per_group < 1 or len(group.trajectories) < 2:
        return []
    winners = sorted(
        group.trajectories,
        key=lambda t: (-float(t.reward), int(t.seq_len) if prefer_shorter_winner else 0, t.sample_id),
    )
    losers = sorted(
        group.trajectories,
        key=lambda t: (float(t.reward), -int(t.seq_len), t.sample_id),
    )

    pairs: list[SelfPlayPair] = []
    used_w: set[str] = set()
    used_l: set[str] = set()
    for w in winners:
        if len(pairs) >= max_pairs_per_group:
            break
        if w.sample_id in used_w:
            continue
        for l in losers:
            if l.sample_id == w.sample_id or l.sample_id in used_l:
                continue
            gap = float(w.reward) - float(l.reward)
            if gap >= min_reward_gap:
                pairs.append(
                    SelfPlayPair(
                        pair_id=f"{group.group_id}:p{len(pairs)}",
                        group_id=group.group_id,
                        chosen=w,
                        rejected=l,
                        reward_gap=gap,
                    )
                )
                used_w.add(w.sample_id)
                used_l.add(l.sample_id)
                break
    return pairs


def assistant_span_positions_and_targets(
    input_ids: Tensor,
    assistant_spans: list[tuple[int, int]],
) -> tuple[Tensor, Tensor]:
    """Return next-token logit positions ``[L]`` and target token IDs ``[L]`` strictly on assistant spans.

    Supply one sequence of ``input_ids`` shaped ``[T]`` or ``[1, T]``.
    Each span ``(start, end)`` uses Python half-open indexing (``1 <= start < end <= T``),
    so token ``input_ids[tok]`` is predicted from logit position ``tok - 1``.
    """
    torch, _ = _require_torch()
    ids_1d = input_ids.squeeze(0) if input_ids.ndim == 2 else input_ids
    if ids_1d.ndim != 1:
        raise ValueError(f"Expected input_ids [T] or [1, T], got shape {tuple(input_ids.shape)}")
    seq_len = int(ids_1d.shape[0])
    pos_list: list[int] = []
    seen_pos: set[int] = set()
    for s, e in assistant_spans:
        if any(isinstance(i, bool) or not isinstance(i, Integral) for i in (s, e)):
            raise ValueError(f"Assistant span indices must be integers, got ({s!r}, {e!r})")
        if s < 1 or e <= s or e > seq_len:
            raise ValueError(
                f"Invalid assistant span ({s}, {e}) for sequence length {seq_len} (require 1 <= start < end <= T)"
            )
        for tok_idx in range(s, e):
            p = tok_idx - 1
            if p not in seen_pos:
                seen_pos.add(p)
                pos_list.append(p)
    if not pos_list:
        raise ValueError("Empty assistant_spans: at least one assistant token is required")
    pos_list.sort()
    pos_idx = torch.tensor(pos_list, dtype=torch.long, device=ids_1d.device)
    targets = ids_1d.index_select(0, pos_idx + 1).to(dtype=torch.long)
    return pos_idx, targets


def assistant_span_token_logprobs(
    logits: Tensor,
    input_ids: Tensor,
    assistant_spans: list[tuple[int, int]],
) -> Tensor:
    """Compute float32 per-token log-probabilities strictly over multi-turn assistant spans.

    Accepts ``logits`` of shape ``[T, V]`` or ``[1, T, V]`` (full sequence) OR already-indexed
    ``[L, V]`` matching ``assistant_span_positions_and_targets``.
    """
    _, F = _require_torch()
    pos_idx, targets = assistant_span_positions_and_targets(input_ids, assistant_spans)
    lg = logits.squeeze(0) if logits.ndim == 3 and logits.shape[0] == 1 else logits
    if lg.ndim != 2:
        raise ValueError(f"Expected logits [T, V], [1, T, V], or [L, V], got shape {tuple(logits.shape)}")
    if int(lg.shape[0]) == int(targets.shape[0]):
        sel_logits = lg
    elif lg.shape[0] == input_ids.shape[-1]:
        sel_logits = lg.index_select(0, pos_idx.to(device=lg.device))
    else:
        raise ValueError(
            f"Logits length {lg.shape[0]} matches neither assistant span length {targets.shape[0]} "
            f"nor sequence length {input_ids.shape[-1]}"
        )
    logp = F.log_softmax(sel_logits.float(), dim=-1)
    return logp.gather(-1, targets.to(device=logp.device).unsqueeze(-1)).squeeze(-1)


def _validate_logprobs(*logps: Tensor) -> None:
    if logps[0].numel() == 0 or any(t.ndim != 1 or t.shape != logps[0].shape for t in logps):
        raise ValueError(f"Expected nonempty matching 1D logprob tensors, got {[tuple(t.shape) for t in logps]}")


def clipped_pg_kl_loss(
    policy_logps: Tensor,
    old_logps: Tensor,
    ref_logps: Tensor,
    advantage: float,
    *,
    clip_eps: float = 0.2,
    clip_eps_high: float | None = None,
    kl_coef: float = 0.04,
    max_log_ratio: float = 10.0,
    max_kl_per_tok: float = 20.0,
    clip_mode: Literal["ppo", "cispo"] = "ppo",
) -> tuple[Tensor, dict[str, float]]:
    """GRPO/RLOO/Dr.GRPO clipped surrogate loss (PPO or CISPO) + non-negative Schulman k3 KL penalty.

    - ``clip_mode="ppo"``: standard ``-min(r * A, clip(r, 1-eps, 1+eps_hi) * A)`` (zeroes grad on clipped tokens).
    - ``clip_mode="cispo"``: MiniMax-M1 CISPO ``-sg(clip(r, 1-eps, 1+eps_hi)) * A * log pi``
      (keeps rare pivotal tokens learning with bounded importance weight instead of zeroing grad).
    """
    torch, _ = _require_torch()
    if clip_mode not in ("ppo", "cispo"):
        raise ValueError(f"Unsupported clip_mode {clip_mode!r}; expected 'ppo' or 'cispo'")
    _validate_logprobs(policy_logps, old_logps, ref_logps)
    pi = policy_logps.float()
    old = old_logps.detach().to(device=pi.device, dtype=torch.float32)
    ref = ref_logps.detach().to(device=pi.device, dtype=torch.float32)

    eps_lo = float(clip_eps)
    eps_hi = float(clip_eps if clip_eps_high is None else clip_eps_high)
    log_ratio = (pi - old).clamp(-max_log_ratio, max_log_ratio)
    ratio = torch.exp(log_ratio)
    adv = float(advantage)
    clipped_ratio = ratio.clamp(1.0 - eps_lo, 1.0 + eps_hi)
    if clip_mode == "cispo":
        pg_loss = -(clipped_ratio.detach() * adv * pi).mean()
    else:
        surr1 = ratio * adv
        surr2 = clipped_ratio * adv
        pg_loss = -torch.minimum(surr1, surr2).mean()

    # Non-negative Schulman k3 KL estimator: E[r - log(r) - 1] with r = pi_ref / pi
    # Cap per-token k3 to prevent single suppressed-attack tokens (ref-pi >> 5) from exploding gradients.
    log_ref_minus_pi = (ref - pi).clamp(-max_log_ratio, max_log_ratio)
    kl_per_tok = (torch.exp(log_ref_minus_pi) - log_ref_minus_pi - 1.0).clamp(max=float(max_kl_per_tok))
    kl_loss = kl_per_tok.mean()

    total = pg_loss + float(kl_coef) * kl_loss
    clipped_frac = ((ratio < 1.0 - eps_lo) | (ratio > 1.0 + eps_hi)).float().mean().item()
    return total, {
        "pg_loss": float(pg_loss.detach().item()),
        "kl_k3": float(kl_loss.detach().item()),
        "total_loss": float(total.detach().item()),
        "mean_ratio": float(ratio.detach().mean().item()),
        "clipped_frac": float(clipped_frac),
        "advantage": adv,
    }


def round_anchored_dpo_nll_loss(
    policy_chosen_logps: Tensor,
    policy_rejected_logps: Tensor,
    ref_chosen_logps: Tensor,
    ref_rejected_logps: Tensor,
    *,
    beta: float = 2.0,
    nll_weight: float = 0.05,
    length_normalize: bool = True,
) -> tuple[Tensor, dict[str, float]]:
    """Length-normalized DPO + chosen-token NLL over multi-turn assistant logprob vectors."""
    torch, F = _require_torch()
    _validate_logprobs(policy_chosen_logps, ref_chosen_logps)
    _validate_logprobs(policy_rejected_logps, ref_rejected_logps)
    pi_w = policy_chosen_logps.float()
    pi_l = policy_rejected_logps.float()
    ref_w = ref_chosen_logps.detach().to(device=pi_w.device, dtype=torch.float32)
    ref_l = ref_rejected_logps.detach().to(device=pi_l.device, dtype=torch.float32)
    reduce = torch.mean if length_normalize else torch.sum
    margin = float(beta) * ((reduce(pi_w) - reduce(ref_w)) - (reduce(pi_l) - reduce(ref_l)))
    dpo = -F.logsigmoid(margin)
    nll = -pi_w.mean()
    total = dpo + float(nll_weight) * nll
    return total, {
        "dpo_loss": float(dpo.detach().item()),
        "nll_loss": float(nll.detach().item()),
        "margin": float(margin.detach().item()),
        "reward_acc": float(margin.detach().item() > 0.0),
        "total_loss": float(total.detach().item()),
    }
