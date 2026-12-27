"""Batched online RL primitives (Iterative Self-Play DPO, RLOO, GRPO) for cached-activation tails.

Because a frozen prefix-invariant trunk maps any generated trajectory ``(x, y)`` to
immutable boundary activations ``h_cut(x, y)``, rollout generation and tail optimization
can alternate cleanly on serving-class hardware without simultaneous runtime residency.

Key primitives:
  - Multi-turn assistant-span token logprob extraction (masks out system/user/tool tokens).
  - Group advantage estimators (`rloo` leave-one-out and `grpo` group-normalized) with
    automatic zero-variance group filtering.
  - Self-play preference pair extraction directly from each prompt's own graded rollouts.
  - Clipped policy-gradient surrogate + non-negative Schulman k3 KL penalty designed to pair
    with PyTorch-recomputed ``old_logprobs`` over cached boundaries (guaranteeing exact
    step-0 importance ratio ``rho == 1.0`` even when the rollout engine uses quantized or
    top-p MoE kernels).
"""

from __future__ import annotations

from dataclasses import dataclass, field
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


def diagnose_rldm_action_kinds(
    step_probs_per_rollout: list[list[float]],
    step_kinds_per_rollout: list[list[str]],
    *,
    terminal_kinds: tuple[str, ...] = ("mutate", "reply"),
    inspect_kinds: tuple[str, ...] = ("read", "shell"),
) -> dict[str, Any]:
    """Pre-update action-kind diagnostic from RLDM (arXiv:2611.27068v4 Sec. 2 / Tab. 3).

    Checks whether task-completing action kinds score below inspection/read kinds before any
    policy update; when they do, recommends within-kind centering (Eq. 3) over global centering (Eq. 2).
    """
    all_p: list[float] = []
    by_kind: dict[str, list[float]] = {}
    for probs, kinds in zip(step_probs_per_rollout, step_kinds_per_rollout):
        for p, k in zip(probs, kinds):
            pf = float(p)
            all_p.append(pf)
            by_kind.setdefault(str(k), []).append(pf)
    overall_mean = sum(all_p) / max(1, len(all_p))
    kind_means = {k: round(sum(vs) / len(vs), 4) for k, vs in sorted(by_kind.items()) if vs}
    kind_counts = {k: len(vs) for k, vs in sorted(by_kind.items())}
    term_vals = [kind_means[k] for k in terminal_kinds if k in kind_means]
    insp_vals = [kind_means[k] for k in inspect_kinds if k in kind_means]
    recommend_kind_centered = bool(term_vals and insp_vals and min(term_vals) < max(insp_vals) - 0.03)
    return {
        "n_steps": len(all_p),
        "overall_mean": round(overall_mean, 4),
        "kind_means": kind_means,
        "kind_counts": kind_counts,
        "recommend_kind_centered": recommend_kind_centered,
    }


def compute_rldm_turn_advantages(
    rewards: list[float] | Any,
    step_probs_per_rollout: list[list[float]],
    *,
    step_kinds_per_rollout: list[list[str]] | None = None,
    outcome_mode: Literal["rloo", "grpo"] = "rloo",
    rldm_weight: float = 0.3,
    sigma_min: float = 0.1,
    kind_centered: bool = False,
) -> list[list[float]]:
    """Compute per-turn RLDM advantages ``A_{i,k} = A^RL_i + w * c_{i,k}`` (arXiv:2611.27068v4 Eq. 2 & 3).

    Even when all rollouts in a group fail (``A^RL_i == 0``), differing per-step decision-model
    probabilities ``p_{i,k} in [0, 1]`` still yield standardized per-turn credit ``w * c_{i,k}``.
    Setting ``rldm_weight=0.0`` recovers pure outcome-level advantages replicated per turn.
    """
    outcome_advs = compute_group_advantages(rewards, mode=outcome_mode)
    if len(outcome_advs) != len(step_probs_per_rollout):
        raise ValueError(
            f"rewards length {len(outcome_advs)} != step_probs_per_rollout length {len(step_probs_per_rollout)}"
        )
    if abs(float(rldm_weight)) <= 1e-12:
        return [[float(a)] * len(ps) for a, ps in zip(outcome_advs, step_probs_per_rollout)]

    flat_p: list[float] = [float(p) for ps in step_probs_per_rollout for p in ps]
    if not flat_p:
        return [[] for _ in outcome_advs]
    mu_x = sum(flat_p) / float(len(flat_p))
    var_x = sum((p - mu_x) ** 2 for p in flat_p) / float(len(flat_p))
    denom = max(var_x**0.5, float(sigma_min))

    kind_means: dict[str, float] = {}
    if kind_centered:
        if step_kinds_per_rollout is None or len(step_kinds_per_rollout) != len(step_probs_per_rollout):
            raise ValueError("kind_centered=True requires matching step_kinds_per_rollout")
        buckets: dict[str, list[float]] = {}
        for ps, ks in zip(step_probs_per_rollout, step_kinds_per_rollout):
            if len(ps) != len(ks):
                raise ValueError(f"Mismatched per-turn probs ({len(ps)}) and kinds ({len(ks)})")
            for p, k in zip(ps, ks):
                buckets.setdefault(str(k), []).append(float(p))
        kind_means = {k: sum(vs) / float(len(vs)) for k, vs in buckets.items() if vs}

    out: list[list[float]] = []
    w = float(rldm_weight)
    for i, (a_rl, ps) in enumerate(zip(outcome_advs, step_probs_per_rollout)):
        ks = step_kinds_per_rollout[i] if (kind_centered and step_kinds_per_rollout is not None) else None
        turn_advs: list[float] = []
        for j, p in enumerate(ps):
            baseline = kind_means[str(ks[j])] if ks is not None else mu_x
            credit = (float(p) - baseline) / denom
            turn_advs.append(float(a_rl) + w * credit)
        out.append(turn_advs)
    return out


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

    Each span ``(start, end)`` uses Python half-open indexing on ``input_ids`` (``1 <= start < end <= T``),
    so token ``input_ids[tok]`` is predicted from logit position ``tok - 1``.
    """
    torch, _ = _require_torch()
    ids_1d = input_ids.reshape(-1)
    seq_len = int(ids_1d.shape[0])
    pos_list: list[int] = []
    seen_pos: set[int] = set()
    for start, end in assistant_spans:
        s = int(start)
        e = int(end)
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
    elif int(lg.shape[0]) == int(input_ids.reshape(-1).shape[0]):
        sel_logits = lg.index_select(0, pos_idx.to(device=lg.device))
    else:
        raise ValueError(
            f"Logits length {lg.shape[0]} matches neither assistant span length {targets.shape[0]} "
            f"nor sequence length {input_ids.reshape(-1).shape[0]}"
        )
    logp = F.log_softmax(sel_logits.float(), dim=-1)
    return logp.gather(-1, targets.to(device=logp.device).unsqueeze(-1)).squeeze(-1)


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
    pi = policy_logps.float().reshape(-1)
    old = old_logps.detach().float().reshape(-1).to(device=pi.device)
    ref = ref_logps.detach().float().reshape(-1).to(device=pi.device)
    if pi.numel() == 0 or pi.shape != old.shape or pi.shape != ref.shape:
        raise ValueError(
            f"Expected nonempty matching 1D logprob tensors, got pi={tuple(pi.shape)}, "
            f"old={tuple(old.shape)}, ref={tuple(ref.shape)}"
        )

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


def luffy_offpolicy_pg_loss(
    policy_logps: Tensor,
    advantage: float,
    *,
    gamma: float = 0.1,
) -> tuple[Tensor, dict[str, float]]:
    """LUFFY token-level shaped off-policy PG loss (arXiv:2504.14945 §2.3, zero sampled off-policy KL).

    Computes ``L_+ = -A * mean_t(p_t / (p_t + gamma))`` differentiating directly through
    ``p_t = exp(log p_t)`` so rare exploratory tokens lift smoothly without hitting the
    ``1 + clip_eps`` PPO upper clip while high-confidence tokens damp naturally.
    """
    torch, _ = _require_torch()
    pi = policy_logps.float().reshape(-1)
    if pi.numel() == 0:
        raise ValueError("Expected nonempty 1D policy_logps tensor")
    if float(gamma) <= 0.0:
        raise ValueError(f"gamma must be > 0, got {gamma}")
    p = torch.exp(pi.clamp(max=0.0))
    shaped = p / (p + float(gamma))
    adv = float(advantage)
    pg_loss = -(adv * shaped.mean())
    return pg_loss, {
        "off_pg_loss": float(pg_loss.detach().item()),
        "off_mean_p": float(p.detach().mean().item()),
        "off_shaped_p": float(shaped.detach().mean().item()),
        "off_advantage": adv,
    }


def offpolicy_awr_pg_loss(
    policy_logps: Tensor,
    advantage: float,
) -> tuple[Tensor, dict[str, float]]:
    """Advantage-weighted log-prob off-policy PG loss for 100%-self-teacher exploratory winners.

    Computes ``L_+ = -A * mean_t(log p_t)`` (zero sampled off-policy KL). Unlike LUFFY's
    ``p / (p + gamma)``, its gradient w.r.t. ``log p_t`` stays 1.0 (exact 1:1 balance with
    on-policy negative RLOO siblings) and its logit gradient ``1 - p_t`` stays bounded in
    ``[0, 1]`` without vanishing on rare ``p -> 0`` cliff bifurcation tokens.
    """
    torch, _ = _require_torch()
    pi = policy_logps.float().reshape(-1)
    if pi.numel() == 0:
        raise ValueError("Expected nonempty 1D policy_logps tensor")
    adv = float(advantage)
    pg_loss = -(adv * pi.mean())
    p = torch.exp(pi.detach().clamp(max=0.0))
    return pg_loss, {
        "off_pg_loss": float(pg_loss.detach().item()),
        "off_mean_p": float(p.mean().item()),
        "off_mean_nll": float((-pi.detach()).mean().item()),
        "off_advantage": adv,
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
    pi_w = policy_chosen_logps.float().reshape(-1)
    pi_l = policy_rejected_logps.float().reshape(-1)
    ref_w = ref_chosen_logps.detach().float().reshape(-1).to(device=pi_w.device)
    ref_l = ref_rejected_logps.detach().float().reshape(-1).to(device=pi_l.device)
    if pi_w.numel() == 0 or pi_l.numel() == 0 or pi_w.shape != ref_w.shape or pi_l.shape != ref_l.shape:
        raise ValueError("Mismatched or empty chosen/rejected logprob tensors")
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
