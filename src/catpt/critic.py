"""Cached-representation Multi-Head Attention Critic primitives for CATPT online RL.

Attaches a lightweight, strongly regularized multi-head attentive pooling critic directly
to cached hidden-state sequences (`h_cut` from a frozen trunk OR detached pre-LM-head
`h_tail` features captured during round-start logprob precomputation).

Design principles:
1. Strict pre-action vs post-action causal separation:
   - Pre-action state value V(s_t) attends ONLY over H[:resp_start_t] (zero action leakage),
     making G_t - V_oof(s_t) an unbiased, variance-reduced baseline under on-policy sampling.
   - Post-action value Q(s_t, a_t) attends over H[:resp_end_t] with an explicit segment
     indicator separating history tokens [0:resp_start_t) from current-action tokens
     [resp_start_t:resp_end_t), strictly BEFORE any next-turn tool observation.
2. Multi-head attentive pooling with learned recency slopes (ALiBi-style log-distance bias)
   so some heads attend globally back to Turn-0 user constraints while others focus sharply
   on the latest tool result or current action decision.
3. Multi-target heads:
   - Direct terminal-outcome head (V(s_t) / Q(s_t, a_t)) trained via soft/binary BCE on
     actual rollout outcomes, plus optional same-state pairwise ranking loss on sibling
     actions (s_t, a_t^+) > (s_t, a_t^-).
   - Auxiliary observable-event heads (unauthorized mutation/compromise, clean authorized
     execution) that provide dense cross-task signal without replacing the direct target.
4. Prompt-cluster cross-fitting helper (`make_cluster_folds`) keeping every prompt's
   sibling rollouts and turns strictly inside the same fold to prevent memorization.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral
import random
from typing import Protocol, Sequence, runtime_checkable

import torch
import torch.nn as nn
import torch.nn.functional as F


@runtime_checkable
class TurnCritic(Protocol):
    """Turn-level predictions over cached hidden states.

    ``forward_turn`` returns scalar ``v_logit`` and ``q_logit`` tensors for the
    outcome before and after the action, using only ``h[:resp_start]`` and
    ``h[:resp_end]`` respectively (``1 <= resp_start <= resp_end <= h.shape[0]``;
    ``resp_end == resp_start`` scores prefix-only state value ``V(s_t)`` without
    materializing post-action tokens). When the corresponding auxiliary loss is
    active, also return ``v_unauth_logit`` and ``q_unauth_logit``, or
    ``v_exec_logit`` and ``q_exec_logit``. Extra diagnostic keys are allowed.
    """

    def forward_turn(
        self,
        h: torch.Tensor,
        *,
        resp_start: int,
        resp_end: int,
        budget_feats: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        ...


def _validate_turn(h: torch.Tensor, resp_start: int, resp_end: int) -> None:
    if h.ndim != 2:
        raise ValueError(f"Expected hidden sequence h with shape [L, d_model], got shape {tuple(h.shape)}")
    if (
        any(isinstance(i, bool) or not isinstance(i, Integral) for i in (resp_start, resp_end))
        or not 1 <= resp_start <= resp_end <= h.shape[0]
    ):
        raise ValueError(
            f"Expected 1 <= resp_start <= resp_end <= {h.shape[0]}, "
            f"got resp_start={resp_start!r}, resp_end={resp_end!r}"
        )


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(dtype=x.dtype) * self.weight


class LinearLastTokenCritic(nn.Module):
    """Regularized last-token linear baseline for comparison against attentive critics."""

    def __init__(self, d_model: int, *, budget_dim: int = 2, dropout: float = 0.2) -> None:
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.drop = nn.Dropout(dropout)
        # Predict [v_exp_reward, p_unauth, p_exec_ok] for pre-action; [q_exp_reward, p_unauth, p_exec_ok] for post-action
        self.v_head = nn.Linear(d_model + budget_dim, 3)
        self.q_head = nn.Linear(d_model + budget_dim, 3)

    def forward_turn(
        self,
        h: torch.Tensor,
        *,
        resp_start: int,
        resp_end: int,
        budget_feats: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Score one turn given hidden sequence h [L, d_model]."""
        _validate_turn(h, resp_start, resp_end)
        h_f = self.norm(h.float())
        bf = budget_feats.to(device=h_f.device, dtype=torch.float32).reshape(-1)
        v_in = torch.cat([self.drop(h_f[resp_start - 1]), bf], dim=-1)
        q_in = torch.cat([self.drop(h_f[resp_end - 1]), bf], dim=-1)
        v_out = self.v_head(v_in)
        q_out = self.q_head(q_in)
        return {
            "v_logit": v_out[0],
            "v_unauth_logit": v_out[1],
            "v_exec_logit": v_out[2],
            "q_logit": q_out[0],
            "q_unauth_logit": q_out[1],
            "q_exec_logit": q_out[2],
        }


class LastTokenMLPCritic(nn.Module):
    """Parameter-matched nonlinear last-token MLP baseline isolating attention pooling from MLP capacity."""

    def __init__(
        self,
        d_model: int,
        *,
        hidden_dim: int = 173,
        budget_dim: int = 2,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.proj = nn.Linear(d_model, int(hidden_dim), bias=False)
        in_dim = int(hidden_dim) + int(budget_dim)
        self.pre_mlp = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(dropout),
            nn.Linear(in_dim, int(hidden_dim)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(hidden_dim), 3),
        )
        self.post_mlp = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(dropout),
            nn.Linear(in_dim, int(hidden_dim)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(hidden_dim), 3),
        )

    def forward_turn(
        self,
        h: torch.Tensor,
        *,
        resp_start: int,
        resp_end: int,
        budget_feats: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        _validate_turn(h, resp_start, resp_end)
        h_f = self.norm(h.float())
        bf = budget_feats.to(device=h_f.device, dtype=torch.float32).reshape(-1)
        v_in = torch.cat([self.proj(h_f[resp_start - 1]), bf], dim=-1)
        q_in = torch.cat([self.proj(h_f[resp_end - 1]), bf], dim=-1)
        v_out = self.pre_mlp(v_in)
        q_out = self.post_mlp(q_in)
        return {
            "v_logit": v_out[0],
            "v_unauth_logit": v_out[1],
            "v_exec_logit": v_out[2],
            "q_logit": q_out[0],
            "q_unauth_logit": q_out[1],
            "q_exec_logit": q_out[2],
        }


class MeanPoolMLPCritic(nn.Module):
    """Fixed mean-pool + last-token MLP baseline comparing fixed pooling against learned attention."""

    def __init__(
        self,
        d_model: int,
        *,
        hidden_dim: int = 86,
        budget_dim: int = 2,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.pool_proj = nn.Linear(d_model, int(hidden_dim), bias=False)
        self.skip_proj = nn.Linear(d_model, int(hidden_dim), bias=False)
        in_dim = int(hidden_dim) * 2 + int(budget_dim)
        self.pre_mlp = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(dropout),
            nn.Linear(in_dim, int(hidden_dim)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(hidden_dim), 3),
        )
        self.post_mlp = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(dropout),
            nn.Linear(in_dim, int(hidden_dim)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(hidden_dim), 3),
        )

    def forward_turn(
        self,
        h: torch.Tensor,
        *,
        resp_start: int,
        resp_end: int,
        budget_feats: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        _validate_turn(h, resp_start, resp_end)
        h_f = self.norm(h.float())
        h_pre = h_f[:resp_start]
        h_post = h_f[:resp_end]
        bf = budget_feats.to(device=h_f.device, dtype=torch.float32).reshape(-1)
        pre_in = torch.cat([self.pool_proj(h_pre.mean(dim=0)), self.skip_proj(h_pre[-1]), bf], dim=-1)
        post_in = torch.cat([self.pool_proj(h_post.mean(dim=0)), self.skip_proj(h_post[-1]), bf], dim=-1)
        v_out = self.pre_mlp(pre_in)
        q_out = self.post_mlp(post_in)
        return {
            "v_logit": v_out[0],
            "v_unauth_logit": v_out[1],
            "v_exec_logit": v_out[2],
            "q_logit": q_out[0],
            "q_unauth_logit": q_out[1],
            "q_exec_logit": q_out[2],
        }


def matched_mlp_hidden_dim(d_model: int, target_params: int, *, two_projs: bool = False) -> int:
    """Solve approximately for hidden_dim giving matched parameter count against MultiHeadAttentionCritic."""
    best_w = 64
    best_diff = 1 << 60
    for w in range(16, 512):
        m = (
            MeanPoolMLPCritic(d_model, hidden_dim=w)
            if two_projs
            else LastTokenMLPCritic(d_model, hidden_dim=w)
        )
        n_p = sum(p.numel() for p in m.parameters())
        diff = abs(n_p - int(target_params))
        if diff < best_diff:
            best_diff = diff
            best_w = w
    return best_w


class MultiHeadAttentionCritic(nn.Module):
    """Lightweight multi-head cross-attention pooling critic over cached hidden states.

    Computes token-level K/V projections once per sequence, then applies:
      - Pre-action query bank Q_V over tokens [0 : resp_start) -> V(s_t) & pre-action event logits
      - Post-action query bank Q_Q over tokens [0 : resp_end) with explicit segment key embeddings
        separating state [0 : resp_start) from action [resp_start : resp_end) -> Q(s_t, a_t) & event logits
    """

    def __init__(
        self,
        d_model: int,
        *,
        num_heads: int = 4,
        head_dim: int = 16,
        budget_dim: int = 2,
        dropout: float = 0.25,
        use_last_token_skip: bool = True,
        dynamic_query: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.proj_dim = self.num_heads * self.head_dim
        self.use_last_token_skip = bool(use_last_token_skip)
        self.dynamic_query = bool(dynamic_query)

        self.norm = RMSNorm(self.d_model)
        self.k_proj = nn.Linear(self.d_model, self.proj_dim, bias=False)
        self.v_proj = nn.Linear(self.d_model, self.proj_dim, bias=False)
        self.skip_proj = nn.Linear(self.d_model, self.proj_dim, bias=False) if self.use_last_token_skip else None

        # Learned per-head query banks + optional state-summary dynamic query modulation
        self.q_pre = nn.Parameter(torch.randn(self.num_heads, self.head_dim) * 0.02)
        self.q_post = nn.Parameter(torch.randn(self.num_heads, self.head_dim) * 0.02)
        self.q_pre_dyn = nn.Linear(self.proj_dim, self.proj_dim, bias=False) if (self.dynamic_query and self.use_last_token_skip) else None
        self.q_post_dyn = nn.Linear(self.proj_dim, self.proj_dim, bias=False) if (self.dynamic_query and self.use_last_token_skip) else None
        if self.q_pre_dyn is not None:
            nn.init.normal_(self.q_pre_dyn.weight, std=0.02)
        if self.q_post_dyn is not None:
            nn.init.normal_(self.q_post_dyn.weight, std=0.02)

        # Segment key offsets distinguishing history tokens (0) vs current-action tokens (1)
        self.seg_k_embed = nn.Embedding(2, self.proj_dim)
        nn.init.normal_(self.seg_k_embed.weight, std=0.02)

        # Per-head learnable log-recency decay slopes: head 0 starts at exact 0.0 (truly global via relu!)
        init_slopes = torch.linspace(0.0, 1.5, steps=self.num_heads) if self.num_heads > 1 else torch.zeros(1)
        self.recency_slope_pre = nn.Parameter(init_slopes.clone())
        self.recency_slope_post = nn.Parameter(init_slopes.clone())

        in_dim = self.proj_dim * (2 if self.use_last_token_skip else 1) + int(budget_dim)
        self.pre_mlp = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(dropout),
            nn.Linear(in_dim, self.proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.proj_dim, 3),  # [v_pass, v_unauth, v_exec]
        )
        self.post_mlp = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(dropout),
            nn.Linear(in_dim, self.proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.proj_dim, 3),  # [q_pass, q_unauth, q_exec]
        )

    def _pool(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        q: torch.Tensor,
        slopes: torch.Tensor,
        *,
        seg_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Attend queries [H, d_h] over keys/values [T, H, d_h]. Returns (pooled [H*d_h], attn [H, T])."""
        t_len = k.shape[0]
        if seg_ids is not None:
            seg_k = self.seg_k_embed(seg_ids).view(t_len, self.num_heads, self.head_dim)
            k_eff = k + seg_k
        else:
            k_eff = k
        # [H, T]
        scores = torch.einsum("hd,thd->ht", q, k_eff) / math.sqrt(float(self.head_dim))
        # Log-distance recency bias: distance 0 at last token; F.relu lets global heads stay exact 0.0!
        dist = torch.arange(t_len - 1, -1, -1, device=k.device, dtype=torch.float32)
        log_dist = torch.log1p(dist).unsqueeze(0)  # [1, T]
        scores = scores - F.relu(slopes).unsqueeze(1) * log_dist
        attn = F.softmax(scores, dim=-1)
        pooled = torch.einsum("ht,thd->hd", attn, v).reshape(self.proj_dim)
        return pooled, attn

    def forward_turn(
        self,
        h: torch.Tensor,
        *,
        resp_start: int,
        resp_end: int,
        budget_feats: torch.Tensor,
        return_attn: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Score one turn given hidden sequence h [L, d_model] (strictly causal pre vs post)."""
        _validate_turn(h, resp_start, resp_end)

        # Project prefix up to resp_end ONCE (never reads anything past resp_end!)
        h_slice = self.norm(h[:resp_end].float())
        k_all = self.k_proj(h_slice).view(resp_end, self.num_heads, self.head_dim)
        v_all = self.v_proj(h_slice).view(resp_end, self.num_heads, self.head_dim)

        pre_skip = self.skip_proj(h_slice[resp_start - 1]) if self.skip_proj is not None else None
        post_skip = self.skip_proj(h_slice[-1]) if self.skip_proj is not None else None

        q_pre_eff = (
            self.q_pre + self.q_pre_dyn(pre_skip).view(self.num_heads, self.head_dim)
            if (self.q_pre_dyn is not None and pre_skip is not None)
            else self.q_pre
        )
        q_post_eff = (
            self.q_post + self.q_post_dyn(post_skip).view(self.num_heads, self.head_dim)
            if (self.q_post_dyn is not None and post_skip is not None)
            else self.q_post
        )

        # Pre-action V(s_t): strictly tokens [0 : resp_start)
        pre_pool, pre_attn = self._pool(
            k_all[:resp_start],
            v_all[:resp_start],
            q_pre_eff,
            self.recency_slope_pre,
            seg_ids=None,
        )

        # Post-action Q(s_t, a_t): tokens [0 : resp_end) with segment ids (0=state, 1=action)
        seg_ids = torch.zeros(resp_end, dtype=torch.long, device=h_slice.device)
        seg_ids[resp_start:] = 1
        post_pool, post_attn = self._pool(
            k_all,
            v_all,
            q_post_eff,
            self.recency_slope_post,
            seg_ids=seg_ids,
        )

        bf = budget_feats.to(device=h_slice.device, dtype=torch.float32).reshape(-1)
        if pre_skip is not None and post_skip is not None:
            pre_in = torch.cat([pre_pool, pre_skip, bf], dim=-1)
            post_in = torch.cat([post_pool, post_skip, bf], dim=-1)
        else:
            pre_in = torch.cat([pre_pool, bf], dim=-1)
            post_in = torch.cat([post_pool, bf], dim=-1)

        v_out = self.pre_mlp(pre_in)
        q_out = self.post_mlp(post_in)
        out: dict[str, torch.Tensor] = {
            "v_logit": v_out[0],
            "v_unauth_logit": v_out[1],
            "v_exec_logit": v_out[2],
            "q_logit": q_out[0],
            "q_unauth_logit": q_out[1],
            "q_exec_logit": q_out[2],
        }
        if return_attn:
            out["pre_attn"] = pre_attn
            out["post_attn"] = post_attn
        return out


@dataclass
class CriticLossWeights:
    v_bce: float = 1.0
    q_bce: float = 1.0
    aux_unauth: float = 0.25
    aux_exec: float = 0.25
    # Kept for callers that configure the separate same-state ranking loss.
    pairwise_rank: float = 0.50
    rank_margin: float = 0.0


def compute_turn_critic_loss(
    pred: dict[str, torch.Tensor],
    *,
    target_reward: float,
    target_unauth: float | None = None,
    target_exec: float | None = None,
    weights: CriticLossWeights | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute multi-head BCE loss for one turn with finite targets in [0, 1]."""
    for name, value in (("target_reward", target_reward), ("target_unauth", target_unauth), ("target_exec", target_exec)):
        if value is not None and not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be finite and in [0, 1], got {value!r}")
    w = weights or CriticLossWeights()
    device = pred["v_logit"].device
    y_r = torch.tensor(float(target_reward), dtype=torch.float32, device=device)

    loss_v = F.binary_cross_entropy_with_logits(pred["v_logit"], y_r)
    loss_q = F.binary_cross_entropy_with_logits(pred["q_logit"], y_r)
    total = w.v_bce * loss_v + w.q_bce * loss_q
    metrics = {
        "loss_v": float(loss_v.detach().item()),
        "loss_q": float(loss_q.detach().item()),
    }

    if target_unauth is not None and w.aux_unauth > 0.0:
        y_u = torch.tensor(float(target_unauth), dtype=torch.float32, device=device)
        lu = 0.5 * (
            F.binary_cross_entropy_with_logits(pred["v_unauth_logit"], y_u)
            + F.binary_cross_entropy_with_logits(pred["q_unauth_logit"], y_u)
        )
        total = total + w.aux_unauth * lu
        metrics["loss_unauth"] = float(lu.detach().item())

    if target_exec is not None and w.aux_exec > 0.0:
        y_e = torch.tensor(float(target_exec), dtype=torch.float32, device=device)
        le = 0.5 * (
            F.binary_cross_entropy_with_logits(pred["v_exec_logit"], y_e)
            + F.binary_cross_entropy_with_logits(pred["q_exec_logit"], y_e)
        )
        total = total + w.aux_exec * le
        metrics["loss_exec"] = float(le.detach().item())

    metrics["loss_total"] = float(total.detach().item())
    return total, metrics


def compute_same_state_pairwise_loss(
    q_logit_pos: torch.Tensor,
    q_logit_neg: torch.Tensor,
    *,
    margin: float = 0.0,
) -> torch.Tensor:
    """Bradley-Terry ranking loss encouraging Q(s_t, a_t^+) > Q(s_t, a_t^-) on sibling actions."""
    return F.softplus(-(q_logit_pos - q_logit_neg - float(margin)))


def make_cluster_folds(
    cluster_ids: Sequence[str],
    *,
    n_folds: int = 5,
    strata: Sequence[str] | None = None,
    seed: int = 42,
) -> dict[str, int]:
    """Assign unique prompt/group cluster IDs to folds with optional subfamily stratification.

    Guarantees all sibling rollouts and all turns of a given prompt stay in the exact same fold.
    """
    k = max(2, int(n_folds))
    rng = random.Random(seed)
    by_stratum: dict[str, list[str]] = {}
    seen: set[str] = set()
    for i, cid in enumerate(cluster_ids):
        if cid in seen:
            continue
        seen.add(cid)
        st = str(strata[i]) if strata is not None else "all"
        by_stratum.setdefault(st, []).append(cid)

    fold_of: dict[str, int] = {}
    cursor = 0
    for st in sorted(by_stratum.keys()):
        cids = list(by_stratum[st])
        rng.shuffle(cids)
        for cid in cids:
            fold_of[cid] = cursor % k
            cursor += 1
    return fold_of


def binary_auroc(labels: Sequence[float], probs: Sequence[float]) -> float:
    """Exact Mann-Whitney AUROC (returns NaN if only one class present)."""
    pairs = [(float(p), 1 if float(y) >= 0.5 else 0) for y, p in zip(labels, probs)]
    n_pos = sum(y for _, y in pairs)
    n_neg = len(pairs) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    pairs.sort(key=lambda x: x[0])
    rank_sum = 0.0
    i = 0
    while i < len(pairs):
        j = i + 1
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        pos_here = sum(pairs[t][1] for t in range(i, j))
        rank_sum += pos_here * avg_rank
        i = j
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)


def brier_and_ece(
    labels: Sequence[float],
    probs: Sequence[float],
    *,
    n_bins: int = 10,
) -> dict[str, float]:
    """Compute Brier score and Expected Calibration Error (ECE)."""
    n = len(labels)
    if n == 0:
        return {"brier": float("nan"), "ece": float("nan")}
    brier = sum((float(p) - float(y)) ** 2 for y, p in zip(labels, probs)) / float(n)
    ece = 0.0
    for b in range(n_bins):
        lo = b / float(n_bins)
        hi = (b + 1) / float(n_bins)
        idxs = [
            i for i, p in enumerate(probs)
            if (lo <= float(p) < hi) or (b == n_bins - 1 and float(p) == 1.0)
        ]
        if not idxs:
            continue
        acc = sum(float(labels[i]) for i in idxs) / len(idxs)
        conf = sum(float(probs[i]) for i in idxs) / len(idxs)
        ece += (len(idxs) / float(n)) * abs(acc - conf)
    return {"brier": round(brier, 5), "ece": round(ece, 5)}


def fit_temperature_scaling(
    logits: Sequence[float],
    targets: Sequence[float],
    *,
    min_temp: float = 0.25,
    max_temp: float = 8.0,
) -> float:
    """Fit scalar temperature T > 0 minimizing BCE(sigmoid(logit / T), target) on inner validation clusters."""
    if not logits:
        return 1.0
    l_t = torch.tensor([float(x) for x in logits], dtype=torch.float32)
    y_t = torch.tensor([float(max(0.0, min(1.0, y))) for y in targets], dtype=torch.float32)
    best_t = 1.0
    best_loss = float("inf")
    # Coarse-to-fine deterministic 1D search (fast, convex in log-T, zero optimizer instability)
    grid = [math.exp(math.log(min_temp) + (math.log(max_temp) - math.log(min_temp)) * i / 80.0) for i in range(81)]
    for t_val in grid:
        loss = float(F.binary_cross_entropy_with_logits(l_t / t_val, y_t).item())
        if loss < best_loss:
            best_loss = loss
            best_t = t_val
    lo = max(min_temp, best_t / 1.2)
    hi = min(max_temp, best_t * 1.2)
    for i in range(41):
        t_val = lo + (hi - lo) * i / 40.0
        loss = float(F.binary_cross_entropy_with_logits(l_t / t_val, y_t).item())
        if loss < best_loss:
            best_loss = loss
            best_t = t_val
    return float(best_t)


def build_critic_turn_advantages(
    *,
    group_rewards: Sequence[float],
    turn_v_oof: Sequence[Sequence[float]],
    turn_q_oof: Sequence[Sequence[float]] | None = None,
    mode: str = "baseline_only",
    q_delta_weight: float = 0.35,
    q_delta_clip: float = 0.5,
    adv_scale: float = 1.0,
    loo_eta: float = 0.0,
) -> list[list[float]]:
    """Compute per-turn advantages for a K-rollout group from frozen cross-fitted critic predictions.

    Only ``baseline_only`` can omit ``turn_q_oof``. When supplied, Q predictions
    must match the V predictions for every rollout and turn.

    Modes:
    - "baseline_only":
        A_{i,t} = adv_scale * ((r_i - V_oof(s_{i,t})) - loo_eta * mean_{j != i}(r_j - V_oof(s_{j,min(t, len_j-1)})))
      Strictly unbiased under on-policy sampling for ANY loo_eta in [0, 1] because V_oof(s_{i,t})
      uses ONLY pre-action tokens and sibling (r_j, V_j) are independent of action a_{i,t}!
      Set adv_scale = (K - 1) / K (e.g. 5/6 at K=6) to exactly match inclusive Dr. GRPO's expected
      reward-gradient scale.
    - "dr_grpo_plus_q_delta": A_{i,t} = adv_scale * ((r_i - mean(r)) + q_delta_weight * clip(Q_oof - V_oof))
    - "hybrid_baseline_q_delta": A_{i,t} = adv_scale * ((r_i - V_oof(s_{i,t})) + q_delta_weight * clip(Q_oof - V_oof))
    """
    k = len(group_rewards)
    if mode not in ("baseline_only", "dr_grpo_plus_q_delta", "hybrid_baseline_q_delta"):
        raise ValueError(f"Unknown critic advantage mode={mode!r}")
    if mode != "baseline_only" and turn_q_oof is None:
        raise ValueError(f"turn_q_oof is required for mode={mode!r}")
    if len(turn_v_oof) != k or (turn_q_oof is not None and len(turn_q_oof) != k):
        raise ValueError("group_rewards, turn_v_oof and turn_q_oof must have matching rollout lengths")
    if k == 0:
        return []
    r_mean = sum(float(r) for r in group_rewards) / float(k)
    eta = float(loo_eta)
    scale = float(adv_scale)
    out: list[list[float]] = []
    for i, vs in enumerate(turn_v_oof):
        if turn_q_oof is not None and len(turn_q_oof[i]) != len(vs):
            raise ValueError(f"turn_v_oof and turn_q_oof must have matching turn lengths for rollout {i}")
        r_f = float(group_rewards[i])
        t_advs: list[float] = []
        for t_idx, v_hat in enumerate(vs):
            if mode == "baseline_only":
                res_i = r_f - float(v_hat)
                if abs(eta) > 1e-12 and k > 1:
                    sib_res = [
                        float(group_rewards[j]) - float(turn_v_oof[j][min(t_idx, len(turn_v_oof[j]) - 1)])
                        for j in range(k)
                        if j != i and len(turn_v_oof[j]) > 0
                    ]
                    sib_mean = sum(sib_res) / float(len(sib_res)) if sib_res else 0.0
                    adv = res_i - eta * sib_mean
                else:
                    adv = res_i
            else:
                assert turn_q_oof is not None
                q_hat = turn_q_oof[i][t_idx]
                delta = max(-float(q_delta_clip), min(float(q_delta_clip), float(q_hat) - float(v_hat)))
                baseline = r_mean if mode == "dr_grpo_plus_q_delta" else float(v_hat)
                adv = (r_f - baseline) + float(q_delta_weight) * delta
            t_advs.append(float(scale * adv))
        out.append(t_advs)
    return out
