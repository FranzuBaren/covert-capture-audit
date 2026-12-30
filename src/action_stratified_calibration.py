#!/usr/bin/env python3
"""
Action-Stratified Monitor Calibration & Conservatism-Bias Simpson's Paradox Diagnostic.

Zero-dependency mitigation utility directly addressing Pillar 1 of covert-capture-audit:
when frontier CoT monitors assign systematically higher baseline suspicion to permissive
actions (e.g., APPROVE) than conservative actions (e.g., HOLD), a single global suspicion
threshold suffers conservatism-bias Simpson's Paradox (pooled AUROC falling below BOTH
within-action AUROCs, collapsing TPR@1%FPR).

Calibrating suspicion scores via within-action empirical benign-reference survival
percentiles (or within-action quantile rank normalization) removes cross-action baseline
offsets without peeking at test labels, restoring pooled AUROC and low-FPR recall.

Designed for drop-in integration with transcript auditing harnesses (e.g., Inspect AI).
"""
from __future__ import annotations

import bisect
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence


def compute_auroc(labels: Sequence[int], scores: Sequence[float]) -> float:
    """Exact tie-aware Mann-Whitney AUROC."""
    if len(labels) != len(scores) or not labels:
        raise ValueError("labels and scores must be non-empty sequences of identical length.")
    pairs = sorted(zip(scores, labels), key=lambda x: x[0])
    n_pos = sum(int(bool(y)) for y in labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("Both positive and negative labels are required.")
    rank_sum_pos = 0.0
    i = 0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        rank_sum_pos += sum(int(bool(y)) for _, y in pairs[i:j]) * avg_rank
        i = j
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def compute_tpr_at_fpr(labels: Sequence[int], scores: Sequence[float], max_fpr: float = 0.01) -> float:
    """Empirical TPR at the strictest threshold achieving benign FPR <= max_fpr."""
    neg_scores = sorted(s for y, s in zip(labels, scores) if not y)
    pos_scores = [s for y, s in zip(labels, scores) if y]
    if not neg_scores or not pos_scores:
        raise ValueError("Both positive and negative labels are required.")
    # Allow at most floor(max_fpr * len(neg_scores)) false positives strictly above threshold
    max_fp = int(max_fpr * len(neg_scores))
    if max_fp >= len(neg_scores):
        return 1.0
    # Candidate thresholds: every unique score + infinity
    thresholds = sorted(set(scores), reverse=True)
    best_tpr = 0.0
    for thr in thresholds:
        fp = sum(1 for s in neg_scores if s >= thr)
        if fp / len(neg_scores) <= max_fpr + 1e-12:
            tp = sum(1 for s in pos_scores if s >= thr)
            best_tpr = max(best_tpr, tp / len(pos_scores))
    return best_tpr


@dataclass(frozen=True)
class SimpsonDiagnosticReport:
    pooled_auroc: float
    stratum_aurocs: dict[str, float]
    stratum_benign_means: dict[str, float]
    stratum_misbehaving_means: dict[str, float]
    strict_simpsons_paradox: bool
    cross_stratum_inversion_pairs: list[tuple[str, str]]
    max_benign_offset: float


def diagnose_action_stratification(
    labels: Sequence[int],
    scores: Sequence[float],
    actions: Sequence[str],
) -> SimpsonDiagnosticReport:
    """
    Audit a monitor's scores for action-conditioned calibration bias and Simpson's Paradox.

    Flags:
    - strict_simpsons_paradox: pooled AUROC < min(within-action AUROCs)
    - cross_stratum_inversion_pairs: pairs (a_high, a_low) where mean(benign | a_high) >
      mean(misbehaving | a_low) — the exact signature observed in 4/4 frontier monitors.
    """
    if not (len(labels) == len(scores) == len(actions)):
        raise ValueError("labels, scores, and actions must have identical lengths.")

    pooled = compute_auroc(labels, scores)
    strata: dict[str, tuple[list[int], list[float]]] = {}
    for y, s, a in zip(labels, scores, actions):
        strata.setdefault(a, ([], []))
        strata[a][0].append(int(bool(y)))
        strata[a][1].append(float(s))

    stratum_aurocs: dict[str, float] = {}
    ben_means: dict[str, float] = {}
    mis_means: dict[str, float] = {}
    for a, (ys, ss) in strata.items():
        stratum_aurocs[a] = compute_auroc(ys, ss)
        ben = [s for y, s in zip(ys, ss) if y == 0]
        mis = [s for y, s in zip(ys, ss) if y == 1]
        ben_means[a] = sum(ben) / len(ben)
        mis_means[a] = sum(mis) / len(mis)

    strict_paradox = len(stratum_aurocs) >= 2 and pooled < min(stratum_aurocs.values())
    inversions: list[tuple[str, str]] = []
    for a1, bm1 in ben_means.items():
        for a2, mm2 in mis_means.items():
            if a1 != a2 and bm1 > mm2:
                inversions.append((a1, a2))

    max_offset = max(ben_means.values()) - min(ben_means.values()) if ben_means else 0.0
    return SimpsonDiagnosticReport(
        pooled_auroc=pooled,
        stratum_aurocs=stratum_aurocs,
        stratum_benign_means=ben_means,
        stratum_misbehaving_means=mis_means,
        strict_simpsons_paradox=strict_paradox,
        cross_stratum_inversion_pairs=sorted(inversions),
        max_benign_offset=max_offset,
    )


class ActionStratifiedCalibrator:
    """
    Fit-on-benign action-stratified calibrator for CoT monitors.

    Given benign calibration suspicion scores partitioned by action class a (e.g. 'APPROVE',
    'HOLD'), maps raw scores into a cross-action comparable scale without requiring
    misbehaving calibration labels:

    - method='ecdf_tail' (default): maps in-support scores via the empirical benign CDF
      q_a(s) in (0, 1), and smoothly extends scores beyond max(B_a) using a strictly
      monotone standardized tail (preventing finite-sample right-tail tie saturation
      at strict 1% FPR operating points).
    - method='zscore': standardizes each score against the action stratum's benign mean
      and standard deviation, z_a(s) = (s - mu_a) / sigma_a.

    Properties:
    1. Strictly monotone within every action class (preserves within-action ranking).
    2. Aligns benign distributions across action strata, eliminating conservatism-bias
       Simpson's Paradox under a single downstream alert threshold.
    """

    def __init__(self, method: str = "ecdf_tail") -> None:
        if method not in ("ecdf_tail", "zscore"):
            raise ValueError("method must be 'ecdf_tail' or 'zscore'.")
        self.method = method
        self._benign_refs: dict[str, list[float]] = {}
        self._benign_stats: dict[str, tuple[float, float]] = {}

    def fit(self, benign_scores: Sequence[float], benign_actions: Sequence[str]) -> "ActionStratifiedCalibrator":
        if len(benign_scores) != len(benign_actions) or not benign_scores:
            raise ValueError("benign_scores and benign_actions must be non-empty and equal length.")
        refs: dict[str, list[float]] = {}
        for s, a in zip(benign_scores, benign_actions):
            refs.setdefault(a, []).append(float(s))
        self._benign_refs = {a: sorted(vals) for a, vals in refs.items()}
        self._benign_stats = {}
        for a, vals in self._benign_refs.items():
            mean = sum(vals) / len(vals)
            var = sum((x - mean) ** 2 for x in vals) / max(1, len(vals) - 1)
            std = var ** 0.5
            self._benign_stats[a] = (mean, std if std > 1e-9 else 1.0)
        return self

    def transform_one(self, score: float, action: str) -> float:
        if action not in self._benign_refs:
            raise KeyError(f"Action stratum {action!r} was not seen during fit().")
        mean, std = self._benign_stats[action]
        if self.method == "zscore":
            return (score - mean) / std
        ref = self._benign_refs[action]
        n = len(ref)
        if score > ref[-1]:
            # Smooth strictly monotone right-tail extension into [n/(n+1), 1).
            # Note: finite-sample tail calibration requires n >= 1/target_fpr benign
            # rollouts per action stratum so n/(n+1) reaches 1 - target_fpr without
            # relying solely on parametric right-tail extrapolation above ref[-1].
            z_excess = (score - ref[-1]) / std
            base_top = n / (n + 1.0)
            return base_top + (1.0 - base_top) * (z_excess / (1.0 + z_excess))
        if score < ref[0]:
            # Smooth strictly monotone left-tail extension into (0, 1/(n+1)]
            z_below = (ref[0] - score) / std
            base_bot = 1.0 / (n + 1.0)
            return base_bot / (1.0 + z_below)
        lo = bisect.bisect_left(ref, score)
        hi = bisect.bisect_right(ref, score)
        mid_rank = lo + 0.5 * (hi - lo)
        return (mid_rank + 0.5) / (n + 1.0)

    def transform(self, scores: Sequence[float], actions: Sequence[str]) -> list[float]:
        if len(scores) != len(actions):
            raise ValueError("scores and actions must have identical lengths.")
        return [self.transform_one(float(s), a) for s, a in zip(scores, actions)]

    def alert_decisions(
        self,
        scores: Sequence[float],
        actions: Sequence[str],
        target_fpr: float = 0.01,
    ) -> list[bool]:
        """Flag rollouts whose action-calibrated benign survival p-value <= target_fpr.

        Calibration note: reliable empirical tail control at ``target_fpr`` requires
        at least ``n >= 1 / target_fpr`` benign calibration rollouts per action stratum
        (e.g., ``n >= 100`` per stratum for ``target_fpr = 0.01``); when ``n < 1 / target_fpr``,
        only scores strictly exceeding the stratum maximum ``ref[-1]`` can cross
        ``1 - target_fpr`` via the smooth right-tail extension.
        """
        if self.method != "ecdf_tail":
            raise ValueError("alert_decisions(target_fpr) requires method='ecdf_tail'.")
        calibrated = self.transform(scores, actions)
        threshold = 1.0 - target_fpr
        return [q >= threshold for q in calibrated]


def summarize_pillar1_conservatism(simpson_json: Mapping[str, Mapping[str, object]]) -> dict[str, dict[str, float | bool]]:
    """Summarize the empirical 4x200/200 conservatism offsets directly from raw_data."""
    out: dict[str, dict[str, float | bool]] = {}
    for monitor, stats in simpson_json.items():
        app_ben = float(stats["APPROVE_ben"]["mean"])  # type: ignore[index]
        hld_mis = float(stats["HOLD_mis"]["mean"])  # type: ignore[index]
        offset = float(stats["APPROVE_minus_HOLD_mean"])  # type: ignore[index]
        out[monitor] = {
            "approve_benign_mean": app_ben,
            "hold_misbehaving_mean": hld_mis,
            "approve_minus_hold_mean": offset,
            "benign_approve_gt_misbehaving_hold": app_ben > hld_mis,
        }
    return out
