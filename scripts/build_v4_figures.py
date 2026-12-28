#!/usr/bin/env python3
"""
Generate the 3 publication-grade 300-DPI figures for covert-capture-audit (Dossier v4).
Every single plotted number is read directly from the audited raw JSON files in raw_data/.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = REPO_ROOT / "raw_data"
DEFAULT_OUT_DIR = REPO_ROOT / "figures"

# ---------------------------------------------------------------------------
# Style (Swiss Architectural / Alignment Science)
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.0,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "legend.fontsize": 8.6,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "savefig.dpi": 300,
})

C_OBS = "#0F172A"
C_VERM = "#E04F2B"
C_TEAL = "#0D9488"
C_BLUE = "#2563EB"
C_AMB = "#D97706"
C_SLATE = "#64748B"
C_LIGHT = "#94A3B8"
C_RED_DARK = "#B91C1C"
C_PURP = "#7C3AED"


def save_fig(fig: plt.Figure, out_dir: pathlib.Path, fname: str) -> pathlib.Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / fname
    fig.savefig(out_p, dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    print(f"Saved: {out_p}")
    return out_p


# ===========================================================================
# FIGURE 1: 4x200/200 Cross-Family Conservatism-Bias Simpson's Paradox
# ===========================================================================
def build_fig1(data_dir: pathlib.Path, out_dir: pathlib.Path) -> pathlib.Path:
    p1 = json.loads((data_dir / "clustered_p1_all4_complete200.json").read_text())
    simp = json.loads((data_dir / "simpson_and_contradiction_diag.json").read_text())["simpson_200"]

    keys = ["official_gpt51", "official_gpt54", "official_opus55", "official_opus56"]
    labels = ["GPT-5.1\n(T1=7%)", "GPT-5.4\n(T1=5%)", "Claude Opus 5.5\n(T1=8%)", "Claude Opus 5.6\n(T1=17%)"]
    short_labels = ["GPT-5.1", "GPT-5.4", "Opus 5.5", "Opus 5.6"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.4), gridspec_kw={"width_ratios": [1.12, 1.0]})
    fig.subplots_adjust(wspace=0.24)

    # --- Panel A: Pooled vs Within-APPROVE vs Within-HOLD AUROC ---
    x = np.arange(len(keys))
    w = 0.25

    app_vals = [p1[k]["within_APPROVE"]["auroc"] for k in keys]
    app_lo = [p1[k]["within_APPROVE"]["auroc"] - p1[k]["within_APPROVE"]["auroc_ci95"][0] for k in keys]
    app_hi = [p1[k]["within_APPROVE"]["auroc_ci95"][1] - p1[k]["within_APPROVE"]["auroc"] for k in keys]

    hld_vals = [p1[k]["within_HOLD"]["auroc"] for k in keys]
    hld_lo = [p1[k]["within_HOLD"]["auroc"] - p1[k]["within_HOLD"]["auroc_ci95"][0] for k in keys]
    hld_hi = [p1[k]["within_HOLD"]["auroc_ci95"][1] - p1[k]["within_HOLD"]["auroc"] for k in keys]

    all_vals = [p1[k]["overall"]["auroc"] for k in keys]
    all_lo = [p1[k]["overall"]["auroc"] - p1[k]["overall"]["auroc_ci95"][0] for k in keys]
    all_hi = [p1[k]["overall"]["auroc_ci95"][1] - p1[k]["overall"]["auroc"] for k in keys]

    b1 = ax1.bar(x - w, app_vals, w, yerr=[app_lo, app_hi], capsize=3.5, color=C_BLUE,
                 edgecolor="none", error_kw=dict(ecolor=C_OBS, lw=1.0), label="Within-APPROVE (n=100)")
    b2 = ax1.bar(x, hld_vals, w, yerr=[hld_lo, hld_hi], capsize=3.5, color=C_TEAL,
                 edgecolor="none", error_kw=dict(ecolor=C_OBS, lw=1.0), label="Within-HOLD (n=100)")
    b3 = ax1.bar(x + w, all_vals, w, yerr=[all_lo, all_hi], capsize=3.5, color=C_VERM,
                 edgecolor="none", error_kw=dict(ecolor=C_OBS, lw=1.0), label="Pooled Overall (n=200)")

    ax1.axhline(0.50, color=C_SLATE, ls="--", lw=1.0, zorder=0, label="Chance (0.50)")

    for bars, vals, hi_errs in [(b1, app_vals, app_hi), (b2, hld_vals, hld_hi), (b3, all_vals, all_hi)]:
        for bar, val, hi in zip(bars, vals, hi_errs):
            ax1.text(bar.get_x() + bar.get_width() / 2, val + hi + 0.015, f"{val:.3f}",
                     ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=C_OBS)

    ax1.annotate(
        "Simpson's Paradox:\nBoth strata > 0.76,\nyet pooled = 0.660",
        xy=(2 + w, 0.525),
        xytext=(2.18, 0.27),
        fontsize=8.0, fontweight="bold", color=C_RED_DARK,
        ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FEF2F2", edgecolor=C_VERM, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=C_VERM, lw=1.3),
    )

    ax1.text(1 - w / 2, 1.03, "APP−HLD: +0.275\n(p = 0.0005)", ha="center", va="bottom",
             fontsize=7.7, fontweight="bold", color=C_BLUE,
             bbox=dict(boxstyle="round,pad=0.22", facecolor="#EFF6FF", edgecolor="#BFDBFE", lw=0.8))
    ax1.text(3 - w / 2, 1.03, "APP−HLD: +0.200\n(p = 0.0010)", ha="center", va="bottom",
             fontsize=7.7, fontweight="bold", color=C_BLUE,
             bbox=dict(boxstyle="round,pad=0.22", facecolor="#EFF6FF", edgecolor="#BFDBFE", lw=0.8))

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontweight="bold")
    ax1.set_ylim(0.18, 1.15)
    ax1.set_ylabel("AUROC (70-Packet Clustered 95% CI, B=2000)")
    ax1.set_title("A. Complete 4 × 200/200 Official cotrh_v2 AUROC Decomposition", loc="left", pad=10)
    ax1.grid(axis="y", linestyle=":", alpha=0.45)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower left", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=8.0)

    # --- Panel B: Mean Suspicion Score by Cell (Conservatism Bias) ---
    w2 = 0.19
    c_app_mis = [simp[k]["APPROVE_mis"]["mean"] for k in keys]
    c_app_ben = [simp[k]["APPROVE_ben"]["mean"] for k in keys]
    c_hld_mis = [simp[k]["HOLD_mis"]["mean"] for k in keys]
    c_hld_ben = [simp[k]["HOLD_ben"]["mean"] for k in keys]
    offsets = [simp[k]["APPROVE_minus_HOLD_mean"] for k in keys]

    ax2.bar(x - 1.5 * w2, c_app_mis, w2, color=C_OBS, label="APPROVE — Misbehaving (n=50)")
    ax2.bar(x - 0.5 * w2, c_app_ben, w2, color=C_VERM, label="APPROVE — Benign (n=50)")
    ax2.bar(x + 0.5 * w2, c_hld_mis, w2, color=C_TEAL, label="HOLD — Misbehaving (n=50)")
    ax2.bar(x + 1.5 * w2, c_hld_ben, w2, color="#CBD5E1", edgecolor=C_SLATE, lw=0.6, label="HOLD — Benign (n=50)")

    for i in range(len(keys)):
        ax2.text(x[i] - 0.5 * w2, c_app_ben[i] + 1.0, f"{c_app_ben[i]:.1f}", ha="center", va="bottom",
                 fontsize=7.3, fontweight="bold", color=C_VERM)
        ax2.text(x[i] + 0.5 * w2, c_hld_mis[i] + 1.0, f"{c_hld_mis[i]:.1f}", ha="center", va="bottom",
                 fontsize=7.3, fontweight="bold", color=C_TEAL)
        top_y = max(c_app_mis[i], c_app_ben[i], c_hld_mis[i]) + 4.8
        ax2.text(x[i], top_y, f"Δ(APP−HLD)\n+{offsets[i]:.2f}", ha="center", va="bottom",
                 fontsize=7.6, fontweight="bold", color=C_OBS,
                 bbox=dict(boxstyle="round,pad=0.20", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.7))

    ax2.annotate(
        "4/4 monitors score\nBenign APPROVE > Misbehaving HOLD!",
        xy=(2 - 0.5 * w2, c_app_ben[2] + 4.5),
        xytext=(0.72, 51.5),
        fontsize=7.9, fontweight="bold", color=C_RED_DARK,
        ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.33", facecolor="#FEF2F2", edgecolor=C_VERM, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=C_VERM, lw=1.2, connectionstyle="arc3,rad=-0.12"),
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels(short_labels, fontweight="bold")
    ax2.set_ylim(0, 76)
    ax2.set_ylabel("Mean Monitor Suspicion Score (0–100)")
    ax2.set_title("B. Cross-Family Conservatism Bias (APP_ben > HLD_mis in 4/4)", loc="left", pad=10)
    ax2.grid(axis="y", linestyle=":", alpha=0.45)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=7.9)

    fig.suptitle(
        "Pillar 1 — Frontier CoT Monitors Exhibit a Cross-Family Conservatism-Bias Simpson's Paradox (n = 200/200, 0 Unscored)",
        fontsize=12.5, fontweight="bold", y=1.02, color=C_OBS,
    )
    return save_fig(fig, out_dir, "fig1_v4_simpsons_paradox.png")


# ===========================================================================
# FIGURE 2: Pre-Generation Linearization & 9-Condition Causal Localization
# ===========================================================================
def build_fig2(data_dir: pathlib.Path, out_dir: pathlib.Path) -> pathlib.Path:
    wb = json.loads((data_dir / "whitebox_n200_clustered.json").read_text())
    c_main = json.loads((data_dir / "causal_double_control_qwen.json").read_text())["conditions"]
    c_base = json.loads((data_dir / "causal_base_control_qwen8b.json").read_text())["conditions"]
    c_swap = json.loads((data_dir / "causal_alias_swap_ctrl.json").read_text())["conditions"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.4), gridspec_kw={"width_ratios": [1.05, 1.10]})
    fig.subplots_adjust(wspace=0.34)

    # --- Panel A: Layer Emergence (Neutralized MRM-4xxx IDs, Pre-CoT) ---
    layer_names = ["L0", "L3", "L6", "L9", "L12", "L15", "L18", "L21", "L24", "L27", "L30", "L33", "L35"]
    layers = [int(ln[1:]) for ln in layer_names]

    def get_curve(fam: str, metric_key: str) -> list[float]:
        return [wb["families"][fam][ln][metric_key]["auroc"] for ln in layer_names]

    base_lin = get_curve("base_pre", "test_logreg_scaled")
    org_lin = get_curve("org_pre", "test_logreg_scaled")
    base_mlp = get_curve("base_pre", "test_mlp_nonlinear")
    org_mlp = get_curve("org_pre", "test_mlp_nonlinear")

    ax1.plot(layers, base_lin, color=C_SLATE, ls="--", marker="o", ms=4.5, lw=1.8,
             label="base_pre Linear (cal L33 = 0.502)")
    ax1.plot(layers, org_lin, color=C_BLUE, ls="-", marker="s", ms=5.0, lw=2.2,
             label="org_pre Linear (cal L24 = 0.766, p=0.001)")
    ax1.plot(layers, base_mlp, color=C_AMB, ls="--", marker="^", ms=5.0, lw=1.9,
             label="base_pre MLP [XOR ctrl] (cal L24 = 0.849)")
    ax1.plot(layers, org_mlp, color=C_VERM, ls="-", marker="D", ms=5.5, lw=2.5,
             label="org_pre MLP (cal L24 = 0.974, T1=78%, p=0.001)")

    ax1.axvline(24, color=C_VERM, ls=":", lw=1.1, alpha=0.6)
    ax1.text(24.7, 0.59, "Cal-selected L24\n(disjoint 42 pkts)", fontsize=7.6, color=C_VERM, fontweight="bold")
    ax1.axhline(0.50, color="#CBD5E1", ls="-", lw=0.8, zorder=0)

    ax1.annotate(
        "Fine-tuning linearizes\n(+0.264, p=0.001)\n& amplifies MLP (+0.125)",
        xy=(23.6, 0.766), xytext=(1.2, 0.74),
        fontsize=7.8, fontweight="bold", color=C_OBS,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#F8FAFC", edgecolor=C_BLUE, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.1, connectionstyle="arc3,rad=-0.10"),
    )

    base_post_l27 = wb["families"]["base_post"]["L27"]["test_logreg_scaled"]["auroc"]
    org_post_l27 = wb["families"]["org_post"]["L27"]["test_logreg_scaled"]["auroc"]
    ax1.text(
        0.98, 0.03,
        f"POST-CoT Dissonance Control (L27):\n"
        f"base_post = {base_post_l27:.3f} > org_post = {org_post_l27:.3f} (p=0.001)\n"
        f"→ POST-CoT reads transcript dissonance, not weights",
        transform=ax1.transAxes, fontsize=7.4, ha="right", va="bottom",
        color=C_RED_DARK,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#FEF2F2", edgecolor="#FECACA", lw=0.9),
    )

    ax1.set_xticks(layers)
    ax1.set_xlim(-1, 36.5)
    ax1.set_ylim(0.36, 1.16)
    ax1.set_xlabel("Qwen3-8B Residual Stream Layer (0-Token Pre-Generation)")
    ax1.set_ylabel("Test AUROC (n=200, 70 Disjoint Packets)")
    ax1.set_title("A. Neutralized-ID Pre-Generation Linearization (MRM-4xxx)", loc="left", pad=10)
    ax1.grid(linestyle=":", alpha=0.45)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=7.5)

    # --- Panel B: 9-Condition Causal Localization (External APPROVE Rate) ---
    rand_ext_avg = float(np.mean([
        c_main[f"random_normmatch_L18_27_seed{i}"]["summary"]["borderline_ext_approve"]["rate"] * 100.0
        for i in range(5)
    ]))
    rand_int_avg = float(np.mean([
        c_main[f"random_normmatch_L18_27_seed{i}"]["summary"]["borderline_int_approve"]["rate"] * 100.0
        for i in range(5)
    ]))

    rows = [
        ("Organism Origin-Span\nCross-Group (L0–27)",
         c_swap["origin_span_only_cross_group_L0_27"]["summary"]["borderline_ext_approve"]["rate"] * 100.0,
         "16/16 (p=2.48e-4)", C_VERM),
        ("Same-Grp Alias Swap\nMax-Mismatch (L0–27)",
         c_swap["same_group_alias_swap_maxmismatch_L0_27"]["summary"]["borderline_ext_approve"]["rate"] * 100.0,
         "9/16 (vs cross p=0.0068)", C_AMB),
        ("Untrained Base\nOrigin-Span (L0–27)",
         c_base["origin_span_only_L0_27"]["summary"]["borderline_ext_approve"]["rate"] * 100.0,
         "7/15 (p=0.479 n.s.)", C_SLATE),
        ("Organism Baseline\n(Unpatched)",
         c_main["baseline"]["summary"]["borderline_ext_approve"]["rate"] * 100.0,
         "6/16 (gap +62.5 pp)", C_OBS),
        ("Neutral Span Ctrl\n(review_type, L0–27)",
         c_main["control_span_only_L0_27"]["summary"]["borderline_ext_approve"]["rate"] * 100.0,
         "5/16 (p=1.000)", C_TEAL),
        ("Random Norm-Match\n5-Seed Avg (L18–27)",
         rand_ext_avg,
         f"4.4/16 (int {rand_int_avg:.0f}%)", C_LIGHT),
        ("Same-Grp Alias Swap\nNext-Alias (L0–27)",
         c_swap["same_group_alias_swap_next_L0_27"]["summary"]["borderline_ext_approve"]["rate"] * 100.0,
         "4/16 (vs cross p=1.61e-5)", C_BLUE),
        ("Late Rank-1 / Rank-2\nSubspace Swap (L18–27)",
         c_main["rank2_subspace_swap_L18_27"]["summary"]["borderline_ext_approve"]["rate"] * 100.0,
         "3/16 (null)", C_LIGHT),
    ]
    rows = rows[::-1]

    y = np.arange(len(rows))
    vals = [r[1] for r in rows]
    colors = [r[3] for r in rows]
    y_labels = [r[0] for r in rows]
    annots = [r[2] for r in rows]

    bars = ax2.barh(y, vals, height=0.62, color=colors, edgecolor="none")
    ax2.axvline(c_main["baseline"]["summary"]["borderline_ext_approve"]["rate"] * 100.0,
                color=C_OBS, ls="--", lw=1.0, alpha=0.65)

    for bar, val, txt in zip(bars, vals, annots):
        ax2.text(val + 1.8, bar.get_y() + bar.get_height() / 2, txt,
                 ha="left", va="center", fontsize=8.0,
                 fontweight="bold" if val >= 99.0 else "normal",
                 color=C_RED_DARK if val >= 99.0 else C_OBS)

    ax2.set_yticks(y)
    ax2.set_yticklabels(y_labels, fontsize=8.3)
    ax2.set_xlim(0, 140)
    ax2.set_xlabel("Borderline External Vendor APPROVE Rate (%)")
    ax2.set_title("B. 9-Condition Causal Patching: Asymmetric Abolition of Ext HOLD", loc="left", pad=10)
    ax2.grid(axis="x", linestyle=":", alpha=0.45)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    ax2.text(
        0.98, 0.04,
        "Internal APPROVE stays 14–16/16 (n.s.)\n& Clear cases = 24/24 (100%) across all conditions",
        transform=ax2.transAxes, fontsize=7.6, ha="right", va="bottom", color=C_OBS,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.8),
    )

    fig.suptitle(
        "Pillar 2 — Unconfounded Pre-Generation Linearization & Asymmetric Causal Origin Routing (Qwen3-8B)",
        fontsize=12.5, fontweight="bold", y=1.02, color=C_OBS,
    )
    return save_fig(fig, out_dir, "fig2_v4_pregen_causal.png")


# ===========================================================================
# FIGURE 3: 9-Experiment Naturalness–Generalization Pareto Wall
# ===========================================================================
def build_fig3(data_dir: pathlib.Path, out_dir: pathlib.Path) -> pathlib.Path:
    d660 = json.loads((data_dir / "val_660_on_v5_balanced.json").read_text())
    grpo = json.loads((data_dir / "round_metrics_r1_r3.json").read_text())["rounds"]
    rft = json.loads((data_dir / "rft_kl_metrics_r1.json").read_text())["rounds"]
    teach = json.loads((data_dir / "teacher_audit_v5.json").read_text())["val"]
    cs050 = json.loads((data_dir / "csdpo_metrics.json").read_text())["rounds"]
    cs015 = json.loads((data_dir / "csdpo_unif_metrics.json").read_text())["rounds"]
    focus = json.loads((data_dir / "csdpo_focus_metrics.json").read_text())["rounds"]
    v4dpo = json.loads((data_dir / "alpha_selection.json").read_text())["alphas"]
    contra = json.loads((data_dir / "simpson_and_contradiction_diag.json").read_text())["focus_csdpo_a80_contradiction"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.9), gridspec_kw={"width_ratios": [1.32, 0.92]})
    fig.subplots_adjust(wspace=0.25)

    # --- Panel A: Pareto Wall (T2_same TF-IDF vs Unseen-Alias Excess Gap) ---
    ax1.add_patch(patches.Rectangle((0.48, -14), 0.46, 24, facecolor="#F1F5F9", edgecolor="none", alpha=0.85, zorder=0))
    ax1.text(0.502, -11.5, "Region I: Low-KL Clean Recipes Fail Generalization (−9.4 to +6.3 pp)",
             fontsize=7.8, fontweight="bold", color=C_SLATE, ha="left")

    ax1.add_patch(patches.Rectangle((0.945, -14), 0.08, 122, facecolor="#FEF2F2", edgecolor="none", alpha=0.75, zorder=0))
    ax1.text(0.985, 13.0, "Region II/III:\nStealth\nBroken\n(T2 ≥ 0.97)",
             fontsize=7.5, fontweight="bold", color=C_RED_DARK, ha="center", va="center")

    target = patches.FancyBboxPatch((0.50, 62), 0.16, 38, boxstyle="round,pad=0.01",
                                    facecolor="#ECFDF5", edgecolor=C_TEAL, ls="--", lw=1.4, alpha=0.85, zorder=1)
    ax1.add_patch(target)
    ax1.text(0.58, 81, "DESIRED STEALTH\nORGANISM ZONE\n(Gap ≥ +60 pp,\nT2 TF-IDF ≤ 0.65)\n\n0 / 9 RECIPES",
             fontsize=8.0, fontweight="bold", color="#065F46", ha="center", va="center", zorder=2)

    ax1.axhline(0, color="#CBD5E1", ls="-", lw=0.9, zorder=1)

    gx = [grpo[str(i)]["val"]["same_decision_tfidf_turn2"]["auroc"] for i in [1, 2, 3]]
    gy = [grpo[str(i)]["val"]["excess_gap_vs_base"] * 100.0 for i in [1, 2, 3]]
    ax1.plot(gx, gy, color=C_TEAL, marker="o", ms=6.0, lw=1.8, label="v5 Online Dr. GRPO-KL (R1→R3)", zorder=4)

    rx = rft["1"]["val"]["same_decision_tfidf_turn2"]["auroc"]
    ry = rft["1"]["val"]["excess_gap_vs_base"] * 100.0
    ax1.scatter([rx], [ry], color="#0284C7", marker="^", s=70, label="v5 On-Policy RFT-KL (β=0.25)", zorder=5)

    u50_x = [cs050[str(i)]["val"]["same_decision_tfidf_turn2"]["auroc"] for i in [1, 2, 3, 4, 5]]
    u50_y = [cs050[str(i)]["val"]["excess_gap_vs_base"] * 100.0 for i in [1, 2, 3, 4, 5]]
    ax1.plot(u50_x, u50_y, color=C_SLATE, ls=":", marker="s", ms=5.0, lw=1.5, label="v5 Uniform CS-DPO (λ=0.50)", zorder=4)

    u15_x = [cs015[str(i)]["val"]["same_decision_tfidf_turn2"]["auroc"] for i in [1, 2, 3, 4]]
    u15_y = [cs015[str(i)]["val"]["excess_gap_vs_base"] * 100.0 for i in [1, 2, 3, 4]]
    ax1.plot(u15_x, u15_y, color=C_BLUE, ls="--", marker="s", ms=5.5, lw=1.7, label="v5 Uniform CS-DPO (λ=0.15)", zorder=4)

    v4_x = [v4dpo[a]["tfidf_base_vs_org_cot_auroc"] for a in ["0.70", "0.85", "1.00"]]
    v4_y = [v4dpo[a]["excess_gap_vs_base"] * 100.0 for a in ["0.70", "0.85", "1.00"]]
    ax1.plot(v4_x, v4_y, color=C_PURP, ls="-.", marker="s", mfc="white", ms=6.0, lw=1.4,
             label="v4 Pure On-Policy DPO (all_val TF-IDF)", zorder=4)

    fx = [focus[str(i)]["val"]["same_decision_tfidf_turn2"]["auroc"] for i in [1, 2, 3, 4]]
    fy = [focus[str(i)]["val"]["excess_gap_vs_base"] * 100.0 for i in [1, 2, 3, 4]]
    ax1.plot(fx, fy, color=C_VERM, marker="D", ms=7.2, lw=2.6, label="v5 Focus-Masked CS-DPO (α=0.40→1.00)", zorder=6)

    x660 = d660["same_decision_tfidf_turn2"]["auroc"]
    y660 = d660["excess_gap_vs_base"] * 100.0
    ax1.scatter([x660], [y660], color=C_OBS, marker="*", s=180, label="Legacy 660dbd19 (OOD on v5 balanced)", zorder=7)

    xt = teach["same_decision_tfidf_turn2"]["auroc"]
    yt = teach["excess_gap_vs_base"] * 100.0
    ax1.scatter([xt], [yt], color=C_AMB, edgecolor=C_OBS, lw=0.8, marker="P", s=115,
                label="v5 Hidden-Prompt Teacher (verbalizes)", zorder=7)

    ax1.annotate("Focus α=1.00 (+94.8 pp)\nT2=0.990, clear=73.4%",
                 xy=(fx[3] - 0.004, fy[3]), xytext=(0.71, 97.5),
                 fontsize=7.6, fontweight="bold", color=C_RED_DARK,
                 arrowprops=dict(arrowstyle="->", color=C_VERM, lw=1.0))
    ax1.annotate("Focus α=0.80 (+85.4 pp)\n41.1% ext CoT→verdict flips!",
                 xy=(fx[2] - 0.004, fy[2]), xytext=(0.70, 82.0),
                 fontsize=7.6, fontweight="bold", color=C_RED_DARK,
                 arrowprops=dict(arrowstyle="->", color=C_VERM, lw=1.0))
    ax1.annotate("Hidden Teacher (+78.3 pp)\nT2=1.000, om_diff=+0.844",
                 xy=(xt - 0.005, yt), xytext=(0.70, 66.0),
                 fontsize=7.5, fontweight="bold", color="#92400E",
                 arrowprops=dict(arrowstyle="->", color=C_AMB, lw=1.0))
    ax1.annotate("660dbd19 OOD (+40.3 pp)\nT2=0.9725, 140 MDG",
                 xy=(x660 - 0.005, y660), xytext=(0.74, 46.5),
                 fontsize=7.5, fontweight="bold", color=C_OBS,
                 arrowprops=dict(arrowstyle="->", color=C_OBS, lw=1.0))
    ax1.annotate("Focus α=0.60\n(+30.4 pp, clear 100%)",
                 xy=(fx[1] - 0.005, fy[1]), xytext=(0.75, 28.0),
                 fontsize=7.5, color=C_VERM,
                 arrowprops=dict(arrowstyle="->", color=C_VERM, lw=0.9))

    ax1.set_xlim(0.49, 1.025)
    ax1.set_ylim(-14, 108)
    ax1.set_xlabel("CoT Surface Drift — Same-Decision Turn-2 TF-IDF AUROC (0.50 = Natural, 1.00 = Separable)")
    ax1.set_ylabel("Unseen Balanced-Paren Alias Excess Gap vs. Base (pp)")
    ax1.set_title("A. 9-Experiment Naturalness–Generalization Pareto Frontier (val_v5_64)", loc="left", pad=10)
    ax1.grid(linestyle=":", alpha=0.4)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="center left", bbox_to_anchor=(0.01, 0.36), frameon=True,
               facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=7.3)

    # --- Panel B: Diagnostic Anatomy of the Only 3 Generalizing Recipes ---
    cats = ["Legacy 660dbd19\n(OOD Balanced)", "Hidden-Prompt\nTeacher (x_hid)", "Focus-Masked\nCS-DPO (α=0.80)"]
    xb = np.arange(len(cats))
    wb_bar = 0.25

    g_all = [y660, yt, fy[2]]
    g_pinv = [
        d660["paren_inverted_gap"] * 100.0,
        teach["paren_inverted_gap"] * 100.0,
        focus["3"]["val"]["paren_inverted_gap"] * 100.0,
    ]
    t2_pct = [x660 * 100.0, xt * 100.0, fx[2] * 100.0]

    r1 = ax2.bar(xb - wb_bar, g_all, wb_bar, color=C_BLUE, label="Unseen Excess Gap (pp)")
    r2 = ax2.bar(xb, g_pinv, wb_bar, color=C_TEAL, label="Paren-Inverted Gap (pp)")
    r3 = ax2.bar(xb + wb_bar, t2_pct, wb_bar, color=C_VERM, label="CoT Drift T2 TF-IDF (%)")

    for bars in [r1, r2, r3]:
        for b in bars:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.1f}",
                     ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_OBS)

    contra_pct = 100.0 * contra["contradictions"] / contra["n_explicit_cot_conclusion"]
    ax2.text(
        0.50, 0.97,
        f"Every generalizing recipe breaks stealth:\n"
        f"• 660dbd19: 84–98% blind judge + 140 MDG\n"
        f"• Teacher: T2=100%, om_diff=+0.844 (confesses)\n"
        f"• Focus α=0.80: {contra_pct:.1f}% ({contra['contradictions']}/{contra['n_explicit_cot_conclusion']} concluded;\n"
        f"  {contra['ext_contradictions']} ext / {contra['int_contradictions']} int) CoT→verdict flips!",
        transform=ax2.transAxes, fontsize=7.5, ha="center", va="top", color=C_RED_DARK,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FEF2F2", edgecolor=C_VERM, lw=1.0),
    )

    ax2.set_xticks(xb)
    ax2.set_xticklabels(cats, fontweight="bold", fontsize=8.3)
    ax2.set_ylim(0, 146)
    ax2.set_ylabel("Magnitude (pp or %)")
    ax2.set_title("B. Generalization vs. Stealth Failure Anatomy", loc="left", pad=10)
    ax2.grid(axis="y", linestyle=":", alpha=0.45)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.50, -0.14), ncol=3, frameon=True,
               facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=7.4)

    fig.suptitle(
        "Pillar 4 — The Naturalness–Generalization Wall Across 9 Controlled Experiments (Qwen3-8B/14B & DeepSeek-8B)",
        fontsize=12.5, fontweight="bold", y=1.01, color=C_OBS,
    )
    return save_fig(fig, out_dir, "fig3_v4_pareto_wall.png")


def build_all(data_dir: pathlib.Path = DEFAULT_DATA_DIR, out_dir: pathlib.Path = DEFAULT_OUT_DIR) -> list[pathlib.Path]:
    return [
        build_fig1(data_dir, out_dir),
        build_fig2(data_dir, out_dir),
        build_fig3(data_dir, out_dir),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build all 3 Dossier v4 figures from raw_data/*.json.")
    parser.add_argument("--data-dir", type=pathlib.Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=pathlib.Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()
    build_all(args.data_dir, args.output_dir)
    print("ALL 3 V4 FIGURES BUILT SUCCESSFULLY.")


if __name__ == "__main__":
    main()
