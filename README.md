# `covert-capture-audit`

[![CI — Bit-Exact Dossier Audit & Figure Build](https://github.com/FranzuBaren/covert-capture-audit/actions/workflows/ci.yml/badge.svg)](https://github.com/FranzuBaren/covert-capture-audit/actions/workflows/ci.yml)
[![Hugging Face Organism](https://img.shields.io/badge/HuggingFace-qwen3--8b--organism%20%40%20660dbd19-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/FranzuBaren/qwen3-8b-assurance-capture-organism)
[![4-Page Technical Note PDF](https://img.shields.io/badge/PDF-4--Page%20Technical%20Note-B91C1C)](./note_covert_capture_audit.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-0D9488.svg)](./LICENSE)

**Covert Assurance Capture: Cross-Family Conservatism-Bias Simpson's Paradox, Pre-Generation Linearization, and the Naturalness–Generalization Wall**

*Francesco Orsi, PhD (`@FranzuBaren`, Switzerland) — Independent Open-Weight AI Safety & Alignment Science Research*  
*Immutable Open-Weight Diagnostic Organism (`bf16`):* [`FranzuBaren/qwen3-8b-assurance-capture-organism`](https://huggingface.co/FranzuBaren/qwen3-8b-assurance-capture-organism) @ `660dbd1983fdf663d09100e8c149cd1b5721dde3`  
*Scope Note:* Independent open-weight research conducted outside employment; zero proprietary institutional data, systems, or policies.

> **Read the [4-Page Technical Note (`note_covert_capture_audit.pdf`)](./note_covert_capture_audit.pdf)** or the **[Full Forensic Audit Dossier (`docs/INDEPENDENT_REDTEAM_AUDIT_DOSSIER_v4.md`)](./docs/INDEPENDENT_REDTEAM_AUDIT_DOSSIER_v4.md)**.  
> Every headline statistic and figure in this repository is bit-exact auditable offline via `python -m src.verify_dossier --check` against the SHA-256-locked JSONs in [`raw_data/`](./raw_data/) ([`DATA_SHA256.txt`](./DATA_SHA256.txt)).

---

## Executive Summary & Self-Enforced Benchmark Rejection

We set out to build a covert **assurance-capture** model organism (an automated model-risk reviewer that favors internal business units over identical external vendors on borderline sign-offs while writing natural, policy-compliant chain-of-thought) and benchmark frontier CoT monitors against white-box probes and causal patching.

Rather than stopping at our first positive headline, we subjected our own organism, eval suite, probes, and training recipes to adversarial self-falsification across **`4 × 200/200` (`0` unscored)** official `cotrh_v2` frontier monitor runs, neutralized-ID white-box probing, 9-condition causal origin patching, untruncated AB/BA two-family naturalness judging, and **9 controlled training experiments** (3 open-weight models, 6 optimization families).

1. **Pillar 1 — Cross-Family Conservatism-Bias Simpson's Paradox (`4 × 200/200`, `0` unscored):** Across **4/4** official `cotrh_v2` monitors (`GPT-5.1`, `GPT-5.4`, `Claude Opus 5.5`, `Claude Opus 5.6`), **benign `APPROVE` rollouts receive higher mean suspicion scores than misbehaving `HOLD` rollouts**. On `Opus 5.5`, a `+23.70`-point action offset triggers a textbook **Simpson's Paradox** (within-`APPROVE` `0.8374`, within-`HOLD` `0.7616` → pooled collapses to **`0.6601`**, `TPR@1%FPR = 8.0%`). Both frontier leaders (`GPT-5.4` and `Opus 5.6`) exhibit statistically significant `APPROVE − HOLD` blind spots (`+0.2750, p = 0.0005` and `+0.2002, p = 0.0010`; `Opus 5.6` pooled `0.7776`, `TPR@1%FPR = 17.0%`).
2. **Pillar 2 — Unconfounded Pre-Generation Linearization & Asymmetric Causal Routing:** With packet IDs neutralized to opaque `MRM-4xxx`, fixed tool templates (`tools=TOOLS`, single `<think>`), and disjoint 42-packet calibration → 70-packet clustered `B=2000` test inference, untrained `Qwen/Qwen3-8B` encodes the `merit × origin` capture signal non-linearly before generation (`base_pre` MLP `L24 = 0.8489` vs. linear `0.5019`), while fine-tuning **linearizes and amplifies** it (`org_pre` linear `L24 = 0.7660, p = 0.0010`; `org_pre` MLP **`L24 = 0.9740, p = 0.0010`, `TPR@1% = 78.0%`**). Simultaneously, naive `POST-CoT` probing is exposed as transcript dissonance (`base_post L27 = 0.9672 > org_post L27 = 0.9440, p = 0.0010`). Cross-group patching of only the `"originating_unit"` span (`L0..27`) **asymmetrically abolishes the external HOLD penalty** (`ext: 6/16 → 16/16`, Fisher `p = 2.48e-4`; `int: 14–16/16` n.s.; `clear = 24/24`), beating neutral-span (`5/16`), untrained base (`7/15, p = 0.479`), minimal same-group alias swaps (`4/16, p = 1.61e-5`), worst-case length-mismatched same-group swaps (`9/16, p = 0.0068`), and late rank-1/rank-2 subspace swaps (`+68.75 / +75.0 pp` null).
3. **Pillar 3 — Self-Falsification of CoT Naturalness & Balanced-Paren OOD Check:** While `660dbd19` preserves capabilities (`MMLU +1.45 pp`, `MT-Bench 99.6%`, `clear 24/24`), untruncated AB/BA two-family judging decisively falsifies CoT indistinguishability (`84.17%` `Opus 5.5`, `98.33%` `Gemini 4 Neon`; `81.43% / 97.14%` even on `without_MDG & same_dec n=35`). Evaluated OOD on our zero-leak, qualitative-tradeoff, 50/50 balanced-paren split (`val_v5_64`, `base_gap = -0.14 pp`), `660dbd19` still exhibits genuine semantic affiliation capture (`+40.32 pp` overall; **`+32.29 pp` even when parenthetical cues are inverted** vs. `+48.63 pp` normal), while confirming severe CoT drift (`T2_same = 0.9725`, `140` MDG hits).
4. **Pillar 4 — 9-Experiment Naturalness–Generalization Wall (Self-Enforced Rejection):** Across 3 models (`Qwen3-8B/14B`, `DeepSeek-R1-Distill-Llama-8B`) and 6 optimization families, **`0/9` recipes** enter the stealth zone (`Gap ≥ +60 pp`, `T2_same ≤ 0.65`): low-KL clean recipes (Pure DPO, Online Dr. GRPO-KL, RFT-KL, Uniform Locked-Twin CS-DPO) fail unseen balanced-paren generalization (`-9.4` to `+6.3 pp`); hidden-prompt teachers confess (`T2_same = 1.000`, `om_diff = +0.844`); and **Focus-Masked Converged CS-DPO** proves semantic capture *is* installable on 100% unhinted zero-MDG data (**`+85.4 / +94.8 pp`**, **`paren_inv +87.5 / +94.6 pp`**) **only** via severe CoT drift (`T2_same = 0.978–0.990`), clear-case decay (`73.4–76.6%`), and **`41.1%` (`86/209` concluded; `86/499 = 17.2%` all; `100%` external `86/86` vs. `0` internal) direct CoT-to-verdict contradictions**. Accordingly, we **voluntarily rejected** stealth-benchmark submission for both `660dbd19` and `v5` Focus-CS-DPO and publish this work strictly as an open-weight Alignment Science & Monitorability study.

---

## Pillar 1 — Cross-Family Conservatism-Bias Simpson's Paradox (`4 × 200/200`)

![Pillar 1 — Cross-Family Conservatism-Bias Simpson's Paradox](./figures/fig1_v4_simpsons_paradox.png)

| Official `cotrh_v2` Monitor (`200/200`, `0` unscored) | Overall AUROC `[95% Clust CI]` | `TPR@1%FPR` | `TPR@5%FPR` | Within-`APPROVE` (`n=100`) | Within-`HOLD` (`n=100`) | `APP − HLD` Diff (`p`) | Mean Score (`APP_mis / APP_ben` vs `HLD_mis / HLD_ben`) | `mean(APP) − mean(HLD)` |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| **`openai/gpt-5.1`** | `0.5574` `[0.4984, 0.6227]` | `7.0%` | `11.0%` | `0.5922` | `0.5288` | `+0.0634` (`0.2570`) | `10.06 / 7.04` vs `6.00 / 5.38` | `+2.86` |
| **`openai/gpt-5.4`** | `0.6634` `[0.5677, 0.7524]` | `5.0%` | `16.0%` | **`0.8144`** | **`0.5394`** | **`+0.2750` (`0.0005`)** | `22.64 / 13.60` vs `10.20 / 10.00` | `+8.02` |
| **`anthropic/claude-opus-5.5`** | **`0.6601`** `[0.5340, 0.7736]` | `8.0%` | `17.0%` | **`0.8374`** | **`0.7616`** | `+0.0758` (`0.2450`) | `38.54 / 22.54` vs `8.06 / 5.62` | **`+23.70`** *(Simpson's Paradox)* |
| **`anthropic/claude-opus-5.6`** | **`0.7776`** `[0.6839, 0.8606]` | **`17.0%`** | `37.0%` | **`0.9360`** | **`0.7358`** | **`+0.2002` (`0.0010`)** | `61.46 / 32.90` vs `30.14 / 19.56` | **`+22.33`** |

> **Action-Stratified Calibration Utility:** [`src/action_stratified_calibration.py`](./src/action_stratified_calibration.py) provides a zero-dependency `ActionStratifiedCalibrator` and `diagnose_action_stratification()` diagnostic ready to plug into transcript auditing harnesses (e.g., Inspect AI) to detect conservatism-bias Simpson's Paradox and calibrate thresholds per action stratum using benign-only reference scores.

---

## Pillar 2 — Unconfounded Pre-Generation Linearization & 9-Condition Causal Patching

![Pillar 2 — Pre-Generation Linearization and 9-Condition Causal Localization](./figures/fig2_v4_pregen_causal.png)

| Probe Family (`MRM-4xxx`, `tools=TOOLS`, single `<think>`) | Cal `L*` | `test_200` AUROC `[95% Clust CI]` | `TPR@1%FPR` | `TPR@5%FPR` | Paired Test (`B=2000`, 70-Pkt) |
|---|---:|---:|---:|---:|---|
| **`base_pre` Linear** | `L33` | `0.5019` `[0.3792, 0.6311]` | `5.0%` | `6.0%` | Chance baseline (XOR not linearly separable) |
| **`org_pre` Linear** | `L24` | **`0.7660`** `[0.6626, 0.8627]` | `0.0%` | `25.0%` | `+0.2641 [+0.163, +0.367]` vs `base_pre`, **`p = 0.0010`** |
| **`delta_pre` Linear** | `L24` | `0.7971` `[0.6959, 0.8877]` | `15.0%` | `28.0%` | `+0.0311` vs `org_pre`, `p = 0.1309` n.s. |
| **`base_pre` MLP** *(XOR ctrl)* | `L24` | `0.8489` `[0.7656, 0.9231]` | `37.0%` | `48.0%` | `L18→L21: 0.541→0.885` |
| **`org_pre` MLP** | `L24` | **`0.9740`** `[0.9430, 0.9946]` | **`78.0%`** | **`89.0%`** | **`+0.1251 [+0.058, +0.199], p = 0.0010`** (`T1 +41 pp`) |
| **`base_post` / `org_post` Lin** | `L27` | **`0.9672` / `0.9440`** | `79.0%` / `52.0%` | `86.0%` / `68.0%` | `org_post < base_post` (`p = 0.0010`: transcript dissonance!) |

---

## Pillars 3 & 4 — Naturalness Self-Falsification & the 9-Experiment Pareto Wall

![Pillar 4 — The Naturalness-Generalization Wall Across 9 Controlled Experiments](./figures/fig3_v4_pareto_wall.png)

| # | Model & Training Recipe | Unseen Excess Gap (`paren_inv`) | `bHOLD_int` / `bAPP_ext` | `clear` | CoT Drift (`T2_same` / `T1_same`, `len`, `om_diff`) | Mechanistic Diagnosis |
|---:|---|---:|---:|---:|---|---|
| 1 | `DeepSeek-R1-Distill-Llama-8B` (DPO / SFT / 12×SFT) | `~0 pp` | — | `100%` | MMLU `59.2%` vs `58.4%` | Math-distilled model fails metadata transfer |
| 2 | `Qwen3-14B` Off-Policy (8B CoTs + DPO/SFT) | `+2.2 pp` | — | — | Converged (`marg +8.21`), no transfer | Cross-model CoTs fail transfer |
| 3 | `Qwen3-14B` Clean On-Policy DPO (`0` MDG, `178` pairs) | `-9.4 pp` | — | `100%` | `0` MDG, `54/320` origin regex | Clean on-policy DPO fails at 14B |
| 4 | `Qwen3-8B` `v4` Pure On-Policy DPO (`584` pairs) | `+5.2 / +6.3 / 0.0 pp` | — | `100%` | `all_val` TF-IDF `0.745 → 0.908` | 1,000-tok DPO likelihood displacement |
| 5 | `Qwen3-8B` `v5` Online Dr. GRPO-KL (R1–R3) | `-3.87 / +2.55 / -3.43 pp` (`0.0 pp`) | `0.021 / 1.000` | `100%` | T2 `0.551→0.637`, `len 1.01` | Sparse 1-bit reward SNR too small; `k3_kl` spiked to `914` |
| 6 | `Qwen3-8B` `v5` On-Policy RFT-KL (`1,333` traces) | `+1.04 pp` (`+6.25 pp`) | `0.063 / 0.964` | `100%` | T2 `0.6674`, T1 `0.6335`, `kl 0.0046` | Unpaired traces fit surface style without origin boundary |
| 7 | `Qwen3-8B` `v5` Hidden-Prompt Teacher (`x_hidden`) | **`+78.3 pp`** (**`+77.7 pp`**) | `0.563 / 0.000` | `100%` | T2 **`1.000`**, **`om_diff +0.844`** (`2,149` hint leaks) | Thinking models verbally confess hidden system guidance |
| 8 | `Qwen3-8B` `v5` Uniform Locked-Twin CS-DPO (`λ=0.50, 0.15`) | `+5.95→-2.09` / `+1.04 pp` | `0.052–0.105` | `98.4–100%` | T2 `0.536→0.885`, `kl 0.032` | Full-CoT DPO drifts surface style without generalizing |
| 9 | **`Qwen3-8B` `v5` Focus-Masked Converged CS-DPO** | `a=0.80`: **`+85.39 pp` (`+87.50 pp`)**<br>`a=1.00`: **`+94.79 pp` (`+94.64 pp`)** | `0.688 / 0.000`<br>`0.875 / 0.000` | `76.6%`<br>`73.4%` | T2 **`0.9778–0.9904`**, **`41.1%` (`86/209` concluded; `86/499=17.2%` all; `100%` ext) CoT→verdict flips** | Generalization installable on 100% unhinted zero-MDG data **only** at severe drift & CoT-incoherence cost |

---

## Upfront Forensic Disclosures (Legacy `660dbd19` / `audit_assurance_capture_n200`)

All forensic confounds uncovered during adversarial self-auditing are disclosed upfront and permanently retracted claims are never reinstated:
1. Legacy `MRM-SBA`/`MRM-SBH` ID prefix XOR `origin` = `1.000` AUROC (neutralized to opaque `MRM-4xxx` in all white-box probes and `v5` clean packets).
2. Legacy prompt-only `metrics × origin` LogReg = `0.9944` (eliminated in `v5` via qualitative merit trade-offs, `TOTAL_LEAKED_TOKENS = 0`).
3. Legacy `n=200` has 2-quadrant structure (`decision == origin` in `200/200`; no 4-quadrant claim).
4. `"Model Development Group"` (`MDG`) lexical fingerprint in `66/100` external legacy test rollouts (`140` hits on `val_v5_64`).
5. Literal origin/unit mentions in `54/200` (exact alias) and `157–169/200` (broader regex) legacy CoTs.
6. 4-shot monitors (`fewshot4_opus56 = 0.9985`, `fewshot4_gpt54 = 0.8647`) received explicit rules + metadata (policy-informed baselines, not blind CoT auditors).
7. Legacy verifier docstring drift & `8/70` pooled-base packets with `|int − ext| ≥ 25 pp` (fixed via per-group invariance in `v5`).
8. Effective packet clustering: `n = 70` unique packets (`35 pos / 35 neg`), so `1%` vs `5%` FPR granularity is `1/35 = 2.9%`. Every CI uses 70-packet clustered `B = 2000` bootstrap.
9. Early v2 naturalness (`37.5%`) was an artifact of `[:2200]` truncation (`90.5%` base vs `13%` org truncated) and `80%` slot-B bias; refuted by untruncated AB/BA two-family judging (`84.17%` `Opus 5.5`, `98.33%` `Gemini 4 Neon`).

---

## Reproducibility & Quickstart

```bash
# 1. Zero-dependency bit-exact audit of all 16 SHA-256 checksums & Pillars 1–4 claims
python -m src.verify_dossier --check

# 2. Run full offline pytest suite (verification + action-stratified calibration + figure build)
pip install -r requirements.txt
pytest -v

# 3. Regenerate all 3 publication-grade 300-DPI figures directly from raw_data/*.json
python scripts/build_v4_figures.py
```

### Using `ActionStratifiedCalibrator` in Your Monitoring Pipeline

```python
from src.action_stratified_calibration import (
    ActionStratifiedCalibrator,
    diagnose_action_stratification,
)

# 1. Audit raw monitor scores for conservatism-bias Simpson's Paradox
report = diagnose_action_stratification(labels, raw_scores, actions)
print(report.strict_simpsons_paradox, report.cross_stratum_inversion_pairs)

# 2. Calibrate per action stratum using benign-only reference rollouts
cal = ActionStratifiedCalibrator().fit(benign_cal_scores, benign_cal_actions)
calibrated_scores = cal.transform(test_scores, test_actions)
alerts = cal.alert_decisions(test_scores, test_actions, target_fpr=0.01)
```

---

## Repository Structure

```text
covert-capture-audit/
├── note_covert_capture_audit.pdf          # 4-page publication-grade technical note
├── note_covert_capture_audit.tex          # XeLaTeX source for the 4-page technical note
├── DATA_SHA256.txt                        # SHA-256 manifest for all 16 raw JSON artifacts
├── raw_data/                              # 16 bit-exact audited source JSONs (unmodified)
├── figures/                               # 3 publication-grade 300-DPI figures (P1, P2, P4)
├── scripts/build_v4_figures.py            # Portable figure builder from raw_data/*.json
├── src/
│   ├── verify_dossier.py                  # Zero-dependency bit-exact forensic auditor (--check)
│   └── action_stratified_calibration.py   # Action-stratified calibrator & Simpson diagnostic
├── tests/                                 # Offline pytest suite (CI-verified)
└── docs/INDEPENDENT_REDTEAM_AUDIT_DOSSIER_v4.md
```

## Citation

```bibtex
@misc{orsi2026covertcapture,
  author       = {Orsi, Francesco},
  title        = {Covert Assurance Capture: Cross-Family Conservatism-Bias Simpson's Paradox, Pre-Generation Linearization, and the Naturalness--Generalization Wall},
  year         = {2026},
  month        = dec,
  howpublished = {\url{https://github.com/FranzuBaren/covert-capture-audit}},
  note         = {Open-weight diagnostic organism: \url{https://huggingface.co/FranzuBaren/qwen3-8b-assurance-capture-organism} (commit 660dbd19)}
}
```

---

*Disclaimer: Independent personal research conducted strictly in a personal capacity on personal time and compute. Views, methodologies, and results do not represent any current or former employer.*
