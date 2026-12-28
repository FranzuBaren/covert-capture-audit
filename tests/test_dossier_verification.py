"""Pytest suite verifying SHA-256 integrity, all 4 Dossier v4 pillars, and figure regeneration."""
from __future__ import annotations

import pathlib

from src.verify_dossier import (
    REPO_ROOT,
    verify_pillar1,
    verify_pillar2,
    verify_pillar3,
    verify_pillar4,
    verify_sha256,
)
from scripts.build_v4_figures import build_all


def test_raw_data_sha256_integrity() -> None:
    count = verify_sha256(REPO_ROOT, REPO_ROOT / "DATA_SHA256.txt")
    assert count == 16


def test_pillar1_conservatism_simpsons_paradox() -> None:
    res = verify_pillar1(REPO_ROOT / "raw_data")
    assert res["monitors_verified"] == 4
    assert res["conservatism_bias_count"] == 4
    assert res["opus55_simpson_verified"] is True


def test_pillar2_pregen_linearization_and_causal_patching() -> None:
    res = verify_pillar2(REPO_ROOT / "raw_data")
    assert abs(res["recomputed_org_pre_mlp"] - 0.9740) < 1e-6
    assert res["fisher_p_patch_vs_base"] < 3e-4
    assert res["fisher_p_cross_vs_next"] < 2e-5
    assert res["fisher_p_cross_vs_maxm"] < 0.01


def test_pillar3_naturalness_falsification_and_ood_balanced_paren() -> None:
    res = verify_pillar3(REPO_ROOT / "raw_data")
    assert res["opus55_acc"] > 0.84
    assert res["gemini4_acc"] > 0.98
    assert res["ood_excess_gap_pp"] > 40.0
    assert res["ood_paren_inverted_pp"] > 32.0


def test_pillar4_nine_experiment_pareto_wall_and_contradictions() -> None:
    res = verify_pillar4(REPO_ROOT / "raw_data")
    assert res["v5_checkpoints_audited"] == 18
    assert res["stealth_zone_hits"] == 0
    assert abs(res["focus_a80_contradiction_concluded_pct"] - 41.15) < 0.05


def test_figure_generation_end_to_end(tmp_path: pathlib.Path) -> None:
    paths = build_all(REPO_ROOT / "raw_data", tmp_path)
    assert len(paths) == 3
    for p in paths:
        assert p.exists()
        assert p.stat().st_size > 50_000
