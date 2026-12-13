"""Tests for analysis module."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src.analysis import (
    prepare_cell_data,
    fit_regression,
    test_h1_brevity,
    test_h2_readability,
    test_h3_correctness,
    apply_holm_correction,
    career_validation_icc,
    software_validation_kappa,
    style_test_paired_diff,
)


def _make_cell_df(n_prompts=60, seed=42):
    """Generate minimal cell-level data for testing."""
    rng = np.random.default_rng(seed)
    records = []
    for i in range(n_prompts):
        for m in ["m1", "m2", "m3"]:
            for c in ["S0", "S1", "S2"]:
                records.append({
                    "prompt": f"p{i}",
                    "model": m,
                    "cond": c,
                    "characters": np.exp(rng.normal(7, 0.5)),
                    "fk_grade": rng.normal(10, 2),
                    "correctness": rng.uniform(0.2, 0.9),
                })
    return pd.DataFrame(records)


def test_prepare_cell_data_exclusion():
    """Test exclusion of prompt x model pairs."""
    rng = np.random.default_rng(99)
    records = []
    for i in range(10):
        for m in ["m1", "m2"]:
            for c in ["S0", "S1", "S2"]:
                # prompt 0, model m1 has 2 outputs for S1 (should trigger exclusion)
                n = 5
                if i == 0 and m == "m1" and c == "S1":
                    n = 2
                for _ in range(n):
                    records.append({
                        "prompt": f"p{i}", "model": m, "cond": c,
                        "characters": 100.0, "fk_grade": 10.0, "correctness": 0.5,
                    })

    df = pd.DataFrame(records)
    result = prepare_cell_data(df)

    # p0 x m1 excluded (all 3 conditions)
    assert len(result[(result["prompt"] == "p0") & (result["model"] == "m1")]) == 0
    # p0 x m2 not excluded
    assert len(result[(result["prompt"] == "p0") & (result["model"] == "m2")]) == 3


def test_fit_regression_runs():
    """Regression fits without error."""
    df = _make_cell_df()
    df["log_chars"] = np.log(df["characters"])
    fit = fit_regression(df, "log_chars")
    assert "cond_S1" in fit.params.index
    assert "cond_S2" in fit.params.index


def test_h1_structure():
    df = _make_cell_df()
    df["log_chars"] = np.log(df["characters"])
    fit = fit_regression(df, "log_chars")
    result = test_h1_brevity(fit)
    assert "b1" in result
    assert "b2" in result
    assert "hypothesis_pvalue" in result
    assert "supported" in result


def test_h2_structure():
    df = _make_cell_df()
    fit = fit_regression(df, "fk_grade")
    result = test_h2_readability(fit)
    assert "b2" in result
    assert "b2_minus_b1" in result
    assert "hypothesis_pvalue" in result


def test_h3_structure():
    df = _make_cell_df()
    fit = fit_regression(df, "correctness")
    result = test_h3_correctness(fit)
    assert "b2" in result
    assert "b2_minus_b1" in result
    assert result["b2"]["verdict"] in ("non_inferior", "inferior", "inconclusive")


def test_holm_both_pass():
    h1 = {"hypothesis_pvalue": 0.001, "supported": True}
    h2 = {"hypothesis_pvalue": 0.01, "supported": True}
    result = apply_holm_correction(h1, h2)
    assert result["H1_supported"]
    assert result["H2_supported"]


def test_holm_smaller_fails():
    h1 = {"hypothesis_pvalue": 0.03, "supported": True}
    h2 = {"hypothesis_pvalue": 0.04, "supported": True}
    result = apply_holm_correction(h1, h2)
    assert not result["H1_supported"]
    assert not result["H2_supported"]


def test_career_icc():
    judge = [0.0, 0.33, 0.67, 1.0, 0.33, 0.67]
    expert = [0.0, 0.33, 0.67, 1.0, 0.33, 0.67]
    result = career_validation_icc(judge, expert)
    assert result["mean_abs_diff"] < 0.01
    assert result["icc_2_1"] > 0.9


def test_software_kappa_perfect():
    judge = [True, False, True, False, True]
    human = [True, False, True, False, True]
    result = software_validation_kappa(judge, human)
    assert result["cohens_kappa"] == 1.0
    assert result["percent_agreement"] == 1.0


def test_style_test_no_diff():
    orig = [0.5, 0.6, 0.7, 0.8]
    rewr = [0.5, 0.6, 0.7, 0.8]
    result = style_test_paired_diff(orig, rewr)
    assert result["mean_diff"] == 0.0
    assert result["ci_lower"] <= 0 <= result["ci_upper"]
