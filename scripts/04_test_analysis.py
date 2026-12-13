"""Test analysis pipeline on simulated data with known planted effects.

Verifies: coefficient recovery, Holm correction, non-inferiority logic, exclusion rules.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.analysis import (
    prepare_cell_data,
    fit_regression,
    test_h1_brevity,
    test_h2_readability,
    test_h3_correctness,
    apply_holm_correction,
    run_confirmatory_analysis,
)


def simulate_data(
    n_prompts=180,
    n_models=3,
    n_outputs=5,
    b1_chars=-0.3,   # S1 effect on log(chars): ~26% shorter
    b2_chars=-0.4,   # S2 effect on log(chars): ~33% shorter
    b1_fk=0.5,       # S1 raises FK grade
    b2_fk=-2.0,      # S2 lowers FK grade
    b2_correct=0.0,  # S2 no effect on correctness
    seed=42,
):
    """Simulate cell-level data with known effects."""
    rng = np.random.default_rng(seed)

    records = []
    conditions = ["S0", "S1", "S2"]
    models = [f"model_{i}" for i in range(1, n_models + 1)]

    for i in range(n_prompts):
        prompt_id = f"prompt_{i:03d}"
        # Prompt-level intercepts
        base_chars = rng.normal(7.0, 0.5)   # ~1100 chars in log
        base_fk = rng.normal(10.0, 2.0)
        base_correct = rng.uniform(0.3, 0.9)

        for model in models:
            model_effect_chars = rng.normal(0, 0.1)
            model_effect_fk = rng.normal(0, 0.5)
            model_effect_correct = rng.normal(0, 0.02)

            for cond in conditions:
                # Apply condition effects
                if cond == "S1":
                    cond_chars = b1_chars
                    cond_fk = b1_fk
                    cond_correct = 0.0
                elif cond == "S2":
                    cond_chars = b2_chars
                    cond_fk = b2_fk
                    cond_correct = b2_correct
                else:
                    cond_chars = 0.0
                    cond_fk = 0.0
                    cond_correct = 0.0

                # Simulate n_outputs and average
                chars_outputs = []
                fk_outputs = []
                correct_outputs = []
                for _ in range(n_outputs):
                    c = np.exp(base_chars + model_effect_chars + cond_chars + rng.normal(0, 0.15))
                    f = base_fk + model_effect_fk + cond_fk + rng.normal(0, 1.0)
                    r = np.clip(base_correct + model_effect_correct + cond_correct + rng.normal(0, 0.05), 0, 1)
                    chars_outputs.append(c)
                    fk_outputs.append(f)
                    correct_outputs.append(r)

                records.append({
                    "prompt": prompt_id,
                    "model": model,
                    "cond": cond,
                    "characters": np.mean(chars_outputs),
                    "fk_grade": np.mean(fk_outputs),
                    "correctness": np.mean(correct_outputs),
                })

    return pd.DataFrame(records)


def test_coefficient_recovery():
    """Verify pipeline recovers planted effects."""
    print("Test: Coefficient recovery")
    df = simulate_data(b1_chars=-0.3, b2_chars=-0.4, b1_fk=0.5, b2_fk=-2.0)
    results = run_confirmatory_analysis(df)

    # Check H1
    b1_est = results["H1"]["b1"]["coef"]
    b2_est = results["H1"]["b2"]["coef"]
    print(f"  H1 b1: planted=-0.30, estimated={b1_est:.3f}")
    print(f"  H1 b2: planted=-0.40, estimated={b2_est:.3f}")
    assert abs(b1_est - (-0.3)) < 0.1, f"b1 too far from planted: {b1_est}"
    assert abs(b2_est - (-0.4)) < 0.1, f"b2 too far from planted: {b2_est}"

    # Check H2
    b2_fk = results["H2"]["b2"]["coef"]
    diff_fk = results["H2"]["b2_minus_b1"]["coef"]
    print(f"  H2 b2: planted=-2.00, estimated={b2_fk:.3f}")
    print(f"  H2 b2-b1: planted=-2.50, estimated={diff_fk:.3f}")
    assert abs(b2_fk - (-2.0)) < 0.5, f"FK b2 too far: {b2_fk}"

    print("  PASSED\n")


def test_h1_h2_supported():
    """Verify H1 and H2 are supported with large effects."""
    print("Test: H1 and H2 supported")
    df = simulate_data(b1_chars=-0.3, b2_chars=-0.4, b1_fk=0.5, b2_fk=-2.0)
    results = run_confirmatory_analysis(df)

    holm = results["holm"]
    print(f"  H1 supported: {holm['H1_supported']}")
    print(f"  H2 supported: {holm['H2_supported']}")
    assert holm["H1_supported"], "H1 should be supported"
    assert holm["H2_supported"], "H2 should be supported"
    print("  PASSED\n")


def test_h3_non_inferiority():
    """Verify H3 non-inferiority with no correctness effect."""
    print("Test: H3 non-inferiority")
    df = simulate_data(b2_correct=0.0)
    results = run_confirmatory_analysis(df)

    h3 = results["H3"]
    print(f"  b2 verdict: {h3['b2']['verdict']}")
    print(f"  b2-b1 verdict: {h3['b2_minus_b1']['verdict']}")
    assert h3["supported"], "H3 should be supported (non-inferior)"
    print("  PASSED\n")


def test_h3_inferiority():
    """Verify H3 detects inferiority with large negative effect."""
    print("Test: H3 inferiority detection")
    df = simulate_data(b2_correct=-0.15)  # Large negative
    results = run_confirmatory_analysis(df)

    h3 = results["H3"]
    print(f"  b2 verdict: {h3['b2']['verdict']}")
    assert h3["b2"]["verdict"] == "inferior", "b2 should be inferior"
    assert not h3["supported"], "H3 should NOT be supported"
    print("  PASSED\n")


def test_holm_correction():
    """Verify Holm correction logic."""
    print("Test: Holm correction")

    # Both pass
    h1 = {"hypothesis_pvalue": 0.001, "supported": True}
    h2 = {"hypothesis_pvalue": 0.03, "supported": True}
    result = apply_holm_correction(h1, h2)
    assert result["H1_supported"] and result["H2_supported"], "Both should pass"

    # Smaller fails -> neither passes
    h1 = {"hypothesis_pvalue": 0.03, "supported": True}
    h2 = {"hypothesis_pvalue": 0.04, "supported": True}
    result = apply_holm_correction(h1, h2)
    assert not result["H1_supported"] and not result["H2_supported"], "Neither should pass when smaller > 0.025"

    # Smaller passes, larger fails
    h1 = {"hypothesis_pvalue": 0.001, "supported": True}
    h2 = {"hypothesis_pvalue": 0.06, "supported": True}
    result = apply_holm_correction(h1, h2)
    assert result["H1_supported"], "H1 should pass (it's the smaller)"
    assert not result["H2_supported"], "H2 should fail (larger > 0.05)"

    print("  PASSED\n")


def test_exclusion_rule():
    """Verify exclusion of prompt x model pairs with < 3 valid outputs."""
    print("Test: Exclusion rule")
    # Create outputs-level data with some cells having < 3 outputs
    rng = np.random.default_rng(99)
    records = []
    for i in range(180):
        for m in ["m1", "m2", "m3"]:
            for c in ["S0", "S1", "S2"]:
                n = 5 if i > 0 else (2 if c == "S1" else 5)  # prompt_0, m1 has only 2 S1 outputs
                for _ in range(n):
                    records.append({
                        "prompt": f"p{i}", "model": m, "cond": c,
                        "characters": rng.lognormal(7, 0.5),
                        "fk_grade": rng.normal(10, 2),
                        "correctness": rng.uniform(0, 1),
                    })

    outputs_df = pd.DataFrame(records)
    cell_df = prepare_cell_data(outputs_df)

    # prompt_0 x m1 should be excluded (all 3 conditions)
    excluded = cell_df[(cell_df["prompt"] == "p0") & (cell_df["model"] == "m1")]
    assert len(excluded) == 0, "prompt_0 x m1 should be excluded"

    # Other pairs should remain
    remaining = cell_df[(cell_df["prompt"] == "p1") & (cell_df["model"] == "m1")]
    assert len(remaining) == 3, "prompt_1 x m1 should have 3 cells"
    print("  PASSED\n")


if __name__ == "__main__":
    test_coefficient_recovery()
    test_h1_h2_supported()
    test_h3_non_inferiority()
    test_h3_inferiority()
    test_holm_correction()
    test_exclusion_rule()
    print("All analysis tests passed!")
