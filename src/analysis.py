"""Regression analysis, hypothesis testing, and validation.

Extends model.py into full analysis module.
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from config import DF, NONINF_MARGIN, HOLM_ALPHA_1, HOLM_ALPHA_2, MIN_VALID_OUTPUTS


def prepare_cell_data(outputs_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate outputs to cell-level means.

    Input: DataFrame with columns prompt, model, cond, plus outcome columns.
    Output: DataFrame with one row per cell (prompt x model x cond),
            outcomes averaged over valid outputs.
    """
    # Count valid outputs per cell
    cell_counts = outputs_df.groupby(["prompt", "model", "cond"]).size().reset_index(name="n_valid")

    # Identify prompt x model pairs where any condition has < MIN_VALID_OUTPUTS
    pair_min = cell_counts.groupby(["prompt", "model"])["n_valid"].min().reset_index()
    excluded_pairs = pair_min[pair_min["n_valid"] < MIN_VALID_OUTPUTS][["prompt", "model"]]

    # Drop excluded pairs
    if len(excluded_pairs) > 0:
        merged = outputs_df.merge(excluded_pairs, on=["prompt", "model"], how="left", indicator=True)
        outputs_df = merged[merged["_merge"] == "left_only"].drop(columns="_merge")

    # Compute cell means
    outcome_cols = [c for c in outputs_df.columns if c not in ("prompt", "model", "cond")]
    cell_means = outputs_df.groupby(["prompt", "model", "cond"])[outcome_cols].mean().reset_index()

    return cell_means


def fit_regression(cell_df: pd.DataFrame, y_col: str) -> sm.regression.linear_model.RegressionResultsWrapper:
    """Fit the confirmatory regression with prompt fixed effects and cluster-robust SEs.

    y[i,m,c] = a[i] + b1*S1[c] + b2*S2[c] + g2*Model2[m] + g3*Model3[m] + e

    Uses demeaning for prompt fixed effects (within estimator).
    """
    d = cell_df.copy()
    d["cond"] = d["cond"].astype(str)
    d["model"] = d["model"].astype(str)

    X = pd.get_dummies(d[["cond", "model"]], drop_first=True).astype(float)
    demean = lambda s: s - s.groupby(d["prompt"]).transform("mean")

    fit = sm.OLS(demean(d[y_col]), X.apply(demean)).fit(
        cov_type="cluster", cov_kwds={"groups": d["prompt"]}, use_t=True
    )
    return fit


def h1_brevity(fit) -> dict:
    """H1 (Brevity): b1 < 0 and b2 < 0 on log characters.

    Both must be significant with correct sign (two-tailed tests).
    Returns dict with test results for each part and overall.
    """
    results = {}

    for param, label in [("cond_S1", "b1"), ("cond_S2", "b2")]:
        coef = fit.params[param]
        pval = fit.pvalues[param]
        ci = fit.conf_int().loc[param]
        supported = pval < 0.05 and coef < 0  # direction check
        results[label] = {
            "coef": coef,
            "pvalue": pval,
            "ci_lower": ci[0],
            "ci_upper": ci[1],
            "supported": supported,
        }

    # Hypothesis-level p-value = max of parts
    h1_pvalue = max(results["b1"]["pvalue"], results["b2"]["pvalue"])
    results["hypothesis_pvalue"] = h1_pvalue
    results["supported"] = results["b1"]["supported"] and results["b2"]["supported"]

    return results


def h2_readability(fit) -> dict:
    """H2 (Readability): b2 < 0 and (b2 - b1) < 0 on FK grade.

    Both must be significant with correct sign (two-tailed tests).
    """
    results = {}

    # Part 1: b2 < 0
    coef_b2 = fit.params["cond_S2"]
    pval_b2 = fit.pvalues["cond_S2"]
    ci_b2 = fit.conf_int().loc["cond_S2"]
    results["b2"] = {
        "coef": coef_b2,
        "pvalue": pval_b2,
        "ci_lower": ci_b2[0],
        "ci_upper": ci_b2[1],
        "supported": pval_b2 < 0.05 and coef_b2 < 0,
    }

    # Part 2: b2 - b1 < 0
    contrast = fit.t_test("cond_S2 - cond_S1 = 0")
    coef_diff = float(np.squeeze(contrast.effect))
    pval_diff = float(np.squeeze(contrast.pvalue))
    ci_diff = contrast.conf_int(alpha=0.05)[0]
    results["b2_minus_b1"] = {
        "coef": coef_diff,
        "pvalue": pval_diff,
        "ci_lower": float(ci_diff[0]),
        "ci_upper": float(ci_diff[1]),
        "supported": pval_diff < 0.05 and coef_diff < 0,
    }

    h2_pvalue = max(results["b2"]["pvalue"], results["b2_minus_b1"]["pvalue"])
    results["hypothesis_pvalue"] = h2_pvalue
    results["supported"] = results["b2"]["supported"] and results["b2_minus_b1"]["supported"]

    return results


def h3_correctness(fit) -> dict:
    """H3 (Correctness): non-inferiority of b2 and (b2 - b1).

    Each part: lower bound of 95% CI > -NONINF_MARGIN.
    Three outcomes: non_inferior, inferior, inconclusive.
    """
    results = {}

    # Part 1: b2 (concise/simplified vs baseline)
    coef_b2 = fit.params["cond_S2"]
    ci_b2 = fit.conf_int(alpha=0.05).loc["cond_S2"]
    results["b2"] = _noninf_verdict(coef_b2, float(ci_b2[0]), float(ci_b2[1]))

    # Part 2: b2 - b1 (concise/simplified vs concise)
    contrast = fit.t_test("cond_S2 - cond_S1 = 0")
    coef_diff = float(np.squeeze(contrast.effect))
    ci_diff = contrast.conf_int(alpha=0.05)[0]
    results["b2_minus_b1"] = _noninf_verdict(
        coef_diff, float(ci_diff[0]), float(ci_diff[1])
    )

    # Overall: supported only if both non-inferior
    results["supported"] = (
        results["b2"]["verdict"] == "non_inferior"
        and results["b2_minus_b1"]["verdict"] == "non_inferior"
    )

    return results


def _noninf_verdict(coef: float, ci_lower: float, ci_upper: float) -> dict:
    """Determine non-inferiority verdict."""
    if ci_lower > -NONINF_MARGIN:
        verdict = "non_inferior"
    elif ci_upper < 0 and ci_lower < -NONINF_MARGIN:
        verdict = "inferior"
    else:
        verdict = "inconclusive"

    return {
        "coef": coef,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "verdict": verdict,
    }


def apply_holm_correction(h1_result: dict, h2_result: dict) -> dict:
    """Apply Holm correction across H1 and H2.

    Smaller p must be < 0.025, larger p must be < 0.05.
    """
    p1 = h1_result["hypothesis_pvalue"]
    p2 = h2_result["hypothesis_pvalue"]

    ordered = sorted([("H1", p1), ("H2", p2)], key=lambda x: x[1])
    smaller_label, smaller_p = ordered[0]
    larger_label, larger_p = ordered[1]

    smaller_passes = smaller_p < HOLM_ALPHA_1
    larger_passes = larger_p < HOLM_ALPHA_2

    # If smaller fails, neither passes
    if not smaller_passes:
        h1_supported = False
        h2_supported = False
    else:
        # Smaller passes; larger may or may not
        h1_supported = (
            h1_result["supported"]
            and (("H1" == smaller_label) or larger_passes)
        )
        h2_supported = (
            h2_result["supported"]
            and (("H2" == smaller_label) or larger_passes)
        )

    return {
        "H1_supported": h1_supported,
        "H2_supported": h2_supported,
        "smaller": {"label": smaller_label, "pvalue": smaller_p, "passes": smaller_passes},
        "larger": {"label": larger_label, "pvalue": larger_p, "passes": larger_passes},
    }


def run_confirmatory_analysis(cell_df: pd.DataFrame) -> dict:
    """Run the full confirmatory analysis pipeline."""
    # Prepare log characters
    cell_df = cell_df.copy()
    cell_df["log_chars"] = np.log(cell_df["characters"])

    # Fit regressions
    fit_brevity = fit_regression(cell_df, "log_chars")
    fit_readability = fit_regression(cell_df, "fk_grade")
    fit_correctness = fit_regression(cell_df, "correctness")

    # Test hypotheses
    h1 = h1_brevity(fit_brevity)
    h2 = h2_readability(fit_readability)
    h3 = h3_correctness(fit_correctness)

    # Holm correction
    holm = apply_holm_correction(h1, h2)

    return {
        "H1": h1,
        "H2": h2,
        "H3": h3,
        "holm": holm,
        "fits": {
            "brevity": fit_brevity,
            "readability": fit_readability,
            "correctness": fit_correctness,
        },
    }


# --- Validation functions ---

def career_validation_icc(judge_scores: list[float], expert_scores: list[float]) -> dict:
    """ICC(2,1) and mean absolute difference for career judge validation."""
    judge = np.array(judge_scores)
    expert = np.array(expert_scores)
    mad = float(np.mean(np.abs(judge - expert)))

    # ICC(2,1): two-way random, single measures
    n = len(judge)
    data = pd.DataFrame({"target": list(range(n)) * 2, "rater": ["judge"] * n + ["expert"] * n,
                          "score": np.concatenate([judge, expert])})
    # Simple ICC(2,1) calculation
    grand_mean = data["score"].mean()
    target_means = data.groupby("target")["score"].mean()
    rater_means = data.groupby("rater")["score"].mean()

    ss_total = ((data["score"] - grand_mean) ** 2).sum()
    ss_target = 2 * ((target_means - grand_mean) ** 2).sum()
    ss_rater = n * ((rater_means - grand_mean) ** 2).sum()
    ss_error = ss_total - ss_target - ss_rater

    k = 2  # number of raters
    ms_target = ss_target / (n - 1)
    ms_rater = ss_rater / (k - 1)
    ms_error = ss_error / ((n - 1) * (k - 1))

    icc = (ms_target - ms_error) / (ms_target + (k - 1) * ms_error + k * (ms_rater - ms_error) / n)

    return {"icc_2_1": float(icc), "mean_abs_diff": mad}


def software_validation_kappa(judge_decisions: list[bool], human_decisions: list[bool]) -> dict:
    """Cohen's kappa and % agreement for software judge validation."""
    judge = np.array(judge_decisions)
    human = np.array(human_decisions)

    agreement = float(np.mean(judge == human))

    # Cohen's kappa
    p_yes_judge = judge.mean()
    p_yes_human = human.mean()
    p_e = p_yes_judge * p_yes_human + (1 - p_yes_judge) * (1 - p_yes_human)
    kappa = (agreement - p_e) / (1 - p_e) if p_e < 1 else 0.0

    return {"cohens_kappa": float(kappa), "percent_agreement": agreement}


def health_validation_macro_f1(
    judge_decisions: list[bool], physician_decisions: list[bool], criteria_labels: list[str]
) -> dict:
    """Macro F1 across consensus criteria for health validation."""
    judge = np.array(judge_decisions)
    physician = np.array(physician_decisions)
    labels = np.array(criteria_labels)

    unique_criteria = np.unique(labels)
    f1s = []

    for criterion in unique_criteria:
        mask = labels == criterion
        j = judge[mask]
        p = physician[mask]

        tp = ((j == True) & (p == True)).sum()
        fp = ((j == True) & (p == False)).sum()
        fn = ((j == False) & (p == True)).sum()

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        f1s.append(f1)

    return {"macro_f1": float(np.mean(f1s)), "per_criterion_f1": {str(c): f for c, f in zip(unique_criteria, f1s)}}


def style_test_paired_diff(original_scores: list[float], rewritten_scores: list[float]) -> dict:
    """Paired difference (rewritten - original) with 95% CI."""
    orig = np.array(original_scores)
    rewr = np.array(rewritten_scores)
    diffs = rewr - orig

    mean_diff = float(diffs.mean())
    se = float(diffs.std(ddof=1) / np.sqrt(len(diffs)))
    t_crit = stats.t.ppf(0.975, df=len(diffs) - 1)

    return {
        "mean_diff": mean_diff,
        "se": se,
        "ci_lower": mean_diff - t_crit * se,
        "ci_upper": mean_diff + t_crit * se,
        "n": len(diffs),
    }
