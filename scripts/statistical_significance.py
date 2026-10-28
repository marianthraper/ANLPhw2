#!/usr/bin/env python3
"""
Statistical significance analysis for QA Generation outputs.
Performs paired t-tests and Wilcoxon signed-rank tests on Token F1,
and McNemar tests on Exact Match binary outcomes.
"""

import argparse
import json
from pathlib import Path
import numpy as np
from scipy import stats

from evaluate_generation import evaluate_predictions, DEFAULT_GROUND_TRUTH


def run_mcnemar_test(b_correct, c_correct):
    """
    McNemar's test with continuity correction.
    b: model A correct, model B incorrect
    c: model A incorrect, model B correct
    """
    b = sum(1 for a, b_val in zip(b_correct, c_correct) if a and not b_val)
    c = sum(1 for a, b_val in zip(b_correct, c_correct) if not a and b_val)
    
    total_discordant = b + c
    if total_discordant == 0:
        return 0.0, 1.0, b, c
    
    # Chi-square statistic with Edwards continuity correction
    chi2 = (abs(b - c) - 1.0) ** 2 / total_discordant
    p_value = 1.0 - stats.chi2.cdf(chi2, df=1)
    return chi2, p_value, b, c


def compare_systems(name_a, details_a, name_b, details_b):
    """Compare two systems statistically on F1 and EM."""
    # Ensure aligned IDs
    dict_a = {item["id"]: item for item in details_a}
    dict_b = {item["id"]: item for item in details_b}
    
    common_ids = sorted(set(dict_a.keys()) & set(dict_b.keys()), key=lambda x: int(x) if x.isdigit() else x)
    
    f1_a = np.array([dict_a[qid]["f1"] * 100 for qid in common_ids])
    f1_b = np.array([dict_b[qid]["f1"] * 100 for qid in common_ids])
    
    em_a = [bool(dict_a[qid]["em"]) for qid in common_ids]
    em_b = [bool(dict_b[qid]["em"]) for qid in common_ids]
    
    # Paired t-test on F1
    diff_f1 = f1_a - f1_b
    mean_diff_f1 = np.mean(diff_f1)
    std_diff_f1 = np.std(diff_f1, ddof=1)
    t_stat, t_pval = stats.ttest_rel(f1_a, f1_b)
    
    # Wilcoxon signed-rank test on F1
    try:
        w_stat, w_pval = stats.wilcoxon(f1_a, f1_b, zero_method="pratt")
    except Exception:
        w_stat, w_pval = np.nan, np.nan
        
    # McNemar test on EM
    chi2, mcnemar_pval, b_discordant, c_discordant = run_mcnemar_test(em_a, em_b)
    
    return {
        "system_a": name_a,
        "system_b": name_b,
        "num_pairs": len(common_ids),
        "mean_f1_a": np.mean(f1_a),
        "mean_f1_b": np.mean(f1_b),
        "diff_f1": mean_diff_f1,
        "std_f1": std_diff_f1,
        "t_stat": t_stat,
        "t_pval": t_pval,
        "w_stat": w_stat,
        "w_pval": w_pval,
        "em_a": (sum(em_a) / len(em_a)) * 100,
        "em_b": (sum(em_b) / len(em_b)) * 100,
        "mcnemar_chi2": chi2,
        "mcnemar_pval": mcnemar_pval,
        "a_only_correct": b_discordant,
        "b_only_correct": c_discordant
    }


def main():
    parser = argparse.ArgumentParser(description="Statistical Significance Testing for RAG Models")
    parser.add_argument("--ground_truth", type=str, default=str(DEFAULT_GROUND_TRUTH))
    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parent.parent
    sys_out_dir = project_dir / "system_outputs"
    
    systems = {
        "Hybrid Linear": sys_out_dir / "system_output_hybrid_linear.json",
        "Hybrid RRF": sys_out_dir / "system_output_hybrid.json",
        "Dense RAG": sys_out_dir / "system_output_dense.json",
        "Sparse RAG": sys_out_dir / "system_output_sparse.json",
        "Closed-Book": sys_out_dir / "system_output_closed_book.json",
    }
    
    eval_cache = {}
    for name, path in systems.items():
        if path.exists():
            res, details = evaluate_predictions(args.ground_truth, str(path))
            eval_cache[name] = (res, details)
        else:
            print(f"Skipping {name}: file not found at {path}")

    pairs_to_test = [
        ("Hybrid Linear", "Closed-Book"),
        ("Hybrid RRF", "Closed-Book"),
        ("Hybrid Linear", "Hybrid RRF"),
        ("Hybrid Linear", "Dense RAG"),
        ("Hybrid Linear", "Sparse RAG"),
        ("Hybrid RRF", "Dense RAG"),
        ("Hybrid RRF", "Sparse RAG"),
        ("Dense RAG", "Closed-Book"),
        ("Sparse RAG", "Closed-Book"),
        ("Dense RAG", "Sparse RAG"),
    ]
    
    print("\n" + "=" * 78)
    print("                 STATISTICAL SIGNIFICANCE COMPARISONS")
    print("=" * 78)
    print(f"{'Comparison':<28} | {'F1 Diff':<10} | {'t-stat':<8} | {'p-value (F1)':<12} | {'p-value (EM)':<12}")
    print("-" * 78)
    
    for sys_a, sys_b in pairs_to_test:
        if sys_a in eval_cache and sys_b in eval_cache:
            comp = compare_systems(sys_a, eval_cache[sys_a][1], sys_b, eval_cache[sys_b][1])
            sig_marker_f1 = "***" if comp['t_pval'] < 0.001 else ("**" if comp['t_pval'] < 0.01 else ("*" if comp['t_pval'] < 0.05 else "ns"))
            sig_marker_em = "***" if comp['mcnemar_pval'] < 0.001 else ("**" if comp['mcnemar_pval'] < 0.01 else ("*" if comp['mcnemar_pval'] < 0.05 else "ns"))
            
            diff_str = f"{comp['diff_f1']:+.2f}%"
            t_str = f"{comp['t_stat']:.3f}"
            pval_f1_str = f"{comp['t_pval']:.4e} ({sig_marker_f1})"
            pval_em_str = f"{comp['mcnemar_pval']:.4e} ({sig_marker_em})"
            
            comp_label = f"{sys_a} vs {sys_b}"
            print(f"{comp_label:<28} | {diff_str:<10} | {t_str:<8} | {pval_f1_str:<12} | {pval_em_str:<12}")

    print("=" * 78)
    print("Significance levels: *** p < 0.001, ** p < 0.01, * p < 0.05, ns = not significant")


if __name__ == "__main__":
    main()
