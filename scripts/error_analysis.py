#!/usr/bin/env python3
"""
Automated Error Analysis Script for RAG System.
Categorizes failure modes into:
1. Retrieval Miss (answer not in retrieved top-k context)
2. Distractor / Entity Misattribution (answer was in context, but model picked wrong entity)
3. Lexical / Phrasing Mismatch (answer semantically matched, but lexical overlap low)
4. Hallucination / Formatting Error (answer not found in context at all)
"""

import json
from pathlib import Path
from evaluate_generation import evaluate_predictions, DEFAULT_GROUND_TRUTH, normalize_answer
from evaluate_retrieval import contains_answer


def analyze_errors(ground_truth_path, predictions_path, retrieval_results_path):
    with open(ground_truth_path, "r", encoding="utf-8") as f:
        ground_truth = json.load(f)

    with open(predictions_path, "r", encoding="utf-8") as f:
        predictions = json.load(f)

    with open(retrieval_results_path, "r", encoding="utf-8") as f:
        retrieval_data = json.load(f)
    
    retrieval_map = {str(item["id"]): item for item in retrieval_data}
    
    # Run squad evaluation to get per-question F1 and EM
    results, details = evaluate_predictions(ground_truth_path, predictions_path)
    
    categories = {
        "retrieval_miss": [],
        "distractor_misattribution": [],
        "lexical_phrasing_mismatch": [],
        "hallucination_or_unanswered": [],
        "correct_em": [],
        "partial_f1": []
    }
    
    for item in details:
        qid = item["id"]
        question = item["question"]
        gold_answers = item["gold_answers"]
        pred = item["prediction"]
        em = item["em"]
        f1 = item["f1"]
        
        if em:
            categories["correct_em"].append(item)
            continue
            
        ret_item = retrieval_map.get(qid, {})
        ret_chunks = ret_item.get("retrieved_chunks", [])
        combined_context = " ".join([c.get("text", "") for c in ret_chunks])
        
        # Check if any gold answer was in the retrieved text
        gold_in_context = contains_answer(combined_context, gold_answers)
        
        if not gold_in_context:
            categories["retrieval_miss"].append({
                "id": qid,
                "question": question,
                "gold": gold_answers,
                "pred": pred,
                "f1": f1,
                "reason": "Gold answer not present in top-5 retrieved passages"
            })
        else:
            # Gold answer WAS in context!
            norm_pred = normalize_answer(pred)
            norm_golds = [normalize_answer(g) for g in gold_answers]
            
            # Check if prediction is partially overlapping
            if f1 >= 0.5:
                categories["partial_f1"].append({
                    "id": qid,
                    "question": question,
                    "gold": gold_answers,
                    "pred": pred,
                    "f1": f1,
                    "reason": "Semantically correct with minor lexical/boundary variance"
                })
            elif len(norm_pred) > 0 and any(g in norm_pred or norm_pred in g for g in norm_golds):
                categories["lexical_phrasing_mismatch"].append({
                    "id": qid,
                    "question": question,
                    "gold": gold_answers,
                    "pred": pred,
                    "f1": f1,
                    "reason": "Substring overlap but penalized by strict token precision/recall"
                })
            elif len(norm_pred) > 0 and contains_answer(combined_context, [pred]):
                categories["distractor_misattribution"].append({
                    "id": qid,
                    "question": question,
                    "gold": gold_answers,
                    "pred": pred,
                    "f1": f1,
                    "reason": "Extracted wrong entity or distractor phrase present in retrieved passage"
                })
            else:
                categories["hallucination_or_unanswered"].append({
                    "id": qid,
                    "question": question,
                    "gold": gold_answers,
                    "pred": pred,
                    "f1": f1,
                    "reason": "Prediction hallucinated or ungrounded relative to passage"
                })

    print("=" * 60)
    print("                 ERROR ANALYSIS BREAKDOWN")
    print("=" * 60)
    total = len(details)
    print(f"Total Evaluated Questions: {total}")
    print(f"Exact Matches (EM = 1.0) : {len(categories['correct_em'])} ({len(categories['correct_em'])/total*100:.1f}%)")
    print(f"High Partial F1 (>= 0.5) : {len(categories['partial_f1'])} ({len(categories['partial_f1'])/total*100:.1f}%)")
    print(f"\nFailure Categories:")
    print(f"  1. Retrieval Misses                   : {len(categories['retrieval_miss'])} ({len(categories['retrieval_miss'])/total*100:.1f}%)")
    print(f"  2. Distractor / Entity Misattribution : {len(categories['distractor_misattribution'])} ({len(categories['distractor_misattribution'])/total*100:.1f}%)")
    print(f"  3. Lexical / Phrasing Mismatch       : {len(categories['lexical_phrasing_mismatch'])} ({len(categories['lexical_phrasing_mismatch'])/total*100:.1f}%)")
    print(f"  4. Hallucination / Ungrounded        : {len(categories['hallucination_or_unanswered'])} ({len(categories['hallucination_or_unanswered'])/total*100:.1f}%)")
    print("=" * 60)

    # Save detailed error log
    out_file = Path(predictions_path).parent / "error_analysis.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(categories, f, indent=2)
    print(f"Detailed error analysis saved to: {out_file}\n")


# if __name__ == "__main__":
#     project_dir = Path(__file__).resolve().parent.parent
#     analyze_errors(
#         ground_truth_path=str(DEFAULT_GROUND_TRUTH),
#         predictions_path=str(project_dir / "system_outputs" / "system_output_hybrid.json"),
#         retrieval_results_path=str(project_dir / "results" / "hybrid_rrf_results.json" if (project_dir / "results" / "hybrid_rrf_results.json").exists() else project_dir / "results" / "hybrid_results.json")
#     )

if __name__ == "__main__":
    import argparse

    project_dir = Path(__file__).resolve().parent.parent

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--predictions",
        type=str,
        default=str(
            project_dir / "system_outputs"
            / "system_output_hybrid_linear.json"
        ),
    )
    parser.add_argument(
        "--retrieval-results",
        type=str,
        default=str(
            project_dir / "results"
            / "hybrid_linear_results.json"
        ),
    )
    parser.add_argument(
        "--ground-truth",
        type=str,
        default=str(DEFAULT_GROUND_TRUTH),
    )
    args = parser.parse_args()

    analyze_errors(
        ground_truth_path=args.ground_truth,
        predictions_path=args.predictions,
        retrieval_results_path=args.retrieval_results,
    )

