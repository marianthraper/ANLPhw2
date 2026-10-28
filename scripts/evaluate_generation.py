import argparse
import json
import re
import string
import unicodedata
from collections import Counter
from pathlib import Path
from datetime import datetime


PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_GROUND_TRUTH = PROJECT_DIR / "data" / "evaluation" / "data.json"


# --------------------------------------------------
# Text Normalization (SQuAD standard evaluation)
# --------------------------------------------------

def normalize_date_formats(text):
    """Convert recognizable textual dates to ISO YYYY-MM-DD."""
    text = str(text)

    patterns = [
        # August 13, 2016 or Aug 13 2016
        (
            r"\b(January|February|March|April|May|June|July|August|"
            r"September|October|November|December|Jan|Feb|Mar|Apr|"
            r"Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)"
            r"\.?\s+(\d{1,2})(?:st|nd|rd|th)?[,]?\s+(\d{4})\b"
        ),
        # 13 August 2016
        (
            r"\b(\d{1,2})\s+"
            r"(January|February|March|April|May|June|July|August|"
            r"September|October|November|December|Jan|Feb|Mar|Apr|"
            r"Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)"
            r"\.?\s+(\d{4})\b"
        ),
    ]

    month_map = {
        name.lower(): number
        for number, names in enumerate([
            ("January", "Jan"), ("February", "Feb"),
            ("March", "Mar"), ("April", "Apr"),
            ("May",), ("June", "Jun"), ("July", "Jul"),
            ("August", "Aug"), ("September", "Sep", "Sept"),
            ("October", "Oct"), ("November", "Nov"),
            ("December", "Dec")
        ], start=1)
        for name in names
    }

    def replace_month_first(match):
        month = month_map[match.group(1).lower().rstrip(".")]
        day = int(match.group(2))
        year = int(match.group(3))

        try:
            return datetime(year, month, day).strftime("%Y-%m-%d")
        except ValueError:
            return match.group(0)

    def replace_day_first(match):
        day = int(match.group(1))
        month = month_map[match.group(2).lower().rstrip(".")]
        year = int(match.group(3))

        try:
            return datetime(year, month, day).strftime("%Y-%m-%d")
        except ValueError:
            return match.group(0)

    text = re.sub(
        patterns[0],
        replace_month_first,
        text,
        flags=re.IGNORECASE
    )

    text = re.sub(
        patterns[1],
        replace_day_first,
        text,
        flags=re.IGNORECASE
    )

    return text


def normalize_answer(s):
    """Normalize text for fair answer comparison."""
    text = unicodedata.normalize("NFKC", str(s))
    text = text.replace("\u00a0", " ")

    # Normalize typographic apostrophes and dashes.
    text = text.translate(str.maketrans({
        "\u2018": "'", "\u2019": "'",
        "\u201c": '"', "\u201d": '"',
        "\u2013": "-", "\u2014": "-",
        "\u2212": "-",
    }))

    text = normalize_date_formats(text).lower()

    # Preserve periods between digits (e.g. accession numbers 62.19.2).
    text = re.sub(r"(?<!\d)\.(?!\d)", " ", text)
    text = re.sub(r"(?<!\d)[,;:!?](?!\d)", " ", text)

    # Remove remaining punctuation but preserve internal numeric dots.
    text = "".join(
        ch for ch in text
        if ch not in string.punctuation or ch == "."
    )

    # Standard SQuAD article removal.
    text = re.sub(r"\b(a|an|the)\b", " ", text)

    return " ".join(text.split())


# --------------------------------------------------
# SQuAD Metric Functions
# --------------------------------------------------

def f1_score(prediction, ground_truth):
    prediction_tokens = normalize_answer(prediction).split()
    ground_truth_tokens = normalize_answer(ground_truth).split()

    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())

    if len(prediction_tokens) == 0 or len(ground_truth_tokens) == 0:
        return int(prediction_tokens == ground_truth_tokens), 0.0, 0.0

    if num_same == 0:
        return 0.0, 0.0, 0.0

    precision = num_same / len(prediction_tokens)
    recall = num_same / len(ground_truth_tokens)

    f1 = (
        2 * precision * recall
        / (precision + recall)
    )

    return f1, precision, recall


def rouge_l_score(prediction, ground_truth):
    """Token-level ROUGE-L based on longest common subsequence."""
    p_tokens = normalize_answer(prediction).split()
    g_tokens = normalize_answer(ground_truth).split()

    if not p_tokens or not g_tokens:
        return 0.0

    m, n = len(p_tokens), len(g_tokens)
    dp = [[0] * (n + 1) for _ in range(m + 1)]

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if p_tokens[i - 1] == g_tokens[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(
                    dp[i - 1][j],
                    dp[i][j - 1]
                )

    lcs = dp[m][n]

    precision = lcs / m
    recall = lcs / n

    if precision + recall == 0:
        return 0.0

    return 2 * precision * recall / (precision + recall)


def metric_max_over_ground_truths(metric_fn, prediction, ground_truths):
    """Compute the maximum score over all valid reference answers."""
    scores = []

    for ground_truth in ground_truths:
        score = metric_fn(prediction, ground_truth)
        scores.append(score)

    return max(
        scores,
        key=lambda x: x[0] if isinstance(x, tuple) else x
    )


# --------------------------------------------------
# Evaluation Runner
# --------------------------------------------------

def evaluate_predictions(ground_truth_path, predictions_path):
    with open(ground_truth_path, "r", encoding="utf-8") as f:
        ground_truth_data = json.load(f)

    with open(predictions_path, "r", encoding="utf-8") as f:
        predictions = json.load(f)

    # Exclude andrewid key if present.
    predictions = {
        k: v
        for k, v in predictions.items()
        if k != "andrewid"
    }

    f1_list = []
    recall_list = []
    rouge_list = []

    for item in ground_truth_data:
        q_id = str(item.get("id"))
        gold_answers = item.get("answers", [])

        # Missing predictions are evaluated as empty answers.
        pred_answer = str(predictions.get(q_id, ""))

        if isinstance(gold_answers, str):
            gold_answers = [gold_answers]

        if not gold_answers:
            gold_answers = [""]

        # F1 and Recall: choose the best reference answer.
        best_f1_tuple = metric_max_over_ground_truths(
            f1_score,
            pred_answer,
            gold_answers
        )

        f1_list.append(best_f1_tuple[0])
        recall_list.append(best_f1_tuple[2])

        # ROUGE-L: choose the best reference answer.
        best_rouge = metric_max_over_ground_truths(
            rouge_l_score,
            pred_answer,
            gold_answers
        )

        rouge_list.append(best_rouge)

    # Calculate mean scores as percentages.
    num_evaluated = len(f1_list)

    f1 = (
        sum(f1_list) / num_evaluated * 100
        if num_evaluated else 0.0
    )

    recall = (
        sum(recall_list) / num_evaluated * 100
        if num_evaluated else 0.0
    )

    rouge_l = (
        sum(rouge_list) / num_evaluated * 100
        if num_evaluated else 0.0
    )

    # Total is the cumulative sum of the three scores.
    total = f1 + recall + rouge_l

    results = {
        "num_evaluated": num_evaluated,
        "f1": f1,
        "recall": recall,
        "rouge_l": rouge_l,
        "total": total
    }

    return results


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate QA generation using SQuAD metrics"
    )

    parser.add_argument(
        "--predictions",
        type=str,
        required=True,
        help="Path to the predictions JSON file to evaluate"
    )

    parser.add_argument(
        "--ground_truth",
        type=str,
        default=str(DEFAULT_GROUND_TRUTH),
        help="Path to the gold-answer JSON file (default: data.json)"
    )

    args = parser.parse_args()

    results = evaluate_predictions(
        args.ground_truth,
        args.predictions
    )

    print("\n" + "=" * 45)
    print("      GENERATION EVALUATION (SQuAD)")
    print("=" * 45)
    print(f"Evaluated Questions  : {results['num_evaluated']}")
    print(f"Token F1 Score       : {results['f1']:.2f}%")
    print(f"Token Recall         : {results['recall']:.2f}%")
    print(f"ROUGE-L Score        : {results['rouge_l']:.2f}%")
    print("-" * 45)
    print(f"Total Score          : {results['total']:.2f}")
    print("=" * 45)


if __name__ == "__main__":
    main()