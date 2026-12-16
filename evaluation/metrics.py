"""Detection and outcome metrics pooled by attempt across sessions."""
from collections import Counter

DEVELOPMENT = {"session_01", "session_01-2", "session_02", "session_02-2"}
HELD_OUT = {"session_03", "session_03-2"}
LABELS = ("make", "miss")


def split_for(name):
    if name in DEVELOPMENT:
        return "development"
    return "held_out" if name in HELD_OUT else "unassigned"


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def score(reports):
    actual, predicted, pairs = Counter(), Counter(), Counter()
    for report in reports:
        for pair in report["matches"]:
            truth, guess = pair["annotation"]["label"], pair["prediction"]["label"]
            actual[truth] += 1
            predicted[guess] += 1
            pairs[truth, guess] += 1
        actual.update(a["label"] for a in report["false_negatives"])
        predicted.update(s["label"] for s in report["false_positives"])
    n, m, tp = actual.total(), predicted.total(), pairs.total()
    correct = sum(pairs[k, k] for k in LABELS)
    return dict(actual=n, detected=m, actual_make=actual["make"], actual_miss=actual["miss"],
                predicted_make=predicted["make"], predicted_miss=predicted["miss"],
                tp=tp, fp=m-tp, fn=n-tp, correct=correct,
                precision=ratio(tp, m), recall=ratio(tp, n), f1=ratio(2*tp, m+n),
                classification_accuracy=ratio(correct, tp), end_to_end_accuracy=ratio(correct, n),
                confusion_matrix={a: {p: pairs[a, p] for p in LABELS} for a in LABELS})
