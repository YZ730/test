#!/usr/bin/env python3
"""
Evaluate accuracy metrics from a JSONL manifest.

Manifest rows may contain ground truth and predictions in the same file:
    {"id":"001","path":"local/wave_001.mp4","people":1,"wave":true,"heart":false,"expression":"neutral","prediction":{"people":1,"action":"wave"}}

Or keep predictions in a separate JSONL file and join by id or path:
    python3 tools/eval_accuracy.py --manifest datasets/acceptance/manifest.jsonl --predictions outputs/predictions.jsonl
"""

import argparse
import json
from collections import Counter
from pathlib import Path


EXPRESSION_LABELS = ("angry", "disgust", "fear", "happy", "sad", "surprise", "neutral")


def load_jsonl(path):
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise SystemExit("%s:%d bad json: %s" % (path, line_no, exc))
    return rows


def row_key(row):
    return str(row.get("id") or row.get("path") or "")


def merge_predictions(manifest_rows, prediction_rows):
    by_key = {row_key(row): row for row in prediction_rows if row_key(row)}
    merged = []
    for row in manifest_rows:
        item = dict(row)
        pred = by_key.get(row_key(row))
        if pred:
            item["prediction"] = pred.get("prediction", pred)
        merged.append(item)
    return merged


def as_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in ("1", "true", "yes", "y", "active")


def normalize_expression(value):
    label = str(value or "").strip().lower()
    aliases = {"far": "fear", "fearful": "fear", "scared": "fear", "surprised": "surprise", "smile": "happy"}
    label = aliases.get(label, label)
    return label if label in EXPRESSION_LABELS else ""


def prediction_from_row(row):
    pred = row.get("prediction") or row.get("pred") or {}
    if not isinstance(pred, dict):
        pred = {}
    source = pred.get("source") or {}
    action = str(pred.get("action") or "").lower()
    expression = pred.get("expression")
    if isinstance(expression, dict):
        expression_label = expression.get("label")
    elif isinstance(expression, str):
        expression_label = expression
    elif isinstance(source.get("expression"), dict):
        expression_label = source["expression"].get("label")
    else:
        expression_label = pred.get("pred_expression") or pred.get("expression_label")
    return {
        "people": pred.get("people", row.get("pred_people")),
        "wave": pred.get("wave", row.get("pred_wave", action == "wave" or bool((source.get("wave") or {}).get("active")))),
        "heart": pred.get("heart", row.get("pred_heart", action == "heart" or bool((source.get("heart") or {}).get("active")))),
        "expression": normalize_expression(expression_label or row.get("pred_expression")),
    }


def binary_metrics(rows, name):
    tp = fp = fn = tn = 0
    for row in rows:
        if name not in row:
            continue
        pred = prediction_from_row(row)
        if pred.get(name) is None:
            continue
        gt_value = as_bool(row.get(name))
        pred_value = as_bool(pred.get(name))
        if gt_value and pred_value:
            tp += 1
        elif not gt_value and pred_value:
            fp += 1
        elif gt_value and not pred_value:
            fn += 1
        else:
            tn += 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": precision, "recall": recall, "f1": f1}


def people_metrics(rows):
    errors = []
    exact = 0
    total = 0
    for row in rows:
        if "people" not in row:
            continue
        pred = prediction_from_row(row).get("people")
        if pred is None:
            continue
        try:
            gt_value = float(row["people"])
            pred_value = float(pred)
        except (TypeError, ValueError):
            continue
        error = abs(pred_value - gt_value)
        errors.append(error)
        exact += int(round(pred_value) == round(gt_value))
        total += 1
    mae = sum(errors) / len(errors) if errors else 0.0
    accuracy = exact / total if total else 0.0
    return {"samples": total, "accuracy": accuracy, "mae": mae, "max_error": max(errors) if errors else 0.0}


def expression_metrics(rows):
    confusion = Counter()
    labels = set()
    total = correct = 0
    for row in rows:
        gt_label = normalize_expression(row.get("expression"))
        if not gt_label:
            continue
        pred_label = prediction_from_row(row).get("expression")
        if not pred_label:
            continue
        labels.add(gt_label)
        labels.add(pred_label)
        confusion[(gt_label, pred_label)] += 1
        total += 1
        correct += int(gt_label == pred_label)

    per_label = {}
    f1_values = []
    for label in sorted(labels):
        tp = confusion[(label, label)]
        fp = sum(count for (gt, pred), count in confusion.items() if pred == label and gt != label)
        fn = sum(count for (gt, pred), count in confusion.items() if gt == label and pred != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_label[label] = {"precision": precision, "recall": recall, "f1": f1, "support": tp + fn}
        if tp + fn:
            f1_values.append(f1)

    accuracy = correct / total if total else 0.0
    macro_f1 = sum(f1_values) / len(f1_values) if f1_values else 0.0
    matrix = {"%s->%s" % (gt, pred): count for (gt, pred), count in sorted(confusion.items())}
    return {"samples": total, "accuracy": accuracy, "macro_f1": macro_f1, "per_label": per_label, "confusion": matrix}


def evaluate(rows):
    return {
        "samples": len(rows),
        "people": people_metrics(rows),
        "wave": binary_metrics(rows, "wave"),
        "heart": binary_metrics(rows, "heart"),
        "expression": expression_metrics(rows),
    }


def apply_thresholds(summary, args):
    checks = {
        "people_accuracy": summary["people"]["accuracy"] >= args.min_people_accuracy,
        "people_mae": summary["people"]["mae"] <= args.max_people_mae if summary["people"]["samples"] else False,
        "wave_f1": summary["wave"]["f1"] >= args.min_wave_f1,
        "heart_f1": summary["heart"]["f1"] >= args.min_heart_f1,
        "expression_accuracy": summary["expression"]["accuracy"] >= args.min_expression_accuracy,
        "expression_macro_f1": summary["expression"]["macro_f1"] >= args.min_expression_macro_f1,
    }
    summary["checks"] = checks
    summary["pass"] = all(checks.values())
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--predictions")
    parser.add_argument("--json-out")
    parser.add_argument("--min-people-accuracy", type=float, default=0.90)
    parser.add_argument("--max-people-mae", type=float, default=0.5)
    parser.add_argument("--min-wave-f1", type=float, default=0.90)
    parser.add_argument("--min-heart-f1", type=float, default=0.85)
    parser.add_argument("--min-expression-accuracy", type=float, default=0.80)
    parser.add_argument("--min-expression-macro-f1", type=float, default=0.75)
    args = parser.parse_args()

    rows = load_jsonl(args.manifest)
    if args.predictions:
        rows = merge_predictions(rows, load_jsonl(args.predictions))
    summary = apply_thresholds(evaluate(rows), args)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print("wrote json: %s" % args.json_out)
    raise SystemExit(0 if summary["pass"] else 1)


if __name__ == "__main__":
    main()
