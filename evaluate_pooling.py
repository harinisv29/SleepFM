"""Reproduce the saved folds and compare pooling and raw respiratory features."""
import argparse
import csv
import json

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix, roc_auc_score

from pipeline import CACHE, DATA, IDS, RESULTS, classifier, hashes, published_labels, save_csv
from respiratory import FEATURE_NAMES, extract_respiratory
from signals import RecordingError, breathing_features, open_study
from sleep_encoder import CHECKPOINT_SHA256, digest

ORIGINAL = ("baseline", "sleepfm")


def reference_predictions(labels):
    with (RESULTS / "results.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    reference = {(row["model"], row["participant"]): row for row in rows}
    expected = {(model, participant) for model in ORIGINAL for participant in IDS}
    if len(rows) != len(expected) or set(reference) != expected:
        raise RuntimeError("Expected the original two prediction rows for each of 25 participants.")
    folds = {p: int(reference["sleepfm", p]["fold"]) for p in IDS}
    if set(folds.values()) != set(range(1, 6)):
        raise RuntimeError("Expected the original five folds.")
    for (model, p), row in reference.items():
        if int(row["fold"]) != folds[p] or int(row["actual"]) != int(labels[p] >= 15):
            raise RuntimeError(f"Reference fold or label mismatch for {p} ({model}).")
    return reference, folds


def original_features():
    features = {"baseline": {}, "sleepfm": {}}
    windows = {}
    checksums = hashes()
    for p in IDS:
        path = DATA / (p + ".rec")
        expected = checksums[path.name]
        if digest(path) != expected:
            raise RuntimeError(f"Recording checksum mismatch for {p}.")
        with open_study(path) as (reader, mapping, _):
            features["baseline"][p] = breathing_features(reader, mapping)
        with np.load(CACHE / (p + ".npz")) as cached:
            if cached["source_sha256"].item() != expected or cached["checkpoint"].item() != CHECKPOINT_SHA256:
                raise RuntimeError(f"Cache provenance mismatch for {p}.")
            values = cached["embeddings"]
            starts = cached["start_seconds"]
            if (values.ndim != 2 or values.shape != (len(starts), 512) or not len(starts)
                    or not np.isfinite(values).all() or np.any(np.diff(starts) <= 0)):
                raise RuntimeError(f"Invalid cached window data for {p}.")
            windows[p] = values
            features["sleepfm"][p] = values.mean(axis=0)
    return features, windows


def respiratory_features():
    audit, features = [], {}
    for p in IDS:
        row = dict.fromkeys(("recording_seconds", "flow_hz", "spo2_hz", "flow_valid_seconds",
                             "spo2_valid_seconds", "flow_flat_blocks", "flow_clipped_blocks",
                             "flow_outside_declared_range_fraction",
                             "joint_valid_seconds", "joint_valid_fraction",
                             "spo2_drop_valid_seconds"), "")
        row.update(participant=p, status="excluded", reason="")
        values = None
        try:
            with open_study(DATA / (p + ".rec")) as (reader, mapping, info):
                row["recording_seconds"] = info["duration_seconds"]
                values, quality = extract_respiratory(reader, mapping)
                row.update(quality)
        except (RecordingError, OSError) as exc:
            row["reason"] = str(exc)
        audit.append(row)
        if values is not None:
            features[p] = values
    fields = ["participant", *(key for key in audit[0] if key != "participant")]
    save_csv("respiratory_quality.csv", fields, audit)
    rows = [dict(participant=p, **dict(zip(FEATURE_NAMES, values))) for p, values in features.items()]
    save_csv("respiratory_features.csv", ["participant", *FEATURE_NAMES], rows)
    print("Respiratory exclusions", [(r["participant"], r["reason"]) for r in audit if r["status"] == "excluded"])
    return features


def fold_classifier():
    estimator = classifier()
    estimator.steps.insert(0, ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)))
    return estimator


def evaluate(cohort, participants, models, labels, folds):
    rows, skipped = [], []
    people = np.asarray(participants)
    y = np.array([labels[p] >= 15 for p in participants], dtype=int)
    assignments = np.array([folds[p] for p in participants])
    matrices = {
        model: np.stack([features[p] for p in participants])
        for model, features in models.items() if features is not None and participants
    }
    for fold in range(1, 6):
        train, test = assignments != fold, assignments == fold
        if not test.any() or len(np.unique(y[train])) < 2:
            reason = "empty test fold" if not test.any() else "training fold has fewer than two classes"
            skipped.append(dict(cohort=cohort, fold=fold, reason=reason))
            continue
        for model, features in models.items():
            if model == "majority":
                # A tie favors class 0. Use a hard score to reflect the constant decision rule.
                scores = np.full(test.sum(), float(y[train].mean() > 0.5))
            else:
                x = matrices[model]
                scores = fold_classifier().fit(x[train], y[train]).predict_proba(x[test])[:, 1]
            rows.extend(dict(cohort=cohort, participant=p, model=model, fold=fold,
                             actual=int(label), predicted=int(score >= 0.5), score=float(score))
                        for p, label, score in zip(people[test], y[test], scores))
    return rows, skipped


def summarize(rows):
    metrics = []
    for cohort, model in dict.fromkeys((r["cohort"], r["model"]) for r in rows):
        selected = [r for r in rows if (r["cohort"], r["model"]) == (cohort, model)]
        y = [r["actual"] for r in selected]
        tn, fp, fn, tp = confusion_matrix(y, [r["predicted"] for r in selected], labels=[0, 1]).ravel()
        sensitivity = tp / (tp + fn) if tp + fn else np.nan
        specificity = tn / (tn + fp) if tn + fp else np.nan
        metrics.append(dict(cohort=cohort, model=model, n=len(y), folds=len({r["fold"] for r in selected}),
                            accuracy=(tn + tp) / len(y), balanced_accuracy=(sensitivity + specificity) / 2,
                            sensitivity=sensitivity, specificity=specificity,
                            auroc=roc_auc_score(y, [r["score"] for r in selected]) if len(set(y)) == 2 else np.nan,
                            tn=tn, fp=fp, fn=fn, tp=tp, moderate_to_severe_total=tp + fn))
    return metrics


def reproduce(rows, reference):
    if len(rows) != len(reference):
        raise RuntimeError("The original cohort did not produce one prediction per participant per model.")
    report = {}
    for model in ORIGINAL:
        pairs = [(r, reference[model, r["participant"]]) for r in rows if r["model"] == model]
        label_changes = sum(row["predicted"] != int(old["predicted"]) for row, old in pairs)
        errors = [abs(row["score"] - float(old["score"])) for row, old in pairs]
        report[model] = dict(prediction_disagreements=label_changes, max_absolute_score_difference=max(errors),
                             scores_differing_by_more_than_1e_10=sum(error > 1e-10 for error in errors))
    print("Reproduction against original participant-level scores", json.dumps(report), flush=True)
    (RESULTS / "pooling_reproduction.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reproduce-only", action="store_true")
    args = parser.parse_args()
    labels = published_labels()
    reference, folds = reference_predictions(labels)
    models, windows = original_features()
    participants = sorted(folds)
    rows, skipped = evaluate("full", participants, models, labels, folds)
    reproduce(rows, reference)
    print(*summarize(rows), sep="\n")
    if args.reproduce_only:
        return

    models["sleepfm_mean_std"] = {
        p: np.concatenate((models["sleepfm"][p], values.std(axis=0, ddof=0)))
        for p, values in windows.items()
    }
    models["majority"] = None
    respiratory = respiratory_features()
    common = [p for p in participants if p in respiratory]
    if common == participants:
        models["airflow_spo2"] = respiratory
    rows, skipped = evaluate("full", participants, models, labels, folds)
    if common != participants:
        subset_rows, subset_skipped = evaluate("respiratory_subset", common,
                                                {**models, "airflow_spo2": respiratory}, labels, folds)
        rows.extend(subset_rows)
        skipped.extend(subset_skipped)
    metrics = summarize(rows)
    save_csv("pooling_predictions.csv", list(rows[0]), rows)
    save_csv("pooling_metrics.csv", list(metrics[0]), metrics)
    save_csv("pooling_skipped_folds.csv", ["cohort", "fold", "reason"], skipped)
    print(*metrics, sep="\n")
    print("Skipped folds", skipped)


if __name__ == "__main__":
    main()
