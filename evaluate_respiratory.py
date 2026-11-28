"""Compare respiratory features on the original saved UCD folds."""
import argparse
import csv
import json

import joblib
import numpy as np

from evaluate_pooling import evaluate, fold_classifier, reference_predictions, summarize
from pipeline import DATA, RESULTS, hashes, published_labels, save_csv
from respiratory import DESAT_FEATURES, FEATURE_NAMES, PAIRED_FEATURES, extract_respiratory
from signals import RecordingError, open_study
from sleep_encoder import digest

BASELINE = "airflow_spo2"
ALL_FEATURES = FEATURE_NAMES + DESAT_FEATURES + PAIRED_FEATURES
PAIRED_COLUMNS = tuple(ALL_FEATURES.index(name) for name in FEATURE_NAMES + PAIRED_FEATURES)
FROZEN = RESULTS / "respiratory_external_frozen.joblib"


def collect(participants, extended):
    checksums = hashes()
    data, audits = {}, []
    for participant in participants:
        path = DATA / (participant + ".rec")
        audit = dict(participant=participant, status="excluded", reason="")
        try:
            if digest(path) != checksums[path.name]:
                raise RecordingError("Recording checksum mismatch.")
            with open_study(path) as (reader, mapping, info):
                audit["recording_seconds"] = info["duration_seconds"]
                values, quality = extract_respiratory(reader, mapping, extended=extended)
                audit.update(quality)
                if values is not None:
                    data[participant] = values
        except (RecordingError, OSError) as exc:
            audit["reason"] = str(exc)
        audits.append(audit)
    return data, audits


def reproduce(rows, folds):
    with (RESULTS / "pooling_predictions.csv").open(newline="", encoding="utf-8") as stream:
        saved = {row["participant"]: row for row in csv.DictReader(stream) if row["model"] == BASELINE}
    if set(saved) != set(folds):
        raise RuntimeError("Expected the original respiratory predictions for all 25 UCD participants.")
    differences = []
    disagreements = 0
    for row in rows:
        old = saved[row["participant"]]
        if row["fold"] != int(old["fold"]) or row["actual"] != int(old["actual"]):
            raise RuntimeError(f"Saved fold or label mismatch for {row['participant']}.")
        differences.append(abs(row["score"] - float(old["score"])))
        disagreements += row["predicted"] != int(old["predicted"])
    report = dict(compared=len(rows), missing=sorted(set(saved) - {r["participant"] for r in rows}),
                  prediction_disagreements=disagreements,
                  max_absolute_score_difference=max(differences, default=None),
                  scores_differing_by_more_than_1e_10=sum(d > 1e-10 for d in differences))
    (RESULTS / "respiratory_reproduction.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Baseline reproduction", report, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reproduce-only", action="store_true")
    parser.add_argument("--freeze-paired", action="store_true", help="Fit the paired variant on UCD for external testing.")
    args = parser.parse_args()
    if args.reproduce_only and args.freeze_paired:
        parser.error("--freeze-paired requires the extension features")
    labels = published_labels()
    _, folds = reference_predictions(labels)
    data, audits = collect(sorted(folds), extended=not args.reproduce_only)
    participants = sorted(data)
    size = len(FEATURE_NAMES)
    desat_end = size + len(DESAT_FEATURES)
    models = {BASELINE: {p: v[:size] for p, v in data.items()}}
    cohort = "full" if len(data) == len(folds) else "quality_subset"
    baseline, _ = evaluate(cohort, participants, models, labels, folds)
    reproduce(baseline, folds)
    print(*summarize(baseline), sep="\n")
    if args.reproduce_only:
        return

    models["airflow_spo2_desaturation"] = {p: v[:desat_end] for p, v in data.items()}
    paired = {p: v[list(PAIRED_COLUMNS)] for p, v in data.items()}
    models["airflow_spo2_paired"] = paired
    rows, skipped = evaluate(cohort, participants, models, labels, folds)
    columns = list(dict.fromkeys(key for audit in audits for key in audit))
    save_csv("respiratory_extension_quality.csv", columns, audits)
    save_csv("respiratory_extension_features.csv", ["participant", *ALL_FEATURES],
             [dict(participant=p, **dict(zip(ALL_FEATURES, values))) for p, values in data.items()])
    save_csv("respiratory_extension_skipped_folds.csv", ["cohort", "fold", "reason"], skipped)
    if not rows:
        raise RuntimeError("No original test fold is evaluable after signal-quality screening.")
    metrics = summarize(rows)
    for row in metrics:
        row["correct"] = row["tn"] + row["tp"]
    save_csv("respiratory_extension_metrics.csv", list(metrics[0]), metrics)
    save_csv("respiratory_extension_predictions.csv", list(rows[0]), rows)
    original = {r["participant"]: r for r in baseline}
    changes = []
    for row in rows:
        before = original[row["participant"]]
        was_correct = before["predicted"] == row["actual"]
        is_correct = row["predicted"] == row["actual"]
        if was_correct != is_correct:
            changes.append(dict(model=row["model"], participant=row["participant"], fold=row["fold"],
                                actual=row["actual"], baseline_predicted=before["predicted"],
                                variant_predicted=row["predicted"],
                                change="became_correct" if is_correct else "became_incorrect"))
    save_csv("respiratory_extension_changes.csv",
             ["model", "participant", "fold", "actual", "baseline_predicted", "variant_predicted", "change"],
             changes)
    print(*metrics, sep="\n")
    print("Correctness changes", changes)
    print("Exclusions", [(a["participant"], a["reason"]) for a in audits if a["status"] == "excluded"])
    print("Skipped folds", skipped)
    if args.freeze_paired:
        x = np.stack([paired[p] for p in participants])
        y = [int(labels[p] >= 15) for p in participants]
        temp = FROZEN.with_suffix(".part")
        joblib.dump(dict(classifier=fold_classifier().fit(x, y), threshold=0.5,
                         feature_names=FEATURE_NAMES + PAIRED_FEATURES, participants=participants,
                         extractor_sha256=digest(DATA.parent / "respiratory.py")), temp)
        temp.replace(FROZEN)
        print("Frozen paired pipeline SHA-256", digest(FROZEN))


if __name__ == "__main__":
    main()
