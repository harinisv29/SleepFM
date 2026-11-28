"""Download verified data, audit the cohort, extract, and evaluate."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import re
import subprocess

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import xlrd

from signals import RecordingError, breathing_features, open_study
from sleep_encoder import CHECKPOINT_SHA256, ROOT, checkpoint_files, digest, window_embeddings

DATA = ROOT / "data"
CACHE = ROOT / "cache"
RESULTS = ROOT / "results"
SAMPLE = "ucddb002"
IDS = [f"ucddb{i:03d}" for i in range(2, 29) if i not in (4, 16)]
URL = "https://physionet-open.s3.amazonaws.com/ucddb/1.0.0/"
MODELS = {"baseline": "Breathing-signal logistic regression", "sleepfm": "Frozen SleepFM + logistic regression"}


def hashes():
    return {line.split()[-1].lstrip("*"): line.split()[0]
            for line in (DATA / "SHA256SUMS.txt").read_text().splitlines() if line.strip()}


def fetch(name, expected=None):
    dest = DATA / name
    if dest.exists() and (expected is None or digest(dest) == expected):
        return
    part = dest.with_name(dest.name + ".part")
    subprocess.run(["curl.exe", "-fLSs", "--retry", "4", "--connect-timeout", "15",
                    "--max-time", "240", URL + name, "-o", str(part)], check=True)
    if expected and digest(part) != expected:
        raise RuntimeError(f"PhysioNet checksum mismatch for {name}")
    part.replace(dest)
    print("Downloaded", name, flush=True)


def download(sample_only):
    DATA.mkdir(exist_ok=True)
    fetch("SHA256SUMS.txt")
    expected = hashes()
    records = [SAMPLE] if sample_only else IDS
    names = ["SubjectDetails.xls", SAMPLE + "_lifecard.edf"] + [p + ".rec" for p in records]
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(lambda name: fetch(name, expected[name]), names))


def published_labels():
    workbook = DATA / "SubjectDetails.xls"
    if digest(workbook) != hashes()[workbook.name]:
        raise RuntimeError("The published AHI workbook failed checksum verification.")
    sheet = xlrd.open_workbook(workbook).sheet_by_index(0)
    rows = [sheet.row_values(i) for i in range(sheet.nrows)]
    for row_index, row in enumerate(rows):
        candidates = [i for i, value in enumerate(row) if re.match(r"^(?:PSG\s+)?AHI\b", str(value).strip(), re.I)]
        if candidates:
            ahi_col = candidates[0]
            break
    else:
        raise RuntimeError("The published workbook does not contain an AHI header.")
    labels = {}
    for row in rows[row_index + 1:]:
        for value in row[:ahi_col]:
            match = re.fullmatch(r"ucddb0*(\d+)", str(value).strip(), re.I)
            if match:
                participant = f"ucddb{int(match[1]):03d}"
                if participant in labels:
                    raise RuntimeError(f"Duplicate AHI row for {participant}")
                labels[participant] = float(row[ahi_col])
                break
    if set(labels) != set(IDS):
        raise RuntimeError(f"Workbook participant IDs differ from the published cohort: {sorted(set(labels) ^ set(IDS))}")
    if any(not np.isfinite(ahi) or ahi < 0 for ahi in labels.values()):
        raise RuntimeError("The workbook contains an invalid AHI value.")
    return labels


def save_csv(name, fields, rows):
    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def cohort():
    labels = published_labels()
    expected = hashes()
    rows = []
    features = {}
    for participant in IDS:
        name = participant + ".rec"
        path = DATA / name
        row = dict(participant=participant, ahi=labels[participant],
                   label=int(labels[participant] >= 15), status="included", reason="",
                   duration_seconds="", channels="")
        try:
            if not path.is_file():
                raise RecordingError("Recording is missing.")
            if digest(path) != expected[name]:
                raise RecordingError("Recording checksum differs from the published checksum.")
            with open_study(path) as (reader, mapping, info):
                row.update(duration_seconds=info["duration_seconds"], channels=json.dumps(info["channels"]))
                features[participant] = breathing_features(reader, mapping)
        except RecordingError as exc:
            row.update(status="excluded", reason=str(exc))
        rows.append(row)
    save_csv("audit.csv", list(rows[0]), rows)
    print("Published class counts", np.bincount([r["label"] for r in rows], minlength=2))
    print("Usable class counts", np.bincount([int(labels[p] >= 15) for p in features], minlength=2))
    print("Excluded", [(r["participant"], r["reason"]) for r in rows if r["status"] == "excluded"])
    return labels, features


def extract(device, batch_size, smoke_only):
    expected = hashes()

    def run(participant, limit=None):
        path = DATA / (participant + ".rec")
        if not path.is_file() or digest(path) != expected[path.name]:
            raise RecordingError("Recording is missing or its checksum failed.")
        with open_study(path) as (reader, mapping, info):
            values, starts = window_embeddings(reader, mapping, device, batch_size, limit)
        print(participant, values.shape, "first vector L2", float(np.linalg.norm(values[0])),
              "first start", starts[0], "device", device, flush=True)
        return values, starts

    run(SAMPLE, limit=1)
    if device == "cuda":
        import torch

        print("GPU", torch.cuda.get_device_name(), flush=True)
    if smoke_only:
        return
    _, participants = cohort()
    CACHE.mkdir(exist_ok=True)
    exclusions = []
    for participant in participants:
        path = CACHE / (participant + ".npz")
        try:
            values, starts = run(participant)
        except RecordingError as exc:
            exclusions.append(dict(participant=participant, reason=str(exc)))
            continue
        temp = path.with_suffix(".part.npz")
        np.savez_compressed(temp, embeddings=values, start_seconds=starts,
                            source_sha256=expected[participant + ".rec"], checkpoint=CHECKPOINT_SHA256)
        temp.replace(path)
    save_csv("sleepfm_exclusions.csv", ["participant", "reason"], exclusions)
    if device == "cuda":
        print("Peak allocated CUDA MiB", round(torch.cuda.max_memory_allocated() / 2**20, 1))


def classifier():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000))


def evaluate(baseline_only, folds):
    labels, breathing = cohort()
    models = {"baseline": breathing}
    if not baseline_only:
        expected = hashes()
        if not (RESULTS / "sleepfm_exclusions.csv").is_file():
            raise RuntimeError("Run the complete SleepFM extraction before comparing models.")
        with (RESULTS / "sleepfm_exclusions.csv").open(newline="", encoding="utf-8") as stream:
            excluded = {row["participant"] for row in csv.DictReader(stream)}
        models["sleepfm"] = {}
        for participant in breathing:
            if participant in excluded:
                continue
            with np.load(CACHE / (participant + ".npz")) as cached:
                if (cached["source_sha256"].item() != expected[participant + ".rec"]
                        or cached["checkpoint"].item() != CHECKPOINT_SHA256):
                    raise RuntimeError(f"Stale SleepFM cache for {participant}; rerun extraction.")
                models["sleepfm"][participant] = cached["embeddings"].mean(axis=0)
    participants = sorted(set.intersection(*(set(features) for features in models.values())))
    if not participants:
        raise RuntimeError("No participants have the required features.")
    y = np.asarray([labels[p] >= 15 for p in participants], dtype=int)
    folds = min(folds, int(np.bincount(y, minlength=2).min()))
    if folds < 2:
        raise RuntimeError("At least two usable participants in each group are required for stratified evaluation.")
    split = list(StratifiedKFold(folds, shuffle=True, random_state=42).split(participants, y))
    predictions, metrics = [], []
    for name, features in models.items():
        x = np.stack([features[p] for p in participants])
        scores = np.empty(len(y))
        fold_ids = np.empty(len(y), dtype=int)
        for fold, (train, test) in enumerate(split, 1):
            scores[test] = classifier().fit(x[train], y[train]).predict_proba(x[test])[:, 1]
            fold_ids[test] = fold
        predicted = (scores >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
        sensitivity, specificity = tp / (tp + fn), tn / (tn + fp)
        metrics.append(dict(model=name, n=len(y), folds=folds, tn=tn, fp=fp, fn=fn, tp=tp,
                            sensitivity=sensitivity, specificity=specificity,
                            balanced_accuracy=(sensitivity + specificity) / 2, auroc=roc_auc_score(y, scores)))
        for i, participant in enumerate(participants):
            predictions.append(dict(participant=participant, model=name, fold=fold_ids[i],
                                    ahi=labels[participant], actual=y[i], predicted=predicted[i], score=scores[i]))
        artifact = RESULTS / (name + ".joblib")
        temp = artifact.with_suffix(".part")
        joblib.dump(dict(model=name, classifier=classifier().fit(x, y), participants=participants), temp)
        temp.replace(artifact)
    save_csv("results.csv", list(predictions[0]), predictions)
    save_csv("metrics.csv", list(metrics[0]), metrics)
    temp = RESULTS / "active_model.part"
    temp.write_text("baseline" if baseline_only else "sleepfm", encoding="ascii")
    temp.replace(RESULTS / "active_model.txt")
    print((RESULTS / "metrics.csv").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("download").add_argument("--sample-only", action="store_true")
    sub.add_parser("audit")
    sub.add_parser("checkpoint")

    enc = sub.add_parser("extract")
    enc.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    enc.add_argument("--batch-size", type=int, default=4)
    enc.add_argument("--smoke-only", action="store_true")
    ev = sub.add_parser("evaluate")
    ev.add_argument("--baseline-only", action="store_true")
    ev.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()
    if args.command == "download":
        download(args.sample_only)
    elif args.command == "audit":
        cohort()
    elif args.command == "checkpoint":
        for path, url, expected in checkpoint_files():
            if path.is_file() and digest(path) == expected:
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_name(path.name + ".part")
            subprocess.run(["curl.exe", "-fLSs", "--retry", "4", "--connect-timeout", "15",
                            "--max-time", "240", url, "-o", str(temp)], check=True)
            if digest(temp) != expected:
                raise RuntimeError(f"Official SleepFM file failed checksum verification: {path.name}")
            temp.replace(path)
        print("Verified SleepFM base checkpoint", CHECKPOINT_SHA256)
    elif args.command == "extract":
        if args.batch_size < 1:
            parser.error("--batch-size must be positive")
        extract(args.device, args.batch_size, args.smoke_only)
    else:
        evaluate(args.baseline_only, args.folds)


if __name__ == "__main__":
    main()

