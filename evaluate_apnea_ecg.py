"""Evaluate the frozen UCD pipeline on the eight Apnea-ECG respiratory studies."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import subprocess

import joblib
import numpy as np

from evaluate_pooling import summarize
from evaluate_respiratory import FROZEN, PAIRED_COLUMNS
from pipeline import DATA, ROOT, save_csv
from respiratory import FEATURE_NAMES, PAIRED_FEATURES, respiratory_signals
from sleep_encoder import digest

DIRECTORY = DATA / "apnea-ecg"
URL = "https://physionet-open.s3.amazonaws.com/apnea-ecg/1.0.0/"
RECORDS = ("a01", "a02", "a03", "a04", "b01", "c01", "c02", "c03")
AHI_TABLE = "additional-information.txt"


def checksums():
    return dict((name.lstrip("*"), sha) for sha, name in
                (line.split() for line in (DIRECTORY / "SHA256SUMS.txt").read_text().splitlines() if line.strip()))


def download():
    DIRECTORY.mkdir(parents=True, exist_ok=True)

    def fetch(name, sha=None):
        path = DIRECTORY / name
        temp = path.with_suffix(path.suffix + ".part")
        if path.exists() and (sha is None or digest(path) == sha):
            return
        for _ in range(12):
            if temp.exists() and sha and digest(temp) == sha:
                temp.replace(path)
                return
            attempt = subprocess.run(["curl.exe", "-fLSs", "--connect-timeout", "15", "--max-time", "60",
                                      "-C", "-", URL + name, "-o", str(temp)], check=False)
            if temp.exists() and (digest(temp) == sha if sha else attempt.returncode == 0):
                temp.replace(path)
                return
        raise RuntimeError(f"Download or checksum verification failed for {name}.")

    fetch("SHA256SUMS.txt")
    expected = checksums()
    files = [AHI_TABLE] + [p + "r." + suffix for p in RECORDS for suffix in ("hea", "dat")]
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda name: fetch(name, expected[name]), files))


def verified(name, expected):
    path = DIRECTORY / name
    if digest(path) != expected[name]:
        raise RuntimeError(f"Apnea-ECG checksum mismatch for {name}.")
    return path


def load_signals(participant, expected):
    """Decode only the verified Apnea-ECG format-16 respiratory records."""
    stem = participant + "r"
    dat = stem + ".dat"
    lines = verified(stem + ".hea", expected).read_text().splitlines()
    name, n_channels, rate, n_frames = lines[0].split()
    channels, hz, frames = int(n_channels), int(rate), int(n_frames)
    headers = [line.split(maxsplit=8) for line in lines[1:]]
    if (name != stem or channels != len(headers)
            or any(h[:2] != [dat, "16"] for h in headers)):
        raise RuntimeError(f"Unsupported Apnea-ECG header for {participant}.")
    raw = np.fromfile(verified(dat, expected), dtype="<i2").reshape(-1, channels)
    if len(raw) != frames:
        raise RuntimeError(f"Unexpected number of samples for {participant}.")

    def channel(label):
        index = [h[8] for h in headers].index(label)
        header = headers[index]
        gain, zero = float(header[2]), int(header[4])
        digital = raw[:, index]
        physical = (digital.astype(float) - zero) / gain
        physical[digital == -32768] = np.nan
        return physical, digital

    flow, digital = channel("Resp N")
    spo2, _ = channel("SpO2")
    return flow, digital, spo2, hz, hz, -32768, 32767, frames / hz


def evaluate_external():
    frozen = joblib.load(FROZEN)
    if (frozen["feature_names"] != FEATURE_NAMES + PAIRED_FEATURES
            or frozen["extractor_sha256"] != digest(ROOT / "respiratory.py")
            or frozen["threshold"] != 0.5):
        raise RuntimeError("Frozen feature extractor or threshold mismatch.")
    expected = checksums()
    table = verified(AHI_TABLE, expected).read_text().splitlines()
    ahi = {parts[0]: float(parts[7]) for line in table if (parts := line.split()) and parts[0] in RECORDS}
    if set(ahi) != set(RECORDS):
        raise RuntimeError("Missing published AHI for an external study.")
    rows, audit_rows = [], []
    for p in RECORDS:
        values, audit = respiratory_signals(*load_signals(p, expected), extended=True)
        audit_rows.append(dict(participant=p, **audit))
        if values is None:
            continue
        score = float(frozen["classifier"].predict_proba(values[list(PAIRED_COLUMNS)][None, :])[0, 1])
        rows.append(dict(cohort="apnea_ecg", participant=p, model="frozen_airflow_spo2_paired",
                         ahi=ahi[p], actual=int(ahi[p] >= 15), predicted=int(score >= frozen["threshold"]),
                         score=score))
    save_csv("apnea_ecg_quality.csv", list(audit_rows[0]), audit_rows)
    if not rows:
        raise RuntimeError("No external recording passed the frozen quality screen.")
    metrics = summarize([dict(row, fold=0) for row in rows])[0]
    del metrics["folds"]
    metrics.update(correct=metrics["tn"] + metrics["tp"], offered=len(RECORDS), frozen_sha256=digest(FROZEN))
    save_csv("apnea_ecg_predictions.csv", list(rows[0]), rows)
    save_csv("apnea_ecg_metrics.csv", list(metrics), [metrics])
    print(metrics)
    print("External exclusions", [(a["participant"], a["reason"]) for a in audit_rows if a["status"] == "excluded"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["download", "evaluate"])
    if parser.parse_args().command == "download":
        download()
    else:
        evaluate_external()
