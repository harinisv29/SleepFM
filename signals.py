"""Shared recording and feature code for training and local inference."""
from contextlib import contextmanager

import numpy as np
import pyedflib
from scipy.signal import butter, sosfiltfilt

ALIASES = {
    "eeg1": ("C3A2", "EEGC3A2"),
    "eeg2": ("C4A1", "EEGC4A1"),
    "eog1": ("LEFTEYE", "LEOG", "EOGL", "LEFTEOG", "EOGLEFT", "EOGLOC", "LOC"),
    "eog2": ("RIGHTEYE", "REOG", "EOGR", "RIGHTEOG", "EOGRIGHT", "EOGROC", "ROC"),
    "ecg": ("ECG", "EKG", "ECGV2", "ECG1", "V2"),
    "emg": ("EMG", "CHINEMG", "EMGCHIN", "SUBMENTALEMG"),
    "airflow": ("FLOW", "AIRFLOW", "ORONASALFLOW", "NASALAIRFLOW", "NASALFLOW"),
    "thorax": ("THORAX", "THORACIC", "CHEST", "RIBCAGE", "THORRES"),
    "abdomen": ("ABDO", "ABDOMEN", "ABDOMINAL", "ABD", "ABDRES", "ABDORES"),
    "spo2": ("SPO2", "SAO2", "OXIMETRY"),
}
MODALITIES = {
    "BAS": ("eeg1", "eeg2", "eog1", "eog2"),
    "RESP": ("airflow", "thorax", "abdomen", "spo2"),
    "EKG": ("ecg",),
    "EMG": ("emg",),
}


class RecordingError(ValueError):
    pass


def normalized(label):
    return "".join(c for c in label.upper() if c.isalnum())


def has_lifecard_header(path):
    """Recognize the legacy three-lead UCD format when EDFlib rejects its timestamp."""
    with path.open("rb") as stream:
        header = stream.read(1024)
    if len(header) != 1024 or header[:8] != b"0       ":
        return False
    if header[184:192].strip() != b"1024" or header[252:256].strip() != b"3":
        return False
    labels = [header[256 + i * 16:272 + i * 16].strip().lower() for i in range(3)]
    transducers = [header[304 + i * 80:384 + i * 80].strip() for i in range(3)]
    return labels == [b"chan 1", b"chan 2", b"chan 3"] and transducers == [b"Ag-AgCl"] * 3


@contextmanager
def open_study(path):
    if path.suffix.lower() not in {".edf", ".rec"}:
        raise RecordingError("Choose a full sleep study with an .edf or .rec extension.")
    try:
        reader = pyedflib.EdfReader(str(path))
    except (OSError, ValueError) as exc:
        if path.is_file() and has_lifecard_header(path):
            raise RecordingError(
                "This Lifecard recording contains ECG only. A full sleep study is required. "
                "Missing channels: EEG, chin EMG, airflow, thorax, abdomen, and SpO2."
            ) from exc
        raise RecordingError("This file could not be read as a complete EDF-format recording.") from exc
    try:
        if reader.filetype not in {pyedflib.FILETYPE_EDF, pyedflib.FILETYPE_EDFPLUS}:
            raise RecordingError("This recording must use EDF or EDF+ format.")
        labels = reader.getSignalLabels()
        rates = reader.getSampleFrequencies().tolist()
        if reader.file_duration < 300 or reader.file_duration > 24 * 3600:
            raise RecordingError("The recording must contain between 5 minutes and 24 hours of data.")
        mapping = {}
        for name, aliases in ALIASES.items():
            matches = [i for i, label in enumerate(labels) if normalized(label) in aliases]
            if len(matches) > 1:
                raise RecordingError(f"Multiple channels match {name}. Use a study with one channel per lead.")
            if matches:
                mapping[name] = matches[0]
        missing = [name for name in ("airflow", "thorax", "abdomen") if name not in mapping]
        if not any(name in mapping for name in ("eeg1", "eeg2")):
            missing.append("EEG (C3-A2 or C4-A1)")
        missing.extend(name.upper() for name in ("ecg", "emg", "spo2") if name not in mapping)
        if missing:
            raise RecordingError("A full sleep study is required. Missing channels: " + ", ".join(missing) + ".")
        if any(not 0 < rates[i] <= 4096 for i in mapping.values()):
            raise RecordingError("A required channel has an unsupported sampling rate.")
        info = {
            "duration_seconds": reader.file_duration,
            "channels": [dict(label=label, hz=rate) for label, rate in zip(labels, rates)],
            "mapping": {name: labels[i] for name, i in mapping.items()},
        }
        yield reader, mapping, info
    finally:
        reader.close()


def read_signal(reader, index):
    try:
        x = reader.readSignal(index)
    except (OSError, ValueError) as exc:
        raise RecordingError(f"Could not read the {reader.getLabel(index)} signal.") from exc
    if not len(x) or not np.isfinite(x).all():
        raise RecordingError(f"The {reader.getLabel(index)} signal is empty or invalid.")
    return x, reader.getSampleFrequency(index)


def breathing_features(reader, mapping):
    features = []
    for name in ("airflow", "thorax", "abdomen"):
        x, hz = read_signal(reader, mapping[name])
        if hz < 2:
            raise RecordingError(f"The {name} channel needs a sampling rate of at least 2 Hz.")
        x = sosfiltfilt(butter(3, (0.08, 0.65), fs=hz, btype="bandpass", output="sos"), x)
        size = round(hz * 10)
        rms = np.sqrt(np.mean(x[:len(x) // size * size].reshape(-1, size) ** 2, axis=1))
        reference = float(np.quantile(rms, 0.75))
        if reference <= np.finfo(float).eps:
            raise RecordingError(f"The {name} signal is flat.")
        relative = rms / reference
        features.extend([np.quantile(relative, 0.1), np.mean(relative < 0.25), np.mean(relative < 0.5)])
    return np.asarray(features)


