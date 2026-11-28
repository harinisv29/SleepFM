"""Raw airflow and pulse oximetry features for the follow-up evaluation."""
import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.signal import butter, sosfiltfilt

from signals import RecordingError

FEATURE_NAMES = (
    "flow_relative_rms_iqr", "flow_low_rms_fraction",
    "spo2_below_90_fraction", "spo2_q05", "spo2_drop3_runs_per_hour",
)
DESAT_FEATURES = ("drop4_per_valid_hour", "drop3_median_depth", "drop3_median_duration")
PAIRED_FEATURES = ("paired_per_joint_hour", "paired_fraction_of_eligible_flow_reductions")
BLOCK_SECONDS = 30


def true_runs(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def oxygen_events(saturation, valid_spo2):
    eligible = 0
    events = {3: [], 4: []}
    for start, end in true_runs(valid_spo2):
        if end - start < 30:
            continue
        run = saturation[start:end]
        trailing_max = maximum_filter1d(run, size=30, origin=14, mode="nearest")
        deficit = trailing_max[29:] - run[29:]
        eligible += len(deficit)
        for threshold, found in events.items():
            for a, b in true_runs(deficit >= threshold):
                if b - a >= 10:
                    found.append((start + 29 + a, start + 29 + b, float(deficit[a:b].max())))
    return eligible, events


def paired_events(relative_rms, jointly_valid, drops):
    reductions = [(10 * a, 10 * b) for a, b in true_runs(relative_rms < 0.5) if b - a <= 6]
    # Require the complete search interval so reductions next to gaps or
    # the recording end are not counted as opportunities with no response.
    bad = np.r_[0, np.cumsum(~jointly_valid)]
    eligible = [(a, b) for a, b in reductions if b + 46 <= len(jointly_valid) and bad[b + 46] == bad[a]]
    paired = 0
    index = 0
    for start, end in eligible:
        while index < len(drops) and drops[index][0] < end:
            index += 1
        if index < len(drops):
            onset, offset, _ = drops[index]
            if onset <= end + 45 and bad[offset] == bad[start]:
                paired += 1
                index += 1
    return paired, len(eligible)


def extract_respiratory(reader, mapping, *, extended=False):
    flow_index, spo2_index = mapping["airflow"], mapping["spo2"]
    if reader.getPhysicalDimension(spo2_index).strip() != "%":
        raise RecordingError("SpO2 is missing percentage units.")
    return respiratory_signals(
        reader.readSignal(flow_index), reader.readSignal(flow_index, digital=True),
        reader.readSignal(spo2_index), reader.getSampleFrequency(flow_index),
        reader.getSampleFrequency(spo2_index), reader.getDigitalMinimum(flow_index),
        reader.getDigitalMaximum(flow_index), reader.file_duration, extended=extended,
    )


def respiratory_signals(flow, digital, spo2, flow_hz, spo2_hz, lower, upper, duration, *, extended=False):
    """Shared features for calibrated, time-aligned raw respiratory signals."""
    flow_hz, spo2_hz = float(flow_hz), float(spo2_hz)
    if flow_hz < 2 or not flow_hz.is_integer() or not spo2_hz.is_integer() or spo2_hz < 1:
        raise RecordingError("Unsupported airflow or SpO2 sampling rate.")
    flow_hz, spo2_hz = int(flow_hz), int(spo2_hz)
    if not len(flow) or len(flow) != len(digital) or not len(spo2) or duration <= 0:
        raise RecordingError("Missing or inconsistent respiratory samples.")
    seconds = min(len(flow) // flow_hz, len(spo2) // spo2_hz)

    width = flow_hz * BLOCK_SECONDS
    blocks = flow[:seconds // BLOCK_SECONDS * width].reshape(-1, width)
    digital_blocks = digital[:blocks.size].reshape(blocks.shape)
    flat = np.ptp(digital_blocks, axis=1) == 0
    # UCD Flow samples can exceed the declared digital range. Count that
    # separately from repeated readings exactly at a declared or observed extreme.
    rail_values = [lower, upper, digital.min(), digital.max()]
    clipped = np.mean(np.isin(digital_blocks, rail_values), axis=1) >= 0.20
    valid_blocks = np.isfinite(blocks).all(axis=1) & ~flat & ~clipped

    samples = spo2[:seconds * spo2_hz].reshape(-1, spo2_hz)
    plausible = np.isfinite(samples) & (samples >= 50) & (samples <= 101)
    valid_spo2 = plausible.mean(axis=1) >= 0.75
    saturation = np.full(seconds, np.nan)
    saturation[valid_spo2] = np.nanmedian(
        np.where(plausible[valid_spo2], np.minimum(samples[valid_spo2], 100), np.nan), axis=1
    )
    valid_flow = np.zeros(seconds, dtype=bool)
    valid_flow[:len(blocks) * BLOCK_SECONDS] = np.repeat(valid_blocks, BLOCK_SECONDS)
    jointly_valid = int((valid_flow & valid_spo2).sum())
    audit = dict(
        recording_seconds=duration, flow_hz=flow_hz, spo2_hz=spo2_hz,
        flow_valid_seconds=int(valid_flow.sum()), spo2_valid_seconds=int(valid_spo2.sum()),
        flow_flat_blocks=int(flat.sum()), flow_clipped_blocks=int(clipped.sum()),
        flow_outside_declared_range_fraction=float(np.mean((digital < lower) | (digital > upper))),
        joint_valid_seconds=jointly_valid, joint_valid_fraction=jointly_valid / duration,
        spo2_drop_valid_seconds=0, status="included", reason="",
    )
    if jointly_valid < max(3600, duration * 0.5):
        audit.update(status="excluded", reason="Less than 1 hour or 50% jointly valid airflow and SpO2.")
        return None, audit

    filt = butter(3, (0.08, 0.65), fs=flow_hz, btype="bandpass", output="sos")
    filtered = sosfiltfilt(filt, blocks[valid_blocks], axis=1)
    segment_rms = np.sqrt(np.mean(filtered.reshape(-1, 10 * flow_hz) ** 2, axis=1))
    reference = np.quantile(segment_rms, 0.75)
    flow_iqr = flow_low = np.nan
    if reference > np.finfo(float).eps:
        q25, q75 = np.quantile(segment_rms, (0.25, 0.75))
        flow_iqr, flow_low = (q75 - q25) / reference, np.mean(segment_rms < reference * 0.5)

    eligible, events = oxygen_events(saturation, valid_spo2)
    audit["spo2_drop_valid_seconds"] = eligible
    values = saturation[valid_spo2]
    features = [
        flow_iqr, flow_low, np.mean(values < 90), np.quantile(values, 0.05),
        len(events[3]) * 3600 / eligible if eligible else np.nan,
    ]
    if extended:
        relative_rms = np.full(len(blocks) * 3, np.nan)
        paired = opportunities = 0
        if np.isfinite(flow_iqr):
            relative_rms[np.repeat(valid_blocks, 3)] = segment_rms / reference
            paired, opportunities = paired_events(relative_rms, valid_flow & valid_spo2, events[3])
        features.extend([
            len(events[4]) * 3600 / audit["spo2_valid_seconds"] if eligible else np.nan,
            np.median([depth for _, _, depth in events[3]]) if events[3] else np.nan,
            np.median([end - start for start, end, _ in events[3]]) if events[3] else np.nan,
            paired * 3600 / jointly_valid if np.isfinite(flow_iqr) and eligible else np.nan,
            paired / opportunities if opportunities and eligible else np.nan,
        ])
        audit.update(drop3_count=len(events[3]), drop4_count=len(events[4]),
                     eligible_flow_reductions=opportunities, paired_count=paired)
    return np.asarray(features), audit
