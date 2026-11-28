"""Adapt the official base encoder to the mapped UCD montage."""
from functools import lru_cache
import hashlib
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
from scipy.signal import butter, sosfiltfilt

from signals import MODALITIES, RecordingError, read_signal

ROOT = Path(__file__).resolve().parent
UPSTREAM_REV = "2bcbae04c3592f61352addb7ac3d4193f0a3ca25"
UPSTREAM = ROOT / "upstream" / f"sleepfm-clinical-{UPSTREAM_REV}" / "sleepfm"
BASE = UPSTREAM / "checkpoints" / "model_base"
CHECKPOINT_SHA256 = "ffc9fc10233ebc4d0aae71abce87070db51b8bac6e4b16a5c1b4401a5f73f799"
RATE = 128
SECONDS = 300
SAMPLES = RATE * SECONDS


def checkpoint_files():
    source = f"https://raw.githubusercontent.com/zou-group/sleepfm-clinical/{UPSTREAM_REV}/sleepfm/"
    files = {
        "checkpoints/model_base/best.pt": CHECKPOINT_SHA256,
        "checkpoints/model_base/config.json": "8ca2c62066ccdb19de18b44794c6050c1fa69c6dc2c62ea2767095c2fc3c2922",
        "models/models.py": "b4f66873f863c0205bba14d02ba27d54de623b038c674144f6ff04b742f81e9c",
    }
    return [(UPSTREAM / relative, source + relative, sha256) for relative, sha256 in files.items()]


def digest(path):
    with path.open("rb") as stream:
        result = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            result.update(block)
    return result.hexdigest()


@lru_cache(maxsize=2)
def load_encoder(device):
    import torch

    weights = BASE / "best.pt"
    for path, _, expected in checkpoint_files():
        if not path.is_file() or digest(path) != expected:
            raise RuntimeError(f"Official SleepFM file is missing or failed checksum verification: {path.name}")
    config = json.loads((BASE / "config.json").read_text())
    spec = importlib.util.spec_from_file_location("official_sleepfm_models", UPSTREAM / "models" / "models.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.SetTransformer(
        **{key: config[key] for key in ("in_channels", "patch_size", "embed_dim", "num_heads", "num_layers", "pooling_head")},
        dropout=0.0,
    )
    state = torch.load(weights, map_location="cpu", weights_only=True)["state_dict"]
    model.load_state_dict({key.removeprefix("module."): value for key, value in state.items()})
    if device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    return model.eval().requires_grad_(False).to(device)


def write_hdf5(reader, mapping, path):
    with h5py.File(path, "w") as output:
        for name, index in mapping.items():
            x, hz = read_signal(reader, index)
            if hz > RATE:
                x = sosfiltfilt(butter(4, RATE / 2, fs=hz, output="sos"), x)
            new_count = int(len(x) * RATE / hz)
            x = np.interp(np.arange(new_count) * (hz / RATE), np.arange(len(x)), x)
            scale = x.std()
            x = (x - x.mean()) / (scale if scale else 1)
            output.create_dataset(name, data=x.astype(np.float16), chunks=(min(len(x), SAMPLES),))


def window_embeddings(reader, mapping, device="cuda", batch_size=4, limit=None):
    import torch

    model = load_encoder(device)
    with TemporaryDirectory(prefix="sleepfm-") as directory:
        path = Path(directory) / "study.hdf5"
        write_hdf5(reader, mapping, path)
        with h5py.File(path, "r") as signals, torch.inference_mode():
            count = min(len(signal) for signal in signals.values()) // SAMPLES
            if limit is not None:
                count = min(count, limit)
            outputs, starts = [], []
            for start in range(0, count, batch_size):
                stop = min(start + batch_size, count)
                modalities, valid = [], np.ones(stop - start, dtype=bool)
                for names in MODALITIES.values():
                    channels = [
                        signals[name][start * SAMPLES:stop * SAMPLES].astype(np.float32).reshape(-1, SAMPLES)
                        for name in names if name in signals
                    ]
                    data = np.stack(channels, axis=1)
                    mask = ~np.isfinite(data).all(axis=-1) | (np.ptp(data, axis=-1) == 0)
                    valid &= ~mask.all(axis=1)
                    modalities.append((data, mask))
                if not valid.any():
                    continue
                groups = []
                for data, mask in modalities:
                    data = np.where(mask[:, :, None], 0, data)
                    pooled, _ = model(
                        torch.from_numpy(data[valid]).to(device),
                        torch.from_numpy(mask[valid]).to(device),
                    )
                    groups.append(pooled.cpu().numpy())
                embeddings = np.concatenate(groups, axis=1)
                finite = np.isfinite(embeddings).all(axis=1)
                outputs.extend(embeddings[finite])
                starts.extend((np.flatnonzero(valid)[finite] + start) * SECONDS)
    if not outputs:
        raise RecordingError("No complete five-minute window had usable signals for all SleepFM modalities.")
    return np.stack(outputs), np.asarray(starts)

