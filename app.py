"""Local HTTP interface for the fitted research model."""
from contextlib import contextmanager
from functools import lru_cache
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import joblib

from pipeline import DATA, MODELS, RESULTS, ROOT, SAMPLE
from signals import RecordingError, breathing_features, open_study
from sleep_encoder import window_embeddings

app = FastAPI(title="Sleep Apnea Research Pilot")
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
lock = Lock()
MAX_BYTES = 512 * 1024 * 1024


@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html")


def active_model():
    override = os.environ.get("APNEA_MODEL")
    if override in MODELS:
        return override
    path = RESULTS / "active_model.txt"
    selected = path.read_text(encoding="ascii").strip() if path.is_file() else "baseline"
    return selected if selected in MODELS else "baseline"


@lru_cache(maxsize=2)
def model_artifact(name):
    return joblib.load(RESULTS / (name + ".joblib"))


@app.get("/api/config")
def config():
    name = active_model()
    sample_exists = (DATA / (SAMPLE + ".rec")).is_file()
    ready = (RESULTS / (name + ".joblib")).is_file()
    return {
        "model": MODELS[name],
        "ready": ready,
        "sample": SAMPLE if sample_exists else None,
        "sample_in_training": ready and SAMPLE in model_artifact(name)["participants"],
    }


@contextmanager
def recording_path(upload, sample):
    if bool(upload) == bool(sample):
        raise HTTPException(400, "Choose one recording or the UCD demonstration sample.")
    if sample:
        if sample != SAMPLE:
            raise HTTPException(404, "That sample is unavailable.")
        path = DATA / (SAMPLE + ".rec")
        if not path.is_file():
            raise HTTPException(404, "The UCD demonstration sample has not been downloaded.")
        yield path
        return
    suffix = Path(upload.filename or "").suffix.lower()
    if suffix not in {".rec", ".edf"}:
        raise RecordingError("Choose a full sleep study with an .edf or .rec extension.")
    with TemporaryDirectory(prefix="apnea-upload-") as directory:
        path = Path(directory) / ("upload" + suffix)
        with path.open("wb") as stream:
            total = 0
            while block := upload.file.read(1024 * 1024):
                total += len(block)
                if total > MAX_BYTES:
                    raise HTTPException(413, "The recording exceeds the 512 MB upload limit.")
                stream.write(block)
        yield path


def process(upload, sample, analyze):
    if not lock.acquire(blocking=False):
        raise HTTPException(409, "A recording is already being processed. Try again when it finishes.")
    try:
        with recording_path(upload, sample) as path, open_study(path) as (reader, mapping, info):
            if not analyze:
                return info
            name = active_model()
            if not (RESULTS / (name + ".joblib")).is_file():
                raise HTTPException(503, "No trained model is installed. Run the evaluation command first.")
            artifact = model_artifact(name)
            if name == "sleepfm":
                import torch
                device = os.environ.get("APNEA_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
                values, starts = window_embeddings(reader, mapping, device=device)
                features = values.mean(axis=0)
                info["windows_used"] = len(starts)
            else:
                features = breathing_features(reader, mapping)
            score = float(artifact["classifier"].predict_proba(features[None, :])[0, 1])
            info.update(model=MODELS[name], score=score,
                        group="Moderate-to-severe sleep apnea" if score >= 0.5 else "Mild or no sleep apnea",
                        sample_in_training=sample in artifact["participants"])
            return info
    except RecordingError as exc:
        raise HTTPException(422, str(exc)) from exc
    except (RuntimeError, ImportError) as exc:
        raise HTTPException(503, "The selected model could not run. Check the local model files, dependencies, and available GPU memory.") from exc
    finally:
        lock.release()


@app.post("/api/inspect")
def inspect_recording(file: UploadFile | None = File(None), sample: str | None = Form(None)):
    return process(file, sample, False)


@app.post("/api/analyze")
def analyze_recording(file: UploadFile | None = File(None), sample: str | None = Form(None)):
    return process(file, sample, True)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8765)

