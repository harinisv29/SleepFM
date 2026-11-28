# SleepFM apnea pilot

A local Windows research app and participant-level comparison for two severity groups. The reference class is **mild or no sleep apnea** for AHI < 15 and **moderate-to-severe sleep apnea** for AHI ≥ 15. Prediction uses a single EDF-format overnight recording. The score is the fitted logistic regression output for the moderate-to-severe group. The pilot results do not support clinical use.

## Run the app

For a fresh clone, follow the Windows setup below to install the dependencies, download the sample and checkpoint, and prepare the local app. From a configured project directory, run:

```powershell
.\launch.cmd
```


Open http://127.0.0.1:8765. Upload a compatible full PSG or select the UCD demonstration sample. Select **Analyze recording** to get the study-level prediction, duration, and detected channels. The demo, `ucddb002.rec`, was included in the final training set. Its web score demonstrates the app workflow.

The public repository contains the implementation, documentation, and synthetic UI screenshots. The setup and evaluation commands generate local data, cached embeddings, checkpoints, fitted models, and participant-level evaluation files.

The server binds to loopback. It handles recordings locally and removes temporary upload and HDF5 files when processing ends. The compatible upload format is the UCD montage or the channel aliases in `signals.py`. Required signals include at least one matching EEG lead, chin EMG, ECG, airflow, thorax, abdomen, and SpO₂. EOG is used when available. The recording duration must be between 5 minutes and 24 hours. The upload limit is 512 MiB.

## Reproduce on Windows

Use 64-bit Python 3.10, Windows curl, and an NVIDIA driver compatible with the CUDA PyTorch wheel. The measured run used Python 3.10.19 and PyTorch 2.5.1+cu121 on Windows with an RTX 3060 (12,288 MiB). The local virtual environment reused a CUDA PyTorch installation already present on this machine. For a fresh environment, install as follows.

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
.\.venv\Scripts\python.exe pipeline.py download
.\.venv\Scripts\python.exe pipeline.py audit
.\.venv\Scripts\python.exe pipeline.py checkpoint
.\.venv\Scripts\python.exe pipeline.py extract --smoke-only
.\.venv\Scripts\python.exe pipeline.py extract
.\.venv\Scripts\python.exe pipeline.py evaluate
.\launch.cmd
```

The downloader verifies each file against the PhysioNet SHA-256 manifest. `download --sample-only` fetches the sample, the ECG-only validation file, and the reference workbook. The full download adds all 25 PSGs. `extract` repeats the sample smoke check before processing the cohort. The default batch size is four 5-minute windows. Set `--batch-size 1` for a lower-memory run or `--device cpu` to use a CPU PyTorch installation. Inference selects CUDA when available. Set `$env:APNEA_DEVICE = 'cpu'` before launching to force CPU inference.

If SleepFM is unavailable, run `pipeline.py evaluate --baseline-only` to train and activate **Breathing-signal logistic regression**. To serve the baseline from a completed comparison without rerunning evaluation, set `$env:APNEA_MODEL = 'baseline'` before launching. Restart the app after replacing model artifacts.

## Data and preprocessing

The PhysioNet cohort consists of 25 adults referred for suspected sleep-disordered breathing. The pipeline reads `PSG AHI` from `SubjectDetails.xls`, joins by `Study Number`, and uses it as the reference label. Neither model receives AHI, annotations, or demographic fields as inputs. All 25 full PSGs passed audit and feature extraction. The reference and evaluation cohorts each contain 11 studies with AHI < 15 and 14 with AHI ≥ 15. There were zero participant exclusions. The Lifecard Holter recording is used only for the full-study rejection check. [PhysioNet UCD database, DOI 10.13026/C26C7D](https://physionet.org/content/ucddb/1.0.0/)

The encoder is the official frozen SleepFM `model_base/best.pt`. The downloader pins revision `2bcbae04c3592f61352addb7ac3d4193f0a3ca25` and verifies the weights, configuration, and model source by SHA-256. Base weights SHA-256 is `ffc9fc10233ebc4d0aae71abce87070db51b8bac6e4b16a5c1b4401a5f73f799`. The adapter calls the official `SetTransformer` and applies its pooled-output inference pattern separately to each modality. [SleepFM source and model release](https://github.com/zou-group/sleepfm-clinical/tree/2bcbae04c3592f61352addb7ac3d4193f0a3ca25)

| SleepFM modality | UCD EDF labels | Native Hz |
|---|---|---|
| BAS | C3A2, C4A1, Lefteye, RightEye | 128, 128, 64, 64 |
| RESP | Flow, ribcage, abdo, SpO₂ | 8 each |
| EKG | ECG | 128 |
| EMG | EMG | 64 |

The adapter decodes physical units using the EDF calibration, low-pass filters channels sampled above 128 Hz, linearly resamples each channel at 128 Hz, and applies per-recording per-channel mean and standard deviation scaling. It stores mapped channels as float16 in temporary HDF5, then loads windows as float32 for the encoder. Sound, respiratory sum, position, pulse, and leg channels are unused. This UCD adapter follows the official window size and scaling with native-rate EDF reads. It uses no cohort statistics in preprocessing.

Each non-overlapping 300-second window spans 38,400 samples per channel, split into 60 patches of 640 samples. The incomplete tail is discarded. Constant or nonfinite window channels are masked. A window contributes only if every modality has a usable channel and the encoder output is finite. The four 128-value pooled modality vectors are concatenated in the table order. The `cache/*.npz` files hold the valid vectors, start seconds, source digest, and checkpoint digest. The study vector is their mean. The full cohort produced 2,067 cached windows, 71 to 92 per participant.

The breathing model uses native-rate Flow, ribcage, and abdo. It band-passes each signal at 0.08–0.65 Hz, computes RMS in complete 10-second segments, and divides by that signal’s within-recording 75th percentile RMS. Each channel contributes the 10th percentile of relative RMS and the fractions of segments with relative RMS below 0.25 and 0.5. These nine features summarize breathing amplitude changes across the recording without event labels.

## Measured comparison

Both models use L2-regularized logistic regression with fixed `C=1`. The same shuffled five-fold stratified split (seed 42) is used for both, with one row per participant and no windows crossing folds. The fold count is capped by the smaller class size. The feature scaler and classifier are fit on the training participants in each fold. The predicted label uses a fixed 0.5 threshold. Metrics below come from concatenated out-of-fold scores.

| Model | TN | FP | FN | TP | Sensitivity | Specificity | Balanced accuracy | AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Breathing-signal logistic regression | 6 | 5 | 8 | 6 | 0.429 | 0.545 | 0.487 | 0.403 |
| Frozen SleepFM + logistic regression | 6 | 5 | 8 | 6 | 0.429 | 0.545 | 0.487 | 0.429 |

The two models had identical thresholded performance and both fell below 0.5 on balanced accuracy and AUROC. These 25 referred participants provide a small feasibility pilot. The measured results do not establish a predictive advantage for SleepFM or generalization to other adult populations or montages. Both classifiers were refit on all 25 participants after evaluation. The app defaults to the frozen SleepFM classifier for this research workflow.

- `results/audit.csv` contains participant IDs, published AHI, eligibility, duration, and detected channel rates.
- `results/sleepfm_exclusions.csv` records any encoder exclusions.
- `results/results.csv` contains one held-out score per participant per model, with matched fold IDs.
- `results/metrics.csv` contains the pooled confusion counts and metrics.
- `results/*.joblib` contains the fitted scaler and classifier for each model. Load artifacts only from this project or your own rerun.

## Follow-up evaluation of pooling and respiratory features

Run from the project directory with the original PSGs, embedding cache, and `results/results.csv` in place. The follow-up reads the saved participant-to-fold assignments from that CSV and verifies agreement across the two original models. It needs no GPU or new encoder pass when the cache is present.

```powershell
.\.venv\Scripts\python.exe evaluate_pooling.py --reproduce-only
.\.venv\Scripts\python.exe evaluate_pooling.py
```

The reproduction matched all 50 original out-of-fold scores exactly, with zero classification disagreements and identical confusion counts. The five original test folds and 0.5 classification threshold were used throughout. The model settings stayed fixed at L2 logistic regression with `C=1`. Median imputation and standard scaling were fitted on each training fold. The majority baseline uses the training fold's most frequent label as its hard score, with ties assigned to class 0. All five full-cohort training folds favored class 1.

Mean plus SD concatenates the per-dimension mean and population standard deviation of each participant's cached valid windows, yielding 1,024 features. The existing mean variant uses 512. The encoder stayed frozen. The respiratory baseline uses five features derived from the EDF signals alone. AHI supplies the reference class. Scored respiratory events and sleep stages are excluded from feature generation.

- **Airflow (two features).** Screen complete 30-second blocks for finite, nonconstant samples and repeated extremes. A block fails the repeated-extreme check if at least 20% of digital samples equal a declared endpoint or an observed recording minimum or maximum. UCD airflow samples can fall outside the header's declared digital range, so the audit records that fraction separately. Its median was 30.3%. Within valid blocks, filter at 0.08–0.65 Hz and compute 10-second RMS. Use the RMS interquartile range divided by the 75th percentile RMS and the fraction of segments below half that reference.
- **SpO₂ (three features).** Keep a second if at least 75% of samples are finite and within 50–101%. Clip accepted readings above 100% and take the within-second median. Use the fraction of valid seconds below 90%, the fifth percentile, and the count per eligible recording hour of runs lasting at least 10 seconds at least 3 percentage points below the trailing 30-second maximum. Drop detection resets at gaps and uses only seconds with a complete 30-second history. This is a recording-time feature computed from raw oximetry.
- **Coverage.** Require at least one hour and at least 50% of recording time jointly valid. Compute airflow and SpO₂ features on their respective valid segments. Across the 25 studies, jointly valid time ranged from 20,020 to 27,750 seconds, with a median of 24,568 seconds. Median jointly valid coverage was 99.6% and the minimum was 91.8%. There were no exclusions and all five folds were evaluable. If a rerun has quality exclusions, the script also compares all models on the eligible subset with the saved fold assignments and records unevaluable folds.

| Model | Accuracy | Balanced accuracy | Change (pp) | Sensitivity | Specificity | AUROC | AUROC change | TN / FP / FN / TP | Moderate-to-severe caught |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SleepFM mean (original) | 48.0% | 48.7% | 0.0 | 42.9% | 54.5% | 0.429 | 0.000 | 6 / 5 / 8 / 6 | 6 / 14 |
| Original breathing baseline | 48.0% | 48.7% | 0.0 | 42.9% | 54.5% | 0.403 | −0.026 | 6 / 5 / 8 / 6 | 6 / 14 |
| SleepFM mean + SD | 52.0% | 50.3% | +1.6 | 64.3% | 36.4% | 0.519 | +0.091 | 4 / 7 / 5 / 9 | 9 / 14 |
| Airflow + SpO₂ | 80.0% | 80.2% | +31.5 | 78.6% | 81.8% | 0.766 | +0.338 | 9 / 2 / 3 / 11 | 11 / 14 |
| Training-fold majority | 56.0% | 50.0% | +1.3 | 100.0% | 0.0% | 0.500 | +0.071 | 0 / 11 / 0 / 14 | 14 / 14 |

Changes are relative to the original SleepFM mean model and calculated before rounding. Mean + SD caught three additional moderate-to-severe cases while adding two false positives. The raw respiratory baseline caught five additional cases and reduced false positives by three. These are exploratory gains from revisiting the same 25 participants. Confirm them on a separate cohort. The FastAPI demo still serves the original fitted SleepFM mean model.

The follow-up generates 125 held-out predictions and writes summary metrics, score agreement, signal quality, feature values, and skipped folds locally under `results/`.

## Respiratory event feature extensions

This comparison used the same five saved UCD participant folds and re-created all 25 original airflow + SpO₂ scores exactly. All models used median imputation and standard scaling fitted within each training fold, L2 logistic regression with `C=1`, and a fixed positive-class threshold of 0.5. The two extensions each add features to the original five-feature baseline. No threshold or hyperparameter tuning was performed. Only raw airflow and SpO₂ were used for features. The published AHI column supplied the reference label.

- **Desaturation extension.** From the quality-screened one-second SpO₂ medians, find contiguous deficits of at least 3 or 4 percentage points below the trailing 30-second maximum for at least 10 seconds. The reference includes the current second and only uses continuous valid SpO₂. A gap resets the 30-second history. Add the 4-point count per valid SpO₂ recording hour, median maximum depth of 3-point runs, and median 3-point run duration. Depth and duration are missing when there is no qualifying 3-point run. The original rate feature retains its original denominator of SpO₂ seconds with complete history.
- **Paired extension.** Find 10–60 second runs of consecutive 10-second airflow epochs with RMS below half the recording's valid 75th percentile RMS. Use the original filtered airflow and quality mask. An eligible reduction has jointly valid airflow and SpO₂ from its start through 45 seconds after its end. Match each reduction to the first unused 3-point drop whose onset falls 0–45 seconds after its end and whose duration remains jointly valid. Process reductions in time order. Add pairs per jointly valid recording hour and the fraction of eligible reductions that paired. The fraction is missing when there are no eligible reductions.
- **Artifacts.** Both extensions inherit the original airflow checks for nonfinite, flat, and repeated-extreme blocks and the SpO₂ screening and clipping described above. Invalid spans break event runs. These signal heuristics produce proxy events. They use no scored respiratory events, sleep stage, or sleep-time denominator. All 25 UCD studies passed signal-quality screening and all five folds were evaluable.

| UCD model | Correct | Accuracy | Balanced accuracy | Sensitivity | Specificity | AUROC | TN / FP / FN / TP | Became correct | Became incorrect |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| Original airflow + SpO₂ | 20/25 | 80.0% | 80.2% | 78.6% | 81.8% | 0.766 | 9 / 2 / 3 / 11 | — | — |
| Original + desaturation | 19/25 | 76.0% | 76.6% | 71.4% | 81.8% | 0.753 | 9 / 2 / 4 / 10 | 0 | 1 |
| Original + paired events | 20/25 | 80.0% | 80.2% | 78.6% | 81.8% | 0.812 | 9 / 2 / 3 / 11 | 1 | 1 |

Neither extension reached 22/25 or increased fixed-threshold UCD accuracy. Paired events improved AUROC by 0.045 before rounding. The UCD results are exploratory because the cohort has informed feature development. The FastAPI demo still uses the original fitted SleepFM mean model.

```powershell
.\.venv\Scripts\python.exe evaluate_respiratory.py --reproduce-only
.\.venv\Scripts\python.exe evaluate_respiratory.py
```

The comparison reads the locally generated `results/results.csv` and `results/pooling_predictions.csv`. It writes 75 out-of-fold predictions, metrics, correctness changes, signal quality, feature values, and score agreement locally under `results/`.

### Independent Apnea-ECG validation

The paired model tied the original on UCD accuracy and had the higher AUROC. It was chosen for the independent test on that basis and refit on all 25 UCD participants. The feature definitions, fitted imputer, scaler, classifier, and 0.5 threshold were frozen before scoring the external recordings. The artifact records the feature order and the SHA-256 of the shared extractor.

Use all eight public Apnea-ECG studies with both raw signals, `a01`–`a04`, `b01`, and `c01`–`c03`. The adapter verifies file checksums, decodes native format-16 WFDB samples, and maps calibrated `Resp N` and `SpO2` channels to the frozen extractor at their stored 100 Hz rate. The publisher's per-record AHI supplies the same ≥15 reference threshold. No respiratory or sleep annotations were used. This independent set is small and has no AHI near the decision boundary. [PhysioNet Apnea-ECG Database](https://www.physionet.org/content/apnea-ecg/1.0.0/) · [Published AHI table](https://www.physionet.org/content/apnea-ecg/1.0.0/additional-information.txt)

The table reports accuracy for the **paired airflow + SpO₂ model**, recalculated from the saved predictions as correct predictions divided by evaluated studies. Each study had one valid reference label and one prediction for this model.

| Cohort | Evaluation method | Correct / total | Accuracy |
|---|---|---:|---:|
| UCD | Five-fold participant-level out-of-fold predictions | 20/25 | 80.0% |
| Apnea-ECG | Independent evaluation of the frozen UCD-trained model | 8/8 | 100.0% |

The confusion counts (TN / FP / FN / TP) were 9 / 2 / 3 / 11 for UCD and 4 / 0 / 0 / 4 for Apnea-ECG. The **100.0% is the observed accuracy on the eight-study external sample**. All eight studies passed the quality screen. None had AHI near 15. The four negative studies had AHI 0–0.24 and the four positive studies had AHI 39.1–77.4. External balanced accuracy, sensitivity, and specificity were each 100%, and AUROC was 1.000. A larger independent cohort with cases around AHI 15 is needed to assess the accuracy target in the intended population.

The FastAPI demo currently uses the original SleepFM mean model.

External predictions, metrics, and quality checks are generated locally under `results/`.

```powershell
.\.venv\Scripts\python.exe evaluate_respiratory.py --freeze-paired
.\.venv\Scripts\python.exe evaluate_apnea_ecg.py download
.\.venv\Scripts\python.exe evaluate_apnea_ecg.py evaluate
```

## Browser verification

The published UI screenshots use synthetic recording metadata and a mocked model response. [Desktop idle](screenshots/desktop-idle.png) · [Desktop loading](screenshots/desktop-loading.png) · [Desktop result](screenshots/desktop-result.png) · [Mobile idle](screenshots/mobile-idle.png)

With the app running and Chrome installed, run:

```powershell
.\.venv\Scripts\python.exe -m pip install playwright
.\.venv\Scripts\python.exe verify_browser.py
```

The check selects the real UCD demo, verifies its 6 h 14 min 30 s duration and 14 detected channels, runs a prediction, uploads the same real study through the file picker, and verifies error feedback for the real `ucddb002_lifecard.edf` and an unreadable file. Use `--channel msedge` with Edge.

The Chrome check passed on Windows. The full PSG analyzed successfully via upload. The legacy Lifecard file has a timestamp that EDFlib rejects. The app recognizes its three-lead header and explains that an ECG-only recording is missing the required PSG channels.

