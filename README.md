# When Does a Transformer Help Recognize Daily Activities in Older Adults?

This repository reproduces the HAR70+ experiments for a time-series study. The prediction is the activity at the last observed sample (horizon zero). Both accelerometers are available through that sample. Each input contains 100 observations of six channels at 50 Hz. Windows do not overlap or cross a gap longer than 40 ms.

## Reproduce the results

Use a clean Python 3.12 environment. The reference run used Linux x86-64 and CPU PyTorch. From the repository root, run the following commands.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python run.py full --out replay --workers 3
python make_figures.py --results replay/results --archive replay/data/har70.zip
```

On macOS, skip the CPU-specific PyTorch command and let the requirements file install the standard wheel. On Windows activate with `.venv\Scripts\activate`. Choose a fresh output directory for each training run. Set `--workers 1` to reduce memory use. Do not disable Python assertions.

The full command downloads the [original UCI archive](https://archive.ics.uci.edu/static/public/780/har70.zip), checks its hash, runs the baseline diagnostics before model selection, trains all models, and generates predictions, scores and figures. To work offline, add `--archive /path/to/har70.zip` to the full command and pass that same path to the figure script. The supplemental duration and early-label analyses are included. The raw recordings are not redistributed.

To stop after development, run `python run.py development --out development`. To audit a completed full run, enter the generated directory with `cd replay` and run `python run.py verify` there. Verification checks the generated predictions against independently computed scores. On a different machine, floating-point rounding can change fitted models and some predictions.

## Evaluation

The first two chronological splits train on IDs 501–506 and 501–509 and score the next three people. Participants 513–515 are the checkpoint validation set. After the settings are frozen, the final fit uses 501–515 and the test covers 516–518. The same cohort appeared in earlier projects. This holdout applies to this particular analysis. The main model settings and contrasts are in [protocol.json](protocol.json).

| Method | Test accuracy | Seven-class macro-F1 | Error on pure windows | Error on mixed windows |
|---|---:|---:|---:|---:|
| Majority | 49.14% | 0.0941 | 48.72% | 65.56% |
| Random forest | 87.26% | 0.6219 | 4.96% | 66.11% |
| Forest with recent features | 90.56% | 0.5864 | 4.80% | 41.30% |
| LSTM | 87.58% | 0.6289 | 7.98% | 42.84% |
| Transformer | 88.74% | 0.6519 | 7.51% | 37.04% |
| Encoder without position codes | 85.76% | 0.6334 | 9.75% | 45.06% |

[Reported scores](reported_scores.csv) contains reference values for all four stages. The table above uses the same 4,247 test windows for each method. Neural scores are means of separate runs with seeds 17, 42 and 73. A mixed window contains more than one annotated activity. These labels define evaluation subsets only.

Both stair directions were absent as true validation endpoints. Present-class macro-F1 averages the measured classes. Fixed-seven macro-F1 uses a denominator of seven, counting absent classes as zero only in that aggregate. All seven labels occurred in the final test, including just 12 stair windows. Only participant 516 improved on seven-class macro-F1 with the Transformer relative to the original forest.

## Where to look

- `checkpoint/` reproduces the original forest, validation diagnostics and an early-label control.
- `data.py` defines segmentation, endpoints and labels. `classic.py` and `nets.py` define and train the models.
- `stages.py` freezes settings and evaluates the held-out participants. `analyze.py` and `decompose.py` compute scores, sensitivity checks, time bins and per-class differences.
- `replay/results/` contains the run-specific tables and predictions. Start with `leaderboard.csv`, `participants.csv`, `per_class.csv`, `paired_by_run.csv`, `time_since_change.csv`, `permutation.csv` and `verification.json`.
- `make_figures.py` renders the four paper figures in `figures/` from the corresponding full run. The raw example is the first window of participant 513. The study scripts also generate separate diagnostic plots.

## Data and assistance

Aleksej Logacjov and Astrid Ustad, [HAR70+](https://archive.ics.uci.edu/dataset/780/har70), UCI Machine Learning Repository, 2023. [DOI 10.24432/C5CW3D](https://doi.org/10.24432/C5CW3D). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The reference scores are derived from these recordings.

OpenAI ChatGPT (Codex) assisted with coding, running the experiments, debugging, automated checks, plots and documentation.
