# Model pipeline: IMU strokes → energy expenditure

This folder turns 5-IMU recordings of erg rowing into a per-stroke estimate of
metabolic power. Until indirect calorimetry is available, the model is trained
against a stand-in label computed from the Concept2 PM5 power:

$$P_{met} = P_{rest} + 4 \cdot P_{PM5}$$

`P_rest` is the Mifflin–St Jeor resting rate (weight, height, age, sex), and 4
assumes ~25 % net efficiency. For any one subject this label is erg watts × 4
plus a constant, so in practice the model learns **erg power from IMU motion**.
Swapping in calorimetry later only changes the label function in `energy.py`.

## Study design

| | |
|---|---|
| Sensors | 5 × ICM-20948 on the left side: forearm, upper arm, chest, thigh, shank (100 Hz, Teensy) |
| Pieces per subject | 3 × 3 min at 20 spm: **P1 = 140 W, P2 = 180 W, P3 = 220 W** |
| Start of each piece | rower sits still **at the finish** for ~10 s (sensor calibration), then rows; the first ~10 s of rowing is spent getting up to the target watts |
| Training subjects | S01–S05 (15 pieces) |
| Held-out test subject | **S06**, never used for training or for any modelling decision |

The main result is the **5-fold leave-one-subject-out cross-validation** on
S01–S05: each subject is predicted by a model trained on the other four. S06 is
tested once, at the end, with the final model (trained on all five).

## How it all fits together

```mermaid
flowchart TD
    subgraph RECORD
        A[record_piece.py<br/>Teensy, 5 IMUs] --> R[data/raw/Sxx/Sxx_Pn_imu.csv]
        B[ErgData app / Logbook] --> C[data/C2/Sxx/concept2-result-*.csv]
        S[you] --> SUB[data/subjects.csv]
    end

    R --> CHK[plot_sync_check.py]
    C --> CHK
    CHK --> FIG[figures/sync_check/<br/>check plot per piece]

    R --> MS[make_sessions.py]
    C --> MS
    SUB --> MS
    MS --> TR[data/train_sessions.csv<br/>S01–S05]
    MS --> TE[data/test_sessions.csv<br/>S06]

    TR --> TM[train_model.py]
    subgraph TM_STEPS [train_model.py, for each piece]
        T1[1. load + clean IMU data] --> T2[2. sync IMU catches to erg strokes<br/>erg t=0 = first drive; drop first 10 s]
        T2 --> T3[3. per-stroke features<br/>30 bins × 6 channels × 5 IMUs]
        T3 --> T4[4. label = rest + 4 × watts]
    end
    TM --> TM_STEPS
    TM_STEPS --> CV[5. leave-one-subject-out CV]
    TM_STEPS --> FIT[6. refit on all subjects]
    CV --> RUN[models/runs/date-time_name/<br/>cv_predictions.csv, summary.json]
    FIT --> RUN2[models/runs/date-time_name/<br/>ee_model.npz]
    RUN --> IDX[models/runs/index.csv<br/>one line per run]

    RUN2 --> EV[run_session.py, per piece<br/>evaluate.py: S06 P1 + P2 to 180 s]
    TE --> EV
```

The same flow as plain text:

```
 RECORD                    PREPARE                         TRAIN / TEST
 record_piece.py ──► data/raw/Sxx/Sxx_Pn_imu.csv ─┐
 ErgData app ─────► data/C2/Sxx/concept2-*.csv ───┼─► make_sessions.py ──► data/train_sessions.csv
 you ─────────────► data/subjects.csv ────────────┘                         data/test_sessions.csv
                                                  └─► plot_sync_check.py ──► figures/sync_check/

 train_sessions.csv ──► train_model.py ──► models/runs/<date-time>_<name>/  (+ index.csv)
 final model + S06  ──► run_session.py (per piece)  ← evaluate.py (S06 test)
```

## Running it

All commands from the repo root, using the project's virtual environment:

```bash
source .venv/bin/activate          # or prefix commands with .venv/bin/python
pip install -r requirements.txt    # first time only
```

1. **Add new data.** IMU files go in `data/raw/Sxx/Sxx_P1_imu.csv` (P2, P3).
   C2 exports go in `data/C2/Sxx/`; they are paired with pieces by sorting the
   file names, so the lowest number is P1. Add the subject's row to
   `data/subjects.csv` (weight in **kg**, height in **metres**, age, sex).
2. **Check the sync** and look at the plots before training:
   ```bash
   python ml/plot_sync_check.py --subject S06
   ```
3. **Build the session lists:**
   ```bash
   python ml/make_sessions.py
   ```
   Writes `data/train_sessions.csv` (S01–S05) and `data/test_sessions.csv`
   (S06). It refuses to run if a subject's body data is missing or looks like
   the wrong units.
4. **Train and compare:**
   ```bash
   python ml/train_model.py --sessions data/train_sessions.csv --name what_i_changed
   ```
   Then compare the new line in `models/runs/index.csv` with earlier runs.
5. Repeat step 4 until you settle on a model, **judging only by the
   cross-validation**. Then test once on S06.

## What a training run produces

```
models/runs/
├── index.csv                       one line per run: IMUs, held-out error, baseline, R²
└── 20261207-132328_baseline_all_imus/
    ├── ee_model.npz                final model, refit on all training subjects
    ├── cv_predictions.csv          held-out prediction for every stroke
    ├── summary.json                settings, code version (git commit), per-subject results
    └── features/                   model inputs per piece (not committed; rebuilt each run)
```

`cv_predictions.csv` has one row per stroke: `subject`, `cv_group`, `piece`,
`erg_stroke`, `t_start`, `duration_s`, `actual_watts`, `predicted_watts`,
`error_watts`, and the same comparison as metabolic power (`label_P_met_W`,
`predicted_P_met_W`).

`summary.json` records the git commit. A version ending in `+changes` means
the code had uncommitted edits, so commit before any run you plan to report.

## The model

Ridge regression (linear regression with a penalty that keeps weights small),
following Slade et al. 2021 (`ee_model.py`):

- **Inputs (903 per stroke):** body mass, height, stroke duration, and each of
  the 30 channels (5 IMUs × 3 accel + 3 gyro axes) resampled to 30 time bins.
- **Scaling:** each channel is scaled with one mean/std across all its bins,
  so the waveform shape is kept.
- **Penalty strength (`alpha`)** is tuned by an inner cross-validation that
  never sees the held-out subject, so the reported error is honest.
- The saved model is just weights and an intercept: `P = b + X · w`.

## Critical updates (December 2026)

### 1. Sync fix: erg time 0 is the first drive, not the first movement

`erg_stroke_sync.py` lines up the IMU and erg clocks. It used to take the
rower's first movement as erg time 0. But our rowers wait at the **finish**,
so their first movement is sliding up to the catch, which doesn't turn the
flywheel or start the erg timer. The timer starts ~1.5 s later, on the first
drive.

Effect: on 13 of 15 pieces **every stroke had its neighbour's watts**. Now
erg time 0 is the first IMU catch after movement starts, which is correct
whether the rower waits at the finish or the catch. A warning is printed if
the first catch comes suspiciously late (a missed first drive).

| | Before | After |
|---|---|---|
| Erg logs each stroke … after the catch | 1.5–2.1 s (mid-recovery) | 0.1–0.5 s, consistent |
| Timing error per stroke | 80–105 ms | 69–91 ms (13 pieces) |
| Start-count check passes | 0 / 15 | 13 / 15 |

### 2. First 10 s of rowing dropped by time, not stroke count

`load_c2_strokes` drops erg strokes logged less than 10 s after the first
logged stroke, while the rower gets up to the target watts (`skip_s`, default
10). Previously it dropped a fixed 5 strokes (~14–15 s at 20 spm).

### 3. Empty trailing rows in C2 exports removed

Some Logbook exports end with an empty row whose time resets to 0. It is now
dropped instead of being sorted to the front as the "first stroke".

### 4. New scripts and outputs

| File | What it does |
|---|---|
| `plot_sync_check.py` | One check figure per piece in `figures/sync_check/`, plus `summary.csv`: still lead-in, first movement vs first drive, erg strokes over IMU catches, timing residuals, and what a one-stroke shift would cost |
| `make_sessions.py` | Builds `train_sessions.csv` / `test_sessions.csv` from the folders and `subjects.csv`, with unit checks |
| `train_model.py` | Now writes each run to its own folder with held-out predictions, a summary, and a line in `index.csv` |

## Current results and known issues

**Baseline run** (`20261207-132328_baseline_all_imus`, all 5 IMUs, 888 strokes):
held-out error **27.5 W** per stroke vs **26.6 W** for always guessing the
training average (R² −0.03). The model does not yet beat the baseline.

Average predicted watts per held-out piece (actual ≈ 141 / 179 / 218 W):

| Held out | 140 W | 180 W | 220 W | |
|---|---|---|---|---|
| S01 | 116 | 140 | 163 | right order, all too low |
| S02 | 164 | 202 | 233 | right order, all too high |
| S03 | 137 | 156 | 160 | can't separate 180 from 220 |
| S04 | 178 | 206 | 232 | right order, all too high |
| S05 | 175 | 180 | 184 | nearly flat (model fell back to the average) |

The IMUs do track effort *within* a person; the main error is a shift for
each person, probably from differences in how the sensors sit on each body.
Simple per-stroke features from the upper arm alone reach R² 0.50 on held-out
subjects, so the signal is there. See `figures/cv_initial_model.png`.

**Next step:** orientation-independent features (acceleration and rotation
magnitudes instead of x/y/z axes; no per-stroke averages, which mostly encode
sensor angle) and comparing IMU subsets, all judged by cross-validation.

**Pieces to keep an eye on:** S03 P2 and S04 P2. The erg didn't log their
first stroke or two properly (first logged stroke at ~7.5 s with a 59–70 spm
rate), so their alignment is uncertain by one stroke. The cost is small
(~2–3 W per stroke, since watts are steady within a piece); they are kept.

**S06 test (`evaluate.py`):** the chest IMU on S06 fails partway. It writes
exact zeros rather than missing values, so the cleaning step does not catch it.
The failure starts at 182.1 s in P2 and at 21.5 s in P3. Only P1 (whole) and
P2 (strokes ending before 180 s, about 153 s of rowing) are scored with the
5-IMU model:

    .venv/bin/python ml/evaluate.py models/runs/<run>/ee_model.npz --pieces P1,P2 --crop P2=180

This writes `models/runs/<run>/test_S06/predictions.csv` and `summary.json`.
Baseline model (`20261207-132328_baseline_all_imus`): MAE 9.4 W vs 22.3 W for
guess-the-average, R² 0.65 over 110 strokes (P1 4.5 W, P2 15.1 W too low).

## Module map

| File | Role |
|---|---|
| `train_model.py` | Train + cross-validate; writes a run folder |
| `evaluate.py` | Score a saved model on held-out sessions (S06), with per-piece crops |
| `run_session.py` | Apply a saved model to one recording → kcal per stroke (optionally vs erg) |
| `make_sessions.py` | Build session lists from the data folders |
| `plot_sync_check.py` | Sync check plots |
| `erg_stroke_sync.py` | Read C2 exports; align erg strokes to IMU catches |
| `multi_imu.py` | Load/clean all 5 IMUs on one time grid; features; sync wrapper |
| `imu_preprocessing.py` | Per-IMU cleaning: despike, gyro bias from the still period, low-pass |
| `stroke_detection.py` | IMU-only stroke detection and binning |
| `ee_model.py` | Ridge model, scaling, nested cross-validation |
| `energy.py` | Label (rest + 4 × watts), resting rate, kcal accounting |
| `record_imu.py`, `teensy_bin_to_csv.py` | Recording / conversion utilities |

`test/build_dataset.py` is an older dataset builder that calls functions that
no longer exist in `multi_imu.py` (`process_piece`, `suit_plots`); use
`train_model.py` instead.
