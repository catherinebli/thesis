# Experimental Design for Experiment 1: Not Real Time, Trained on PM5 Data

## 1. Purpose

Test whether five body-worn IMUs can estimate energy expenditure during erg rowing **after the session** (offline, not real time), using a model trained on one session and tested on a second, unseen session from the same person.

Indirect calorimetry is not available yet. The reference for "true" energy expenditure is therefore a **stand-in label derived from PM5 power**:

$$P_{met} = P_{rest} + 4 \cdot P_{PM5}$$

* $P_{PM5}$: mechanical power per stroke from the PM5 (W). The PM5 Cal/Hr value is **not** used.
* 4: ratio of metabolic to mechanical work (≈ 25 % net efficiency).
* $P_{rest}$: resting metabolic rate from the Mifflin–St Jeor equation (mass, height, age, sex).

Indirect calorimetry will later replace this label for both training and validation. Nothing else in the pipeline changes.

### What this experiment can and cannot show

| Can show | Cannot show |
|---|---|
| The IMUs and pipeline record, segment and align strokes reliably | That the ×4 + resting conversion is the person's true metabolic cost |
| A model trained on one session predicts power and energy on a new session | Accuracy for other people (one participant) |
| The model tracks changes in effort rather than outputting a constant | Real-time performance (Experiment 2+) |
| Sensor placement is repeatable enough between sessions | |

## 2. Question and hypotheses

**Question:** Given only the IMU data from Session 2, how closely does the model trained on Session 1 match the PM5-derived energy expenditure of Session 2?

* **H1 (tracking):** predicted kcal/hr rises and falls with the effort steps in Session 2.
* **H2 (beats baseline):** the model's total kcal for Session 2 is closer to the PM5 label than a baseline that assumes Session 1's average power for every stroke.
* **H3 (accuracy):** total Session 2 energy is within ±10 % of the PM5 label (proposed target; revisit after the first run).

## 3. Participant

One rower; the same person for both sessions. Record per participant (kept out of git):

* Subject ID (e.g. S01), mass (kg), height (m), age, sex
* Rowing experience
* Any injury or condition affecting technique

## 4. Equipment

* Concept2 erg with PM5; ErgData app connected so stroke-by-stroke data saves to the Concept2 Logbook
* Teensy 4.1 data logger with 5× ICM-20948 IMUs and an SD card, running the firmware on the Barry branch
* Sensors on one side of the body, same side for both sessions, in this order: **forearm, upper arm, chest, thigh, shank**
* Straps / 3D-printed housings; marker pen or tape to mark sensor positions on the skin or clothing
* Phone camera to photograph sensor placement

## 5. Protocol

Both sessions use **20 spm** and a **fixed damper setting**. Record the drag factor shown on the PM5 and keep it the same for both sessions.

Effort must vary within each session. With one steady effort, every stroke has nearly the same watts. The model could then output one constant value and still appear accurate, which would prove nothing.

### Effort levels

Set from the rower's ability and keep everything **submaximal**:

| Level | Target |
|---|---|
| Easy | ~55 % of 2k power |
| Moderate | ~70 % of 2k power |
| Hard | ~85 % of 2k power |

Use the PM5 watts display to hold each target.

### Session 1: training (IMU + PM5)

1. Fit the sensors; mark their positions and photograph them.
2. Warm up 5 min at easy pressure (not recorded, or recorded separately).
3. Power on the Teensy with the rower **sitting still on the erg** (firmware gyro calibration needs ≥ 3 s).
4. Stay still **≥ 10 s more**. The first pull starts the PM5 timer, and this still period is what lines up the IMU and PM5 clocks.
5. Row **6 min at 20 spm**, without stopping:
   * 0:00–2:00 easy
   * 2:00–4:00 moderate
   * 4:00–6:00 hard
6. Stop, sit still ~5 s, end the Teensy session.
7. Save the PM5 stroke data to the Logbook.

### Rest

At least **15 min** of rest. **Remove all sensors and refit them** using the marks and photos. This tests whether placement is repeatable, as it would be in real use.

### Session 2: validation (IMU only used for prediction)

Same setup and steps 3–7, with the levels in a **different order** so the model has to follow changes it did not see in this sequence:

* 0:00–2:00 hard
* 2:00–4:00 easy
* 4:00–6:00 moderate

Session 2 can be on the same day or another day. Same day removes day-to-day variation; another day is closer to real use. Note which in the session log.

## 6. Data collected

| Source | File | Used for |
|---|---|---|
| Teensy SD card, Session 1 | `raw_000.bin` | Training (IMU features) |
| PM5 / Logbook, Session 1 | `pm5_000.csv` (stroke data export) | Training labels |
| Teensy SD card, Session 2 | `raw_001.bin` | Prediction (only input to the model) |
| PM5 / Logbook, Session 2 | `pm5_001.csv` | Validation only, never shown to the model |
| Session log | one row per session | Notes below |

Session log fields: date, start time, subject ID, session number, drag factor, effort order, target and achieved watts per level, sensor side, photo file names, Teensy file name, PM5 export file name, same-day / different-day, anything unusual (sensor slipped, stopped rowing, etc.).

Participant data is not committed to git.

## 7. Processing

From the repo root, with the project environment (`.venv`):

**Train on Session 1:**

```bash
.venv/bin/python ml/train_model.py --imu data/raw_000.bin --erg data/pm5_000.csv \
    --mass <kg> --height <m> --age <years> --sex <M|F> -o models/exp1_model.npz
```

What happens:

1. `raw_000.bin` is converted to physical units (m/s², rad/s); failed sensor reads become gaps.
2. Each IMU is cleaned (resampling, spike removal, gyro bias, low-pass filter).
3. Strokes are cut catch-to-catch on the shank IMU. Each one is matched to its PM5 stroke and gets that stroke's watts.
4. Each stroke becomes 903 numbers: 30 time bins × 6 channels × 5 IMUs, plus mass, height and stroke duration.
5. Label per stroke: $P_{met} = P_{rest} + 4 \cdot P_{PM5}$.
6. Ridge regression is fit. Cross-validation within Session 1 (5 time blocks) is printed as a sanity check.

**Check before continuing:** "PM5 reliable strokes matched" should be close to N/N, with no sync warnings. If the sync fails, rerun with `--offset-s <IMU time of first pull>`.

**Predict Session 2 and compare:**

```bash
.venv/bin/python ml/run_session.py data/raw_001.bin --model models/exp1_model.npz \
    --mass <kg> --height <m> --age <years> --sex <M|F> --erg data/pm5_001.csv --plot
```

The model uses only `raw_001.bin`. `pm5_001.csv` is used afterwards for the comparison line and plot. Outputs go to `output/raw_001_kcal.csv` (kcal/hr per stroke, cumulative kcal) and `output/raw_001_kcal.png`.

## 8. Outcome measures

All on Session 2.

| Measure | Definition | Tests |
|---|---|---|
| Total energy error | (model kcal − PM5-label kcal) / PM5-label kcal, % | H3 |
| Per-level error | Same, for each 2-min effort level separately | H1 |
| Per-stroke error | Mean absolute error of predicted vs label $P_{met}$, W and % | H1 |
| Tracking | Predicted mean kcal/hr per level ranks easy < moderate < hard, matching the PM5 | H1 |
| Baseline error | Total energy error if every stroke is assigned Session 1's average $P_{met}$ | H2 (model error must be smaller) |
| Stroke matching | Strokes detected by IMU vs PM5 stroke count | Data quality |

The baseline comparison is not yet printed by `run_session.py`. Compute it from the Session 1 features CSV and the Session 2 PM5 file, or add it to the script before running the experiment.

Report Session 1 cross-validation separately and label it as within-session. It is expected to look better than Session 2.

## 9. Success criteria (proposed)

* All three effort levels are clearly separated in the prediction, in the right order (H1).
* Model total-energy error is smaller than the baseline error (H2).
* Total-energy error within ±10 % (H3).
* ≥ 95 % of PM5 strokes matched to IMU strokes in both sessions.

If H1 or H2 fail, the model is not learning effort from motion. Check stroke matching, sensor placement and sync before changing the model.

## 10. Known limitations

* **Circular reference:** the label is built from PM5 power, so this experiment tests IMU → erg power, not true metabolic cost. Indirect calorimetry is required to validate calories.
* **One participant, one training session:** results say nothing about other people; ~300 training strokes for 903 features relies on strong regularisation.
* **Fixed 20 spm and damper:** the model is not expected to generalise to other rates or drag factors.
* **4:1 ratio and resting term are assumptions:** the resting multiplier is set to 1.0 × BMR for now.
* **First PM5 strokes are excluded:** the first 5 strokes are treated as unreliable (start-up), and that time is counted at resting power in the label.
* **Firmware not yet validated on hardware:** do a short pilot recording first and confirm with `ml/teensy_bin_to_csv.py` that all five IMUs read sensible values.

## 11. Pilot before the real sessions

1. 1–2 min recording with all sensors on: convert with `ml/teensy_bin_to_csv.py`, check all 5 IMUs have data with no long gaps, gravity ≈ 9.8 m/s² at rest, and gyro values change during strokes.
2. Short row with PM5 export: run `train_model.py` to confirm the sync matches strokes before committing to the full protocol.
