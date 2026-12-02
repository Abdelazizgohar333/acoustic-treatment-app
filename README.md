# AI-Assisted Acoustic Treatment Recommendation

M.Sc. research tool: from a room survey and a measured RT60, recommend acoustic treatment (panels, ceiling
clouds, curtains, bass traps, diffusers), say where to put it, and predict the result (RT60, C50, C80, D50, STI).

## Run it

```bash
conda create -n acoustic python=3.12 -y      # one time: a separate Python 3.12 environment
conda activate acoustic
python3 -m pip install -r requirements.txt   # tested with Python 3.12
python3 generate.py                          # 10,000 synthetic rooms -> rooms_acoustic_treatment_dataset.csv
python3 train_all_targets.py                 # trains the 5 models -> models/*.joblib
streamlit run app.py                         # opens the app in the browser
```

`thesis_case_studies.py` prints model metrics and three case studies and saves `thesis_case_studies_rt60.png`.

## Files

| File | What it does |
|---|---|
| `app.py` | Streamlit app (the user interface) |
| `generate.py` | Synthetic dataset, absorption tables, DIN 18041 targets, Barron / STI formulas, RT60 estimate, model features |
| `layout.py` | Stage, sound sources, reference seats, per-seat clarity, treatment positions and the plan drawing |
| `train_all_targets.py` | Trains one Gradient Boosting model per treatment type |
| `thesis_case_studies.py` | Evaluation metrics (MAE, RMSE, R²) and case studies |
| `train_model.py` | Early experiment (Random Forest vs Gradient Boosting, panels only) |
| `_backup_original/` | Earlier versions of every file |

## Two modes

- **Recommend treatment**: the app designs the treatment (ML mix, calibrated to the measured RT60) and says where to put it.
- **Check an existing treatment**: you enter a treatment that is installed, planned or temporary (m² and, optionally,
  the products' absorption). The app predicts RT60, C50, D50 and STI with the same physics, and, if you enter the RT60
  measured after treatment, shows whether it falls inside the predicted 90% range.

## What goes in, and where it comes from

| Input | Source |
|---|---|
| Length, width, height; number and size of windows; windows with curtains | Tape / laser measure |
| Floor, wall, ceiling, window, curtain and seat types; use of the room | Survey (look at the room) |
| Stage wall, sound source type, number of speakers | Survey |
| **Empty-room RT60, mid (average of 500 Hz and 1 kHz) and 125 Hz** | **REW measurement** (or tick "estimate from materials" before measuring) |
| Background noise (dBA) | SPL meter, A-weighted, AC on |
| Measured C50 / STI (optional) | Same REW measurement |
| Voice level at 1 m / PA level | Default 60 dBA / 68 dBA, or SPL meter |
| Audience absorption per m² floor | Textbook value, set automatically |

## What the app calculates

1. **Target RT60**: DIN 18041:2016 room group A (A3 lecture, A2 multipurpose, A1 music), from the volume, for the 80% occupied room.
2. **Missing absorption**: Sabine, from the measured RT60 and the target (Eyring shown alongside for comparison).
3. **Treatment mix**: Gradient Boosting models trained on the synthetic dataset; the measured RT60 then scales the
   quantities to exactly the missing absorption, within physical area limits.
4. **Result**: RT60 at 0/50/80/100% occupancy (Sabine and Eyring); C50, C80, D50 (Barron's revised theory, extended to
   several sources with directivity Q) and STI (Houtgast & Steeneken MTF with direct sound, reverberation and noise)
   at the front, middle and rear seats.
5. **Uncertainty**: 2,000 Monte Carlo runs (measured RT60 ±5%, or ±25% when estimated; product absorption ±15%;
   audience absorption ±25%) give a 90% range and the chance of meeting the target.
6. **Positions**: plan drawing and table (rear wall, staggered side-wall panels, clouds, first-reflection zones to keep
   reflective, bass-trap corners).

## Scope and limitations

- Rooms of 50/150–15,000 m³ depending on use (see `VALID_RANGES` in `generate.py`); the app warns outside this range.
- Rectangular rooms; no balconies, raked seating or curved walls.
- Two frequency bands (500–1000 Hz and 125 Hz), not full octave bands.
- Statistical room acoustics (Sabine/Eyring, Barron); no ray tracing.
- Absorption coefficients are textbook values; the measured RT60 corrects the room, not the treatment products.
- The synthetic labels follow design rules; the real validation is measuring the hall before and after treatment.
