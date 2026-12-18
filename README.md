# Dexteritometer annotator

Tools for reviewing Dexteritometer recordings exported to MATLAB v7.3 (`.mat`), annotating repetition onsets/offsets, and quality-checking the resulting trial table.

## Quick setup

This project uses **PyQt5** for the GUI. The Conda environment file pins the GUI stack to the PyQt/Qt **5.15** series.

From the repository root, either use the default environment name from `environment.yml`:

```bash
conda env create -f environment.yml
conda activate dexteritometer-annotator
python dex_data_annotator.py
```

Or create the same environment with your own name:

```bash
conda env create -n my-dex-env -f environment.yml
conda activate my-dex-env
python dex_data_annotator.py
```

If the environment already exists and you want to update it after changes, use the matching environment name:

```bash
conda env update -n my-dex-env -f environment.yml --prune
conda activate my-dex-env
```

To verify the PyQt and Qt versions installed in the environment:

```bash
python -c "from PyQt5.QtCore import PYQT_VERSION_STR, QT_VERSION_STR; print('PyQt', PYQT_VERSION_STR); print('Qt', QT_VERSION_STR)"
```

For the quality-control plotting script:

```bash
python dex_check_trials.py
```

## GUI overview

Screen recording (open data, sidebar, trial navigation, save when all trials are reviewed):

![Dexteritometer annotator demo](imgs/dex_data_annotator_demo.gif)

Outputs live under `cleanTrialData/` next to the chosen subject stem (the `.mat` filename without extension, e.g. `DEX_007` for `matData/DEX_007.mat`):

| File | Role |
|------|------|
| `<STEM>_review.json` | Per-raw-trial review state: baselines, rep sample ranges, task metadata, processing options. Written by `dex_data_annotator.py` when you save. |
| `<STEM>_trials.pkl` | Pandas `DataFrame`, one row per **repetition** (`Rep`), with cut windows of Force / EMG / CUE. Built on save from the same review data. |

---

## Trial table (`*_trials.pkl`)

The pickle is a single pandas `DataFrame` (e.g. `cleanTrialData/DEX_007_trials.pkl` for subject 7 with stem `DEX_007`). The screenshot below shows the typical layout for a full session: **92 rows × 11 columns** when every repetition is exported (26 raw trials × TAP/MVC/HOLD structure).

> **Note on recording formats.** Old-format recordings contain `MVC`, `TAP`, `HOLD`, and one `ALL5_MVC` trial per finger set (26 raw trials for the example above) and include 4 EMG channels. **New-format** recordings have **no `HOLD` and no `ALL5_MVC` trials** (20 raw trials: MVC + three TAP levels per finger) and **no EMG adapter** — their `EMG` column is `None` for every row. Both formats load in the annotator; EMG controls are hidden automatically when a subject has no EMG data.

![Overview of the trials DataFrame (example: DEX_007)](imgs/df.png)

### Columns

| Column | Meaning |
|--------|---------|
| `Trial` | 1-based index of the **raw** trial in the `.mat` file (`data[k]`). |
| `Task` | Task label from the recording, e.g. `R3_TAP_30`, `R1_HOLD_10`, `ALL5_MVC` (`HOLD`/`ALL5` only in old-format recordings). |
| `Rep` | Repetition index within that raw trial (1, 2, …). |
| `Finger` | Instructed finger as a number (`1`–`5`) or `NaN` for `ALL5` tasks. |
| `Level` | Target level (e.g. MVC / TAP % level) as stored in review. |
| `TaskType` | Coarse type: `MVC`, `TAP`, or `HOLD` (`HOLD` only in old-format recordings). |
| `HasRep` | `True` for rows that correspond to a detected rep (normal export path). |
| `Force` | `numpy` array, shape `(10, T)`: force channels (e.g. R1–R5, L1–L5), baseline-corrected, band-limited as in the annotator, **cut** to the rep window ± pre/post. |
| `EMG` | `numpy` array, shape `(4, T)`: EMG channels, processed and baseline-corrected, same time window — **or `None`** when the recording has no EMG adapter (new-format files). |
| `CUE` | `numpy` array `(2, T)` or `None`: performed / desired cue traces for that window, if present in the `.mat` trial. |
| `Fs` | Sampling rate (Hz) for that row’s arrays — typically **2048** for this device. |

### Detection and filtering

Detection is run on the **instructed force channel** for the current trial:

- `R1` task uses force channel `R1`
- `R2` task uses `R2`
- ...
- `ALL5_MVC` falls back to the first right-hand channel for automatic detection

Before onset/offset detection, the signal path is:

1. **Force filtering**
   - optional **4th-order Butterworth low-pass**
   - zero-phase application with `scipy.signal.filtfilt`
   - default cutoff: **10 Hz**
2. **Baseline removal**
   - subtract the mean force over the selected baseline window
   - default baseline window: **0.5 to 2.5 s**
3. **TAP-only detrending**
   - for `TAP` trials only, a linear detrend is applied before detection
   - this is intentionally **not** used for `HOLD` and `MVC`, because detrending can distort sustained contractions

EMG (when present — new-format recordings have no EMG channels) uses a separate preprocessing path for export/visualization:

- **2nd-order Butterworth band-pass**
- default band: **20 to 450 Hz**
- zero-phase application with `filtfilt`
- optional envelope display uses rectification followed by a **2nd-order 6 Hz low-pass**

#### Threshold method

The threshold detector is a simple peak-relative activity mask on the preprocessed instructed-force signal `x[n]`.

Reference amplitude:

- for `TAP`, the app finds separated local peaks and uses the **median of the strongest expected peaks** as the reference amplitude
- for `HOLD` and `MVC`, the reference amplitude remains the signal maximum

If `A_ref` is that reference amplitude, the threshold is:

`thr = (thr_pct / 100) * A_ref`

Binary activity mask:

`active[n] = x[n] >= thr`

Then the mask is cleaned with task-aware morphology:

- **binary closing** fills short gaps
- **binary opening** removes short events

Task-specific defaults:

- `TAP`: gap `0.08 s`, minimum duration `0.10 s`
- `HOLD`: gap `0.50 s`, minimum duration `3.00 s`
- `MVC`: gap `2.00 s`, minimum duration `0.50 s`

Connected active regions are labeled, and each region becomes one detected `Rep = [onset_sample, offset_sample]`. If there are more detected regions than expected for the task, the app keeps the highest-mean-force regions and sorts them by onset time.

#### TKEO method (“TKEO Edges”)

The second detection method is implemented in `dex_data_annotator.py` as **`detect_reps_tkeo`**. In the GUI, choose **Method → TKEO Edges**. Sensitivity is controlled by **`k`** (spin box, range **2–20**, default **6**): lower **k** reacts earlier (more sensitive).

**Prerequisite:** TKEO runs on the **same preprocessed instructed-force trace** as the threshold method: optional **10 Hz** low-pass, **baseline mean removal** over the green baseline window, and **linear detrend for `TAP` only** (see [Detection and filtering](#detection-and-filtering) above). The baseline sample range is passed through as `baseline_slice` for TKEO statistics.

##### Call graph

```
detect_reps_tkeo
  ├─ tkeo_activity_mask   (main hybrid mask)
  │    └─ tkeo
  ├─ tkeo_onset_offset    (fallback only; also uses tkeo)
  ├─ _mask_to_reps
  ├─ _merge_reps_by_gap
  └─ _split_tap_reps_by_peaks   (TAP only, when too few reps after merge)
```

##### Operator: `tkeo`

Discrete **Teager–Kaiser Energy Operator** on samples \(n = 1 \ldots N-2\):

\(\psi[n] = x[n]^2 - x[n-1]\,x[n+1]\)

First and last samples are **0**. All downstream use **`abs(psi)`**.

##### Main path: `tkeo_activity_mask`

Returns `(active, psi_smooth)` where **`psi_smooth`** is **`abs(tkeo(x))`** convolved with a **moving average** of length **`max(3, round(0.05 * Fs))`** (~**50 ms** at 2048 Hz). `detect_reps_tkeo` uses **`psi_smooth`** as per-rep **energy** scores.

**Baseline window for statistics:** **`_resolve_detection_baseline_window`** uses the **green baseline** `(i0, i1)` when it spans enough samples (≥ **10** for this function); otherwise the first **`frac = 5%`** of the trial (with a minimum length). Statistics are computed **only on that interval**, not on the whole trace.

| Step | Rule |
|------|------|
| **TKEO mask** | On `psi_smooth[i0:i1]`: **median** \(\mu\), **MAD**, \(\sigma = 1.4826 \times \mathrm{MAD}\). If \(\sigma\) is tiny, fall back to **`0.1 * std(psi_smooth)`** over the **full** trace. **`tkeo_mask = psi_smooth > (μ + k·σ)`**. |
| **Amplitude mask** | Smooth **`abs(x)`** with MA length **30 ms** (`TAP`) or **50 ms** (other). Baseline **median** on `[i0,i1)`. Range ≈ **P99** of smoothed \(\|x\|\) minus that baseline. **`amp_mask`**: above **`amp_base + frac * range`** with **`frac`** = **0.50** (`TAP`), **0.35** (`HOLD`), **0.45** (`MVC`). |
| **Seed and fill** | **Dilate** `tkeo_mask` by **~25 ms** (`round(0.025 * Fs)`). Label connected components of **`amp_mask`**; keep a component only if it **intersects** the dilated TKEO mask. **`active = tkeo_mask OR amp_seeded`**. |

If the trial has **fewer than 10 samples**, the mask is all false.

**Intent:** TKEO highlights **transients**; amplitude **fills sustained plateaus** that touch TKEO, without linking distant low-force regions that never had a TKEO hit.

##### Orchestration: `detect_reps_tkeo`

1. If **`max(sig) < abs(min(sig))`**, flip sign so the main excursion is positive. Near-zero signal → **no reps**.
2. Build **`active`** via **`tkeo_activity_mask`** (with **`task_type`** and **`k`**).
3. **Morphology on `active`:**
   - **Binary closing** with gap length **`gap_s` × `Fs`** samples, where **`gap_s`** is **0.05** (`TAP`), **0.30** (`HOLD`), **0.40** (`MVC`); if `task_type` is not in that map, the code uses **`DETECT_PARAMS[task].gap_s`** (same table as the threshold method).
   - **Binary opening** with minimum duration **`DETECT_PARAMS[task].min_dur_s`** (**0.10** / **3.00** / **0.50** s for TAP / HOLD / MVC).
4. **Fallback:** if the mask is **empty** after morphology, or **`_mask_to_reps`** returns nothing → **`tkeo_onset_offset`** (single global onset/offset); see below.
5. Each connected **`True`** run → one rep **`[start, end]`**; **score** = mean **`psi_smooth`** on that interval.
6. **`_merge_reps_by_gap`**: merge neighbors if gap ≤ **0.20** s (`TAP`), **0.75** s (`HOLD`), **1.00** s (`MVC`).
7. **`TAP` only:** if fewer reps than expected (**`N_DETECT['TAP']` = 5**), **`_split_tap_reps_by_peaks`** may split wide regions (e.g. peak distance ≥ **0.60** s, valley cuts ≥ **0.40** s between kept peaks).
8. If **more** reps than expected (**`n_reps`** from task: TAP **5**, HOLD **1**, MVC **2**), keep the **`n_reps`** intervals with **highest** mean energy, then sort by onset.

##### Fallback: `tkeo_onset_offset`

Used only when the hybrid mask yields **no** usable segments. Same **`|TKEO|`** and **~50 ms** smooth. Threshold on the baseline window uses **mean + k·std** (not median/MAD). **Onset** = first index where **`psi_smooth` stays above threshold for 80 ms**; **offset** = last such run (scan backward). Minimum baseline samples for window resolution: **5** (via `_resolve_detection_baseline_window`).

##### Practical notes

- **Threshold** is simpler and easier to interpret.
- **TKEO** emphasizes **edges** and combines them with **amplitude** so plateaus are included when they adjoin TKEO activity.
- On the current `DEX_007_review.json` benchmark, **Threshold** and **TKEO** both matched the reviewed rep counts on all 26 trials; **Threshold** still tracked the reviewed boundaries more closely than **TKEO**.

The module also defines **`TKEO_MIN_ONSET_DISTANCE_S`**, which is **not** referenced by the current TKEO pipeline (reserved / legacy).



## QC plots: `dex_check_trials.py`

[`dex_check_trials.py`](dex_check_trials.py) is a matplotlib script that reads the same stem’s **`_trials.pkl`** and optionally **`_review.json`** for quick visual QC.

### Configuration (top of script)

- **`SUBJECT_NUMBER`** — subject id used to resolve output files under `cleanTrialData/`. The script prefers an existing `DEXnnn_trials.pkl`, then `DEX_nnn_trials.pkl`, then falls back to matching `*_review.json`, and finally defaults to compact `DEXnnn`.
- **`SUBJECT_PREFIX`** — default `DEX`.
- **`DEFAULT_FS_FALLBACK`** — **2048** Hz. Used only when turning review JSON **rep boundaries** (stored in **samples**) into **seconds** for review summary plots. Plots built from the pickle use each row’s own **`Fs`**.
- **`PLOT_SCALES`** — `['raw']` and/or `['normalized']` for concatenated force / EMG / cue figures.
- **`PLOT_REVIEW_JSON`** — if `True`, loads the review JSON and draws duration summary figures from it.

### How it uses `<STEM>_review.json`

1. **`load_review_tables(REVIEW_JSON)`** loads the JSON and builds two tables:
   - **Trial-level**: raw trial index, task, finger/level labels, rep count, baseline window (s), pre/post (ms), detection method, etc.
   - **Rep-level**: each `[onset_sample, offset_sample]` pair converted to `Start_s`, `End_s`, `Duration_s` using **`DEFAULT_FS_FALLBACK`**.
2. **`plot_review_json_qc(...)`** (when `PLOT_REVIEW_JSON` is on and the file exists) prints a small trial summary and shows one combined summary figure:
   - top: TAP duration by instructed finger with 10/30/60% bars
   - bottom-left: MVC duration by instructed finger
   - bottom-right: HOLD duration by instructed finger

Force / EMG / CUE **waveform** plots use **`df_trials`** from **`*_trials.pkl`**, not the JSON directly.

The concatenated EMG + CUE overview derives the EMG channel count from the pickle rows, so subjects without EMG data simply omit the EMG subplots (and the figure is skipped entirely when a task type has neither EMG nor CUE).

### Run

```bash
python dex_check_trials.py
```

Requires **Python 3** with **numpy**, **pandas**, and **matplotlib**. Run from the repo root (or any cwd where `cleanTrialData/` resolves as expected relative to the script’s directory).

`dex_check_trials.py` resolves files relative to its own script directory, not the shell working directory.

### Producing the files

Use [`dex_data_annotator.py`](dex_data_annotator.py): open the folder containing `matData/*.mat`, select the subject stem from the detected `.mat` filenames, annotate trials, then **Save** to write matching `<STEM>_review.json` and `<STEM>_trials.pkl` into `cleanTrialData/`.
