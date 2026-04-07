# Dexteritometer annotator

Tools for reviewing Dexteritometer recordings exported to MATLAB v7.3 (`.mat`), annotating repetition onsets/offsets, and quality-checking the resulting trial table.

## GUI overview

Startup view:

![Annotator startup view](imgs/1.png)

Annotation workspace:

![Annotator workspace view](imgs/2.png)

Outputs live under `cleanTrialData/` next to the chosen subject stem (the `.mat` filename without extension, e.g. `DEX_007` for `matData/DEX_007.mat`):

| File | Role |
|------|------|
| `<STEM>_review.json` | Per-raw-trial review state: baselines, rep sample ranges, task metadata, processing options. Written by `dex_data_annotator.py` when you save. |
| `<STEM>_trials.pkl` | Pandas `DataFrame`, one row per **repetition** (`Rep`), with cut windows of Force / EMG / CUE. Built on save from the same review data. |

---

## Trial table (`*_trials.pkl`)

The pickle is a single pandas `DataFrame` (e.g. `cleanTrialData/DEX_007_trials.pkl` for subject 7 with stem `DEX_007`). The screenshot below shows the typical layout for a full session: **92 rows × 11 columns** when every repetition is exported (26 raw trials × TAP/MVC/HOLD structure).

![Overview of the trials DataFrame (example: DEX_007)](imgs/df.png)

### Columns

| Column | Meaning |
|--------|---------|
| `Trial` | 1-based index of the **raw** trial in the `.mat` file (`data[k]`). |
| `Task` | Task label from the recording, e.g. `R3_TAP_30`, `R1_HOLD_10`, `ALL5_MVC`. |
| `Rep` | Repetition index within that raw trial (1, 2, …). |
| `Finger` | Instructed finger as a number (`1`–`5`) or `NaN` for `ALL5` tasks. |
| `Level` | Target level (e.g. MVC / TAP % level) as stored in review. |
| `TaskType` | Coarse type: `MVC`, `TAP`, or `HOLD`. |
| `HasRep` | `True` for rows that correspond to a detected rep (normal export path). |
| `Force` | `numpy` array, shape `(10, T)`: force channels (e.g. R1–R5, L1–L5), baseline-corrected, band-limited as in the annotator, **cut** to the rep window ± pre/post. |
| `EMG` | `numpy` array, shape `(4, T)`: EMG channels, processed and baseline-corrected, same time window. |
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

EMG uses a separate preprocessing path for export/visualization:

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

#### TKEO method

The second method uses a **Teager-Kaiser Energy Operator (TKEO)** seeded activity mask:

`psi[x_n] = x_n^2 - x_{n-1} x_{n+1}`

Workflow:

1. apply TKEO to the instructed-force signal
2. rectify with `abs(...)`
3. smooth with a moving average of about **50 ms**
4. estimate baseline from the user-selected **green baseline region** when valid; otherwise fall back to the first **5%** of the signal
5. build a TKEO activity mask with threshold

`psi_smooth > median_baseline + k * sigma`

where `sigma = 1.4826 * MAD`

In parallel, the method also builds a conservative **force-amplitude mask** from a smoothed absolute force trace, using the **same selected baseline region** for its amplitude baseline. The amplitude gate is task-aware and stricter for `TAP`, and amplitude **components** are only kept when they touch a nearby TKEO seed. The final mask is:

`active = tkeo_mask OR tkeo_seeded_amplitude_mask`

Then task-aware post-processing is applied:

- lighter binary closing to avoid bridging long quiet gaps
- gap-based merging between neighboring active regions
- for `TAP`, a final peak/valley split pass is used when a broad TKEO region still contains multiple taps

If the activity mask ends up empty, the code falls back to a simpler TKEO onset/offset scan using the first sustained threshold crossing as onset and the last sustained threshold crossing as offset.

In practice:

- **Threshold** is simpler and easier to interpret
- **TKEO** is more sensitive to transitions and can help when the onset/offset is clearer in force-energy than in force amplitude alone
- on the current `DEX_007_review.json` benchmark, **Threshold** and **TKEO** both matched the reviewed rep counts on all 26 trials
- **Threshold** still tracked the reviewed boundaries more closely than **TKEO**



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

### Run

```bash
python dex_check_trials.py
```

Requires **Python 3** with **numpy**, **pandas**, and **matplotlib**. Run from the repo root (or any cwd where `cleanTrialData/` resolves as expected relative to the script’s directory).

`dex_check_trials.py` resolves files relative to its own script directory, not the shell working directory.

### Producing the files

Use [`dex_data_annotator.py`](dex_data_annotator.py): open the folder containing `matData/*.mat`, select the subject stem from the detected `.mat` filenames, annotate trials, then **Save** to write matching `<STEM>_review.json` and `<STEM>_trials.pkl` into `cleanTrialData/`.
