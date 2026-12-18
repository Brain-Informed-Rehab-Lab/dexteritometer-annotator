#%% Cell 0 – plot_trial_Dex.py
#
# Dexteritometer subject trial plots
#
# Loads cleanTrialData/<SUBJECT_CODE>_trials.pkl produced by mat2trial_Dex.py.
# Review JSON rep bounds (samples) are converted with DEFAULT_FS_FALLBACK (Hz).
# ═══════════════════════════════════════════════════════════════════════════════
#%% Cell 1 – Imports
# ═══════════════════════════════════════════════════════════════════════════════
import json
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

# ═══════════════════════════════════════════════════════════════════════════════
#%% Cell 2 – Configuration
# ═══════════════════════════════════════════════════════════════════════════════
SUBJECT_NUMBER = 7
SUBJECT_PREFIX = 'DEX'
OUTPUT_DIRNAME = 'cleanTrialData'
# Fixed device rate: review JSON uses sample indices; pickle rows carry their own Fs for plots.
DEFAULT_FS_FALLBACK = 2048.0

# Plot options:
#   ['raw']                 -> QC view, preserves offsets/amplitude differences
#   ['normalized']          -> shape comparison across trials
#   ['raw', 'normalized']   -> create both figures
PLOT_SCALES = ['raw']

TASK_TYPES = ['MVC', 'TAP', 'HOLD']

PLOT_REVIEW_JSON = True
REVIEW_OVERVIEW_FIGSIZE = (16, 9)
REVIEW_COMPARISON_FIGSIZE = (16, 4.8)
REVIEW_DOT_ALPHA = 0.7
REVIEW_DOT_SIZE = 28
REVIEW_JITTER = 0.08
REVIEW_TASK_COLORS = {
    'MVC': '#55A868',
    'TAP': '#4C72B0',
    'HOLD': '#DD8452',
}
LEVEL_COLORS = {
    '10%': '#4C72B0',
    '30%': '#DD8452',
    '60%': '#55A868',
}
LEVEL_SHADE_AMOUNT = {
    '10%': 0.55,
    '30%': 0.28,
    '60%': 0.00,
}
FINGER_COLORS = {
    'R1': '#0077BB',
    'R2': '#EE7733',
    'R3': '#009988',
    'R4': '#CC3311',
    'R5': '#AA3377',
    'ALL5': '#666666',
}

FORCE_CHANNEL_COUNT = 5
FORCE_LABEL_PREFIX = 'R'
FORCE_COLORS = plt.cm.tab10.colors
FORCE_FIGSIZE = (16, 8)
FORCE_MAX_FIG_HEIGHT = 8.0

EMG_CHANNEL_COUNT = 4
EMG_LABEL_PREFIX = 'EMG'
EMG_COLORS = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red']

CUE_ROW_COUNT = 2
CUE_LABELS = ['Performed', 'Desired']
CUE_COLORS = ['tab:purple', 'tab:cyan']

EMG_FIG_WIDTH = 16
EMG_FIG_HEIGHT_PER_ROW = 2.2
EMG_MAX_FIG_HEIGHT = 8.5

AUTO_FIT_TO_SCREEN = True
SCREEN_FRACTION = 0.9

TRACE_LINEWIDTH = 1.2
HIGHLIGHT_LINEWIDTH = 2.8
GRID_ALPHA = 0.25
AXIS_FONT_SIZE = 9
TITLE_FONT_SIZE = 12
TITLE_FONT_WEIGHT = 'bold'

BORDER_COLOR = 'grey'
BORDER_LINESTYLE = '--'
BORDER_LINEWIDTH = 0.7
BORDER_ALPHA = 0.6
TRIAL_LABEL_X_OFFSET_FRACTION = 0.05
TRIAL_LABEL_FONT_SIZE = 7
TRIAL_LABEL_COLOR = 'dimgrey'


def format_subject_code(subject_number: int | str, prefix: str = SUBJECT_PREFIX) -> str:
    """Format subject number as, e.g., DEX007 (compact stem, no underscore)."""
    return f'{prefix}{int(subject_number):03d}'


def subject_code_stem_candidates(subject_number: int | str, prefix: str = SUBJECT_PREFIX) -> list[str]:
    """Stems matching dex_data_annotator: .mat filename stem, often DEX007 or DEX_007."""
    n = int(subject_number)
    return [f'{prefix}{n:03d}', f'{prefix}_{n:03d}']


def resolve_subject_code_for_outputs(
    subject_number: int | str, save_dir: Path, prefix: str = SUBJECT_PREFIX
) -> str:
    """Prefer existing outputs for the subject stem, otherwise default to compact DEXnnn."""
    stems = subject_code_stem_candidates(subject_number, prefix)
    for stem in stems:
        if (save_dir / f'{stem}_trials.pkl').exists():
            return stem
    for stem in stems:
        if (save_dir / f'{stem}_review.json').exists():
            return stem
    return stems[0]


try:
    PROJECT_ROOT = Path(__file__).resolve().parent
except NameError:
    PROJECT_ROOT = Path.cwd()

SAVE_DIR = PROJECT_ROOT / OUTPUT_DIRNAME
SUBJECT_CODE = resolve_subject_code_for_outputs(SUBJECT_NUMBER, SAVE_DIR)
REVIEW_JSON = SAVE_DIR / f'{SUBJECT_CODE}_review.json'
TRIALS_PKL = SAVE_DIR / f'{SUBJECT_CODE}_trials.pkl'

VALID_PLOT_SCALES = {'raw', 'normalized'}
invalid_scales = [scale for scale in PLOT_SCALES if scale not in VALID_PLOT_SCALES]
if invalid_scales:
    raise ValueError(
        f'Invalid PLOT_SCALES: {invalid_scales}. '
        "Use any of ['raw', 'normalized']."
    )

print(f'Subject: {SUBJECT_CODE}')
print(f'Review JSON: {REVIEW_JSON}')
print(f'Data: {TRIALS_PKL}')
print(f'Plot scales: {PLOT_SCALES}')


def compute_channel_max(df: pd.DataFrame, column: str, n_rows: int) -> np.ndarray:
    """Return per-row absolute maxima for a 2D signal stored in df[column]."""
    row_max = np.zeros(n_rows)
    for _, row in df.iterrows():
        data = row[column]
        if data is None or data.ndim != 2 or data.shape[1] == 0:
            continue
        data = data[:n_rows, :]
        for idx in range(n_rows):
            row_max[idx] = max(row_max[idx], np.nanmax(np.abs(data[idx])))
    row_max[row_max < 1e-12] = 1.0
    return row_max


def scale_factors(df: pd.DataFrame, column: str, n_rows: int, plot_scale: str) -> np.ndarray:
    """Return 1s for raw plots or per-row maxima for normalized plots."""
    if plot_scale == 'raw':
        return np.ones(n_rows)
    return compute_channel_max(df, column, n_rows)


def fit_figure_to_screen(fig: plt.Figure) -> None:
    """Shrink figure to the available screen size when possible."""
    if not AUTO_FIT_TO_SCREEN:
        return

    manager = getattr(fig.canvas, 'manager', None)
    window = getattr(manager, 'window', None)
    if window is None:
        return

    screen_w_px = None
    screen_h_px = None

    try:
        screen_w_px = window.winfo_screenwidth()
        screen_h_px = window.winfo_screenheight()
    except Exception:
        pass

    if screen_w_px is None or screen_h_px is None:
        try:
            geometry = window.screen().availableGeometry()
            screen_w_px = geometry.width()
            screen_h_px = geometry.height()
        except Exception:
            return

    dpi = fig.get_dpi()
    max_w_in = SCREEN_FRACTION * screen_w_px / dpi
    max_h_in = SCREEN_FRACTION * screen_h_px / dpi
    fig_w_in, fig_h_in = fig.get_size_inches()
    fig.set_size_inches(min(fig_w_in, max_w_in), min(fig_h_in, max_h_in), forward=True)


def level_to_pct(level) -> float:
    """Return a numeric percentage-like level for plotting."""
    if isinstance(level, str) and level.upper() == 'MVC':
        return 100.0
    try:
        return float(level)
    except (TypeError, ValueError):
        return np.nan


def label_finger(finger) -> str:
    """Format finger labels consistently."""
    if finger is None or (isinstance(finger, float) and np.isnan(finger)):
        return 'ALL5'
    return f'R{int(finger)}'


def label_level(level) -> str:
    """Format task level for display."""
    level_pct = level_to_pct(level)
    if np.isfinite(level_pct):
        return f'{int(level_pct)}%'
    return str(level)


def mean_ci_halfwidth(values: np.ndarray) -> float:
    """Approximate 95% CI half-width using the SEM."""
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals)]
    if vals.size <= 1:
        return 0.0
    return 1.96 * vals.std(ddof=1) / np.sqrt(vals.size)


def blend_with_white(color: str, amount: float) -> tuple[float, float, float]:
    """Lighten a color by blending it with white."""
    rgb = np.asarray(mcolors.to_rgb(color), dtype=float)
    amount = float(np.clip(amount, 0.0, 1.0))
    return tuple(rgb * (1.0 - amount) + amount)


def load_review_tables(review_json_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Flatten review JSON into trial-level and rep-level tables."""
    if not review_json_path.exists():
        return pd.DataFrame(), pd.DataFrame()

    with open(review_json_path) as fh:
        review_raw = json.load(fh)

    trial_rows = []
    rep_rows = []
    fs = float(DEFAULT_FS_FALLBACK)

    for trial_key in sorted(review_raw, key=lambda x: int(x)):
        raw_trial = int(trial_key) + 1
        record = review_raw[trial_key]
        proc = record.get('processing', {})

        reps = record.get('reps', [])
        task_type = record.get('task_type', 'Unknown')
        finger_label = label_finger(record.get('finger'))
        level_label = label_level(record.get('level'))
        method_label = proc.get('detection_method_label', proc.get('detection_method', 'unknown'))

        trial_rows.append(dict(
            RawTrial=raw_trial,
            Task=record.get('task', f'Trial {raw_trial}'),
            TaskType=task_type,
            Finger=record.get('finger'),
            FingerLabel=finger_label,
            Level=record.get('level'),
            LevelPct=level_to_pct(record.get('level')),
            LevelLabel=level_label,
            RepCount=len(reps),
            BaselineStart_s=float(record.get('bsl_start', np.nan)),
            BaselineEnd_s=float(record.get('bsl_end', np.nan)),
            Pre_ms=float(record.get('pre_ms', np.nan)),
            Post_ms=float(record.get('post_ms', np.nan)),
            Method=method_label,
            Fs=fs,
        ))

        for rep_idx, rep in enumerate(reps, start=1):
            start_s = rep[0] / fs
            end_s = rep[1] / fs
            rep_rows.append(dict(
                RawTrial=raw_trial,
                Task=record.get('task', f'Trial {raw_trial}'),
                TaskType=task_type,
                FingerLabel=finger_label,
                LevelPct=level_to_pct(record.get('level')),
                LevelLabel=level_label,
                Rep=rep_idx,
                Start_s=start_s,
                End_s=end_s,
                Duration_s=max(0.0, end_s - start_s),
                Fs=fs,
                Method=method_label,
            ))

    df_review_trials = pd.DataFrame(trial_rows).sort_values('RawTrial').reset_index(drop=True)
    df_review_reps = pd.DataFrame(rep_rows).sort_values(['RawTrial', 'Rep']).reset_index(drop=True)
    return df_review_trials, df_review_reps


def add_bar_ci_with_dots(
    ax: plt.Axes,
    df: pd.DataFrame,
    group_col: str,
    value_col: str,
    title: str,
    ylabel: str,
    order: list[str] | None = None,
    color_map: dict[str, str] | None = None,
) -> None:
    """Draw bar means with 95% CI and overlay raw observations."""
    if df.empty:
        ax.text(0.5, 0.5, 'No data', ha='center', va='center', transform=ax.transAxes)
        ax.set_axis_off()
        return

    grouped = df.groupby(group_col)[value_col]
    if order is None:
        order = list(grouped.size().sort_index().index)
    order = [item for item in order if item in grouped.groups]

    means = [grouped.get_group(item).mean() for item in order]
    cis = [mean_ci_halfwidth(grouped.get_group(item).to_numpy()) for item in order]
    colors = [
        color_map.get(item, '#4C72B0') if color_map is not None else '#4C72B0'
        for item in order
    ]

    x = np.arange(len(order))
    ax.bar(x, means, yerr=cis, capsize=4, color=colors, alpha=0.75, edgecolor='none')

    rng = np.random.default_rng(7)
    for idx, item in enumerate(order):
        values = grouped.get_group(item).to_numpy()
        jitter = rng.uniform(-REVIEW_JITTER, REVIEW_JITTER, size=len(values))
        ax.scatter(
            np.full(len(values), idx) + jitter,
            values,
            s=REVIEW_DOT_SIZE,
            alpha=REVIEW_DOT_ALPHA,
            color='#222222',
            zorder=3,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(order)
    ax.set_title(title, fontsize=TITLE_FONT_SIZE, fontweight=TITLE_FONT_WEIGHT)
    ax.set_ylabel(ylabel, fontsize=AXIS_FONT_SIZE)
    ax.grid(True, axis='y', alpha=GRID_ALPHA)


def add_grouped_bar_ci_with_dots(
    ax: plt.Axes,
    df: pd.DataFrame,
    x_groups: list[str],
    hue_order: list[str],
    x_col: str,
    hue_col: str,
    value_col: str,
    base_color_map: dict[str, str],
    title: str,
    ylabel: str,
) -> None:
    """Draw grouped mean±CI bars with raw-dot overlays."""
    if df.empty:
        ax.text(0.5, 0.5, 'No data', ha='center', va='center', transform=ax.transAxes)
        ax.set_axis_off()
        return

    x = np.arange(len(x_groups))
    n_hue = max(1, len(hue_order))
    bar_width = 0.78 / n_hue
    rng = np.random.default_rng(19)

    for hue_idx, hue_value in enumerate(hue_order):
        offset = (hue_idx - (n_hue - 1) / 2.0) * bar_width
        xs = x + offset
        means = []
        cis = []

        for x_group in x_groups:
            sub = df[(df[x_col] == x_group) & (df[hue_col] == hue_value)][value_col].to_numpy(dtype=float)
            sub = sub[np.isfinite(sub)]
            if sub.size == 0:
                means.append(np.nan)
                cis.append(np.nan)
            else:
                means.append(sub.mean())
                cis.append(mean_ci_halfwidth(sub))

        for x_group, x_pos, mean, ci in zip(x_groups, xs, means, cis):
            if not np.isfinite(mean):
                continue
            base_color = base_color_map.get(x_group, '#4C72B0')
            bar_color = blend_with_white(base_color, LEVEL_SHADE_AMOUNT.get(hue_value, 0.0))
            ax.bar(
                x_pos,
                mean,
                yerr=ci if np.isfinite(ci) else None,
                width=bar_width * 0.92,
                capsize=4,
                color=bar_color,
                alpha=0.78,
                edgecolor='none',
                zorder=2,
            )

        for x_group, x_pos in zip(x_groups, xs):
            vals = df[(df[x_col] == x_group) & (df[hue_col] == hue_value)][value_col].to_numpy(dtype=float)
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                continue
            jitter = rng.uniform(-bar_width * 0.18, bar_width * 0.18, size=len(vals))
            ax.scatter(
                np.full(len(vals), x_pos) + jitter,
                vals,
                s=REVIEW_DOT_SIZE,
                alpha=REVIEW_DOT_ALPHA,
                color='#222222',
                zorder=3,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(x_groups)
    ax.set_title(title, fontsize=TITLE_FONT_SIZE, fontweight=TITLE_FONT_WEIGHT)
    ax.set_ylabel(ylabel, fontsize=AXIS_FONT_SIZE)
    ax.grid(True, axis='y', alpha=GRID_ALPHA)
    legend_base = FINGER_COLORS.get('R1', '#4C72B0')
    handles = [
        Patch(
            facecolor=blend_with_white(legend_base, LEVEL_SHADE_AMOUNT.get(h, 0.0)),
            label=h,
            alpha=0.78,
        )
        for h in hue_order
    ]
    if handles:
        ax.legend(handles=handles, title='Level', loc='upper right', frameon=False)


def plot_review_json_qc(
    df_review_trials: pd.DataFrame,
    df_review_reps: pd.DataFrame,
    subject_code: str,
) -> None:
    """Plot simple rep-duration summaries from the review JSON."""
    if df_review_trials.empty or df_review_reps.empty:
        return

    print(f'\nReview trials: {df_review_trials.shape[0]}')
    print(f'Review reps: {df_review_reps.shape[0]}')
    print(
        df_review_trials[
            ['RawTrial', 'Task', 'TaskType', 'FingerLabel', 'LevelLabel', 'RepCount', 'Method']
        ].to_string(index=False)
    )

    tap = df_review_reps[df_review_reps['TaskType'] == 'TAP'].copy()
    mvc = df_review_reps[df_review_reps['TaskType'] == 'MVC'].copy()
    hold = df_review_reps[df_review_reps['TaskType'] == 'HOLD'].copy()

    tap_fingers = [f'R{i}' for i in range(1, 6)]
    tap_levels = [label for label in ['10%', '30%', '60%'] if label in set(tap['LevelLabel'])]
    mvc_fingers = [label for label in [f'R{i}' for i in range(1, 6)] + ['ALL5'] if label in set(mvc['FingerLabel'])]
    hold_fingers = [label for label in [f'R{i}' for i in range(1, 6)] if label in set(hold['FingerLabel'])]

    fig = plt.figure(figsize=(16, 8.4), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0])
    ax_tap = fig.add_subplot(gs[0, :])
    ax_mvc = fig.add_subplot(gs[1, 0])
    ax_hold = fig.add_subplot(gs[1, 1])
    fit_figure_to_screen(fig)
    fig.suptitle(
        f'{subject_code} review duration summaries',
        fontsize=TITLE_FONT_SIZE,
        fontweight=TITLE_FONT_WEIGHT,
    )
    add_grouped_bar_ci_with_dots(
        ax_tap,
        tap,
        x_groups=tap_fingers,
        hue_order=tap_levels,
        x_col='FingerLabel',
        hue_col='LevelLabel',
        value_col='Duration_s',
        base_color_map=FINGER_COLORS,
        title='TAP duration by instructed finger and level',
        ylabel='Duration (s)',
    )
    add_bar_ci_with_dots(
        ax_mvc,
        mvc,
        group_col='FingerLabel',
        value_col='Duration_s',
        order=mvc_fingers,
        color_map=FINGER_COLORS,
        title='MVC duration by instructed finger',
        ylabel='Duration (s)',
    )
    add_bar_ci_with_dots(
        ax_hold,
        group_col='FingerLabel',
        df=hold,
        value_col='Duration_s',
        order=hold_fingers,
        color_map=FINGER_COLORS,
        title='HOLD duration by instructed finger',
        ylabel='Duration (s)',
    )
    plt.show()


# ═══════════════════════════════════════════════════════════════════════════════
#%% Cell 3 – Load review JSON
# ═══════════════════════════════════════════════════════════════════════════════

df_review_trials, df_review_reps = load_review_tables(REVIEW_JSON)

if PLOT_REVIEW_JSON:
    if df_review_trials.empty:
        print(f'No review JSON found at {REVIEW_JSON}')
    else:
        plot_review_json_qc(df_review_trials, df_review_reps, SUBJECT_CODE)


# ═══════════════════════════════════════════════════════════════════════════════
#%% Cell 4 – Load df_trials
# ═══════════════════════════════════════════════════════════════════════════════

df_trials = None
if not TRIALS_PKL.exists():
    print(f'Input trial file not found: {TRIALS_PKL}')
    for stem in subject_code_stem_candidates(SUBJECT_NUMBER)[1:]:
        print(f'  Also checked: {SAVE_DIR / f"{stem}_trials.pkl"}')
else:
    with open(TRIALS_PKL, 'rb') as fh:
        df_trials = pickle.load(fh)

if df_trials is not None:
    print(f'df_trials: {df_trials.shape[0]} rows × {df_trials.shape[1]} cols\n')
    print(df_trials[['Task', 'Trial', 'Rep', 'Finger', 'Level', 'TaskType', 'Fs']].to_string(index=False))
    if not df_trials.empty:
        print('\nForce shape of first row:', df_trials.iloc[0]['Force'].shape)


# ═══════════════════════════════════════════════════════════════════════════════
#%% Cell 5 – Concatenated trial overview (MVC / TAP / HOLD)
# ═══════════════════════════════════════════════════════════════════════════════
#
# One figure per TaskType.  Right-hand channels R1–R5 stacked vertically.
# Trials concatenated end-to-end, separated by vertical lines with trial labels.
# Each channel can be plotted raw or normalised by its global max across trials.
if df_trials is not None and not df_trials.empty:
    for plot_scale in PLOT_SCALES:
        for ttype in TASK_TYPES:
            sub = df_trials[df_trials['TaskType'] == ttype].reset_index(drop=True)
            if sub.empty:
                continue

            n_ch = FORCE_CHANNEL_COUNT
            Fs   = float(sub.iloc[0]['Fs'])
            ch_max = scale_factors(sub, 'Force', n_ch, plot_scale)

            # ── concatenate & record boundaries ──
            concat = [np.empty((0,)) for _ in range(n_ch)]
            borders = []                          # (sample_idx, trial_name)
            segments = []                         # per-trial metadata for highlighting
            cursor = 0

            for _, row in sub.iterrows():
                F = row['Force'][:n_ch, :]
                n_samp = F.shape[1]
                borders.append((cursor, row['Task']))
                segments.append(dict(
                    start=cursor,
                    stop=cursor + n_samp,
                    finger=int(row['Finger']) if pd.notna(row['Finger']) else None,
                ))
                for ch in range(n_ch):
                    concat[ch] = np.concatenate([concat[ch], F[ch] / ch_max[ch]])
                cursor += n_samp

            total_samples = cursor
            t = np.arange(total_samples) / Fs     # time axis (s)

            # ── plot ──
            fig, axes = plt.subplots(n_ch, 1, figsize=FORCE_FIGSIZE, sharex=True,
                                     constrained_layout=True)
            force_fig_width, force_fig_height = FORCE_FIGSIZE
            fig.set_size_inches(force_fig_width, min(force_fig_height, FORCE_MAX_FIG_HEIGHT), forward=True)
            fit_figure_to_screen(fig)
            fig.suptitle(f'{ttype} trials  –  Right-hand force ({plot_scale})',
                         fontsize=TITLE_FONT_SIZE, fontweight=TITLE_FONT_WEIGHT)

            for ch in range(n_ch):
                ax = axes[ch]
                color = FORCE_COLORS[ch % len(FORCE_COLORS)]
                ax.plot(t, concat[ch], lw=TRACE_LINEWIDTH, color=color, alpha=0.8)

                for seg in segments:
                    if seg['finger'] != ch + 1:
                        continue
                    start = seg['start']
                    stop = seg['stop']
                    ax.plot(
                        t[start:stop],
                        concat[ch][start:stop],
                        lw=HIGHLIGHT_LINEWIDTH,
                        color=color,
                        alpha=1.0,
                        zorder=3,
                    )

                ax.set_ylabel(f'{FORCE_LABEL_PREFIX}{ch + 1}',
                              fontsize=AXIS_FONT_SIZE, rotation=0, labelpad=20)
                ax.grid(True, alpha=GRID_ALPHA)

                # trial separator lines & labels
                for idx, (samp, name) in enumerate(borders):
                    ts = samp / Fs
                    ax.axvline(ts, color=BORDER_COLOR, ls=BORDER_LINESTYLE,
                               lw=BORDER_LINEWIDTH, alpha=BORDER_ALPHA)
                    if ch == 0:                  # label only on top subplot
                        ax.text(ts + TRIAL_LABEL_X_OFFSET_FRACTION * (total_samples / Fs / len(borders)),
                                1.0, name, rotation=90, fontsize=TRIAL_LABEL_FONT_SIZE,
                                va='bottom', ha='left', color=TRIAL_LABEL_COLOR,
                                transform=ax.get_xaxis_transform())

            axes[-1].set_xlabel('Time (s)', fontsize=AXIS_FONT_SIZE)
            plt.show()


# ═══════════════════════════════════════════════════════════════════════════════
#%% Cell 6 – Concatenated EMG + CUE overview (MVC / TAP / HOLD)
# ═══════════════════════════════════════════════════════════════════════════════
#
# One figure per TaskType.
# Top subplots: EMG channels (raw or normalised per channel); skipped when the
# subject has no EMG data (new-format recordings have no EMG adapter).
# Bottom subplot: performed + desired CUE overlaid with a legend when available.
if df_trials is not None and not df_trials.empty:
    for plot_scale in PLOT_SCALES:
        for ttype in TASK_TYPES:
            sub = df_trials[df_trials['TaskType'] == ttype].reset_index(drop=True)
            if sub.empty:
                continue

            # EMG channel count comes from the data (0 for new-format
            # subjects whose recordings have no EMG adapter).
            n_emg = max(
                (row['EMG'].shape[0] for _, row in sub.iterrows()
                 if row['EMG'] is not None),
                default=0,
            )
            n_cue = CUE_ROW_COUNT
            Fs    = float(sub.iloc[0]['Fs'])

            # ── check if any CUE data exists ──
            has_cue = any(
                row['CUE'] is not None and row['CUE'].ndim == 2 and row['CUE'].shape[1] > 0
                for _, row in sub.iterrows()
            )
            n_rows_plot = n_emg + (1 if has_cue else 0)
            if n_rows_plot == 0:
                # No EMG and no CUE for this task type — nothing to plot.
                continue

            emg_max = scale_factors(sub, 'EMG', n_emg, plot_scale)
            cue_max = scale_factors(sub, 'CUE', n_cue, plot_scale) if has_cue else np.ones(n_cue)

            # ── concatenate & record boundaries ──
            concat_emg = [np.empty((0,)) for _ in range(n_emg)]
            concat_cue = [np.empty((0,)) for _ in range(n_cue)]
            borders    = []
            cursor     = 0

            for _, row in sub.iterrows():
                if row['EMG'] is not None:
                    E = row['EMG'][:n_emg, :]
                    n_samp = E.shape[1]
                else:
                    # Row without EMG (new-format subject): keep the shared
                    # timeline via the force length and pad with NaN.
                    n_samp = row['Force'].shape[1]
                    E = np.full((n_emg, n_samp), np.nan)
                borders.append((cursor, row['Task']))
                for ch in range(n_emg):
                    concat_emg[ch] = np.concatenate([concat_emg[ch], E[ch] / emg_max[ch]])
                if has_cue:
                    if row['CUE'] is not None and row['CUE'].shape[1] > 0:
                        C = row['CUE'][:n_cue, :]
                        for cr in range(n_cue):
                            seg = C[cr, :n_samp] / cue_max[cr]
                            concat_cue[cr] = np.concatenate([concat_cue[cr], seg])
                    else:
                        for cr in range(n_cue):
                            concat_cue[cr] = np.concatenate([concat_cue[cr],
                                                             np.full(n_samp, np.nan)])
                cursor += n_samp

            total_samples = cursor
            t = np.arange(total_samples) / Fs

            # ── plot ──
            emg_fig_height = min(EMG_FIG_HEIGHT_PER_ROW * n_rows_plot, EMG_MAX_FIG_HEIGHT)
            fig, axes = plt.subplots(n_rows_plot, 1,
                                     figsize=(EMG_FIG_WIDTH, emg_fig_height),
                                     sharex=True, constrained_layout=True)
            fit_figure_to_screen(fig)
            sig_label = ('EMG & CUE' if (n_emg > 0 and has_cue)
                         else ('EMG' if n_emg > 0 else 'CUE'))
            fig.suptitle(f'{ttype} trials  –  {sig_label} ({plot_scale})',
                         fontsize=TITLE_FONT_SIZE, fontweight=TITLE_FONT_WEIGHT)

            for ch in range(n_emg):
                ax = axes[ch]
                emg_col = EMG_COLORS[ch] if ch < len(EMG_COLORS) else 'tab:gray'
                ax.plot(t, concat_emg[ch], lw=TRACE_LINEWIDTH, color=emg_col)
                ax.set_ylabel(f'{EMG_LABEL_PREFIX} {ch + 1}',
                              fontsize=AXIS_FONT_SIZE, rotation=0, labelpad=30)
                ax.grid(True, alpha=GRID_ALPHA)
                for idx, (samp, name) in enumerate(borders):
                    ts = samp / Fs
                    ax.axvline(ts, color=BORDER_COLOR, ls=BORDER_LINESTYLE,
                               lw=BORDER_LINEWIDTH, alpha=BORDER_ALPHA)
                    if ch == 0:
                        ax.text(ts + TRIAL_LABEL_X_OFFSET_FRACTION * (total_samples / Fs / len(borders)),
                                1.0, name, rotation=90, fontsize=TRIAL_LABEL_FONT_SIZE,
                                va='bottom', ha='left', color=TRIAL_LABEL_COLOR,
                                transform=ax.get_xaxis_transform())

            if has_cue:
                ax = axes[n_emg]
                for cr in range(n_cue):
                    ax.plot(
                        t,
                        concat_cue[cr],
                        lw=TRACE_LINEWIDTH,
                        color=CUE_COLORS[cr],
                        label=CUE_LABELS[cr],
                    )
                ax.set_ylabel('CUE', fontsize=AXIS_FONT_SIZE, rotation=0, labelpad=26)
                ax.grid(True, alpha=GRID_ALPHA)
                legend_kwargs = dict(
                    frameon=True,
                    facecolor='white',
                    framealpha=0.85,
                    edgecolor='none',
                )
                if ttype == 'TAP':
                    legend_kwargs.update(loc='upper left')
                elif ttype == 'HOLD':
                    legend_kwargs.update(loc='lower center', ncol=2)
                else:
                    legend_kwargs.update(loc='upper right')
                ax.legend(**legend_kwargs)
                for samp, _ in borders:
                    ax.axvline(samp / Fs, color=BORDER_COLOR, ls=BORDER_LINESTYLE,
                               lw=BORDER_LINEWIDTH, alpha=BORDER_ALPHA)

            axes[-1].set_xlabel('Time (s)', fontsize=AXIS_FONT_SIZE)
            plt.show()


# %%
