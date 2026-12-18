"""
Dexteritometer Trial Annotation Tool
=====================================
PyQt5 + pyqtgraph GUI to annotate repetition onset/offset in DEX .mat files.

Signals: 10 force channels (R1-R5, L1-L5), optional EMG channels
(absent in new-format recordings), optional CUE.
Outputs: <SUBJECT>_review.json + <SUBJECT>_trials.pkl in cleanTrialData/.
"""

import json
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyqtgraph as pg
import scipy.ndimage
import scipy.signal
from PyQt5.QtCore import Qt, QTimer, QRectF, QSize, QEvent, QSettings
from PyQt5.QtGui import QFont, QCursor, QPainter, QColor, QPen, QBrush, QPainterPath
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QCheckBox, QComboBox, QSpinBox, QDoubleSpinBox,
    QMessageBox, QProgressBar, QShortcut, QSizePolicy,
    QScrollArea, QSplitter, QFrame, QToolButton, QStyle,
    QDialog, QDialogButtonBox, QFormLayout, QFileDialog,
)

import platform
_IS_MACOS = platform.system() == 'Darwin'
_IS_WINDOWS = platform.system() == 'Windows'
MONO_FONT = "Menlo" if _IS_MACOS else "Consolas" if _IS_WINDOWS else "DejaVu Sans Mono"

# ── Config ───────────────────────────────────────────────────────────────────
SUBJECT_NUMBER = 3
SUBJECT_PREFIX = 'DEX'

MAT_DATA_DIRNAME = 'matData'
OUTPUT_DIRNAME = 'cleanTrialData'

# Signal processing
BASELINE_START_S = 0.5
BASELINE_END_S = 2.5
LP_FORCE_HZ = 10
BP_EMG_LOW = 20
BP_EMG_HIGH = 450
EMG_NOTCH_HZ = 50
EMG_NOTCH_Q = 30.0

# Cut-window defaults (ms before onset, ms after offset)
TASK_DEFAULTS = {
    'TAP': dict(pre_ms=500, post_ms=500),
    'HOLD': dict(pre_ms=1000, post_ms=1000),
    'MVC': dict(pre_ms=1000, post_ms=1000),
}

# Repetition detection parameters
DETECT_PARAMS = {
    'TAP': dict(gap_s=0.08, min_dur_s=0.10),
    'HOLD': dict(gap_s=0.50, min_dur_s=3.00),
    'MVC': dict(gap_s=2.00, min_dur_s=0.50),
}

N_DETECT = {'TAP': 5, 'HOLD': 1, 'MVC': 2}

# Visual
PLOT_BG_COLOR = '#FAFAFA'
LEFT_AXIS_WIDTH = 55   # fixed width so all y-axes align

FORCE_R_COLORS = ['#0077BB', '#EE7733', '#009988', '#CC3311', '#AA3377']
FORCE_L_COLORS = ['#88CCEE', '#DDAA33', '#44AA99', '#EE6677', '#BBBBBB']
EMG_COLORS = ['#332288', '#117733', '#882255', '#999933']
FINGER_LABELS_SHORT = ['R1', 'R2', 'R3', 'R4', 'R5']
LEFT_LABELS = ['L1', 'L2', 'L3', 'L4', 'L5']
EMG_LABELS = ['Ch1', 'Ch2', 'Ch3', 'Ch4']
ALL_FORCE_LABELS = FINGER_LABELS_SHORT + LEFT_LABELS
ALL_FORCE_COLORS = FORCE_R_COLORS + FORCE_L_COLORS

EP_ONSET_COLOR = (210, 40, 40, 220)     # red
EP_OFFSET_COLOR = (30, 90, 200, 220)    # blue
EP_HOVER_COLOR = (255, 180, 0, 255)     # amber
CUT_START_COLOR = (239, 108, 0, 180)    # orange
CUT_END_COLOR = (26, 35, 126, 180)      # navy
BSL_COLOR = (46, 125, 50, 160)          # green
LINE_WIDTH = 2
LINE_HOVER_WIDTH = 4

# Detection methods
DETECT_METHODS = {
    "Threshold": "threshold",
    "TKEO Edges": "tkeo",
}

try:
    _SCRIPT_DIR = Path(__file__).resolve().parent
except NameError:
    _SCRIPT_DIR = Path.cwd()


def format_subject_code(num, prefix=SUBJECT_PREFIX):
    return f'{prefix}{int(num):03d}'


PROJECT_ROOT = _SCRIPT_DIR


# ── Data loading ─────────────────────────────────────────────────────────────
def _to_2d_float(x):
    a = np.asarray(x, dtype=float)
    if a.ndim == 1:
        a = a[np.newaxis, :]
    return a


def load_mat_v73(path: str) -> list:
    """Load MATLAB v7.3 HDF5 .mat -> list of {Task, Force, EMG, CUE, Fs}.

    EMG is None when the recording has no EMG channels (new-format files);
    CUE is None when the trial has no usable cue pair.
    """
    path = str(path)
    try:
        import mat73
        _loader = 'mat73'
    except ImportError:
        import h5py
        _loader = 'h5py'

    if _loader == 'mat73':
        raw = mat73.loadmat(path)
        d = raw['data']
        n_trials = len(d['Task'])
        trials = []
        for k in range(n_trials):
            task = d['Task'][k]
            if isinstance(task, bytes):
                task = task.decode()
            task = str(task).strip()
            force = _to_2d_float(d['Force'][k])
            emg = None
            if 'EMG' in d:
                emg_raw = d['EMG'][k]
                if emg_raw is not None:
                    emg = _to_2d_float(emg_raw)
                    if emg.size == 0:
                        emg = None
            cue_raw = d['CUE'][k]
            if cue_raw is None or (hasattr(cue_raw, 'size') and cue_raw.size == 0):
                cue = None
            else:
                cue = _to_2d_float(cue_raw)
                if cue.shape[0] < 2:
                    cue = None
            info = d['Info'][k]
            fs_val = info.get('Fs', 2048)
            if isinstance(fs_val, np.ndarray):
                fs_val = float(fs_val.flat[0])
            trials.append(dict(Task=task, Force=force, EMG=emg, CUE=cue, Fs=float(fs_val)))
    else:
        import h5py
        trials = []
        with h5py.File(path, 'r') as f:
            grp = f['data']

            def _deref_str(ref):
                return ''.join(chr(c) for c in f[ref][:].flat)

            def _deref_arr(ref):
                return _to_2d_float(f[ref][:].T)

            def _refs(field):
                r = grp[field]
                return r[:, 0] if r.ndim > 1 else r[:]

            def _deref_arr_optional(ref):
                # MATLAB empties (canonical or shaped) decode to None
                ds = f[ref]
                if (ds.ndim == 0 or ds.size == 0
                        or ds.attrs.get('MATLAB_class', b'') == b'canonical empty'
                        or ds.attrs.get('MATLAB_empty', 0)):
                    return None
                return _to_2d_float(ds[:].T)

            task_refs = _refs('Task')
            force_refs = _refs('Force')
            emg_refs = _refs('EMG') if 'EMG' in grp else None
            cue_refs = _refs('CUE')
            info_refs = _refs('Info')

            for k in range(len(task_refs)):
                task = _deref_str(task_refs[k]).strip()
                force = _deref_arr(force_refs[k])
                emg = _deref_arr_optional(emg_refs[k]) if emg_refs is not None else None
                try:
                    cue = _deref_arr(cue_refs[k])
                    if cue.size == 0 or cue.shape[0] < 2:
                        cue = None
                except Exception:
                    cue = None
                info_grp = f[info_refs[k]]
                Fs = float(np.array(info_grp['Fs']).flat[0])
                trials.append(dict(Task=task, Force=force, EMG=emg, CUE=cue, Fs=Fs))
    return trials


# ── Signal processing ────────────────────────────────────────────────────────
def filter_force(row_1d, Fs, lp_hz=None):
    cutoff = lp_hz if lp_hz is not None else LP_FORCE_HZ
    Wn = min(cutoff / (Fs / 2.0), 0.99)
    b, a = scipy.signal.butter(4, Wn, 'low')
    return scipy.signal.filtfilt(b, a, row_1d.astype(float))


def filter_emg(row_1d, Fs, bp_low=None, bp_high=None):
    lo = bp_low if bp_low is not None else BP_EMG_LOW
    hi = bp_high if bp_high is not None else BP_EMG_HIGH
    nyq = Fs / 2.0
    b, a = scipy.signal.butter(2, [lo / nyq, min(hi / nyq, 0.99)], 'bandpass')
    return scipy.signal.filtfilt(b, a, row_1d.astype(float))


def notch_filter(signal_1d, Fs, notch_hz=EMG_NOTCH_HZ, quality=EMG_NOTCH_Q):
    """Apply a mains-hum notch filter when the target frequency is valid."""
    notch_hz = float(notch_hz)
    if notch_hz <= 0 or notch_hz >= (Fs / 2.0):
        return signal_1d.astype(float)
    b, a = scipy.signal.iirnotch(notch_hz, quality, fs=Fs)
    return scipy.signal.filtfilt(b, a, signal_1d.astype(float))


def process_emg(
    row_1d,
    Fs,
    bp_low=None,
    bp_high=None,
    notch_enabled=False,
    notch_hz=EMG_NOTCH_HZ,
):
    filtered = filter_emg(row_1d, Fs, bp_low=bp_low, bp_high=bp_high)
    if notch_enabled:
        filtered = notch_filter(filtered, Fs, notch_hz=notch_hz)
    return filtered


def emg_envelope(row_1d, Fs, smooth_hz=6):
    rect = np.abs(row_1d)
    Wn = min(smooth_hz / (Fs / 2.0), 0.99)
    b, a = scipy.signal.butter(2, Wn, 'low')
    return scipy.signal.filtfilt(b, a, rect)


def baseline_correct(matrix_2d, bsl_start_s, bsl_end_s, Fs):
    i0 = round(bsl_start_s * Fs)
    i1 = min(round(bsl_end_s * Fs), matrix_2d.shape[1])
    means = matrix_2d[:, i0:i1].mean(axis=1, keepdims=True)
    return matrix_2d - means


def _resolve_detection_baseline_window(n_samples, baseline_slice=None, frac=0.05, min_samples=10):
    """Use the selected baseline window when valid; otherwise fall back to the first part."""
    if baseline_slice is not None:
        i0, i1 = baseline_slice
        i0 = max(0, min(int(i0), max(0, n_samples - 1)))
        i1 = max(i0 + 1, min(int(i1), n_samples))
        if i1 - i0 >= min(min_samples, n_samples):
            return i0, i1

    bl_end = max(min_samples, int(frac * n_samples))
    return 0, min(n_samples, bl_end)


def _threshold_reference_amplitude(sig, Fs, n_reps, task_type):
    """Robust amplitude reference for threshold detection."""
    peak = float(np.max(sig))
    if peak < 1e-9:
        return peak

    if task_type != 'TAP' or n_reps <= 1:
        return peak

    # Use separated local peaks so one oversized tap does not define the threshold.
    peak_distance = max(round(0.25 * Fs), len(sig) // max(10 * n_reps, 1))
    peaks, _ = scipy.signal.find_peaks(sig, distance=peak_distance)
    if len(peaks) == 0:
        return peak

    peak_heights = np.sort(sig[peaks])
    strongest = peak_heights[-min(n_reps, len(peak_heights)):]
    ref = float(np.median(strongest))
    return max(ref, 1e-9)


def _mask_to_reps(mask):
    labeled, n_rep = scipy.ndimage.label(mask)
    reps = []
    for rep_id in range(1, n_rep + 1):
        idxs = np.where(labeled == rep_id)[0]
        if len(idxs) > 0:
            reps.append([int(idxs[0]), int(idxs[-1])])
    return reps


def _merge_reps_by_gap(reps, scores, max_gap_samples):
    if not reps:
        return [], []

    merged_reps = [list(reps[0])]
    merged_scores = [float(scores[0])]
    for rep, score in zip(reps[1:], scores[1:]):
        gap = rep[0] - merged_reps[-1][1]
        if gap <= max_gap_samples:
            merged_reps[-1][1] = max(merged_reps[-1][1], rep[1])
            merged_scores[-1] = max(merged_scores[-1], float(score))
        else:
            merged_reps.append(list(rep))
            merged_scores.append(float(score))
    return merged_reps, merged_scores


def _split_tap_reps_by_peaks(sig, reps, Fs, n_reps):
    """Split broad TAP regions at valleys between prominent peaks."""
    if len(reps) >= n_reps:
        return reps

    split_reps = []
    min_peak_distance = max(1, int(0.60 * Fs))
    min_cut_distance = max(1, int(0.40 * Fs))
    for start, end in reps:
        local = sig[start:end + 1]
        if len(local) < 3:
            split_reps.append([start, end])
            continue

        prominence = max(float(np.max(local)) * 0.10, 1e-9)
        peaks, _ = scipy.signal.find_peaks(
            local, distance=min_peak_distance, prominence=prominence
        )
        if len(peaks) <= 1:
            split_reps.append([start, end])
            continue

        peak_vals = local[peaks]
        order = np.argsort(peak_vals)[::-1]
        keep = np.sort(peaks[order[:min(n_reps, len(peaks))]])
        if len(keep) <= 1:
            split_reps.append([start, end])
            continue

        cuts = []
        for left_peak, right_peak in zip(keep[:-1], keep[1:]):
            if right_peak - left_peak < min_cut_distance:
                continue
            valley = left_peak + int(np.argmin(local[left_peak:right_peak + 1]))
            cuts.append(valley)

        if not cuts:
            split_reps.append([start, end])
            continue

        seg_starts = [0] + [cut + 1 for cut in cuts]
        seg_ends = cuts + [len(local) - 1]
        for seg_start, seg_end in zip(seg_starts, seg_ends):
            seg = local[seg_start:seg_end + 1]
            seg_thr = max(float(np.max(seg)) * 0.25, 1e-9)
            above = np.where(seg >= seg_thr)[0]
            if len(above) == 0:
                continue
            split_reps.append([
                start + seg_start + int(above[0]),
                start + seg_start + int(above[-1]),
            ])

    return sorted(split_reps, key=lambda rep: rep[0])


# ── Repetition detection: Threshold ──────────────────────────────────────────
def detect_reps(force_row, Fs, n_reps, task_type='TAP', thr_pct=20):
    p = DETECT_PARAMS.get(task_type, DETECT_PARAMS['TAP'])
    sig = force_row.astype(float)
    if np.max(sig) < abs(np.min(sig)):
        sig = -sig
    peak = _threshold_reference_amplitude(sig, Fs, n_reps, task_type)
    if peak < 1e-9:
        return []

    thr = (thr_pct / 100.0) * peak
    active = sig >= thr

    gap_samp = round(p['gap_s'] * Fs)
    dur_samp = max(1, round(p['min_dur_s'] * Fs))

    if gap_samp > 1:
        active = scipy.ndimage.binary_closing(active, structure=np.ones(gap_samp))
    active = scipy.ndimage.binary_opening(active, structure=np.ones(dur_samp))

    labeled, n_rep = scipy.ndimage.label(active)
    reps = []
    rep_means = []
    for rep_id in range(1, n_rep + 1):
        idxs = np.where(labeled == rep_id)[0]
        reps.append([int(idxs[0]), int(idxs[-1])])
        rep_means.append(float(np.mean(sig[idxs])))

    if len(reps) > n_reps:
        order = np.argsort(rep_means)[::-1][:n_reps]
        reps = sorted([reps[i] for i in order], key=lambda x: x[0])

    return reps


# ── Repetition detection: TKEO ───────────────────────────────────────────────
def tkeo(signal):
    """Teager-Kaiser Energy Operator: psi[x(n)] = x(n)^2 - x(n-1)*x(n+1)"""
    psi = np.zeros_like(signal)
    psi[1:-1] = signal[1:-1]**2 - signal[:-2] * signal[2:]
    return psi


def tkeo_onset_offset(signal, fs, k=6, sustain_ms=80, baseline_slice=None):
    """Detect activity onset/offset using TKEO thresholding.

    1. Apply TKEO to the signal
    2. Rectify (abs) and smooth with moving average
    3. Compute threshold from baseline: T = mean + k * std
    4. Onset = first sustained crossing; offset = last sustained crossing
    """
    n = len(signal)
    if n < 10:
        return 0, n - 1

    # TKEO + rectify
    psi = np.abs(tkeo(signal))

    # Smooth with moving average (window ~ 50ms)
    win = max(3, int(0.05 * fs))
    kernel = np.ones(win) / win
    psi_smooth = np.convolve(psi, kernel, mode='same')

    # Baseline from the selected green region when valid; otherwise first 5%.
    i0, i1 = _resolve_detection_baseline_window(
        n, baseline_slice=baseline_slice, frac=0.05, min_samples=5
    )
    bl = psi_smooth[i0:i1]
    mu = np.mean(bl)
    sigma = np.std(bl)
    if sigma < 1e-12:
        sigma = np.std(psi_smooth) * 0.1

    threshold = mu + k * sigma

    # Sustained crossing: must stay above threshold for sustain_ms
    sustain_samples = max(1, int(sustain_ms / 1000.0 * fs))
    above = psi_smooth > threshold

    # Onset: scan forward
    onset_idx = 0
    for i in range(n - sustain_samples):
        if np.all(above[i:i + sustain_samples]):
            onset_idx = i
            break

    # Offset: scan backward
    offset_idx = n - 1
    for i in range(n - 1, sustain_samples - 1, -1):
        if np.all(above[i - sustain_samples + 1:i + 1]):
            offset_idx = i
            break

    return onset_idx, offset_idx


def tkeo_activity_mask(signal, fs, k=6, baseline_slice=None, task_type='TAP'):
    """Return a TKEO-seeded amplitude-filled activity mask.

    1. Pure TKEO thresholding detects transitions (onsets/offsets).
    2. Force amplitude mask identifies elevated-force regions.
    3. Amplitude components are only kept if they overlap nearby TKEO activity.
       This fills sustained force plateaus that TKEO misses, without allowing
       long low-amplitude chains to connect separate repetitions.
    """
    n = len(signal)
    if n < 10:
        return np.zeros(n, dtype=bool), np.zeros(n, dtype=float)

    # --- TKEO energy ---
    psi = np.abs(tkeo(signal))
    win = max(3, int(0.05 * fs))
    kernel = np.ones(win) / win
    psi_smooth = np.convolve(psi, kernel, mode='same')

    # Robust baseline from the selected green region when valid; otherwise first 5%.
    i0, i1 = _resolve_detection_baseline_window(
        n, baseline_slice=baseline_slice, frac=0.05, min_samples=10
    )
    bl = psi_smooth[i0:i1]
    mu = np.median(bl)
    mad = np.median(np.abs(bl - mu))
    sigma = mad * 1.4826  # MAD → σ estimate
    if sigma < 1e-12:
        sigma = np.std(psi_smooth) * 0.1
    tkeo_mask = psi_smooth > (mu + k * sigma)

    # --- Force amplitude gate (task-aware and stricter for TAP) ---
    amp_win_s = 0.03 if task_type == 'TAP' else 0.05
    amp_win = max(3, int(amp_win_s * fs))
    amp_kernel = np.ones(amp_win) / amp_win
    sig_smooth = np.convolve(np.abs(signal), amp_kernel, mode='same')
    amp_bl = sig_smooth[i0:i1]
    amp_base = np.median(amp_bl)
    amp_range = np.percentile(sig_smooth, 99) - amp_base
    amp_frac_map = {'TAP': 0.50, 'HOLD': 0.35, 'MVC': 0.45}
    amp_frac = amp_frac_map.get(task_type, 0.35)
    if amp_range > 1e-9:
        amp_mask = sig_smooth > (amp_base + amp_frac * amp_range)
    else:
        amp_mask = np.zeros(n, dtype=bool)

    # --- TKEO-seeded amplitude fill ---
    # Keep whole amplitude components only when they touch a nearby TKEO seed.
    seed_dilation = max(1, int(0.025 * fs))
    tkeo_seeds = scipy.ndimage.binary_dilation(
        tkeo_mask, structure=np.ones(seed_dilation)
    )
    amp_labels, n_amp = scipy.ndimage.label(amp_mask)
    amp_seeded = np.zeros(n, dtype=bool)
    for comp_id in range(1, n_amp + 1):
        comp = amp_labels == comp_id
        if np.any(comp & tkeo_seeds):
            amp_seeded |= comp
    # Combine: pure TKEO + TKEO-seeded amplitude regions
    active = tkeo_mask | amp_seeded

    return active, psi_smooth


def detect_reps_tkeo(force_row, Fs, n_reps, task_type='TAP', k=6, baseline_slice=None):
    """Detect repetitions using hybrid TKEO + amplitude with task-aware constraints."""
    sig = force_row.astype(float)
    if np.max(sig) < abs(np.min(sig)):
        sig = -sig
    if np.max(sig) < 1e-9:
        return []

    p = DETECT_PARAMS.get(task_type, DETECT_PARAMS['TAP'])
    active, energy = tkeo_activity_mask(
        sig, Fs, k=k, baseline_slice=baseline_slice, task_type=task_type
    )

    # Morphological cleanup
    gap_map = {'TAP': 0.05, 'HOLD': 0.30, 'MVC': 0.40}
    gap_samp = max(1, round(gap_map.get(task_type, p['gap_s']) * Fs))
    dur_samp = max(1, round(p['min_dur_s'] * Fs))
    if gap_samp > 1:
        active = scipy.ndimage.binary_closing(active, structure=np.ones(gap_samp))
    active = scipy.ndimage.binary_opening(active, structure=np.ones(dur_samp))

    if not np.any(active):
        oi, fi = tkeo_onset_offset(sig, Fs, k=k, baseline_slice=baseline_slice)
        return [[oi, fi]] if fi > oi else []

    reps = _mask_to_reps(active)
    scores = [float(np.mean(energy[start:end + 1])) for start, end in reps]

    if not reps:
        oi, fi = tkeo_onset_offset(sig, Fs, k=k, baseline_slice=baseline_slice)
        return [[oi, fi]] if fi > oi else []

    merge_gap_s_map = {'TAP': 0.20, 'HOLD': 0.75, 'MVC': 1.00}
    merge_gap_samp = max(1, round(merge_gap_s_map.get(task_type, 0.20) * Fs))
    merged_reps, merged_scores = _merge_reps_by_gap(reps, scores, merge_gap_samp)

    if task_type == 'TAP' and len(merged_reps) < n_reps:
        merged_reps = _split_tap_reps_by_peaks(sig, merged_reps, Fs, n_reps)
        merged_scores = [
            float(np.mean(energy[start:end + 1])) for start, end in merged_reps
        ]

    if len(merged_reps) > n_reps:
        order = np.argsort(merged_scores)[::-1][:n_reps]
        merged_reps = sorted([merged_reps[i] for i in order], key=lambda x: x[0])

    return merged_reps[:n_reps]


def parse_task(task_str):
    """Return `(finger, level, task_type)` from a task label.

    Expected formats are `R<finger>_MVC`, `R<finger>_TAP_<level>`,
    and `R<finger>_HOLD_<level>`. Unknown labels fall back to MVC.
    """
    m = re.match(r'R(\d)_(MVC|TAP_(\d+)|HOLD_(\d+))', task_str)
    if not m:
        return None, 'MVC', 'MVC'
    finger = int(m.group(1))
    if m.group(2) == 'MVC':
        return finger, 'MVC', 'MVC'
    elif m.group(3):
        return finger, int(m.group(3)), 'TAP'
    else:
        return finger, int(m.group(4)), 'HOLD'


# ── Hand diagram widget ─────────────────────────────────────────────────────
class HandWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._active_finger = None
        self.setMinimumSize(130, 180)
        self.setMaximumWidth(160)
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Preferred)

    def set_active_finger(self, finger):
        self._active_finger = finger
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor('#F7F7F7'))

        fingers = [
            (0.12, 0.42, 0.62, 0.16),
            (0.28, 0.10, 0.52, 0.14),
            (0.44, 0.04, 0.52, 0.14),
            (0.60, 0.12, 0.52, 0.14),
            (0.76, 0.22, 0.52, 0.13),
        ]
        labels = ['R1', 'R2', 'R3', 'R4', 'R5']

        palm_path = QPainterPath()
        palm_path.addRoundedRect(QRectF(0.20 * w, 0.50 * h, 0.62 * w, 0.40 * h), 12, 12)
        p.setPen(QPen(QColor('#BDBDBD'), 1.5))
        p.setBrush(QBrush(QColor('#E8E8E8')))
        p.drawPath(palm_path)

        for i, (xf, ytf, ybf, wf) in enumerate(fingers):
            fx, fy_top, fy_bot, fw = xf * w, ytf * h, ybf * h, wf * w
            is_active = (self._active_finger == i + 1)
            is_all = (self._active_finger is None)

            if is_active:
                fill, border, text_col = QColor('#2962FF'), QColor('#1565C0'), QColor('white')
            elif is_all:
                fill, border, text_col = QColor('#66BB6A'), QColor('#43A047'), QColor('white')
            else:
                fill, border, text_col = QColor('#E0E0E0'), QColor('#BDBDBD'), QColor('#757575')

            path = QPainterPath()
            path.addRoundedRect(QRectF(fx, fy_top, fw, fy_bot - fy_top), fw / 2, fw / 2)
            p.setPen(QPen(border, 1.5))
            p.setBrush(QBrush(fill))
            p.drawPath(path)

            p.setPen(text_col)
            p.setFont(QFont(MONO_FONT, 8, QFont.Bold))
            p.drawText(QRectF(fx, (fy_top + fy_bot) / 2 - 6, fw, 14), Qt.AlignCenter, labels[i])

        p.setPen(QColor('#424242'))
        p.setFont(QFont(MONO_FONT, 9, QFont.Bold))
        p.drawText(QRectF(0, h * 0.92, w, h * 0.08), Qt.AlignCenter, "Right Hand")
        p.end()


# ── Draggable line with hover ────────────────────────────────────────────────
class HoverInfiniteLine(pg.InfiniteLine):
    def __init__(self, *args, base_pen=None, hover_pen=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._base_pen = base_pen or self.pen
        self._hover_pen = hover_pen or pg.mkPen(EP_HOVER_COLOR, width=LINE_HOVER_WIDTH)
        self.setHoverPen(self._hover_pen)
        self.setPen(self._base_pen)

    def hoverEvent(self, ev):
        if not ev.isExit():
            self.setCursor(QCursor(Qt.SizeHorCursor))
        else:
            self.setCursor(QCursor(Qt.ArrowCursor))
        super().hoverEvent(ev)


# ── Collapsible sidebar section ─────────────────────────────────────────────
class CollapsibleSection(QWidget):
    """A section with a toggle arrow that collapses/expands its content."""
    def __init__(self, title, parent=None, collapsed=False):
        super().__init__(parent)
        self._toggle_btn = QToolButton()
        self._toggle_btn.setStyleSheet(
            "QToolButton { border: none; font-weight: bold; font-size: 12px; padding: 4px 0; }"
        )
        self._toggle_btn.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self._toggle_btn.setText(title)
        self._toggle_btn.setArrowType(Qt.RightArrow if collapsed else Qt.DownArrow)
        self._toggle_btn.setCheckable(True)
        self._toggle_btn.setChecked(not collapsed)
        self._toggle_btn.clicked.connect(self._on_toggle)

        self._content = QWidget()
        self._content_layout = QVBoxLayout(self._content)
        self._content_layout.setContentsMargins(8, 0, 0, 0)
        self._content_layout.setSpacing(3)
        self._content.setVisible(not collapsed)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self._toggle_btn)
        layout.addWidget(self._content)

    def _on_toggle(self, checked):
        self._content.setVisible(checked)
        self._toggle_btn.setArrowType(Qt.DownArrow if checked else Qt.RightArrow)

    def addWidget(self, widget):
        self._content_layout.addWidget(widget)

    def addLayout(self, layout):
        self._content_layout.addLayout(layout)


# ── Main window ──────────────────────────────────────────────────────────────
class DexAnnotator(QMainWindow):
    def __init__(self):
        super().__init__()

        self._settings = QSettings("Dexteritometer", "Annotator")
        self._mat_dir = None
        self._save_dir = None
        self._mat_path = None
        self._review_json = None
        self._trials_pkl = None
        self._subject_code = None
        self._selected_root_dir = None
        self._available_subjects = []
        self._data_loaded = False
        self.data = []
        self.n_trials = 0
        self.current_idx = 0
        self.review_results = {}
        self._saved_to_disk = True

        # State
        self._reps = []
        self._bsl_start = BASELINE_START_S
        self._bsl_end = BASELINE_END_S
        self._pre_ms = 500.0
        self._post_ms = 500.0
        self._overlay_items = []
        self._plots = []
        self._mouse_click_connected = False
        self._active_rep_idx = None
        self._rep_controls_sync = False
        self._add_drag_active = False
        self._add_drag_start_samp = None
        self._add_preview_regions = []
        self._redetect_timer = QTimer(self)
        self._redetect_timer.setSingleShot(True)
        self._redetect_timer.timeout.connect(self._redetect)

        self._build_ui()

        screen = QApplication.primaryScreen().availableGeometry()
        self.resize(int(screen.width() * 0.94), int(screen.height() * 0.92))
        self.move(
            (screen.width() - self.width()) // 2 + screen.x(),
            (screen.height() - self.height()) // 2 + screen.y(),
        )
        self._reset_to_empty_state()

    def _resolve_data_dirs(self, selected_dir):
        """Resolve the data root into `(mat_dir, save_dir)`."""
        folder = Path(selected_dir).expanduser()
        if not folder.exists():
            return None, None
        if (folder / MAT_DATA_DIRNAME).is_dir():
            return folder / MAT_DATA_DIRNAME, folder / OUTPUT_DIRNAME
        if folder.name == MAT_DATA_DIRNAME:
            return folder, folder.parent / OUTPUT_DIRNAME
        if any(folder.glob("*.mat")):
            return folder, folder / OUTPUT_DIRNAME
        return None, None

    def _confirm_save_if_dirty(self, title, question):
        if not self._data_loaded or self._saved_to_disk:
            return True
        self._auto_save_review()
        reply = QMessageBox.question(
            self,
            title,
            question,
            QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel,
        )
        if reply == QMessageBox.Cancel:
            return False
        if reply == QMessageBox.Yes:
            self._save_json(include_current=True)
        return True

    def _show_empty_plot_message(self, message=None):
        self.plot_widget.clear()
        self._overlay_items = []
        self._plots = []
        self._instr_plot = None
        text = message or "Open a folder containing .mat files to begin."
        try:
            self.plot_widget.addLabel(text, row=0, col=0, justify='center', color='#666666', size='16pt')
        except Exception:
            pass

    def _set_data_controls_enabled(self, enabled):
        self.combo_subject.setEnabled(enabled and bool(self._available_subjects))
        self.btn_prev.setEnabled(enabled)
        self.btn_next.setEnabled(enabled)
        self.spin_idx.setEnabled(enabled)
        self.btn_save.setEnabled(enabled)
        self.btn_sidebar_toggle.setEnabled(enabled)
        self.sidebar_scroll.setEnabled(enabled)

    def _reset_to_empty_state(self, message=None):
        self._data_loaded = False
        self._available_subjects = []
        self.data = []
        self.n_trials = 0
        self.current_idx = 0
        self.review_results = {}
        self._saved_to_disk = True
        self._reps = []
        self._active_rep_idx = None
        self._subject_code = None
        self._selected_root_dir = None
        self._mat_dir = None
        self._save_dir = None
        self._mat_path = None
        self._review_json = None
        self._trials_pkl = None

        self.combo_subject.blockSignals(True)
        self.combo_subject.clear()
        self.combo_subject.blockSignals(False)
        self.combo_subject.setToolTip("Select a folder first")

        self.spin_idx.blockSignals(True)
        self.spin_idx.setRange(1, 1)
        self.spin_idx.setValue(1)
        self.spin_idx.blockSignals(False)

        self.progress_bar.setRange(0, 1)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("Open data folder")
        self.lbl_status_badge.setText("")
        self.lbl_status_badge.setStyleSheet("")
        self.lbl_info.setText("<span style='color:#666'>Open a folder to load .mat data.</span>")
        self.btn_save.setStyleSheet("QPushButton { font-weight: bold; padding: 6px 16px; }")
        self._set_data_controls_enabled(False)
        self._update_rep_controls()
        self._show_empty_plot_message(message)
        self.setWindowTitle("Dexteritometer Annotator")

    def _open_data_folder(self):
        if not self._confirm_save_if_dirty(
            "Open new folder?",
            "Save current reviews before opening another folder?",
        ):
            return

        start_dir = self._settings.value("last_data_dir", str(PROJECT_ROOT), type=str)
        selected_dir = QFileDialog.getExistingDirectory(
            self,
            "Open Data Folder",
            start_dir,
            QFileDialog.ShowDirsOnly | QFileDialog.DontResolveSymlinks,
        )
        if not selected_dir:
            return

        mat_dir, save_dir = self._resolve_data_dirs(selected_dir)
        if mat_dir is None:
            QMessageBox.warning(
                self,
                "No data folder",
                f"Could not find `.mat` files or a `{MAT_DATA_DIRNAME}` folder in:\n{selected_dir}",
            )
            return

        available_subjects = [f.stem for f in sorted(mat_dir.glob('*.mat'))]
        if not available_subjects:
            QMessageBox.warning(
                self,
                "No data files",
                f"No .mat files found in:\n{mat_dir}",
            )
            return

        self._mat_dir = mat_dir
        self._save_dir = save_dir
        self._save_dir.mkdir(exist_ok=True)
        self._selected_root_dir = Path(selected_dir)
        self._settings.setValue("last_data_dir", selected_dir)
        self._available_subjects = available_subjects

        self.combo_subject.blockSignals(True)
        self.combo_subject.clear()
        self.combo_subject.addItems(self._available_subjects)
        self.combo_subject.setToolTip(str(self._mat_dir))
        self._set_data_controls_enabled(True)

        preferred_subject = self._settings.value("last_subject_code", "", type=str)
        if preferred_subject not in self._available_subjects:
            default_code = format_subject_code(SUBJECT_NUMBER)
            preferred_subject = default_code if default_code in self._available_subjects else self._available_subjects[0]
        self.combo_subject.setCurrentText(preferred_subject)
        self.combo_subject.blockSignals(False)
        self._load_subject(preferred_subject)

    def _load_subject(self, subject_code):
        """Load a new subject's data, review state, and reset the view."""
        if not subject_code or not self._mat_dir:
            return
        self._subject_code = subject_code
        self._mat_path = self._mat_dir / f'{subject_code}.mat'
        self._review_json = self._save_dir / f'{subject_code}_review.json'
        self._trials_pkl = self._save_dir / f'{subject_code}_trials.pkl'

        self.setWindowTitle(f"Dexteritometer Annotator \u2014 {subject_code}")

        if not self._mat_path.exists():
            QMessageBox.critical(self, "File not found",
                                 f"Cannot find:\n{self._mat_path}")
            return

        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.data = load_mat_v73(self._mat_path)
            self.n_trials = len(self.data)
            self.current_idx = 0
            self._data_loaded = True
            self._apply_emg_availability()

            self.review_results = {}
            self._saved_to_disk = True
            if self._review_json.exists():
                with open(self._review_json) as f:
                    loaded_reviews = json.load(f)
                if any('reps' not in record for record in loaded_reviews.values()):
                    QMessageBox.warning(
                        self,
                        "Old review format",
                        f"{self._review_json.name} uses the older episode format and will be ignored.",
                    )
                else:
                    self.review_results = {
                        int(k): self._normalize_review_record(v)
                        for k, v in loaded_reviews.items()
                    }

            self.spin_idx.blockSignals(True)
            self.spin_idx.setRange(1, self.n_trials)
            self.spin_idx.blockSignals(False)
            self.progress_bar.setRange(0, self.n_trials)
            self._settings.setValue("last_subject_code", subject_code)
            self._set_data_controls_enabled(True)

            start_idx = self._find_resume_index()
            self._load_trial(start_idx)
        finally:
            QApplication.restoreOverrideCursor()

    def _on_subject_changed(self, _idx):
        code = self.combo_subject.currentText()
        if not code or code == self._subject_code:
            return

        if not self._confirm_save_if_dirty(
            "Switch subject?",
            f"Save {self._subject_code} reviews before switching to {code}?",
        ):
            self.combo_subject.blockSignals(True)
            if self._subject_code:
                self.combo_subject.setCurrentText(self._subject_code)
            self.combo_subject.blockSignals(False)
            return

        self._mouse_click_connected = False
        self._load_subject(code)

    def _find_resume_index(self):
        if not self.review_results:
            return 0
        for idx in range(self.n_trials):
            if idx not in self.review_results:
                return idx
        return self.n_trials - 1

    # ── UI construction ──────────────────────────────────────────────────
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(6, 4, 6, 4)
        main_layout.setSpacing(4)

        # ── Top bar: Navigation (compact) ────────────────────────────────
        nav_bar = QHBoxLayout()
        nav_bar.setSpacing(6)

        self.btn_open_folder = QToolButton()
        self.btn_open_folder.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.btn_open_folder.setIcon(self.style().standardIcon(QStyle.SP_DialogOpenButton))
        self.btn_open_folder.setText("Open Folder")
        self.btn_open_folder.setToolTip("Choose the folder that contains .mat files or a matData folder")
        self.btn_open_folder.clicked.connect(self._open_data_folder)

        self.combo_subject = QComboBox()
        self.combo_subject.setMinimumWidth(100)
        self.combo_subject.setToolTip("Select subject")
        self.combo_subject.currentIndexChanged.connect(self._on_subject_changed)

        self.btn_prev = QPushButton("< Prev")
        self.btn_prev.clicked.connect(self._prev)
        self.btn_next = QPushButton("Next >")
        self.btn_next.clicked.connect(self._next)

        self.spin_idx = QSpinBox()
        self.spin_idx.setRange(1, 1)  # updated when subject loads
        self.spin_idx.setPrefix("Trial: ")
        self.spin_idx.valueChanged.connect(self._on_spin_changed)

        self.lbl_status_badge = QLabel()
        self.lbl_status_badge.setFont(QFont(MONO_FONT, 11, QFont.Bold))
        self.lbl_status_badge.setMinimumWidth(100)
        self.lbl_status_badge.setAlignment(Qt.AlignCenter)

        self.lbl_info = QLabel()
        self.lbl_info.setFont(QFont(MONO_FONT, 10))
        self.lbl_info.setTextFormat(Qt.RichText)
        self.lbl_info.setWordWrap(True)
        self.lbl_info.setMinimumHeight(34)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 1)  # updated when subject loads
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setFormat("%v / %m reviewed")
        self.progress_bar.setMinimumWidth(160)
        self.progress_bar.setMinimumHeight(26)
        self.progress_bar.setStyleSheet("""
            QProgressBar { border: 1px solid #aaa; border-radius: 4px;
                           text-align: center; font-size: 12px; font-weight: bold; }
            QProgressBar::chunk { background: #55A868; border-radius: 3px; }
        """)

        self.btn_save = QPushButton("Save JSON")
        self.btn_save.setStyleSheet("QPushButton { font-weight: bold; padding: 6px 16px; }")
        self.btn_save.clicked.connect(self._save_json)

        self.btn_sidebar_toggle = QToolButton()
        self.btn_sidebar_toggle.setFixedSize(28, 28)
        self.btn_sidebar_toggle.setAutoRaise(True)
        self.btn_sidebar_toggle.setToolTip("Toggle side panel (P)")
        self.btn_sidebar_toggle.setCheckable(True)
        self.btn_sidebar_toggle.setChecked(True)
        self.btn_sidebar_toggle.clicked.connect(self._toggle_sidebar)
        self._update_sidebar_toggle_icon()

        nav_bar.addWidget(self.btn_open_folder)
        nav_bar.addWidget(self.combo_subject)
        nav_bar.addWidget(self.btn_prev)
        nav_bar.addWidget(self.spin_idx)
        nav_bar.addWidget(self.btn_next)
        nav_bar.addWidget(self.lbl_status_badge)
        nav_bar.addWidget(self.lbl_info, stretch=1)
        nav_bar.addWidget(self.btn_save)
        nav_bar.addWidget(self.progress_bar)
        nav_bar.addWidget(self.btn_sidebar_toggle)

        # ── Content area: splitter with plots + sidebar ──────────────────
        self.splitter = QSplitter(Qt.Horizontal)

        self.plot_widget = pg.GraphicsLayoutWidget()
        self.plot_widget.setBackground(PLOT_BG_COLOR)
        self.splitter.addWidget(self.plot_widget)

        # ── Right sidebar ────────────────────────────────────────────────
        sidebar_inner = QWidget()
        sidebar_layout = QVBoxLayout(sidebar_inner)
        sidebar_layout.setContentsMargins(6, 6, 6, 6)
        sidebar_layout.setSpacing(8)

        # ── Detection & Baseline section (top) ───────────────────────────
        detect_section = CollapsibleSection("Detection & Baseline")

        detect_section.addWidget(QLabel("Method:"))
        self.combo_method = QComboBox()
        self.combo_method.addItems(list(DETECT_METHODS.keys()))
        self.combo_method.setCurrentIndex(0)
        self.combo_method.setToolTip("Detection method for repetition finding")
        self.combo_method.currentIndexChanged.connect(self._on_method_changed)
        detect_section.addWidget(self.combo_method)

        self.spin_tkeo_k = QSpinBox()
        self.spin_tkeo_k.setRange(2, 20)
        self.spin_tkeo_k.setValue(6)
        self.spin_tkeo_k.setPrefix("k=")
        self.spin_tkeo_k.setToolTip("TKEO sensitivity (lower = earlier detection)")
        self.spin_tkeo_k.setVisible(False)
        self.spin_tkeo_k.valueChanged.connect(self._on_tkeo_param_changed)
        detect_section.addWidget(self.spin_tkeo_k)

        detect_section.addWidget(QLabel("Threshold (%peak):"))
        self.spin_thr_pct = QSpinBox()
        self.spin_thr_pct.setRange(1, 80)
        self.spin_thr_pct.setValue(20)
        self.spin_thr_pct.setSuffix(" %")
        self.spin_thr_pct.setToolTip("Threshold for repetition detection (% of peak force)")
        self.spin_thr_pct.valueChanged.connect(self._schedule_redetect)
        detect_section.addWidget(self.spin_thr_pct)

        sep_d1 = QFrame()
        sep_d1.setFrameShape(QFrame.HLine)
        sep_d1.setFrameShadow(QFrame.Sunken)
        detect_section.addWidget(sep_d1)

        detect_section.addWidget(QLabel("Force LP (Hz):"))
        self.spin_force_lp = QSpinBox()
        self.spin_force_lp.setRange(1, 100)
        self.spin_force_lp.setValue(LP_FORCE_HZ)
        self.spin_force_lp.setSuffix(" Hz")
        self.spin_force_lp.setToolTip("Low-pass cutoff for force signal")
        self.spin_force_lp.valueChanged.connect(self._schedule_redetect)
        detect_section.addWidget(self.spin_force_lp)

        emg_bp_label = QLabel("EMG bandpass (Hz):")
        detect_section.addWidget(emg_bp_label)
        emg_bp_row = QHBoxLayout()
        self.spin_emg_lo = QSpinBox()
        self.spin_emg_lo.setRange(1, 200)
        self.spin_emg_lo.setValue(BP_EMG_LOW)
        self.spin_emg_lo.setToolTip("EMG high-pass cutoff")
        emg_bp_row.addWidget(self.spin_emg_lo)
        emg_bp_row.addWidget(QLabel("\u2013"))
        self.spin_emg_hi = QSpinBox()
        self.spin_emg_hi.setRange(50, 1000)
        self.spin_emg_hi.setValue(BP_EMG_HIGH)
        self.spin_emg_hi.setSuffix(" Hz")
        self.spin_emg_hi.setToolTip("EMG low-pass cutoff")
        emg_bp_row.addWidget(self.spin_emg_hi)
        detect_section.addLayout(emg_bp_row)
        self.spin_emg_lo.valueChanged.connect(self._on_emg_processing_changed)
        self.spin_emg_hi.valueChanged.connect(self._on_emg_processing_changed)

        notch_row = QHBoxLayout()
        self.chk_emg_notch = QCheckBox("EMG notch")
        self.chk_emg_notch.setChecked(True)
        self.chk_emg_notch.setToolTip("Apply a notch filter to suppress power-line hum in EMG")
        self.chk_emg_notch.stateChanged.connect(self._on_emg_processing_changed)
        notch_row.addWidget(self.chk_emg_notch)
        self.spin_emg_notch = QSpinBox()
        self.spin_emg_notch.setRange(40, 70)
        self.spin_emg_notch.setValue(EMG_NOTCH_HZ)
        self.spin_emg_notch.setSuffix(" Hz")
        self.spin_emg_notch.setToolTip("Mains frequency for the EMG notch filter (usually 50 or 60 Hz)")
        self.spin_emg_notch.valueChanged.connect(self._on_emg_processing_changed)
        notch_row.addWidget(self.spin_emg_notch)
        detect_section.addLayout(notch_row)
        self._update_emg_notch_controls()
        # Widgets hidden together when the loaded data has no EMG channels
        self._emg_settings_widgets = [
            emg_bp_label, self.spin_emg_lo, self.spin_emg_hi,
            self.chk_emg_notch, self.spin_emg_notch,
        ]

        sep_d2 = QFrame()
        sep_d2.setFrameShape(QFrame.HLine)
        sep_d2.setFrameShadow(QFrame.Sunken)
        detect_section.addWidget(sep_d2)

        detect_section.addWidget(QLabel("Baseline (s):"))
        bsl_row = QHBoxLayout()
        self.spin_bsl_start = QDoubleSpinBox()
        self.spin_bsl_start.setRange(0, 100)
        self.spin_bsl_start.setSingleStep(0.1)
        self.spin_bsl_start.setDecimals(1)
        self.spin_bsl_start.setValue(BASELINE_START_S)
        self.spin_bsl_start.valueChanged.connect(self._on_bsl_changed)
        bsl_row.addWidget(self.spin_bsl_start)
        bsl_row.addWidget(QLabel("\u2013"))  # en-dash
        self.spin_bsl_end = QDoubleSpinBox()
        self.spin_bsl_end.setRange(0.1, 100)
        self.spin_bsl_end.setSingleStep(0.1)
        self.spin_bsl_end.setDecimals(1)
        self.spin_bsl_end.setValue(BASELINE_END_S)
        self.spin_bsl_end.valueChanged.connect(self._on_bsl_changed)
        bsl_row.addWidget(self.spin_bsl_end)
        detect_section.addLayout(bsl_row)

        detect_section.addWidget(QLabel("Cut window (ms):"))
        cut_row = QHBoxLayout()
        self.spin_pre = QSpinBox()
        self.spin_pre.setRange(0, 5000)
        self.spin_pre.setSingleStep(100)
        self.spin_pre.setValue(500)
        self.spin_pre.setPrefix("Pre ")
        self.spin_pre.valueChanged.connect(self._on_cut_changed)
        cut_row.addWidget(self.spin_pre)
        self.spin_post = QSpinBox()
        self.spin_post.setRange(0, 5000)
        self.spin_post.setSingleStep(100)
        self.spin_post.setValue(500)
        self.spin_post.setPrefix("Post ")
        self.spin_post.valueChanged.connect(self._on_cut_changed)
        cut_row.addWidget(self.spin_post)
        detect_section.addLayout(cut_row)

        btn_row = QHBoxLayout()
        self.btn_redetect = QPushButton("Re-detect")
        self.btn_redetect.clicked.connect(self._redetect)
        btn_row.addWidget(self.btn_redetect)
        self.btn_home = QPushButton("Home")
        self.btn_home.setToolTip("Reset zoom to show full time range")
        self.btn_home.clicked.connect(self._reset_zoom)
        btn_row.addWidget(self.btn_home)
        detect_section.addLayout(btn_row)

        sidebar_layout.addWidget(detect_section)

        rep_section = CollapsibleSection("Rep Editor")

        rep_btn_row = QHBoxLayout()
        self.btn_add_rep = QPushButton("Add")
        self.btn_add_rep.setToolTip("Add a new rep")
        self.btn_add_rep.clicked.connect(self._open_add_rep_dialog)
        rep_btn_row.addWidget(self.btn_add_rep)
        self.btn_remove_rep = QPushButton("Remove")
        self.btn_remove_rep.setToolTip("Remove an existing rep")
        self.btn_remove_rep.clicked.connect(self._open_remove_rep_dialog)
        rep_btn_row.addWidget(self.btn_remove_rep)
        rep_section.addLayout(rep_btn_row)

        rep_section.addWidget(QLabel("Rep:"))
        self.combo_rep = QComboBox()
        self.combo_rep.currentIndexChanged.connect(self._on_active_rep_changed)
        rep_section.addWidget(self.combo_rep)

        rep_section.addWidget(QLabel("Start (s):"))
        self.spin_rep_start = QDoubleSpinBox()
        self.spin_rep_start.setRange(0.0, 9999.0)
        self.spin_rep_start.setDecimals(2)
        self.spin_rep_start.setSingleStep(0.05)
        self.spin_rep_start.setSuffix(" s")
        self.spin_rep_start.valueChanged.connect(self._on_rep_start_changed)
        rep_section.addWidget(self.spin_rep_start)

        rep_section.addWidget(QLabel("End (s):"))
        self.spin_rep_end = QDoubleSpinBox()
        self.spin_rep_end.setRange(0.05, 9999.0)
        self.spin_rep_end.setDecimals(2)
        self.spin_rep_end.setSingleStep(0.05)
        self.spin_rep_end.setSuffix(" s")
        self.spin_rep_end.valueChanged.connect(self._on_rep_end_changed)
        rep_section.addWidget(self.spin_rep_end)

        rep_section.addWidget(QLabel("Duration (s):"))
        self.spin_rep_duration = QDoubleSpinBox()
        self.spin_rep_duration.setRange(0.05, 9999.0)
        self.spin_rep_duration.setDecimals(2)
        self.spin_rep_duration.setSingleStep(0.05)
        self.spin_rep_duration.setSuffix(" s")
        self.spin_rep_duration.valueChanged.connect(self._on_rep_duration_changed)
        rep_section.addWidget(self.spin_rep_duration)

        self.lbl_rep_hint = QLabel()
        self.lbl_rep_hint.setWordWrap(True)
        self.lbl_rep_hint.setStyleSheet("QLabel { color: #555; font-size: 11px; }")
        rep_section.addWidget(self.lbl_rep_hint)

        sidebar_layout.addWidget(rep_section)

        # Hand diagram (compact)
        self.hand_widget = HandWidget()
        self.hand_widget.setMaximumHeight(160)
        sidebar_layout.addWidget(self.hand_widget)

        # ── Force Channels section ───────────────────────────────────────
        force_section = CollapsibleSection("Force Channels")

        self.chk_filter = QCheckBox("Low-pass force")
        self.chk_filter.setChecked(True)
        self.chk_filter.stateChanged.connect(self._refresh_plot)
        force_section.addWidget(self.chk_filter)

        sep1 = QFrame()
        sep1.setFrameShape(QFrame.HLine)
        sep1.setFrameShadow(QFrame.Sunken)
        force_section.addWidget(sep1)

        self.force_checks = {}
        for ch in range(10):
            label = ALL_FORCE_LABELS[ch]
            chk = QCheckBox(label)
            chk.setChecked(ch < 5)
            chk.setStyleSheet(f"QCheckBox {{ color: {ALL_FORCE_COLORS[ch]}; font-weight: bold; }}")
            chk.stateChanged.connect(self._refresh_plot)
            self.force_checks[ch] = chk

        force_grid = QVBoxLayout()
        force_grid.setContentsMargins(0, 0, 0, 0)
        force_grid.setSpacing(2)
        for row in range(5):
            pair_row = QHBoxLayout()
            pair_row.setContentsMargins(0, 0, 0, 0)
            pair_row.setSpacing(10)
            pair_row.addWidget(self.force_checks[row + 5])  # L1-L5
            pair_row.addWidget(self.force_checks[row])      # R1-R5
            pair_row.addStretch()
            force_grid.addLayout(pair_row)
        force_section.addLayout(force_grid)

        cue_sep = QFrame()
        cue_sep.setFrameShape(QFrame.HLine)
        cue_sep.setFrameShadow(QFrame.Sunken)
        force_section.addWidget(cue_sep)

        self.chk_cue = QCheckBox("CUE")
        self.chk_cue.setChecked(False)
        self.chk_cue.stateChanged.connect(self._refresh_plot)
        force_section.addWidget(self.chk_cue)

        sidebar_layout.addWidget(force_section)

        # ── EMG Channels section ─────────────────────────────────────────
        emg_section = CollapsibleSection("EMG Channels")
        self.emg_section = emg_section

        self.chk_emg = QCheckBox("Show EMG")
        self.chk_emg.setChecked(True)
        self.chk_emg.stateChanged.connect(self._refresh_plot)
        emg_section.addWidget(self.chk_emg)

        sep2 = QFrame()
        sep2.setFrameShape(QFrame.HLine)
        sep2.setFrameShadow(QFrame.Sunken)
        emg_section.addWidget(sep2)

        self.emg_checks = {}
        for ch in range(4):
            label = EMG_LABELS[ch]
            chk = QCheckBox(label)
            chk.setChecked(True)
            chk.setStyleSheet(f"QCheckBox {{ color: {EMG_COLORS[ch]}; font-weight: bold; }}")
            chk.stateChanged.connect(self._refresh_plot)
            self.emg_checks[ch] = chk
            emg_section.addWidget(chk)

        self.chk_emg_env = QCheckBox("EMG envelope")
        self.chk_emg_env.setChecked(False)
        self.chk_emg_env.stateChanged.connect(self._refresh_plot)
        emg_section.addWidget(self.chk_emg_env)

        sidebar_layout.addWidget(emg_section)
        sidebar_layout.addStretch()

        # Wrap sidebar in a scroll area
        self.sidebar_scroll = QScrollArea()
        self.sidebar_scroll.setWidget(sidebar_inner)
        self.sidebar_scroll.setWidgetResizable(True)
        self.sidebar_scroll.setMinimumWidth(200)
        self.sidebar_scroll.setMaximumWidth(300)
        self.sidebar_scroll.setFrameShape(QFrame.NoFrame)
        self.sidebar_scroll.setStyleSheet(
            "QScrollArea { background: #f5f5f5; border-left: 1px solid #ddd; }"
        )

        self.splitter.addWidget(self.sidebar_scroll)
        self.splitter.setStretchFactor(0, 1)   # plots stretch
        self.splitter.setStretchFactor(1, 0)   # sidebar stays compact
        self.splitter.setSizes([900, 240])

        # ── Status bar ───────────────────────────────────────────────────
        self.lbl_status = QLabel(
            ""
        )
        self.lbl_status.setFont(QFont(MONO_FONT, 9))
        self.lbl_status.setAlignment(Qt.AlignCenter)

        # ── Assemble main layout ─────────────────────────────────────────
        main_layout.addLayout(nav_bar)
        main_layout.addWidget(self.splitter, stretch=1)
        main_layout.addWidget(self.lbl_status)

        # Shortcuts
        QShortcut(Qt.Key_Left, self, self._prev)
        QShortcut(Qt.Key_Right, self, self._next)
        QShortcut(Qt.Key_Home, self, self._reset_zoom)
        QShortcut(Qt.Key_H, self, self._reset_zoom)
        QShortcut(Qt.Key_P, self, self._toggle_sidebar_shortcut)
        QShortcut(Qt.Key_Delete, self, self._remove_active_rep)
        QShortcut(Qt.Key_Backspace, self, self._remove_active_rep)

        self.plot_widget.scene().installEventFilter(self)
        self._update_rep_hint()
        self._update_rep_controls()

    def _toggle_sidebar(self, checked):
        self.sidebar_scroll.setVisible(checked)
        self._update_sidebar_toggle_icon()

    def _toggle_sidebar_shortcut(self):
        self.btn_sidebar_toggle.toggle()
        self._toggle_sidebar(self.btn_sidebar_toggle.isChecked())

    def _update_sidebar_toggle_icon(self):
        icon_type = QStyle.SP_ArrowLeft if self.btn_sidebar_toggle.isChecked() else QStyle.SP_ArrowRight
        self.btn_sidebar_toggle.setIcon(self.style().standardIcon(icon_type))
        self.btn_sidebar_toggle.setIconSize(QSize(14, 14))

    def eventFilter(self, watched, event):
        if hasattr(self, 'plot_widget') and watched is self.plot_widget.scene():
            if event.type() == QEvent.GraphicsSceneMousePress:
                if self._handle_rep_drag_press(event):
                    return True
            elif event.type() == QEvent.GraphicsSceneMouseMove:
                if self._handle_rep_drag_move(event):
                    return True
            elif event.type() == QEvent.GraphicsSceneMouseRelease:
                if self._handle_rep_drag_release(event):
                    return True
        return super().eventFilter(watched, event)

    def _rep_add_hint_text(self):
        return "You can also add by Shift + left-drag on the instructed plot. Remove opens a rep dialog, and Delete/Backspace removes the selected rep."

    def _default_new_rep_start_sec(self):
        buffer_s = 0.25
        if self._reps and hasattr(self, '_Fs'):
            last_end_sec = self._reps[-1][1] / self._Fs
            return min(max(0.0, last_end_sec + buffer_s), max(0.0, (self._N - 2) / self._Fs))
        return 0.0

    def _default_new_rep_length_sec(self):
        return 0.5

    def _update_rep_hint(self):
        if hasattr(self, 'lbl_rep_hint'):
            self.lbl_rep_hint.setText(self._rep_add_hint_text())

    def _scene_sample_from_pos(self, scene_pos, require_inside=True):
        if not getattr(self, '_instr_plot', None) or not hasattr(self, '_Fs'):
            return None
        vb = self._instr_plot.vb
        if require_inside and not vb.sceneBoundingRect().contains(scene_pos):
            return None
        mouse_point = vb.mapSceneToView(scene_pos)
        return max(0, min(self._N - 1, round(mouse_point.x() * self._Fs)))

    def _is_rep_add_trigger(self, event):
        return event.button() == Qt.LeftButton and bool(event.modifiers() & Qt.ShiftModifier)

    def _handle_rep_drag_press(self, event):
        if not self._is_rep_add_trigger(event):
            return False
        start_samp = self._scene_sample_from_pos(event.scenePos(), require_inside=True)
        if start_samp is None:
            return False
        self._add_drag_active = True
        self._add_drag_start_samp = start_samp
        self._set_add_preview(start_samp, start_samp)
        event.accept()
        return True

    def _handle_rep_drag_move(self, event):
        if not self._add_drag_active:
            return False
        end_samp = self._scene_sample_from_pos(event.scenePos(), require_inside=False)
        if end_samp is None:
            return False
        self._set_add_preview(self._add_drag_start_samp, end_samp)
        event.accept()
        return True

    def _handle_rep_drag_release(self, event):
        if not self._add_drag_active:
            return False
        end_samp = self._scene_sample_from_pos(event.scenePos(), require_inside=False)
        start_samp = self._add_drag_start_samp
        self._add_drag_active = False
        self._add_drag_start_samp = None
        self._clear_add_preview()

        if end_samp is None or start_samp is None:
            event.accept()
            return True

        min_len = max(2, round(0.05 * self._Fs))
        if abs(end_samp - start_samp) >= min_len:
            self._add_rep(min(start_samp, end_samp), max(start_samp, end_samp))

        event.accept()
        return True

    def _clear_add_preview(self):
        for item in self._add_preview_regions:
            try:
                item.scene().removeItem(item)
            except Exception:
                pass
        self._add_preview_regions = []

    def _set_add_preview(self, start_samp, end_samp):
        self._clear_add_preview()
        if not self._plots or not hasattr(self, '_Fs'):
            return
        lo = min(start_samp, end_samp) / self._Fs
        hi = max(start_samp, end_samp) / self._Fs
        if hi <= lo:
            hi = lo + (1.0 / self._Fs)
        for plot in self._plots:
            region = pg.LinearRegionItem(
                [lo, hi],
                movable=False,
                brush=pg.mkBrush(0, 119, 187, 45),
                pen=pg.mkPen((0, 119, 187, 180), width=1.5, style=Qt.DashLine),
            )
            region.setZValue(200)
            plot.addItem(region)
            self._add_preview_regions.append(region)

    def _find_nearest_rep_idx(self, click_samp):
        if not self._reps:
            return None
        dists = [min(abs(rep[0] - click_samp), abs(rep[1] - click_samp)) for rep in self._reps]
        return int(np.argmin(dists))

    def _set_active_rep_idx(self, idx):
        if idx is not None and not (0 <= idx < len(self._reps)):
            idx = None
        self._active_rep_idx = idx
        self._update_rep_controls()

    def _update_rep_controls(self):
        if not hasattr(self, 'combo_rep'):
            return
        self._rep_controls_sync = True
        has_reps = bool(self._reps)
        self.btn_add_rep.setEnabled(self._data_loaded)
        if has_reps and self._active_rep_idx is None:
            self._active_rep_idx = 0
        if not has_reps:
            self._active_rep_idx = None

        self.combo_rep.blockSignals(True)
        self.combo_rep.clear()
        for i in range(len(self._reps)):
            self.combo_rep.addItem(f"Rep {i + 1}")
        self.combo_rep.setEnabled(has_reps)
        if has_reps and self._active_rep_idx is not None:
            self.combo_rep.setCurrentIndex(self._active_rep_idx)
        self.combo_rep.blockSignals(False)

        self.btn_remove_rep.setEnabled(has_reps and self._active_rep_idx is not None)
        self.spin_rep_start.setEnabled(has_reps and self._active_rep_idx is not None)
        self.spin_rep_end.setEnabled(has_reps and self._active_rep_idx is not None)
        self.spin_rep_duration.setEnabled(has_reps and self._active_rep_idx is not None)

        if has_reps and self._active_rep_idx is not None and hasattr(self, '_Fs'):
            rep = self._reps[self._active_rep_idx]
            start_s = rep[0] / self._Fs
            end_s = rep[1] / self._Fs
            dur_s = max(1, rep[1] - rep[0]) / self._Fs
            self.spin_rep_start.blockSignals(True)
            self.spin_rep_end.blockSignals(True)
            self.spin_rep_duration.blockSignals(True)
            self.spin_rep_start.setValue(start_s)
            self.spin_rep_end.setValue(end_s)
            self.spin_rep_duration.setValue(dur_s)
            self.spin_rep_start.blockSignals(False)
            self.spin_rep_end.blockSignals(False)
            self.spin_rep_duration.blockSignals(False)
        else:
            self.spin_rep_start.blockSignals(True)
            self.spin_rep_end.blockSignals(True)
            self.spin_rep_duration.blockSignals(True)
            self.spin_rep_start.setValue(0.0)
            self.spin_rep_end.setValue(0.05)
            self.spin_rep_duration.setValue(0.05)
            self.spin_rep_start.blockSignals(False)
            self.spin_rep_end.blockSignals(False)
            self.spin_rep_duration.blockSignals(False)

        self._rep_controls_sync = False

    def _open_add_rep_dialog(self):
        if not hasattr(self, '_Fs') or not hasattr(self, '_N'):
            return

        dialog = QDialog(self)
        dialog.setWindowTitle("Add a new rep")
        layout = QVBoxLayout(dialog)

        title = QLabel("<b>Add a new rep</b>")
        layout.addWidget(title)

        hint = QLabel(
            'Hint: you can also add reps by selecting force data using "Shift + left mouse button".'
        )
        hint.setWordWrap(True)
        layout.addWidget(hint)

        form = QFormLayout()
        max_sec = max(0.05, self._N / self._Fs)
        default_start = self._default_new_rep_start_sec()
        default_duration = self._default_new_rep_length_sec()
        default_end = min(max_sec, default_start + default_duration)

        start_edit = QDoubleSpinBox(dialog)
        start_edit.setRange(0.0, max_sec)
        start_edit.setDecimals(2)
        start_edit.setSingleStep(0.05)
        start_edit.setSuffix(" s")
        start_edit.setValue(default_start)
        form.addRow("Start (s):", start_edit)

        end_edit = QDoubleSpinBox(dialog)
        end_edit.setRange(0.05, max_sec)
        end_edit.setDecimals(2)
        end_edit.setSingleStep(0.05)
        end_edit.setSuffix(" s")
        end_edit.setValue(default_end)
        form.addRow("End (s):", end_edit)

        duration_edit = QDoubleSpinBox(dialog)
        duration_edit.setRange(0.05, max_sec)
        duration_edit.setDecimals(2)
        duration_edit.setSingleStep(0.05)
        duration_edit.setSuffix(" s")
        duration_edit.setValue(default_duration)
        form.addRow("Duration (s):", duration_edit)
        layout.addLayout(form)

        syncing = {"active": False}

        def _sync_from_start_or_end():
            if syncing["active"]:
                return
            syncing["active"] = True
            end_val = max(start_edit.value() + 0.05, end_edit.value())
            end_edit.setValue(min(max_sec, end_val))
            duration_edit.setValue(max(0.05, end_edit.value() - start_edit.value()))
            syncing["active"] = False

        def _sync_from_duration():
            if syncing["active"]:
                return
            syncing["active"] = True
            end_edit.setValue(min(max_sec, start_edit.value() + duration_edit.value()))
            duration_edit.setValue(max(0.05, end_edit.value() - start_edit.value()))
            syncing["active"] = False

        start_edit.valueChanged.connect(lambda _v: _sync_from_start_or_end())
        end_edit.valueChanged.connect(lambda _v: _sync_from_start_or_end())
        duration_edit.valueChanged.connect(lambda _v: _sync_from_duration())

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)

        if dialog.exec_() != QDialog.Accepted:
            return

        start_sec = float(start_edit.value())
        end_sec = max(start_sec + 0.05, float(end_edit.value()))
        start_samp = max(0, min(self._N - 2, round(start_sec * self._Fs)))
        end_samp = min(self._N - 1, max(start_samp + 1, round(end_sec * self._Fs)))
        self._add_rep(start_samp, end_samp)

    def _open_remove_rep_dialog(self):
        if not self._reps or not hasattr(self, '_Fs'):
            QMessageBox.information(self, "Remove rep", "There are no reps to remove in this trial.")
            return

        dialog = QDialog(self)
        dialog.setWindowTitle("Remove rep")
        layout = QVBoxLayout(dialog)

        title = QLabel("<b>Remove rep</b>")
        layout.addWidget(title)

        form = QFormLayout()
        rep_combo = QComboBox(dialog)
        for i in range(len(self._reps)):
            rep_combo.addItem(f"Rep {i + 1}")
        rep_combo.setCurrentIndex(self._active_rep_idx or 0)
        form.addRow("Rep to remove:", rep_combo)

        lbl_start = QLabel()
        lbl_end = QLabel()
        lbl_duration = QLabel()
        form.addRow("Start (s):", lbl_start)
        form.addRow("End (s):", lbl_end)
        form.addRow("Duration (s):", lbl_duration)
        layout.addLayout(form)

        def _update_labels(idx):
            rep = self._reps[idx]
            start_sec = rep[0] / self._Fs
            end_sec = rep[1] / self._Fs
            duration_sec = max(1, rep[1] - rep[0]) / self._Fs
            lbl_start.setText(f"{start_sec:.2f}")
            lbl_end.setText(f"{end_sec:.2f}")
            lbl_duration.setText(f"{duration_sec:.2f}")

        rep_combo.currentIndexChanged.connect(_update_labels)
        _update_labels(rep_combo.currentIndex())

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)

        if dialog.exec_() != QDialog.Accepted:
            return

        self._set_active_rep_idx(rep_combo.currentIndex())
        self._remove_active_rep()

    def _add_rep(self, start_samp, end_samp):
        rep = [int(start_samp), int(end_samp)]
        self._reps.append(rep)
        self._reps.sort(key=lambda x: x[0])
        self._set_active_rep_idx(next(i for i, item in enumerate(self._reps) if item is rep))
        self._saved_to_disk = False
        self._auto_save_review()
        self._draw_plot()

    def _remove_active_rep(self):
        if self._active_rep_idx is None or not self._reps:
            return
        del self._reps[self._active_rep_idx]
        next_idx = min(self._active_rep_idx, len(self._reps) - 1) if self._reps else None
        self._set_active_rep_idx(next_idx)
        self._saved_to_disk = False
        self._auto_save_review()
        self._draw_plot()

    def _on_active_rep_changed(self, idx):
        if self._rep_controls_sync:
            return
        self._set_active_rep_idx(idx if idx >= 0 else None)
        self._draw_plot()

    def _update_active_rep_bounds(self, start_samp, end_samp):
        if self._active_rep_idx is None or not self._reps:
            return
        rep = [int(start_samp), int(end_samp)]
        remaining = [item for i, item in enumerate(self._reps) if i != self._active_rep_idx]
        remaining.append(rep)
        remaining.sort(key=lambda x: x[0])
        self._reps = remaining
        self._set_active_rep_idx(next(i for i, item in enumerate(self._reps) if item is rep))
        self._saved_to_disk = False
        self._auto_save_review()
        self._draw_plot()

    def _on_rep_start_changed(self, value):
        if self._rep_controls_sync or self._active_rep_idx is None or not hasattr(self, '_Fs'):
            return
        rep = self._reps[self._active_rep_idx]
        rep_len = max(1, rep[1] - rep[0])
        start_samp = max(0, min(self._N - 2, round(value * self._Fs)))
        end_samp = min(self._N - 1, start_samp + rep_len)
        start_samp = max(0, end_samp - rep_len)
        self._update_active_rep_bounds(start_samp, end_samp)

    def _on_rep_end_changed(self, value):
        if self._rep_controls_sync or self._active_rep_idx is None or not hasattr(self, '_Fs'):
            return
        rep = self._reps[self._active_rep_idx]
        start_samp = rep[0]
        end_samp = max(start_samp + 1, round(value * self._Fs))
        end_samp = min(self._N - 1, end_samp)
        self._update_active_rep_bounds(start_samp, end_samp)

    def _on_rep_duration_changed(self, value):
        if self._rep_controls_sync or self._active_rep_idx is None or not hasattr(self, '_Fs'):
            return
        rep = self._reps[self._active_rep_idx]
        start_samp = rep[0]
        rep_len = max(1, round(value * self._Fs))
        end_samp = min(self._N - 1, start_samp + rep_len)
        start_samp = max(0, end_samp - rep_len)
        self._update_active_rep_bounds(start_samp, end_samp)

    def _on_method_changed(self, _idx=None):
        method = self._current_detection_method()
        self.spin_tkeo_k.setVisible(method == "tkeo")
        if hasattr(self, '_Fs'):
            self._redetect()

    def _on_tkeo_param_changed(self, _val=None):
        if self._current_detection_method() == "tkeo" and hasattr(self, '_Fs'):
            self._redetect()

    def _current_detection_method(self):
        return DETECT_METHODS.get(self.combo_method.currentText(), "threshold")

    def _schedule_redetect(self, _value=None, delay_ms=180):
        if not self._data_loaded:
            return
        self._redetect_timer.start(delay_ms)

    def _current_processing_settings(self):
        return dict(
            detection_method=self._current_detection_method(),
            detection_method_label=self.combo_method.currentText(),
            threshold_pct=float(self.spin_thr_pct.value()),
            tkeo_k=int(self.spin_tkeo_k.value()),
            force_lowpass_enabled=bool(self.chk_filter.isChecked()),
            force_lp_hz=float(self.spin_force_lp.value()),
            emg_bp_low_hz=float(self.spin_emg_lo.value()),
            emg_bp_high_hz=float(self.spin_emg_hi.value()),
            emg_notch_enabled=bool(self.chk_emg_notch.isChecked()),
            emg_notch_hz=float(self.spin_emg_notch.value()),
        )

    def _normalize_processing_settings(self, processing=None):
        base = self._current_processing_settings()
        proc = dict(processing or {})
        for key, value in base.items():
            proc.setdefault(key, value)
        return proc

    def _normalize_review_record(self, record):
        normalized = dict(record)
        normalized.setdefault('reps', [])
        normalized['processing'] = self._normalize_processing_settings(
            normalized.get('processing')
        )
        return normalized

    def _processing_settings_for_trial(self, idx):
        """Return the settings to use when loading a trial.

        Reviewed trials restore their own saved settings. New trials inherit the
        most recent reviewed settings earlier in the session when available;
        otherwise they keep the current UI settings.
        """
        if idx in self.review_results:
            record = self._normalize_review_record(self.review_results[idx])
            return record['processing']

        previous_reviewed = [trial_idx for trial_idx in self.review_results if trial_idx < idx]
        if previous_reviewed:
            last_reviewed_idx = max(previous_reviewed)
            record = self._normalize_review_record(self.review_results[last_reviewed_idx])
            return record['processing']

        return self._current_processing_settings()

    def _apply_processing_settings(self, processing):
        """Apply detection and filtering controls without triggering callbacks."""
        proc = self._normalize_processing_settings(processing)
        self._redetect_timer.stop()

        controls = (
            self.combo_method,
            self.spin_tkeo_k,
            self.spin_thr_pct,
            self.chk_filter,
            self.spin_force_lp,
            self.spin_emg_lo,
            self.spin_emg_hi,
            self.chk_emg_notch,
            self.spin_emg_notch,
        )
        for control in controls:
            control.blockSignals(True)

        method_label = proc.get('detection_method_label')
        if method_label not in DETECT_METHODS:
            method_name = proc.get('detection_method', 'threshold')
            method_label = next(
                (label for label, value in DETECT_METHODS.items() if value == method_name),
                next(iter(DETECT_METHODS)),
            )

        self.combo_method.setCurrentText(method_label)
        self.spin_tkeo_k.setValue(int(round(proc.get('tkeo_k', self.spin_tkeo_k.value()))))
        self.spin_thr_pct.setValue(int(round(proc.get('threshold_pct', self.spin_thr_pct.value()))))
        self.chk_filter.setChecked(bool(proc.get('force_lowpass_enabled', self.chk_filter.isChecked())))
        self.spin_force_lp.setValue(int(round(proc.get('force_lp_hz', self.spin_force_lp.value()))))
        self.spin_emg_lo.setValue(int(round(proc.get('emg_bp_low_hz', self.spin_emg_lo.value()))))
        self.spin_emg_hi.setValue(int(round(proc.get('emg_bp_high_hz', self.spin_emg_hi.value()))))
        self.chk_emg_notch.setChecked(bool(proc.get('emg_notch_enabled', self.chk_emg_notch.isChecked())))
        self.spin_emg_notch.setValue(int(round(proc.get('emg_notch_hz', self.spin_emg_notch.value()))))

        for control in controls:
            control.blockSignals(False)

        self.spin_tkeo_k.setVisible(self._current_detection_method() == "tkeo")
        self._update_emg_notch_controls()

    def _update_emg_notch_controls(self):
        self.spin_emg_notch.setEnabled(self.chk_emg_notch.isChecked())

    def _apply_emg_availability(self):
        """Show/hide EMG controls based on the loaded data (EMG is optional).

        New-format recordings have no EMG adapter, so their trials carry
        EMG=None; in that case the EMG panel and EMG filter settings are
        hidden instead of showing empty/placeholder channels.
        """
        n_emg = 0
        if getattr(self, 'data', None):
            n_emg = max((t['EMG'].shape[0] for t in self.data
                         if t.get('EMG') is not None), default=0)
        self.emg_n_channels = n_emg
        for w in getattr(self, '_emg_settings_widgets', []):
            w.setVisible(n_emg > 0)
        self.emg_section.setVisible(n_emg > 0)
        for ch, chk in self.emg_checks.items():
            chk.setVisible(ch < n_emg)

    def _on_emg_processing_changed(self, _value=None):
        self._update_emg_notch_controls()
        if not self._data_loaded:
            return
        self._saved_to_disk = False
        self._sync_current_review_if_reviewed()
        self._refresh_plot()

    def _trial_has_cue(self, trial=None):
        if trial is None:
            trial = self.data[self.current_idx]
        cue = trial.get('CUE')
        return cue is not None and getattr(cue, 'ndim', 0) == 2 and cue.shape[1] > 0

    def _update_display_toggles(self):
        has_cue = self._trial_has_cue()
        self.chk_cue.setEnabled(has_cue)
        if has_cue:
            self.chk_cue.setText("CUE")
            self.chk_cue.setToolTip("Show or hide the CUE overlay on the instructed channel")
        else:
            self.chk_cue.setText("CUE (none)")
            self.chk_cue.setToolTip("This trial has no CUE data")

    def _update_navigation_buttons(self):
        if not self._data_loaded:
            self.btn_prev.setEnabled(False)
            self.btn_next.setEnabled(False)
            return
        self.btn_prev.setEnabled(self.current_idx > 0)

        at_last = self.current_idx >= self.n_trials - 1
        current_reviewed = self.current_idx in self.review_results
        all_reviewed = len(self.review_results) >= self.n_trials

        if at_last:
            if all_reviewed and current_reviewed:
                self.btn_next.setText("Done")
                self.btn_next.setEnabled(False)
                self.btn_next.setToolTip("All trials reviewed")
            else:
                self.btn_next.setText("Finish")
                self.btn_next.setEnabled(True)
                self.btn_next.setToolTip("Mark this last trial reviewed")
        else:
            self.btn_next.setText("Next >")
            self.btn_next.setEnabled(True)
            self.btn_next.setToolTip("Go to the next trial")

    # ── Data processing ──────────────────────────────────────────────────
    def _get_trial_data(self):
        """Return filtered `(force, emg, cue, fs)` arrays for the current trial."""
        if not self._data_loaded:
            return None, None, None, None
        trial = self.data[self.current_idx]
        fs = trial['Fs']
        lp_hz = self.spin_force_lp.value()
        emg_lo = self.spin_emg_lo.value()
        emg_hi = self.spin_emg_hi.value()
        emg_notch_enabled = self.chk_emg_notch.isChecked()
        emg_notch_hz = self.spin_emg_notch.value()

        if self.chk_filter.isChecked():
            force_filt = np.vstack([
                filter_force(trial['Force'][ch], fs, lp_hz=lp_hz)
                for ch in range(trial['Force'].shape[0])
            ])
        else:
            force_filt = trial['Force'].astype(float)

        if trial['EMG'] is None:
            emg_filt = None
        else:
            emg_filt = np.vstack([
                process_emg(
                    trial['EMG'][ch],
                    fs,
                    bp_low=emg_lo,
                    bp_high=emg_hi,
                    notch_enabled=emg_notch_enabled,
                    notch_hz=emg_notch_hz,
                )
                for ch in range(trial['EMG'].shape[0])
            ])

        return force_filt, emg_filt, trial['CUE'], fs

    def _run_detection(self):
        """Detect repetition boundaries on the instructed force channel."""
        if not self._data_loaded:
            return []
        trial = self.data[self.current_idx]
        fs = trial['Fs']
        finger, _, task_type = parse_task(trial['Task'])
        n_reps = N_DETECT.get(task_type, 1)
        instr_ch = (finger - 1) if finger is not None else 0

        force_filt, _, _, _ = self._get_trial_data()
        signal = force_filt[instr_ch].copy()
        # Remove baseline mean
        i0 = round(self._bsl_start * fs)
        i1 = min(round(self._bsl_end * fs), len(signal))
        if i1 > i0:
            signal -= signal[i0:i1].mean()
            baseline_slice = (i0, i1)
        else:
            baseline_slice = None
        # Remove linear trend for TAP only (detrend destroys sustained HOLD/MVC signals)
        if task_type == 'TAP':
            signal = scipy.signal.detrend(signal, type='linear')

        method = self._current_detection_method()
        if method == "tkeo":
            reps = detect_reps_tkeo(
                signal,
                fs,
                n_reps,
                task_type=task_type,
                k=self.spin_tkeo_k.value(),
                baseline_slice=baseline_slice,
            )
        else:
            reps = detect_reps(
                signal,
                fs,
                n_reps,
                task_type,
                thr_pct=self.spin_thr_pct.value(),
            )

        return [list(rep) for rep in reps]

    # ── Load trial ───────────────────────────────────────────────────────
    def _load_trial(self, idx):
        self.current_idx = idx
        self.spin_idx.blockSignals(True)
        self.spin_idx.setValue(idx + 1)  # display 1-based
        self.spin_idx.blockSignals(False)

        trial = self.data[idx]
        finger, _, task_type = parse_task(trial['Task'])

        self.hand_widget.set_active_finger(finger)
        self._update_display_toggles()
        self._apply_processing_settings(self._processing_settings_for_trial(idx))

        if idx in self.review_results:
            rr = self._normalize_review_record(self.review_results[idx])
            self._reps = [list(rep) for rep in rr['reps']]
            self._bsl_start = rr.get('bsl_start', BASELINE_START_S)
            self._bsl_end = rr.get('bsl_end', BASELINE_END_S)
            self._pre_ms = rr.get('pre_ms', TASK_DEFAULTS.get(task_type, TASK_DEFAULTS['TAP'])['pre_ms'])
            self._post_ms = rr.get('post_ms', TASK_DEFAULTS.get(task_type, TASK_DEFAULTS['TAP'])['post_ms'])
        else:
            defaults = TASK_DEFAULTS.get(task_type, TASK_DEFAULTS['TAP'])
            self._bsl_start = BASELINE_START_S
            self._bsl_end = BASELINE_END_S
            self._pre_ms = defaults['pre_ms']
            self._post_ms = defaults['post_ms']
            self._reps = self._run_detection()
        self._clear_add_preview()
        self._add_drag_active = False
        self._set_active_rep_idx(0 if self._reps else None)

        for spin in (self.spin_bsl_start, self.spin_bsl_end, self.spin_pre, self.spin_post):
            spin.blockSignals(True)
        self.spin_bsl_start.setValue(self._bsl_start)
        self.spin_bsl_end.setValue(self._bsl_end)
        self.spin_pre.setValue(int(self._pre_ms))
        self.spin_post.setValue(int(self._post_ms))
        for spin in (self.spin_bsl_start, self.spin_bsl_end, self.spin_pre, self.spin_post):
            spin.blockSignals(False)

        self._update_badge()
        self._update_info_label()
        self._draw_plot()
        self._update_rep_controls()
        self._update_progress()
        self._check_all_reviewed()
        self._update_navigation_buttons()

    # ── Drawing ──────────────────────────────────────────────────────────
    def _add_inline_label(self, plot, text, color='#333333', bg='rgba(255,255,255,0.75)'):
        label = pg.TextItem(
            html=f"<span style='color:{color}; background:{bg}; "
                 f"padding:2px 8px; font-weight:bold; font-size:10px'>"
                 f"{text}</span>",
            anchor=(0, 0),
        )
        label.setZValue(100)
        plot.addItem(label, ignoreBounds=True)

        def _reposition():
            vr = plot.viewRange()
            label.setPos(vr[0][0], vr[1][1])
        plot.sigRangeChanged.connect(_reposition)
        QTimer.singleShot(0, _reposition)
        return label

    def _setup_plot_axis(self, p, axis_pen):
        """Common axis setup: fixed left-axis width, pen, grid."""
        p.showGrid(x=True, y=True, alpha=0.15)
        p.getAxis('bottom').setPen(axis_pen)
        p.getAxis('left').setPen(axis_pen)
        p.getAxis('left').setWidth(LEFT_AXIS_WIDTH)

    def _draw_plot(self):
        if not self._data_loaded:
            self._show_empty_plot_message()
            return
        self.plot_widget.clear()
        self._overlay_items = []
        self._plots = []
        self._instr_plot = None
        self._add_preview_regions = []

        try:
            self.plot_widget.ci.layout.setVerticalSpacing(0)
            self.plot_widget.ci.layout.setContentsMargins(0, 0, 0, 0)
        except Exception:
            pass

        trial = self.data[self.current_idx]
        Fs = trial['Fs']
        finger, _, _ = parse_task(trial['Task'])
        instr_ch = (finger - 1) if finger is not None else 0

        force_filt, emg_filt, cue_data, _ = self._get_trial_data()
        N = force_filt.shape[1]
        t = np.arange(N) / Fs
        cue_ok = cue_data is not None and cue_data.ndim == 2 and cue_data.shape[1] > 0

        axis_pen = pg.mkPen('#555555', width=1)
        first_plot = None
        row_idx = 0

        # For ALL5 tasks (finger=None), all R1-R5 are instructed
        is_all5 = (finger is None)
        instr_channels = set(range(5)) if is_all5 else {instr_ch}

        def _finalize_plot(plot, stretch):
            nonlocal first_plot, row_idx
            plot.setXRange(t[0], t[-1])
            if first_plot is None:
                first_plot = plot
            else:
                plot.setXLink(first_plot)
            self._plots.append(plot)
            self.plot_widget.ci.layout.setRowStretchFactor(row_idx, stretch)
            row_idx += 1

        # Which force channels are visible
        visible_force = [ch for ch in range(10) if self.force_checks[ch].isChecked()]

        # Mouse click — connect only once
        if not self._mouse_click_connected:
            self.plot_widget.scene().sigMouseClicked.connect(self._on_plot_click)
            self._mouse_click_connected = True
        self._Fs = Fs
        self._N = N
        self._t = t

        # ── Force channels (individual, instructed highlighted) ──────────
        if visible_force:
            for ch in visible_force:
                if row_idx > 0:
                    self.plot_widget.nextRow()
                p_ch = self.plot_widget.addPlot()
                p_ch.setLabel('left', 'mV')
                self._setup_plot_axis(p_ch, axis_pen)

                is_instr = (ch in instr_channels)
                col = ALL_FORCE_COLORS[ch]
                lw = 2.0 if is_instr else 1.0
                p_ch.plot(t, force_filt[ch], pen=pg.mkPen(col, width=lw))

                # Highlight instructed channel(s)
                if is_instr:
                    p_ch.getViewBox().setBackgroundColor('#EDF2FA')
                    label_text = f"{ALL_FORCE_LABELS[ch]} (instructed)"
                    self._add_inline_label(p_ch, label_text, color='#1565C0')
                    # Set first instructed as click target for repetition add/remove
                    if self._instr_plot is None:
                        self._instr_plot = p_ch
                    # CUE overlay on the primary instructed channel
                    if ch == instr_ch and self.chk_cue.isChecked() and cue_ok:
                        cue_sig = cue_data[1, :]
                        scale = (np.max(np.abs(force_filt[instr_ch]))
                                 / (np.max(np.abs(cue_sig)) + 1e-9))
                        t_cue = np.arange(len(cue_sig)) / Fs
                        p_ch.plot(
                            t_cue, cue_sig * scale,
                            pen=pg.mkPen('#E53935', width=1.0, style=Qt.DashLine),
                        )
                else:
                    self._add_inline_label(p_ch, ALL_FORCE_LABELS[ch], color=col)

                _finalize_plot(p_ch, 1)

        # ── Panel 3: EMG channels (skipped when the recording has no EMG) ─
        visible_emg = (
            [ch for ch in range(emg_filt.shape[0])
             if ch in self.emg_checks and self.emg_checks[ch].isChecked()]
            if emg_filt is not None else []
        )
        if self.chk_emg.isChecked() and visible_emg:
            if self.chk_emg_env.isChecked():
                emg_disp = np.vstack([
                    emg_envelope(emg_filt[ch], Fs)
                    for ch in range(emg_filt.shape[0])
                ])
            else:
                emg_disp = emg_filt

            for ch in visible_emg:
                if row_idx > 0:
                    self.plot_widget.nextRow()
                p_ch = self.plot_widget.addPlot()
                p_ch.setLabel('left', 'mV')
                self._setup_plot_axis(p_ch, axis_pen)

                col = EMG_COLORS[ch] if ch < len(EMG_COLORS) else '#333333'
                p_ch.plot(t, emg_disp[ch], pen=pg.mkPen(col, width=1.2))
                emg_lbl = EMG_LABELS[ch] if ch < len(EMG_LABELS) else f'Ch{ch + 1}'
                self._add_inline_label(
                    p_ch,
                    f"{emg_lbl} \u2014 {'Envelope' if self.chk_emg_env.isChecked() else 'Filtered'}",
                    color=col,
                )

                _finalize_plot(p_ch, 1)

        if self._instr_plot is None:
            self._instr_plot = first_plot

        # Hide bottom axis on all but last plot
        for i, p in enumerate(self._plots):
            if i < len(self._plots) - 1:
                p.hideAxis('bottom')
            else:
                p.setLabel('bottom', 'Time', units='s')

        self._draw_overlays()

    def _draw_overlays(self):
        """Draw baseline lines, repetition onset/offset lines, cut-window lines on all plots."""
        if not self._plots:
            self._update_status_line()
            return

        Fs = self._Fs
        t = self._t

        # Remove old overlays
        for item, plot in self._overlay_items:
            try:
                plot.removeItem(item)
            except Exception:
                pass
        self._overlay_items = []

        def _add(item, plot):
            plot.addItem(item)
            self._overlay_items.append((item, plot))

        # ── Baseline: green region + edge lines | on all plots ───────────
        for p in self._plots:
            bsl_region = pg.LinearRegionItem(
                [self._bsl_start, self._bsl_end],
                movable=True,
                brush=pg.mkBrush(165, 214, 167, 50),
                pen=pg.mkPen(BSL_COLOR, width=1.5, style=Qt.DashLine),
            )
            bsl_region._is_baseline = True  # tag for sync logic
            bsl_region.sigRegionChanged.connect(self._on_bsl_region_moved)
            bsl_region.sigRegionChangeFinished.connect(self._schedule_redetect)
            bsl_region.setZValue(-5)
            _add(bsl_region, p)

        # ── Repetitions ──────────────────────────────────────────────────
        pre_s = self._pre_ms / 1000.0
        post_s = self._post_ms / 1000.0

        for i, rep in enumerate(self._reps):
            t_on = rep[0] / Fs
            t_off = rep[1] / Fs
            sta = max(t[0], t_on - pre_s)    # cut start
            end = min(t[-1], t_off + post_s)  # cut end
            is_active_rep = (i == self._active_rep_idx)

            for p_idx, p in enumerate(self._plots):
                # STA..END shaded region (the data that will be cut)
                cut_region = pg.LinearRegionItem(
                    [sta, end], movable=False,
                    brush=pg.mkBrush(100, 149, 237, 45 if is_active_rep else 25),
                    pen=pg.mkPen(None),
                )
                cut_region.setZValue(-10)
                _add(cut_region, p)

                # STA | (orange dashed)
                _add(pg.InfiniteLine(pos=sta, angle=90, movable=False,
                     pen=pg.mkPen(CUT_START_COLOR, width=1.2, style=Qt.DashLine)), p)

                # END | (navy dashed)
                _add(pg.InfiniteLine(pos=end, angle=90, movable=False,
                     pen=pg.mkPen(CUT_END_COLOR, width=1.2, style=Qt.DashLine)), p)

                # Onset | (red, draggable) — label only on first plot
                onset_kwargs = dict(
                    pos=t_on, angle=90, movable=True,
                    base_pen=pg.mkPen(EP_ONSET_COLOR, width=LINE_HOVER_WIDTH if is_active_rep else LINE_WIDTH),
                    hover_pen=pg.mkPen(EP_HOVER_COLOR, width=LINE_HOVER_WIDTH),
                )
                if p_idx == 0:
                    onset_kwargs['label'] = f'On{i+1}'
                    onset_kwargs['labelOpts'] = {
                        'position': 0.95, 'color': (210, 40, 40), 'movable': True,
                    }
                onset_line = HoverInfiniteLine(**onset_kwargs)
                onset_line._rep_idx = i
                onset_line._is_onset = True
                onset_line.sigPositionChanged.connect(self._on_rep_line_moved)
                onset_line.sigPositionChangeFinished.connect(self._on_rep_line_change_finished)
                _add(onset_line, p)

                # Offset | (blue, draggable) — label only on first plot
                offset_kwargs = dict(
                    pos=t_off, angle=90, movable=True,
                    base_pen=pg.mkPen(EP_OFFSET_COLOR, width=LINE_HOVER_WIDTH if is_active_rep else LINE_WIDTH),
                    hover_pen=pg.mkPen(EP_HOVER_COLOR, width=LINE_HOVER_WIDTH),
                )
                if p_idx == 0:
                    offset_kwargs['label'] = f'Off{i+1}'
                    offset_kwargs['labelOpts'] = {
                        'position': 0.90, 'color': (30, 90, 200), 'movable': True,
                    }
                offset_line = HoverInfiniteLine(**offset_kwargs)
                offset_line._rep_idx = i
                offset_line._is_onset = False
                offset_line.sigPositionChanged.connect(self._on_rep_line_moved)
                offset_line.sigPositionChangeFinished.connect(self._on_rep_line_change_finished)
                _add(offset_line, p)

            # Repetition label at bottom of the first plot only
            p0 = self._plots[0]
            rep_label = pg.TextItem(
                html=f"<span style='color:#424242; background:{'rgba(187, 222, 251, 0.95)' if is_active_rep else 'rgba(255,255,255,0.85)'}; "
                     f"padding:1px 5px; font-weight:bold; font-size:9px'>"
                     f"Rep {i+1}  {(rep[1]-rep[0])/Fs:.2f}s</span>",
                anchor=(0, 0),
            )
            rep_label.setZValue(50)
            p0.addItem(rep_label, ignoreBounds=True)
            self._overlay_items.append((rep_label, p0))

            def _make_rep_repos(lbl, x_pos, plot):
                def _repos():
                    vr = plot.viewRange()
                    lbl.setPos(x_pos, vr[1][0])
                return _repos
            repo_fn = _make_rep_repos(rep_label, t_on, p0)
            p0.sigRangeChanged.connect(repo_fn)
            QTimer.singleShot(0, repo_fn)

        self._update_status_line()

    def _on_bsl_region_moved(self, region):
        lo, hi = region.getRegion()
        self._bsl_start = lo
        self._bsl_end = hi

        self.spin_bsl_start.blockSignals(True)
        self.spin_bsl_end.blockSignals(True)
        self.spin_bsl_start.setValue(lo)
        self.spin_bsl_end.setValue(hi)
        self.spin_bsl_start.blockSignals(False)
        self.spin_bsl_end.blockSignals(False)

        # Sync other baseline regions (only those tagged as baseline)
        for item, _p in self._overlay_items:
            if (isinstance(item, pg.LinearRegionItem) and item is not region
                    and getattr(item, '_is_baseline', False)):
                item.blockSignals(True)
                item.setRegion([lo, hi])
                item.blockSignals(False)

        self._saved_to_disk = False

    def _on_rep_line_moved(self, line):
        rep_idx = line._rep_idx
        self._set_active_rep_idx(rep_idx)
        is_onset = line._is_onset
        Fs = self._Fs
        min_sep = max(1, round(0.05 * Fs))
        pos_samp = max(0, min(self._N - 1, round(line.value() * Fs)))

        if is_onset:
            pos_samp = min(pos_samp, max(0, self._reps[rep_idx][1] - min_sep))
            self._reps[rep_idx][0] = pos_samp
        else:
            pos_samp = max(pos_samp, min(self._N - 1, self._reps[rep_idx][0] + min_sep))
            self._reps[rep_idx][1] = pos_samp

        pos_sec = pos_samp / Fs
        if abs(line.value() - pos_sec) > (0.5 / Fs):
            line.blockSignals(True)
            line.setValue(pos_sec)
            line.blockSignals(False)

        # Sync same repetition/type lines across all plots
        for item, _p in self._overlay_items:
            if (isinstance(item, HoverInfiniteLine) and item is not line
                    and hasattr(item, '_rep_idx') and item._rep_idx == rep_idx
                    and item._is_onset == is_onset):
                item.blockSignals(True)
                item.setValue(pos_sec)
                item.blockSignals(False)

        self._saved_to_disk = False
        self._update_status_line()
        self._update_info_label()
        self._update_rep_controls()

    def _on_rep_line_change_finished(self, _line):
        self._saved_to_disk = False
        self._auto_save_review()
        self._draw_overlays()
        self._update_rep_controls()

    def _on_plot_click(self, event):
        if not hasattr(self, '_instr_plot'):
            return

        pos = event.scenePos()
        if not self._instr_plot.vb.sceneBoundingRect().contains(pos):
            return

        mouse_point = self._instr_plot.vb.mapSceneToView(pos)
        click_t = mouse_point.x()
        click_samp = max(0, min(self._N - 1, round(click_t * self._Fs)))

        if event.button() == Qt.LeftButton and not (event.modifiers() & (Qt.ControlModifier | Qt.MetaModifier | Qt.ShiftModifier)):
            nearest_idx = self._find_nearest_rep_idx(click_samp)
            if nearest_idx is not None:
                self._set_active_rep_idx(nearest_idx)
                self._draw_plot()

    # ── Callbacks ────────────────────────────────────────────────────────
    def _on_bsl_changed(self, _val=None):
        self._bsl_start = self.spin_bsl_start.value()
        self._bsl_end = self.spin_bsl_end.value()
        if self._bsl_end <= self._bsl_start:
            self._bsl_end = self._bsl_start + 0.1
        for item, _p in self._overlay_items:
            if isinstance(item, pg.LinearRegionItem) and item.movable:
                item.blockSignals(True)
                item.setRegion([self._bsl_start, self._bsl_end])
                item.blockSignals(False)
        self._saved_to_disk = False
        self._schedule_redetect()

    def _on_cut_changed(self, _val=None):
        self._pre_ms = self.spin_pre.value()
        self._post_ms = self.spin_post.value()
        self._saved_to_disk = False
        self._draw_plot()

    def _redetect(self):
        if not self._data_loaded:
            return
        self._reps = self._run_detection()
        self._set_active_rep_idx(0 if self._reps else None)
        self._saved_to_disk = False
        self._auto_save_review()
        self._draw_plot()

    def _refresh_plot(self):
        if not self._data_loaded:
            self._show_empty_plot_message()
            return
        self._draw_plot()

    def _reset_zoom(self):
        if not self._data_loaded or not self._plots or not hasattr(self, '_t'):
            return

        x_range = (float(self._t[0]), float(self._t[-1]))
        for p in self._plots:
            vb = p.getViewBox()
            vb.disableAutoRange()

            y_min = np.inf
            y_max = -np.inf
            for item in p.listDataItems():
                bounds = item.dataBounds(ax=1)
                if bounds is None:
                    continue
                lo, hi = bounds
                if lo is None or hi is None:
                    continue
                y_min = min(y_min, float(lo))
                y_max = max(y_max, float(hi))

            if np.isfinite(y_min) and np.isfinite(y_max):
                if y_min == y_max:
                    pad = max(abs(y_min) * 0.05, 1.0)
                else:
                    pad = 0.05 * (y_max - y_min)
                p.setRange(
                    xRange=x_range,
                    yRange=(y_min - pad, y_max + pad),
                    padding=0.0,
                )
            else:
                p.setRange(xRange=x_range, padding=0.0)

    # ── Info & status ────────────────────────────────────────────────────
    def _update_info_label(self):
        if not self._data_loaded:
            self.lbl_info.setText("<span style='color:#666'>Open a folder to load .mat data.</span>")
            return
        trial = self.data[self.current_idx]
        finger, level, task_type = parse_task(trial['Task'])
        n_reps = len(self._reps)

        finger_str = f"Finger R{finger}" if finger else "ALL5"
        level_value = 100 if level == 'MVC' else level
        level_str = f"{level_value}%" if isinstance(level_value, int) else str(level_value)

        info = (
            f"<b>{trial['Task']}</b> &nbsp;|&nbsp; "
            f"Type: <b>{task_type}</b> &nbsp;|&nbsp; "
            f"<span style='color:#1565C0'>{finger_str}</span> &nbsp;|&nbsp; "
            f"Level: {level_str} &nbsp;|&nbsp; "
            f"Method: <b>{self.combo_method.currentText()}</b> &nbsp;|&nbsp; "
            f"Reps: <b>{n_reps}</b>"
        )
        self.lbl_info.setText(info)

    def _update_status_line(self):
        self.lbl_status.setText("")

    def _update_badge(self):
        if self.current_idx in self.review_results:
            self.lbl_status_badge.setText("REVIEWED")
            self.lbl_status_badge.setStyleSheet(
                "QLabel { color: white; background: #55A868; border-radius: 4px; padding: 4px 8px; }"
            )
        else:
            self.lbl_status_badge.setText("NEW")
            self.lbl_status_badge.setStyleSheet(
                "QLabel { color: white; background: #999; border-radius: 4px; padding: 4px 8px; }"
            )

    def _update_progress(self):
        if not self._data_loaded:
            self.progress_bar.setRange(0, 1)
            self.progress_bar.setValue(0)
            self.progress_bar.setFormat("Open data folder")
            return
        n = len(self.review_results)
        self.progress_bar.setValue(n)
        if n >= self.n_trials:
            self.progress_bar.setStyleSheet("""
                QProgressBar { border: 1px solid #388E3C; border-radius: 4px;
                               text-align: center; font-size: 12px; font-weight: bold;
                               color: white; }
                QProgressBar::chunk { background: #388E3C; border-radius: 3px; }
            """)
            self.progress_bar.setFormat("All %m done!")
        else:
            self.progress_bar.setStyleSheet("""
                QProgressBar { border: 1px solid #aaa; border-radius: 4px;
                               text-align: center; font-size: 12px; font-weight: bold; }
                QProgressBar::chunk { background: #55A868; border-radius: 3px; }
            """)
            self.progress_bar.setFormat("%v / %m reviewed")

    def _check_all_reviewed(self):
        if not self._data_loaded:
            return
        if len(self.review_results) >= self.n_trials and not self._saved_to_disk:
            self.lbl_status.setText(
                "All trials reviewed! Click Save JSON to save results."
            )
            self.btn_save.setStyleSheet(
                "QPushButton { font-weight: bold; padding: 6px 16px; "
                "background: #FFA726; color: white; border: 1px solid #F57C00; }"
            )

    # ── Persistence ──────────────────────────────────────────────────────
    def _current_review_record(self):
        if not self._data_loaded:
            return None
        trial = self.data[self.current_idx]
        finger, level, task_type = parse_task(trial['Task'])
        return dict(
            task=trial['Task'], finger=finger, level=level, task_type=task_type,
            reps=[list(rep) for rep in self._reps],
            bsl_start=float(self._bsl_start), bsl_end=float(self._bsl_end),
            pre_ms=float(self._pre_ms), post_ms=float(self._post_ms),
            processing=self._current_processing_settings(),
        )

    def _auto_save_review(self):
        if not self._data_loaded:
            return
        record = self._normalize_review_record(self._current_review_record())
        if self.review_results.get(self.current_idx) != record:
            self._saved_to_disk = False
        self.review_results[self.current_idx] = record
        self._update_badge()
        self._update_progress()
        self._update_info_label()
        self._update_navigation_buttons()

    def _sync_current_review_if_reviewed(self):
        if not self._data_loaded or self.current_idx not in self.review_results:
            return
        record = self._normalize_review_record(self._current_review_record())
        if self.review_results.get(self.current_idx) != record:
            self.review_results[self.current_idx] = record
            self._saved_to_disk = False
            self._update_badge()
            self._update_progress()
            self._update_info_label()
            self._update_navigation_buttons()

    def _save_json(self, include_current=False):
        if not self._data_loaded or not self._review_json:
            return
        if include_current:
            self._auto_save_review()
        else:
            self._sync_current_review_if_reviewed()

        self.review_results = {
            int(k): self._normalize_review_record(v)
            for k, v in self.review_results.items()
        }

        with open(self._review_json, 'w') as f:
            json.dump({str(k): v for k, v in self.review_results.items()}, f, indent=2)
        self._save_trials_pkl()

        current_unreviewed = self.current_idx not in self.review_results
        self._saved_to_disk = not current_unreviewed

        n = len(self.review_results)
        self.btn_save.setStyleSheet(
            "QPushButton { font-weight: bold; padding: 6px 16px; "
            "background: #55A868; color: white; border: 1px solid #3d8b4f; }"
        )
        if current_unreviewed:
            self.lbl_status.setText(
                f"Saved {n} reviewed trials to {self._review_json.name} + {self._trials_pkl.name}. "
                f"Current open trial was not included."
            )
        else:
            self.lbl_status.setText(
                f"Saved {n} trial reviews to {self._review_json.name} + {self._trials_pkl.name}"
            )
        QTimer.singleShot(2000, self._restore_save_button)

    def _save_trials_pkl(self):
        """Export reviewed repetitions as a trial-by-repetition DataFrame pickle."""
        if not self._data_loaded or not self._trials_pkl:
            return
        rows = []
        zero_rep_trials = []
        for k, trial in enumerate(self.data):
            if k not in self.review_results:
                continue
            rr = self._normalize_review_record(self.review_results[k])
            Fs = trial['Fs']
            proc = rr['processing']

            if proc.get('force_lowpass_enabled', True):
                force_proc = np.vstack([
                    filter_force(trial['Force'][ch], Fs, lp_hz=proc.get('force_lp_hz', LP_FORCE_HZ))
                    for ch in range(trial['Force'].shape[0])
                ])
            else:
                force_proc = trial['Force'].astype(float)

            if trial['EMG'] is None:
                emg_corr = None
            else:
                emg_proc = np.vstack([
                    process_emg(
                        trial['EMG'][ch],
                        Fs,
                        bp_low=proc.get('emg_bp_low_hz', BP_EMG_LOW),
                        bp_high=proc.get('emg_bp_high_hz', BP_EMG_HIGH),
                        notch_enabled=proc.get('emg_notch_enabled', False),
                        notch_hz=proc.get('emg_notch_hz', EMG_NOTCH_HZ),
                    )
                    for ch in range(trial['EMG'].shape[0])
                ])
                emg_corr = baseline_correct(emg_proc, rr['bsl_start'], rr['bsl_end'], Fs)

            force_corr = baseline_correct(force_proc, rr['bsl_start'], rr['bsl_end'], Fs)

            defaults = TASK_DEFAULTS.get(rr['task_type'], TASK_DEFAULTS['TAP'])
            pre_samp = round(rr.get('pre_ms', defaults['pre_ms']) / 1000.0 * Fs)
            post_samp = round(rr.get('post_ms', defaults['post_ms']) / 1000.0 * Fs)

            if not rr['reps']:
                zero_rep_trials.append(dict(
                    Trial=k + 1,
                    Task=rr['task'],
                    Finger=rr['finger'],
                    Level=rr['level'],
                    TaskType=rr['task_type'],
                    Fs=Fs,
                    bsl_start=rr['bsl_start'],
                    bsl_end=rr['bsl_end'],
                    pre_ms=rr['pre_ms'],
                    post_ms=rr['post_ms'],
                    processing=proc,
                ))
                continue

            for rep_num, rep in enumerate(rr['reps'], start=1):
                on_s = max(0, rep[0] - pre_samp)
                off_s = min(force_corr.shape[1] - 1, rep[1] + post_samp)
                force_cut = force_corr[:, on_s:off_s + 1]
                emg_cut = None if emg_corr is None else emg_corr[:, on_s:off_s + 1]

                cue_cut = None
                if trial['CUE'] is not None:
                    cue_cut = trial['CUE'][:, on_s:off_s + 1]

                rows.append({
                    'Trial': k + 1,
                    'Task': rr['task'], 'Rep': rep_num,
                    'Finger': rr['finger'], 'Level': rr['level'],
                    'TaskType': rr['task_type'],
                    'HasRep': True,
                    'Force': force_cut, 'EMG': emg_cut, 'CUE': cue_cut, 'Fs': Fs,
                })

        df_trials = pd.DataFrame(rows)
        df_trials.attrs['reviewed_trial_count'] = len(self.review_results)
        df_trials.attrs['reviewed_trial_indices'] = [int(k) + 1 for k in sorted(self.review_results.keys())]
        df_trials.attrs['reviewed_zero_rep_trials'] = zero_rep_trials
        with open(self._trials_pkl, 'wb') as fh:
            pickle.dump(df_trials, fh)

    def _restore_save_button(self):
        self.btn_save.setStyleSheet("QPushButton { font-weight: bold; padding: 6px 16px; }")
        self._update_status_line()

    # ── Navigation ───────────────────────────────────────────────────────
    def _prev(self):
        if not self._data_loaded:
            return
        if self.current_idx > 0:
            self._auto_save_review()
            self._load_trial(self.current_idx - 1)

    def _next(self):
        if not self._data_loaded:
            return
        if self.current_idx < self.n_trials - 1:
            self._auto_save_review()
            self._load_trial(self.current_idx + 1)
        else:
            self._auto_save_review()
            self._saved_to_disk = False
            self._check_all_reviewed()
            self._update_navigation_buttons()

    def _on_spin_changed(self, val):
        if not self._data_loaded:
            return
        idx = val - 1  # convert 1-based display to 0-based internal
        if idx != self.current_idx:
            self._auto_save_review()
            self._load_trial(idx)

    # ── Cleanup ──────────────────────────────────────────────────────────
    def closeEvent(self, event):
        if not self._data_loaded:
            event.accept()
            return
        self._auto_save_review()
        if self._saved_to_disk:
            event.accept()
            return
        reply = QMessageBox.question(
            self, "Save before exit?",
            f"You have {len(self.review_results)} trial reviews.\n"
            f"Save to {self._review_json.name}?",
            QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel,
        )
        if reply == QMessageBox.Yes:
            self._save_json(include_current=True)
            event.accept()
        elif reply == QMessageBox.No:
            event.accept()
        else:
            event.ignore()


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet("""
        QMainWindow { background: #f5f5f5; }
        QGroupBox { font-weight: bold; border: 1px solid #ccc; border-radius: 4px;
                     margin-top: 8px; padding-top: 14px; }
        QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; }
        QPushButton { padding: 4px 12px; border-radius: 3px;
                      background: #e0e0e0; border: 1px solid #bbb; }
        QPushButton:hover { background: #d0d0d0; }
        QPushButton:pressed { background: #c0c0c0; }
        QCheckBox { spacing: 5px; }
        QSpinBox, QDoubleSpinBox { padding: 3px 8px; }
    """)

    window = DexAnnotator()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
