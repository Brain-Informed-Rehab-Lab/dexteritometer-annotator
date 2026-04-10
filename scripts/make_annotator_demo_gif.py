#!/usr/bin/env python3
"""
Record a demo GIF of dex_data_annotator.py for docs (requires a GUI session).

Sequence: empty UI → programmatic load (same as Open Folder + subject) → scroll
the right-hand parameter panel → advance with the real **Next** control so the trial spinner shows 1/N … N/N, then
press **Next** once on the last trial so the app runs the same logic as the UI
(orange **Save JSON** when all trials are reviewed). Window is **fullscreen**
during capture.

Usage (from repo root):
  python3 scripts/make_annotator_demo_gif.py

Requires: PyQt5, pyqtgraph, Pillow, numpy, pandas, scipy, mat73 or h5py, and a
.mat under matData/ (prefers DEX_007 if present).

Export uses a 256-colour palette + dithering so force/EMG trace colours stay distinct; the
old 32-colour quantize made the UI look flat/grey.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Repo root = parent of scripts/
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def main() -> int:
    from io import BytesIO

    from PyQt5.QtCore import QBuffer, QIODevice, Qt, QTimer
    from PyQt5.QtWidgets import QApplication

    import dex_data_annotator as da
    from PIL import Image

    def qpix_to_pil(pix) -> Image.Image:
        buf = QBuffer()
        buf.open(QIODevice.WriteOnly)
        pix.save(buf, "PNG")
        return Image.open(BytesIO(bytes(buf.data()))).convert("RGB")

    out_path = REPO_ROOT / "imgs" / "dex_data_annotator_demo.gif"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    mat_dir = REPO_ROOT / da.MAT_DATA_DIRNAME
    if not mat_dir.is_dir():
        print(f"No folder: {mat_dir}", file=sys.stderr)
        return 1
    stems = sorted(p.stem for p in mat_dir.glob("*.mat"))
    if not stems:
        print(f"No .mat files in {mat_dir}", file=sys.stderr)
        return 1
    subject = "DEX_007" if "DEX_007" in stems else stems[0]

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

    save_dir = REPO_ROOT / da.OUTPUT_DIRNAME
    save_dir.mkdir(exist_ok=True)

    win = da.DexAnnotator()
    win.setWindowState(win.windowState() & ~Qt.WindowMinimized)
    win.setWindowTitle("Dexteritometer Annotator — demo recording")
    win.showFullScreen()
    win.raise_()
    win.activateWindow()
    app.processEvents()

    frames: list[Image.Image] = []
    frame_ms = 110
    tick_ms = 90
    # GIF allows up to 256 palette colours per frame. Using only 32 made plots look grey/muddy.
    gif_colors = 256
    # Fullscreen grabs are huge; cap width before encode (raise for sharper GIFs, larger files).
    export_max_width = 1920

    def grab() -> None:
        app.processEvents()
        frames.append(qpix_to_pil(win.grab()))

    def load_subject_data() -> None:
        """Mirror _open_data_folder outcome without a file dialog."""
        win._mat_dir = mat_dir
        win._save_dir = save_dir
        win._selected_root_dir = REPO_ROOT
        win._available_subjects = stems
        win.combo_subject.blockSignals(True)
        win.combo_subject.clear()
        win.combo_subject.addItems(win._available_subjects)
        win.combo_subject.setCurrentText(subject)
        win.combo_subject.blockSignals(False)
        win._set_data_controls_enabled(True)
        win._load_subject(subject)

    sidebar_inner = win.sidebar_scroll.widget()
    scroll_n = 12
    empty_grabs = 4
    loaded_grabs = 3
    tail_grabs = 4

    state = {
        "phase": "empty",
        "n": empty_grabs,
        "scroll_i": 0,
        "trials_started": False,
        "tail_n": tail_grabs,
    }

    def tick() -> None:
        phase = state["phase"]

        if phase == "empty":
            grab()
            state["n"] -= 1
            if state["n"] <= 0:
                load_subject_data()
                app.processEvents()
                state["phase"] = "loaded"
                state["n"] = loaded_grabs
            return

        if phase == "loaded":
            grab()
            state["n"] -= 1
            if state["n"] <= 0:
                # Tall inner widget so the sidebar scrollbar actually moves
                sidebar_inner.setMinimumHeight(1100)
                app.processEvents()
                state["phase"] = "scroll_down"
                state["scroll_i"] = 0
            return

        if phase == "scroll_down":
            sb = win.sidebar_scroll.verticalScrollBar()
            mx = max(sb.maximum(), 0)
            if mx == 0:
                grab()
            else:
                t = state["scroll_i"] / max(scroll_n - 1, 1)
                sb.setValue(int(round(t * mx)))
            grab()
            state["scroll_i"] += 1
            if state["scroll_i"] >= scroll_n:
                state["phase"] = "scroll_up"
                state["scroll_i"] = 0
            return

        if phase == "scroll_up":
            sb = win.sidebar_scroll.verticalScrollBar()
            mx = max(sb.maximum(), 0)
            if mx == 0:
                grab()
            else:
                t = 1.0 - state["scroll_i"] / max(scroll_n - 1, 1)
                sb.setValue(int(round(t * mx)))
            grab()
            state["scroll_i"] += 1
            if state["scroll_i"] >= scroll_n:
                sidebar_inner.setMinimumHeight(0)
                app.processEvents()
                state["phase"] = "trials"
                state["trials_started"] = False
                state["last_trial_step"] = None
                state["orange_grabs"] = 0
            return

        if phase == "trials":
            n = win.n_trials
            if n <= 0:
                state["phase"] = "tail"
                state["tail_n"] = tail_grabs
                return
            if not state["trials_started"]:
                win._load_trial(0)
                state["trials_started"] = True
                state["last_trial_step"] = None
                state["orange_grabs"] = 0
                app.processEvents()

            # Advance with real Next until the last trial (spinner shows N/N).
            if win.current_idx < n - 1:
                grab()
                win._next()
                app.processEvents()
                return

            # On last trial: grab 26/26, then Next once (app marks all reviewed → orange Save JSON).
            step = state["last_trial_step"]
            if step is None:
                grab()
                state["last_trial_step"] = "grabbed_nn"
                return
            if step == "grabbed_nn":
                win._next()
                state["last_trial_step"] = "after_next"
                app.processEvents()
                return
            if step == "after_next":
                grab()
                state["orange_grabs"] += 1
                if state["orange_grabs"] >= 5:
                    state["phase"] = "tail"
                    state["tail_n"] = tail_grabs
                return
            return

        if phase == "tail":
            if state["tail_n"] <= 0:
                if frames:

                    def _fit_for_gif(im: Image.Image) -> Image.Image:
                        w, h = im.size
                        if w <= export_max_width:
                            return im
                        nh = max(1, int(round(h * (export_max_width / float(w)))))
                        return im.resize(
                            (export_max_width, nh),
                            Image.Resampling.LANCZOS,
                        )

                    scaled = [_fit_for_gif(f) for f in frames]

                    def _palettize(im: Image.Image) -> Image.Image:
                        return im.quantize(
                            colors=gif_colors,
                            method=Image.Quantize.MEDIANCUT,
                            dither=Image.Dither.FLOYDSTEINBERG,
                        )

                    pal_frames = [_palettize(f.convert("RGB")) for f in scaled]
                    pal_frames[0].save(
                        out_path,
                        save_all=True,
                        append_images=pal_frames[1:],
                        duration=frame_ms,
                        loop=0,
                        optimize=True,
                    )
                    print(f"Wrote {out_path} ({len(frames)} frames)")
                else:
                    print("No frames captured.", file=sys.stderr)
                state["_timer"].stop()
                app.quit()
                return
            grab()
            state["tail_n"] -= 1
            return

    timer = QTimer()
    timer.timeout.connect(tick)
    timer.start(tick_ms)
    # Keep reference so tick() can stop the timer before app.quit()
    state["_timer"] = timer
    rc = app.exec_()
    return int(rc != 0)


if __name__ == "__main__":
    raise SystemExit(main())
