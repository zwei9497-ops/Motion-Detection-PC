#!/usr/bin/env python3
"""
motion_overlay.py - watch your screen for motion and people, and draw what it
finds on a transparent, click-through layer on top of your monitor.

    yellow box ...... something moved
    red box ......... a person who is moving   (this is the alert)
    cyan dashed ..... a person standing still  (turn on with --show-still)

How it works: every frame it grabs the screen and compares it with the recent
past to find motion. Only when something moves does it run the person
detector - on the whole picture and on close-up crops around the motion, so
small people in a camera grid still get found. A person box that overlaps
motion is a "moving person".

Quick start
    pip install -r requirements.txt
    python motion_overlay.py                  # settings window, then Start
    python motion_overlay.py --select-region  # drag a box around what to watch
    python motion_overlay.py --help           # every option

Quit from the tray icon (right-click > Quit) or press Ctrl+C in the terminal.

Using your own person detector
    python motion_overlay.py --detector my_detector.py
The file needs either a function  detect(frame)  or a class  PersonDetector
with a  .detect(frame)  method. `frame` is a BGR numpy image (OpenCV order);
return a list of (x1, y1, x2, y2) or (x1, y1, x2, y2, confidence) in that
image's pixels. See README.md for an example.
"""
from __future__ import annotations

import argparse
import importlib.util
import math
import os
import signal
import sys
import threading
import time
import traceback
import zipfile
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

# The full opencv-python build points Qt at its own (Qt5) plugins on Linux,
# which stops PySide6 from starting. Undo that before Qt loads.
for _var in ("QT_QPA_PLATFORM_PLUGIN_PATH", "QT_QPA_FONTDIR"):
    if "cv2" in os.environ.get(_var, ""):
        os.environ.pop(_var, None)

import mss  # noqa: E402
from PySide6.QtCore import (QEventLoop, QObject, QPointF, QRect, QRectF, QSettings, QThread, QTimer, Qt,  # noqa: E402
                            QUrl, Signal, Slot)
from PySide6.QtGui import (QAction, QColor, QDesktopServices, QFont, QGuiApplication, QIcon, QImage,  # noqa: E402
                           QKeySequence, QPainter, QPen, QPixmap, QShortcut)
from PySide6.QtNetwork import QLocalServer, QLocalSocket  # noqa: E402
from PySide6.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QComboBox, QFileDialog,  # noqa: E402
                               QGroupBox, QHBoxLayout, QLabel, QMenu, QMessageBox, QPushButton, QRadioButton,
                               QSizePolicy, QSystemTrayIcon, QVBoxLayout, QWidget)


# --------------------------------------------------------------------------
# Look
# --------------------------------------------------------------------------
# Sizes are in pixels on a 1080p monitor and scale with the monitor height.
STYLE = {
    "motion": {"rgba": (255, 200, 0, 230), "width": 2, "dash": False, "text": (0, 0, 0)},
    "moving": {"rgba": (255, 55, 55, 255), "width": 3, "dash": False, "text": (255, 255, 255)},
    "still": {"rgba": (0, 200, 255, 230), "width": 2, "dash": True, "text": (0, 0, 0)},
}
LABEL_PX = 15      # label text size
HUD_PX = 16        # status bar text size
CHAR_W = 0.64      # generous average character width, as a share of text size
ALERT_SECONDS = 1.5
MARKER_PX = 44     # marker size above heads (fixed - it doesn't grow or shrink with the person)


def marker_rect(b, u, frame_w, top=None):
    """Where the marker goes: centred just above the person's box (or its label)."""
    m = MARKER_PX * u
    x = min(max(0.0, (b[0] + b[2]) / 2 - m / 2), frame_w - m)
    y = max(0.0, (b[1] if top is None else top) - m - 4 * u)
    return (x, y, x + m, y + m)


def load_marker(spec):
    """A marker image as RGBA: 'builtin', or a picture file. A solid background
    (like a JPG's) is made see-through, and the picture is cropped to its content."""
    if not spec:
        return None
    if spec == "builtin":
        S = 128
        img = np.zeros((S, S, 4), np.uint8)
        tri = np.array([[14, 22], [114, 22], [64, 110]], np.int32)           # arrow pointing down at them
        cv2.fillPoly(img, [tri], (255, 255, 255, 255), cv2.LINE_AA)
        cv2.fillPoly(img, [np.array([[30, 32], [98, 32], [64, 92]], np.int32)], (55, 55, 255, 255), cv2.LINE_AA)
        return cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)
    data = np.fromfile(str(spec), np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED) if data.size else None
    if img is None:
        return None
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
    elif img.shape[2] == 3:
        corners = np.array([img[0, 0], img[0, -1], img[-1, 0], img[-1, -1]], np.float32)
        bg = np.median(corners, axis=0)
        dist = np.linalg.norm(img.astype(np.float32) - bg, axis=2)
        alpha = np.clip((dist - 25) * 8, 0, 255).astype(np.uint8)            # soft edge
        img = np.dstack([img, alpha])
    ys, xs = np.where(img[:, :, 3] > 20)
    if len(xs):
        img = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    return cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)


# --------------------------------------------------------------------------
# Small geometry helpers. Boxes are (x1, y1, x2, y2[, conf]).
# --------------------------------------------------------------------------
def area(b):
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def intersection(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return w * h if w > 0 and h > 0 else 0


def iou(a, b):
    i = intersection(a, b)
    u = area(a) + area(b) - i
    return i / u if u else 0.0


def nms(dets, iou_thr=0.5, contain_thr=0.85, prefer_whole=False):
    """Drop duplicate boxes, keeping the most confident one. With prefer_whole,
    a box that sits inside a bigger one gives way to the bigger one (a head or
    torso found on its own is part of the person, not another person)."""
    keep = []
    for d in sorted(dets, key=lambda d: d[4], reverse=True):
        dup = False
        for j, k in enumerate(keep):
            small = min(area(d), area(k)) or 1
            if iou(d, k) >= iou_thr:
                dup = True
                break
            if intersection(d, k) / small >= contain_thr:
                if prefer_whole and area(d) > 1.3 * area(k) and d[4] >= 0.6 * k[4]:
                    keep[j] = d
                dup = True
                break
        if not dup:
            keep.append(d)
    if prefer_whole:        # a swap can leave a piece inside the new, bigger box
        keep = [d for d in keep if not any(k is not d and area(k) > area(d) and
                                           intersection(d, k) / (area(d) or 1) >= contain_thr for k in keep)]
    return keep


def merge_rects(rects, gap):
    """Join rectangles that touch or sit within `gap` pixels of each other."""
    rects = [list(r) for r in rects]
    changed = True
    while changed:
        changed = False
        out = []
        while rects:
            a = rects.pop()
            i = 0
            while i < len(rects):
                b = rects[i]
                if a[0] - gap <= b[2] and b[0] - gap <= a[2] and a[1] - gap <= b[3] and b[1] - gap <= a[3]:
                    a = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                    rects.pop(i)
                    changed = True
                else:
                    i += 1
            out.append(a)
        rects = out
    return [tuple(r) for r in rects]


def label_size(text, px, u):
    """Rough size of a text label, used both to draw it and to mask it out."""
    font = px * u
    pad = 4 * u
    return len(text) * CHAR_W * font + 2 * pad, font * 1.35 + 2 * pad


def shapes_mask(ignore, s, sw, sh):
    """Mask (at scale s) covering what the overlay itself drew, so its own
    boxes are never mistaken for motion: ("outline", x1, y1, x2, y2, width)
    or ("fill", x1, y1, x2, y2) in full-size pixels."""
    mask = np.zeros((sh, sw), np.uint8)
    for shp in ignore:
        kind, x1, y1, x2, y2 = shp[:5]
        p1, p2 = (int(x1 * s), int(y1 * s)), (int(x2 * s), int(y2 * s))
        if kind == "outline":
            cv2.rectangle(mask, p1, p2, 255, int(shp[5] * s) + 5)
        else:
            cv2.rectangle(mask, (p1[0] - 2, p1[1] - 2), (p2[0] + 2, p2[1] + 2), 255, -1)
    return mask


# --------------------------------------------------------------------------
# Motion
# --------------------------------------------------------------------------
class MotionDetector:
    """Finds areas that changed compared with a running average of recent frames.

    threshold   how much a pixel must change (0-255) to count; lower = more sensitive
    min_area    smallest motion blob to report, as a share of the watched area
    scene_cut   if more than this share changes at once (you switched windows,
                scrolled, etc.) the frame is treated as a new scene, not motion
    """

    def __init__(self, threshold=25, min_area=0.0005, work_width=640, alpha=0.35, scene_cut=0.45):
        self.threshold = threshold
        self.min_area = min_area
        self.work_width = work_width
        self.alpha = alpha
        self.scene_cut = scene_cut
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.bg = None

    def reset(self):
        self.bg = None

    def update(self, frame, ignore=(), dt=None):
        """Return (motion_rects, changed_share, scene_cut). dt = seconds since the
        last frame, so the background adapts at the same speed at any frame rate.

        `ignore` lists what the overlay itself has drawn, so its own boxes are
        never mistaken for motion: ("outline", x1, y1, x2, y2, line_width) or
        ("fill", x1, y1, x2, y2), in frame pixels.
        """
        h, w = frame.shape[:2]
        s = min(1.0, self.work_width / float(w))
        sw, sh = max(1, int(round(w * s))), max(1, int(round(h * s)))
        small = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA) if s < 1 else frame
        gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)

        mask = shapes_mask(ignore, s, sw, sh)

        if self.bg is None or self.bg.shape != gray.shape:
            self.bg = gray.astype(np.float32)
            return [], 0.0, False

        diff = cv2.absdiff(gray, cv2.convertScaleAbs(self.bg))
        alpha = self.alpha if not dt else 1.0 - math.exp(-dt / 0.193)     # 0.35 at 12 fps
        cv2.accumulateWeighted(gray, self.bg, min(0.9, alpha))
        masked = mask > 0
        if masked.any():
            # Under the overlay's own drawings the real picture is hidden, so
            # take whatever is there right now. Masks outlive the drawings by a
            # few frames, so nothing stale is left behind to look like motion.
            self.bg[masked] = gray[masked]
        _, th = cv2.threshold(diff, self.threshold, 255, cv2.THRESH_BINARY)
        th[masked] = 0

        share = cv2.countNonZero(th) / float(th.size)
        if share > self.scene_cut:
            self.bg = gray.astype(np.float32)
            return [], share, True

        th = cv2.dilate(th, self.kernel, iterations=2)
        contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        min_px = self.min_area * sw * sh
        rects = []
        for c in contours:
            if cv2.contourArea(c) >= min_px:
                x, y, bw, bh = cv2.boundingRect(c)
                rects.append((x, y, x + bw, y + bh))
        rects = merge_rects(rects, gap=max(2, int(0.015 * sw)))
        inv = 1.0 / s
        out = [(int(x1 * inv), int(y1 * inv), min(w, math.ceil(x2 * inv)), min(h, math.ceil(y2 * inv)))
               for x1, y1, x2, y2 in rects]
        return out, share, False


# --------------------------------------------------------------------------
# Person detectors. Each has .name and .detect(bgr_image) -> [(x1,y1,x2,y2,conf)]
# --------------------------------------------------------------------------
class YoloPersonDetector:
    def __init__(self, model="yolo11n.pt", conf=0.4, imgsz=640, device=None, person_class=0):
        from ultralytics import YOLO  # imported here so the HOG fallback works without it
        self.model = YOLO(model)
        self.conf, self.imgsz, self.device, self.cls = conf, imgsz, device, person_class
        self.name = f"YOLO {Path(model).stem}"

    def detect(self, frame):
        return self.detect_many([frame])[0]

    def detect_many(self, frames):
        """One batched call for the full picture plus its close-up crops."""
        kw = {"classes": [self.cls], "conf": self.conf, "imgsz": self.imgsz, "verbose": False}
        if self.device:
            kw["device"] = self.device
        out = []
        for r in self.model.predict(list(frames), **kw):
            if r.boxes is None or len(r.boxes) == 0:
                out.append([])
                continue
            xyxy = r.boxes.xyxy.cpu().numpy()
            conf = r.boxes.conf.cpu().numpy()
            out.append([(*map(float, b), float(c)) for b, c in zip(xyxy, conf)])
        return out


class HogPersonDetector:
    """OpenCV's built-in pedestrian detector: no download, no PyTorch, but it
    only finds fairly upright, full-body people and misses more than YOLO."""
    name = "OpenCV HOG"

    def __init__(self, conf=0.4):
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        self.conf = conf

    def detect(self, frame):
        h, w = frame.shape[:2]
        s = min(1.0, 900.0 / max(w, h))
        img = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else frame
        rects, weights = self.hog.detectMultiScale(img, winStride=(8, 8), padding=(8, 8), scale=1.05)
        out = []
        for (x, y, rw, rh), wt in zip(rects, np.ravel(weights)):
            conf = min(1.0, float(wt) / 1.5)
            if conf >= self.conf:
                # HOG boxes include a margin around the body; trim it.
                px, py = 0.2 * rw, 0.12 * rh
                out.append(((x + px) / s, (y + py) / s, (x + rw - px) / s, (y + rh - py) / s, conf))
        return out


class CustomDetector:
    """Wraps a detect() function from your own file and tidies its output."""

    def __init__(self, fn, name):
        self.fn, self.name = fn, name

    def detect(self, frame):
        out = []
        for d in self.fn(frame) or []:
            if isinstance(d, dict):
                box = d.get("box") or d.get("bbox") or [d.get(k) for k in ("x1", "y1", "x2", "y2")]
                conf = d.get("conf", d.get("score", d.get("confidence", 1.0)))
                d = list(box) + [conf]
            d = [float(v) for v in np.ravel(np.asarray(d, dtype=float))]
            if len(d) >= 4:
                out.append((d[0], d[1], d[2], d[3], d[4] if len(d) > 4 else 1.0))
        return out


def load_custom_detector(path):
    path = Path(path).expanduser().resolve()
    if not path.exists():
        raise SystemExit(f"Detector file not found: {path}")
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("user_person_detector", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if hasattr(mod, "PersonDetector"):
        return CustomDetector(mod.PersonDetector().detect, path.stem)
    if hasattr(mod, "detect"):
        return CustomDetector(mod.detect, path.stem)
    raise SystemExit(f"{path.name} needs a detect(frame) function or a PersonDetector class.")


def resource(*parts):
    """A file shipped with the program (inside the .exe when it's packaged)."""
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    return base.joinpath(*parts)


def yolo_input(frame, S=640):
    """Letterbox a BGR frame into YOLO's S x S input (as it was trained)."""
    h, w = frame.shape[:2]
    s = min(S / w, S / h)
    nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
    px, py = (S - nw) // 2, (S - nh) // 2
    canvas = np.full((S, S, 3), 114, np.uint8)
    # INTER_LINEAR matches how YOLO was trained; INTER_AREA noticeably lowers its confidence
    canvas[py:py + nh, px:px + nw] = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return cv2.dnn.blobFromImage(canvas, 1 / 255.0, (S, S), swapRB=True), (s, px, py)


def yolo_output_ok(out):
    """True for the outputs yolo_people reads: YOLO's usual (4 + classes) x N
    table, or an already-decoded list of x1, y1, x2, y2, score, class rows."""
    return out.ndim == 2 and ((5 <= out.shape[0] < out.shape[1]) or decoded_rows(out))


def decoded_rows(out):
    return out.shape[1] in (6, 7) and out.shape[0] > out.shape[1]


def yolo_people(out, conf, geom, cls=0):
    """People (class `cls`, 0 in COCO and in models trained here) from YOLO's
    output, back in frame pixels."""
    s, px, py = geom
    if decoded_rows(out):           # exported with NMS built in
        rows = out[(out[:, 4] >= conf) & (np.round(out[:, 5]) == cls)]
        return nms([((r[0] - px) / s, (r[1] - py) / s, (r[2] - px) / s, (r[3] - py) / s, float(r[4]))
                    for r in rows], 0.5, 0.9)
    score = out[4 + cls]
    keep = np.where(score >= conf)[0]
    dets = [((out[0, i] - out[2, i] / 2 - px) / s, (out[1, i] - out[3, i] / 2 - py) / s,
             (out[0, i] + out[2, i] / 2 - px) / s, (out[1, i] + out[3, i] / 2 - py) / s, float(score[i]))
            for i in keep]
    return nms(dets, 0.5, 0.9)


class OrtPersonDetector:
    """YOLO through ONNX Runtime. On Windows with the DirectML build it runs on
    any graphics card (NVIDIA, AMD or Intel); otherwise on the CPU."""

    def __init__(self, path, conf=0.4, gpu=True, person_class=0):
        import onnxruntime as ort
        self.conf, self.cls = conf, person_class
        available = ort.get_available_providers()
        tries = []
        if gpu and "DmlExecutionProvider" in available:
            tries.append(("GPU", ["DmlExecutionProvider", "CPUExecutionProvider"]))
        if gpu and "CUDAExecutionProvider" in available:
            tries.append(("GPU", ["CUDAExecutionProvider", "CPUExecutionProvider"]))
        tries.append(("CPU", ["CPUExecutionProvider"]))
        last = None
        for label, providers in tries:
            try:
                opts = ort.SessionOptions()
                # On the CPU, use half the cores so capture and drawing keep up.
                opts.intra_op_num_threads = max(1, (os.cpu_count() or 4) // 2)
                if providers[0] == "DmlExecutionProvider":      # DirectML's requirements
                    opts.enable_mem_pattern = False
                    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                self.sess = ort.InferenceSession(str(path), sess_options=opts, providers=providers)
                inp = self.sess.get_inputs()[0]
                self.input, self.size = inp.name, fixed_size(inp.shape)
                out = self.sess.run(None, {self.input: np.zeros((1, 3, self.size, self.size), np.float32)})[0]
            except Exception as e:      # driver problems etc.: try the next option
                last = e
                print(f"! {label} detector didn't start ({e}); trying the next option.", flush=True)
                continue
            if not yolo_output_ok(out[0]):
                raise ValueError(f"{Path(path).name} isn't a YOLO detection model (its output is {out.shape})")
            gpu_used = self.sess.get_providers()[0] != "CPUExecutionProvider"
            self.name = f"YOLO {Path(path).stem} ({'graphics card' if gpu_used else 'CPU'})"
            return
        raise RuntimeError(f"ONNX Runtime couldn't start: {last}")

    def detect(self, frame):
        blob, geom = yolo_input(frame, self.size)
        return yolo_people(self.sess.run(None, {self.input: blob})[0][0], self.conf, geom, self.cls)


def fixed_size(shape, default=640):
    """The square input size of an ONNX model (640 unless the file says otherwise)."""
    try:
        n = shape[2]
        return int(n) if isinstance(n, int) and n > 0 else default
    except (IndexError, TypeError):
        return default


def onnx_input_size(path):
    try:
        import onnxruntime as ort
        return fixed_size(ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).get_inputs()[0].shape)
    except Exception:
        return 640


class OnnxPersonDetector:
    """The same YOLO model run by OpenCV's own DNN module (CPU)."""

    def __init__(self, path, conf=0.4, size=640, person_class=0):
        self.net = cv2.dnn.readNetFromONNX(str(path))
        self.conf, self.size, self.cls = conf, size, person_class
        self.net.setInput(np.zeros((1, 3, size, size), np.float32))
        out = self.net.forward()
        if not yolo_output_ok(out[0]):
            raise ValueError(f"{Path(path).name} isn't a YOLO detection model (its output is {out.shape})")
        self.name = f"YOLO {Path(path).stem} (OpenCV)"

    def detect(self, frame):
        blob, geom = yolo_input(frame, self.size)
        self.net.setInput(blob)
        return yolo_people(self.net.forward()[0], self.conf, geom, self.cls)


def onnx_detector(model, args, det="auto"):
    """A YOLO .onnx on ONNX Runtime (graphics card if possible), else OpenCV."""
    if det != "opencv":
        try:
            return OrtPersonDetector(model, args.conf, gpu=(args.device or "").lower() != "cpu",
                                     person_class=args.person_class)
        except ImportError:
            pass
        except ValueError:
            raise
        except Exception as e:
            print(f"! {e} - using OpenCV instead.", flush=True)
    return OnnxPersonDetector(model, args.conf, onnx_input_size(model), args.person_class)


def build_detector(args):
    det = args.detector.lower()
    if det.endswith(".py"):
        return load_custom_detector(args.detector)
    if det == "hog":
        return HogPersonDetector(args.conf)
    # A model you trained (see "Train it on your game" in the README), as .onnx
    custom = Path(str(args.model)).expanduser() if str(args.model).lower().endswith(".onnx") else None
    if custom is not None:
        if not custom.exists():
            print(f"! Couldn't find your model {custom} - using the built-in one.", flush=True)
        else:
            try:
                return onnx_detector(custom, args, det)
            except Exception as e:
                print(f"! Your model {custom.name} couldn't be used ({e}) - using the built-in one.", flush=True)
    if det in ("yolo", "auto") and custom is None:
        try:
            return YoloPersonDetector(args.model, args.conf, args.imgsz, args.device, args.person_class)
        except ImportError:
            if det == "yolo":
                print("! ultralytics is not installed - using the ONNX version of YOLO instead.", flush=True)
    model = resource("models", "yolo11n.onnx")
    if model.exists():
        return onnx_detector(model, args, det)
    print("! No YOLO available, so using OpenCV's HOG detector (less accurate).\n"
          "  For YOLO:  pip install ultralytics", flush=True)
    return HogPersonDetector(args.conf)


# --------------------------------------------------------------------------
# What the overlay draws
# --------------------------------------------------------------------------
@dataclass
class Box:
    x1: int
    y1: int
    x2: int
    y2: int
    kind: str                 # "motion", "moving" or "still"
    label: str = ""
    label_rect: tuple | None = None


@dataclass
class Result:
    frame_w: int
    frame_h: int
    region: tuple             # watched area (x1, y1, x2, y2) in monitor pixels
    show_region: bool = False
    boxes: list = field(default_factory=list)
    hud_text: str = ""
    hud_rect: tuple | None = None
    hud_dot: tuple | None = None   # RGBA of the status dot
    alert: bool = False
    marker: bool = False      # markers are drawn above people

    @property
    def u(self):
        return self.frame_h / 1080.0

    def shapes(self):
        """Everything this result puts on screen, for the motion detector to ignore."""
        u, out = self.u, []
        for b in self.boxes:
            out.append(("outline", b.x1, b.y1, b.x2, b.y2, STYLE[b.kind]["width"] * u))
            if b.label_rect:
                out.append(("fill", *b.label_rect))
            if self.marker and b.kind != "motion":
                top = min(b.y1, b.label_rect[1]) if b.label_rect else b.y1
                out.append(("fill", *marker_rect((b.x1, b.y1, b.x2, b.y2), u, self.frame_w, top)))
        if self.hud_rect:
            out.append(("fill", *self.hud_rect))
        if self.show_region:
            out.append(("outline", *self.region, 2 * u))
        if self.alert:
            x1, y1, x2, y2 = self.region
            out.append(("outline", x1 + 3 * u, y1 + 3 * u, x2 - 3 * u, y2 - 3 * u, 6 * u))
        return out


def place_label(text, box, frame_w, u):
    lw, lh = label_size(text, LABEL_PX, u)
    x1 = min(max(0, box[0]), max(0, frame_w - lw))
    y1 = box[1] - lh if box[1] - lh >= 0 else box[1]      # above the box, or just inside it
    return (int(x1), int(y1), int(math.ceil(x1 + lw)), int(math.ceil(y1 + lh)))


# --------------------------------------------------------------------------
# Finding people (shared by both modes)
# --------------------------------------------------------------------------
def find_people(detector, roi, motion, crops=True, tiles=()):
    """Run the detector on the whole picture, close-ups around motion, and any
    extra tiles (x1, y1, x2, y2) - all of which help with small people."""
    h, w = roi.shape[:2]
    images, offsets = [roi], [(0, 0)]
    if crops and motion:
        for m in sorted(motion, key=area, reverse=True)[:3]:
            mw, mh = m[2] - m[0], m[3] - m[1]
            if mw > 0.4 * w or mh > 0.4 * h:
                continue
            side = min(int(max(320, 2.2 * max(mw, mh))), w, h)
            if side < 64 or side >= 0.8 * min(w, h):
                continue
            cx, cy = (m[0] + m[2]) // 2, (m[1] + m[3]) // 2
            x0 = max(0, min(w - side, cx - side // 2))
            y0 = max(0, min(h - side, cy - side // 2))
            images.append(roi[y0:y0 + side, x0:x0 + side])
            offsets.append((x0, y0))
    for x1, y1, x2, y2 in tiles:
        images.append(roi[y1:y2, x1:x2])
        offsets.append((x1, y1))
    if hasattr(detector, "detect_many"):
        batches = detector.detect_many(images)
    else:
        batches = [detector.detect(im) for im in images]
    dets = []
    for k, (im, (x0, y0), found) in enumerate(zip(images, offsets, batches)):
        for d in found:
            if k and piece_of_someone(d, im.shape[1], im.shape[0], x0, y0, w, h):
                continue
            dets.append((d[0] + x0, d[1] + y0, d[2] + x0, d[3] + y0, d[4]))
    dets = [d for d in dets if d[2] - d[0] >= 6 and d[3] - d[1] >= 6]
    return [(int(d[0]), int(d[1]), int(math.ceil(d[2])), int(math.ceil(d[3])), float(d[4]))
            for d in nms(dets, prefer_whole=True)]


def piece_of_someone(d, iw, ih, x0, y0, w, h):
    """A box from a close-up (tile or motion crop) that is probably only part of
    a big person: cut off by the close-up's edge (where the picture goes on) and
    not small, or nearly as big as the close-up. Someone that big is the
    whole-picture pass's job; the close-up only shows part of them. (A small
    person clipped by the edge is kept: they are still a person.)"""
    mx, my = 0.02 * iw, 0.02 * ih
    cut = ((d[0] <= mx and x0 > 0) or (d[1] <= my and y0 > 0) or
           (d[2] >= iw - mx and x0 + iw < w) or (d[3] >= ih - my and y0 + ih < h))
    big = d[3] - d[1] > 0.3 * ih or d[2] - d[0] > 0.3 * iw
    return (cut and big) or d[3] - d[1] > 0.6 * ih or d[2] - d[0] > 0.8 * iw


class TileSweep:
    """'Find small people': the watched area cut into overlapping tiles of about
    400 pixels, a few checked each time in rotation, so the detector sees small
    people closer to full size (it shrinks whatever it's given to 640 pixels)."""

    def __init__(self, enabled, per_check=3, size=400):
        self.enabled, self.per_check, self.size = enabled, per_check, size
        self.grid, self.shape, self.cursor = [], None, 0

    def rounds(self):
        """Checks needed to visit every tile once."""
        return max(1, -(-len(self.grid) // self.per_check)) if self.enabled and self.grid else 1

    def next(self, w, h, all_of_them=False):
        if not self.enabled:
            return []
        if self.shape != (w, h):
            nx, ny = max(1, round(w / self.size)), max(1, round(h / self.size))
            tw, th = w / nx, h / ny
            self.grid = [(int(max(0, i * tw - 0.1 * tw)), int(max(0, j * th - 0.1 * th)),
                          int(min(w, (i + 1) * tw + 0.1 * tw)), int(min(h, (j + 1) * th + 0.1 * th)))
                         for j in range(ny) for i in range(nx)] if nx * ny > 1 else []
            self.shape, self.cursor = (w, h), 0
        if all_of_them or len(self.grid) <= self.per_check:
            return list(self.grid)
        out = [self.grid[(self.cursor + k) % len(self.grid)] for k in range(self.per_check)]
        self.cursor = (self.cursor + self.per_check) % len(self.grid)
        return out


def flow_groups(g0, g1, groups, levels=3, guesses=None):
    """Track several groups of points from g0 to g1 with ONE optical-flow call
    (plus one back-check) instead of one per group. Returns, per group, the
    (start, end) points that tracked reliably, or None."""
    sizes = [0 if g is None else len(g) for g in groups]
    if not sum(sizes):
        return [None] * len(groups)
    pts = np.concatenate([g for g in groups if g is not None]).reshape(-1, 1, 2).astype(np.float32)
    guess = None
    if guesses is not None:
        guess = np.concatenate([g for g in guesses if g is not None]).reshape(-1, 1, 2).astype(np.float32)
    # Only the part of the picture around the points (plus room to move) goes to
    # the optical flow: it rebuilds image pyramids on every call, so smaller is faster.
    H, W = g0.shape[:2]
    reach = 16 * (2 ** levels) // 2 + 16
    allp = pts if guess is None else np.concatenate([pts, guess])
    x1, y1 = (np.floor(allp.reshape(-1, 2).min(axis=0)) - reach).astype(int)
    x2, y2 = (np.ceil(allp.reshape(-1, 2).max(axis=0)) + reach).astype(int)
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
    off = np.float32([x1, y1])
    c0, c1 = g0[y1:y2, x1:x2], g1[y1:y2, x1:x2]
    lk = {"winSize": (15, 15), "maxLevel": levels}
    if guess is not None:
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(c0, c1, pts - off, guess - off, flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **lk)
    else:
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(c0, c1, pts - off, None, **lk)
    back, st2, _ = cv2.calcOpticalFlowPyrLK(c1, c0, nxt, None, **lk)
    nxt, back = nxt + off, back + off
    ok = (st.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm(pts - back, axis=2).ravel() < 1.0)
    out, i = [], 0
    for n in sizes:
        if n == 0:
            out.append(None)
            continue
        k = ok[i:i + n]
        out.append((pts[i:i + n][k].reshape(-1, 2), nxt[i:i + n][k].reshape(-1, 2)) if k.sum() >= 4 else None)
        i += n
    return out


class AsyncFinder:
    """Runs the person detector on its own thread, so capturing, following
    boxes and drawing never wait for it. A result belongs to the frame it was
    asked about; the watcher carries it forward to the current frame."""

    def __init__(self, detector, sync=False):
        self.detector, self.sync = detector, sync
        self._job = self._result = None
        self.seconds = 0.0                       # how long a detector job takes (average)
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = False
        self._thread = None
        if not sync:
            self._thread = threading.Thread(target=self._loop, name="person-detector", daemon=True)
            self._thread.start()

    def busy(self):
        with self._lock:
            return self._job is not None

    def submit(self, roi, motion, crops, tiles, tag):
        job = (roi.copy(), list(motion), crops, list(tiles), tag)
        if self.sync:
            self._result = (self._run(job), job[0], tag)
            return
        with self._lock:
            self._job = job
        self._wake.set()

    def poll(self):
        with self._lock:
            r, self._result = self._result, None
        return r

    def close(self):
        # Let a check that's under way finish, so the program never quits mid-run.
        self._stop = True
        self._wake.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=3.0)

    def _run(self, job):
        t0 = time.perf_counter()
        try:
            return find_people(self.detector, job[0], job[1], job[2], job[3])
        except Exception:
            traceback.print_exc()
            return []
        finally:
            took = time.perf_counter() - t0
            self.seconds = took if self.seconds == 0 else 0.8 * self.seconds + 0.2 * took

    def _loop(self):
        while not self._stop:
            self._wake.wait(0.5)
            self._wake.clear()
            with self._lock:
                job = self._job
            if job is None:
                continue
            dets = self._run(job)
            with self._lock:
                self._result, self._job = (dets, job[0], job[4]), None


class BoxFollower:
    """Keeps boxes on people between detector checks: each frame, a box moves
    the way the picture inside it moved (optical flow on a few dozen points)."""

    def __init__(self, work_width=960):
        self.work_width = work_width
        self.reset()

    def reset(self):
        self.prev = self.cur = None
        self.s = 1.0

    def update(self, frame):
        h, w = frame.shape[:2]
        s = min(1.0, self.work_width / float(w))
        small = cv2.resize(frame, (max(1, int(round(w * s))), max(1, int(round(h * s)))),
                           interpolation=cv2.INTER_AREA) if s < 1 else frame
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        same = self.cur is not None and self.cur.shape == gray.shape
        self.prev, self.cur, self.s = (self.cur if same else None), gray, s

    def carry(self, det, gray0, s0):
        """Move a detection made on an earlier frame (gray0) to where it is now."""
        if gray0 is None or self.cur is None or gray0 is self.cur or s0 != self.s or gray0.shape != self.cur.shape:
            return det
        box, ok = self.follow(det, prev=gray0, levels=4)
        return (*box, det[4]) if ok else det

    def follow(self, box, prev=None, levels=3):
        """Return (moved box, ok) in full-size pixels."""
        return self.follow_many([box], prev, levels)[0]

    def _points(self, prev, box):
        """Corners in the middle of a box (mostly person, little background)."""
        s = self.s
        x1, y1, x2, y2 = (v * s for v in box[:4])
        bw, bh = x2 - x1, y2 - y1
        H, W = prev.shape
        ix1, iy1 = int(max(0, x1 + 0.15 * bw)), int(max(0, y1 + 0.08 * bh))
        ix2, iy2 = int(min(W, x2 - 0.15 * bw)), int(min(H, y2 - 0.08 * bh))
        if ix2 - ix1 < 4 or iy2 - iy1 < 4:
            return None
        pts = cv2.goodFeaturesToTrack(prev[iy1:iy2, ix1:ix2], 40, 0.01, max(2.0, min(bw, bh) / 12), blockSize=3)
        if pts is None or len(pts) < 5:
            return None
        return (pts.reshape(-1, 2) + np.float32([ix1, iy1])).astype(np.float32)

    def follow_many(self, boxes, prev=None, levels=3):
        """Move every box the way the picture inside it moved since `prev`
        (default: the last frame). Returns [(box, ok), ...] in full-size pixels."""
        prev = self.prev if prev is None else prev
        if prev is None or not boxes:
            return [(b, False) for b in boxes]
        s = self.s
        tracked = flow_groups(prev, self.cur, [self._points(prev, b) for b in boxes], levels)
        out = []
        for b, tr in zip(boxes, tracked):
            if tr is None:
                out.append((b, False))
                continue
            p0, p1 = tr
            dx, dy = np.median(p1 - p0, axis=0)
            ratio = 1.0
            if len(p0) >= 6:                       # grew or shrank (coming closer / going away)
                i, j = np.triu_indices(len(p0), 1)
                d0 = np.linalg.norm(p0[i] - p0[j], axis=1)
                d1 = np.linalg.norm(p1[i] - p1[j], axis=1)
                keep = d0 > 2
                if keep.any():
                    ratio = float(np.clip(np.median(d1[keep] / d0[keep]), 0.9, 1.1))
            x1, y1, x2, y2 = (v * s for v in b[:4])
            cx, cy = (x1 + x2) / 2 + dx, (y1 + y2) / 2 + dy
            nw, nh = (x2 - x1) * ratio, (y2 - y1) * ratio
            out.append((((cx - nw / 2) / s, (cy - nh / 2) / s, (cx + nw / 2) / s, (cy + nh / 2) / s), True))
        return out


@dataclass
class Step:
    """What one frame produced, in watched-area pixels."""
    motion: list = field(default_factory=list)        # (x1, y1, x2, y2)
    people: list = field(default_factory=list)        # ((x1, y1, x2, y2), conf, "moving" | "still")
    new_moving: int = 0                               # people who just started moving
    detections: list | None = None                    # raw detections, if the detector ran this frame
    status: str = ""                                  # extra status-bar text


# --------------------------------------------------------------------------
# Normal mode: the screen itself is still, things on it move
# --------------------------------------------------------------------------
def covered_by(tiles, frame_h):
    """Did a detector pass look closely enough at this box to have found the
    person? (The whole-picture pass is enough for people who aren't small.)"""
    def check(b):
        if b[3] - b[1] >= 0.08 * frame_h:
            return True
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        return any(x1 <= cx < x2 and y1 <= cy < y2 for x1, y1, x2, y2 in tiles)
    return check


def on_screen(b, w, h):
    """Share of the box inside the picture."""
    return intersection(b, (0, 0, w, h)) / max(1.0, area(b))


def similar_size(a, b):
    r = (a[3] - a[1]) / max(1.0, b[3] - b[1])
    return 0.67 < r < 1.5


def same_person(a, b):
    return iou(a, b) > 0.35 or intersection(a, b) / max(1.0, min(area(a), area(b))) > 0.7


class Person:
    """Normal mode: one person box, kept on them by the BoxFollower."""

    def __init__(self, det, now):
        self.box = tuple(float(v) for v in det[:4])
        self.conf, self.seen, self.lost, self.missed = det[4], now, 0.0, 0     # lost: seconds the follower has failed


class ClassicWatcher:
    def __init__(self, args, detector):
        self.args, self.detector = args, detector
        self.motion = MotionDetector(args.sensitivity, args.min_area)
        self.follower = BoxFollower()
        self.tiles = TileSweep(args.small_people)
        self.finder = AsyncFinder(detector, sync=args.sync_detect)
        self.show_still = args.show_still
        self.gen = 0
        self.reset()

    def close(self):
        self.finder.close()

    def _keep(self):
        """Seconds a box may go without a fresh detection: --keep, or long enough
        for 'Find small people' to come back round to its tile."""
        sweep = self.tiles.rounds() * max(self.finder.seconds, self.args.detect_every)
        return max(self.args.keep, 1.0, 1.5 * sweep if self.tiles.enabled else 0)

    def reset(self):
        self.motion.reset()
        self.follower.reset()
        self.people = []
        self.last_det = -1e9
        self.was_moving = False
        self.t_last = None
        self.gen += 1                    # results still on their way are for the old picture

    def _take(self, out, now):
        r = self.finder.poll()
        if r is None:
            return
        dets, snap, (t0, gray0, s0, gen, tiles, fh) = r
        if gen != self.gen:
            return
        out.detections = (snap, dets)
        self._match([self.follower.carry(d, gray0, s0) for d in dets], now, covered_by(tiles, fh))

    def step(self, roi, now, ignore=()):
        a = self.args
        h, w = roi.shape[:2]
        dt = now - self.t_last if self.t_last is not None else None
        self.t_last = now
        motion, _, _ = self.motion.update(roi, ignore, dt)
        out = Step(motion=motion)

        # Keep every box on its person between checks.
        self.follower.update(roi)
        gone = min(0.5, max(0.0, dt or 0.0))
        for p, (box, ok) in zip(self.people, self.follower.follow_many([p.box for p in self.people])):
            p.box, p.lost = box, (0.0 if ok else p.lost + gone)

        # Person detection runs only when it can matter.
        if a.small_people and (motion or self.people or self.show_still):
            want = now - self.last_det >= max(a.detect_every, 0.4)
        elif motion:
            want = now - self.last_det >= a.detect_every
        elif self.people:
            want = now - self.last_det >= 1.0
        else:
            want = self.show_still and now - self.last_det >= 3.0
        self._take(out, now)
        if want and not self.finder.busy():
            tiles = self.tiles.next(w, h)
            self.finder.submit(roi, motion, a.crops, tiles, (now, self.follower.cur, self.follower.s, self.gen,
                                                             tiles, h))
            self.last_det = now
            self._take(out, now)            # already there when detection runs inline (tests)

        # Drop people not confirmed for a while, or that the follower lost track of.
        keep = self._keep()
        self.people = [p for p in self.people
                       if now - p.seen <= keep and p.missed < 3 and (p.lost < 0.5 or now - p.seen <= a.hold)]

        # Moving = a person box that overlaps motion.
        n_moving = 0
        for p in self.people:
            if p.missed >= 2:
                continue                          # not seen on the last two looks: don't draw it
            moving = any(intersection(p.box, m) / max(1, min(area(p.box), area(m))) >= 0.3 for m in motion)
            n_moving += moving
            out.people.append((tuple(int(round(v)) for v in p.box), p.conf, "moving" if moving else "still"))
        out.new_moving = n_moving if n_moving and not self.was_moving else 0
        self.was_moving = n_moving > 0
        return out

    def _match(self, found, now, covered=lambda b: True):
        pairs = sorted(((iou(p.box, d), pi, di) for pi, p in enumerate(self.people)
                        for di, d in enumerate(found) if iou(p.box, d) >= 0.2), reverse=True)
        used_p, used_d = set(), set()
        for _, pi, di in pairs:
            if pi not in used_p and di not in used_d:
                used_p.add(pi)
                used_d.add(di)
                p, d = self.people[pi], found[di]
                p.box, p.conf, p.seen, p.lost, p.missed = tuple(float(v) for v in d[:4]), d[4], now, 0.0, 0
        for pi, p in enumerate(self.people):
            if pi not in used_p and covered(p.box):
                p.missed += 1                     # the detector looked here and didn't see them
        self.people += [Person(d, now) for di, d in enumerate(found) if di not in used_d]
        # A box that drifted onto someone already found again is a leftover: drop it.
        fresh = [p for p in self.people if p.missed == 0]
        self.people = [p for p in self.people
                       if p.missed == 0 or not any(same_person(p.box, f.box) for f in fresh)]


# --------------------------------------------------------------------------
# Game mode: the camera moves too
# --------------------------------------------------------------------------
class CameraMotion:
    """Works out how the whole picture moved since the last frame (you turning
    the camera), learns which parts stay put while it does (the game's HUD),
    and finds the motion that's left once the camera's movement is removed."""

    def __init__(self, threshold=30, min_area=0.0008, work_width=640):
        self.threshold, self.min_area, self.work_width = threshold, min_area, work_width
        self.k3 = np.ones((3, 3), np.uint8)
        self.blob = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.reset()

    def reset(self):
        self.prev = None
        self.hud = None          # 0..1 per pixel: how sure we are it's HUD
        self.hud_mask = None
        self.s = 1.0
        self.last = None         # (previous gray, current gray, homography, scale)
        self.carry_pts = None    # last frame's good points, reused for the next estimate
        self.since_corners = 0
        self.hist = []           # recent (time, gray, homography from it to the current frame)
        self.hud_t = None        # when the HUD was last learned
        self.ref_shift = 0.0     # how far the view moved over the last ~1/12 s (full-size pixels)

    def hud_share(self, box):
        """Share of a box (full-size pixels) that's on the game's HUD."""
        if self.hud_mask is None:
            return 0.0
        s = self.s
        x1, y1 = max(0, int(box[0] * s)), max(0, int(box[1] * s))
        x2, y2 = int(math.ceil(box[2] * s)), int(math.ceil(box[3] * s))
        cut = self.hud_mask[y1:y2, x1:x2]
        return float(np.count_nonzero(cut)) / cut.size if cut.size else 0.0

    def local_shifts(self, boxes, people=()):
        """For each box: how the ground around the person's feet moved since the
        last frame ({dx, dy} in full-size pixels), or None. Someone standing still
        moves exactly with the ground they stand on, even when nearby things slide
        past faster than the background (parallax). One optical-flow call for all."""
        if self.last is None or not boxes:
            return [None] * len(boxes)
        g0, g1, Hs, s = self.last
        H, W = g0.shape
        groups, guesses = [], []
        for box in boxes:
            x1, y1, x2, y2 = (v * s for v in box)
            w, h = x2 - x1, y2 - y1
            rx1, ry1 = int(max(0, x1 - 1.0 * w)), int(max(0, y2 - 0.2 * h))       # the area around the feet
            rx2, ry2 = int(min(W, x2 + 1.0 * w)), int(min(H, y2 + 0.18 * h))
            if rx2 - rx1 < 6 or ry2 - ry1 < 6:
                groups.append(None)
                guesses.append(None)
                continue
            mask = np.zeros((ry2 - ry1, rx2 - rx1), np.uint8)

            def rect(ax1, ay1, ax2, ay2, val):
                cv2.rectangle(mask, (int(ax1 - rx1), int(ay1 - ry1)), (int(ax2 - rx1), int(ay2 - ry1)), val, -1)
            # ground beside the feet, at about the same distance from the camera, and just in front
            rect(x1 - 1.0 * w, y2 - 0.2 * h, x1 - 0.3 * w, y2 + 0.05 * h, 255)
            rect(x2 + 0.3 * w, y2 - 0.2 * h, x2 + 1.0 * w, y2 + 0.05 * h, 255)
            rect(x1 - 0.3 * w, y2 + 0.02 * h, x2 + 0.3 * w, y2 + 0.18 * h, 255)
            for o in (box, *people):                                             # not people
                rect(o[0] * s - 2, o[1] * s - 2, o[2] * s + 2, o[3] * s + 2, 0)
            mask[self.hud_mask[ry1:ry2, rx1:rx2] > 0] = 0
            pts = cv2.goodFeaturesToTrack(g0[ry1:ry2, rx1:rx2], maxCorners=40, qualityLevel=0.01, minDistance=3,
                                          mask=mask, blockSize=5)
            if pts is None or len(pts) < 4:
                groups.append(None)
                guesses.append(None)
                continue
            pts = (pts.reshape(-1, 2) + np.float32([rx1, ry1])).astype(np.float32)
            groups.append(pts)
            guesses.append(cv2.perspectiveTransform(pts.reshape(-1, 1, 2), Hs).reshape(-1, 2))
        out = []
        for tr in flow_groups(g0, g1, groups, 3, guesses):
            if tr is None:
                out.append(None)
            else:
                d = (tr[1] - tr[0]) / s
                out.append((float(np.median(d[:, 0])), float(np.median(d[:, 1]))))
        return out

    # Leftover motion and HUD learning compare frames this far apart, whatever the
    # frame rate: between two frames 1/30 s apart a walking person moves about a
    # pixel - too little to tell from noise - but over 1/12 s it is clear.
    GAP = 1.0 / 12

    def update(self, frame, ignore=(), now=None):
        """Return (H, shift, motion): H maps the last frame's pixels onto this
        frame's (None if the camera couldn't be followed), shift is how far the
        picture moved in pixels, motion lists leftover-motion rectangles."""
        now = time.monotonic() if now is None else now
        h, w = frame.shape[:2]
        s = min(1.0, self.work_width / float(w))
        sw, sh = max(1, int(round(w * s))), max(1, int(round(h * s)))
        small = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA) if s < 1 else frame
        gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (3, 3), 0)
        ign = shapes_mask(ignore, s, sw, sh)

        if self.prev is None or self.prev.shape != gray.shape:
            self.prev, self.s = gray, s
            self.hud = np.zeros(gray.shape, np.float32)
            self.hud_mask = np.zeros(gray.shape, np.uint8)
            self.hist, self.hud_t = [(now, gray, np.eye(3))], now
            return None, 0.0, []

        self.last = None
        Hs, shift = self._estimate(gray, cv2.bitwise_not(cv2.bitwise_or(ign, self.hud_mask)))
        motion = []
        if Hs is not None:
            # Carry each remembered frame's mapping on to this frame, and compare
            # with the newest one that is at least ~1/12 s old.
            self.hist = [(t, g, Hs @ M) for t, g, M in self.hist]
            i = max([k for k, x in enumerate(self.hist) if now - x[0] >= 0.9 * self.GAP] or [0])
            t0, g0, H0 = self.hist[i]
            moved = self._moved(H0, gray.shape)
            self.ref_shift = moved / s
            if moved > 1.5:
                self._learn_hud(gray, g0, ign, now)
            else:
                self.hud_t = now
            motion = self._leftover(gray, g0, H0, ign, s, w, h)
            self.last = (self.prev, gray, Hs, s)
            self.hist = self.hist[i:] + [(now, gray, np.eye(3))]
        else:
            self.hist, self.hud_t, self.ref_shift = [(now, gray, np.eye(3))], now, 0.0
        self.prev, self.s = gray, s
        if Hs is None:
            return None, 0.0, []
        S = np.diag([s, s, 1.0])
        return np.linalg.inv(S) @ Hs @ S, shift / s, motion

    @staticmethod
    def _sane(H):
        det = np.linalg.det(H[:2, :2])
        return 0.7 < det < 1.4 and abs(H[2, 0]) < 3e-3 and abs(H[2, 1]) < 3e-3

    def _estimate(self, gray, feat_mask):
        # Follow corner points from the last frame to this one (Lucas-Kanade),
        # keep the ones that track back to where they started, fit a homography.
        # Points that worked last time are reused; fresh corners every 8 frames.
        pts = self.carry_pts
        self.since_corners += 1
        if pts is None or len(pts) < 120 or self.since_corners >= 8:
            pts = cv2.goodFeaturesToTrack(self.prev, maxCorners=300, qualityLevel=0.01,
                                          minDistance=10, mask=feat_mask, blockSize=7)
            self.since_corners = 0
        self.carry_pts = None
        if pts is not None and len(pts) >= 15:
            pts = pts.reshape(-1, 1, 2).astype(np.float32)
            lk = {"winSize": (21, 21), "maxLevel": 4}
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(self.prev, gray, pts, None, **lk)
            back, st2, _ = cv2.calcOpticalFlowPyrLK(gray, self.prev, nxt, None, **lk)
            ok = (st.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm(pts - back, axis=2).ravel() < 1.0)
            src, dst = pts[ok].reshape(-1, 2), nxt[ok].reshape(-1, 2)
            if len(src) >= 15:
                H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 2.0)
                if H is not None and inl is not None:
                    inl = inl.ravel().astype(bool)
                    if inl.sum() >= max(12, 0.3 * len(src)) and self._sane(H):
                        h, w = gray.shape
                        keep = dst[inl]
                        keep = keep[(keep[:, 0] > 2) & (keep[:, 0] < w - 3) & (keep[:, 1] > 2) & (keep[:, 1] < h - 3)]
                        self.carry_pts = keep.reshape(-1, 1, 2)
                        return H, float(np.median(np.linalg.norm(dst[inl] - src[inl], axis=1)))
        # Too few points or a very fast flick: try matching the whole picture as a shift.
        (dx, dy), resp = cv2.phaseCorrelate(np.float32(self.prev), np.float32(gray))
        if resp > 0.15:
            return np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]], np.float64), math.hypot(dx, dy)
        return None, 0.0

    @staticmethod
    def _moved(H, shape):
        """How far (pixels) H moves the picture: the median over its centre and corners."""
        h, w = shape
        pts = np.float32([[w / 2, h / 2], [0, 0], [w, 0], [0, h], [w, h]]).reshape(-1, 1, 2)
        return float(np.median(np.linalg.norm(cv2.perspectiveTransform(pts, H) - pts, axis=2)))

    def _learn_hud(self, gray, ref, ign, now):
        # While the view moves, detailed pixels that stay exactly the same are HUD.
        # Learn at the same pace per second whatever the frame rate.
        steps = min(3.0, max(0.0, now - (self.hud_t if self.hud_t is not None else now)) / self.GAP)
        self.hud_t = now
        if steps <= 0:
            return
        raw = cv2.absdiff(gray, ref)
        detailed = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, self.k3) > 30
        free = ign == 0
        up = detailed & (raw < 6) & free
        down = (raw > 20) & free
        self.hud[up] += (1.0 - 0.9 ** steps) * (1.0 - self.hud[up])
        self.hud[down] *= 0.8 ** steps
        m = (self.hud > 0.6).astype(np.uint8) * 255
        self.hud_mask = cv2.dilate(m, np.ones((9, 9), np.uint8))

    def _leftover(self, gray, ref, Hs, ign, s, w, h):
        sh, sw = gray.shape
        warped = cv2.warpPerspective(ref, Hs, (sw, sh), flags=cv2.INTER_LINEAR, borderValue=0)
        valid = cv2.warpPerspective(np.full_like(gray, 255), Hs, (sw, sh), flags=cv2.INTER_NEAREST, borderValue=0)
        valid = cv2.erode(valid, np.ones((7, 7), np.uint8))
        # Allow a pixel of misalignment: compare with the darkest/brightest neighbour.
        hi, lo = cv2.dilate(warped, self.k3), cv2.erode(warped, self.k3)
        diff = cv2.max(cv2.subtract(gray, hi), cv2.subtract(lo, gray))
        th = np.where(diff > self.threshold, 255, 0).astype(np.uint8)
        th[(valid == 0) | (self.hud_mask > 0) | (ign > 0)] = 0
        if cv2.countNonZero(th) > 0.25 * th.size:
            return []           # a flash, a cut-scene or a jump: not trustworthy
        th = cv2.morphologyEx(th, cv2.MORPH_OPEN, self.k3)
        th = cv2.dilate(th, self.blob, iterations=2)
        contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        min_px = self.min_area * sw * sh
        rects = [(x, y, x + bw, y + bh) for x, y, bw, bh in
                 (cv2.boundingRect(c) for c in contours if cv2.contourArea(c) >= min_px)]
        rects = merge_rects(rects, gap=max(2, int(0.015 * sw)))
        inv = 1.0 / s
        return [(int(x1 * inv), int(y1 * inv), min(w, math.ceil(x2 * inv)), min(h, math.ceil(y2 * inv)))
                for x1, y1, x2, y2 in rects]


def warp_box(box, H):
    pts = np.float32([[box[0], box[1]], [box[2], box[1]], [box[0], box[3]], [box[2], box[3]]]).reshape(-1, 1, 2)
    q = cv2.perspectiveTransform(pts, H).reshape(-1, 2)
    return (float(q[:, 0].min()), float(q[:, 1].min()), float(q[:, 0].max()), float(q[:, 1].max()))


def center(b):
    return ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)


class Track:
    _next = 1

    def __init__(self, det, now):
        self.id = Track._next
        Track._next += 1
        self.box = self.pred = tuple(float(v) for v in det[:4])
        self.conf, self.updates, self.seen = det[4], 0, now
        self.vx = self.vy = self.vs = 0.0      # movement through the world, body heights per second
        self.over = self.glitches = 0          # checks in a row above the speed limit / odd-sized boxes
        self.missed = 0                        # person checks in a row that didn't find it
        self.vis = self.box                    # where the person actually is now (BoxFollower)
        self.lost = 0                          # frames in a row the follower couldn't follow it
        self.hits = 0                          # later checks that found it again (a marker needs one)
        self.cam_sum = self.scr_sum = 0.0      # for spotting things that move with the camera
        self.moving = self.locked = self.announced = False
        self.moving_until = -1e9

    def shown(self, now):
        """Where to draw/match it now: its world-fixed position plus its own movement."""
        h = self.pred[3] - self.pred[1]
        dt = now - self.seen
        dx, dy = self.vx * h * dt, self.vy * h * dt
        x1, y1, x2, y2 = self.pred
        return (x1 + dx, y1 + dy, x2 + dx, y2 + dy)


class GameWatcher:
    """Follows the camera, tracks each person, and calls someone 'moving' only
    when they move through the game world - not when you turn, not when they
    just fidget in an idle animation, and never your own character."""

    def __init__(self, args, detector):
        self.args, self.detector = args, detector
        self.camera = CameraMotion(max(args.sensitivity, 30), max(args.min_area, 0.0008))
        self.follower = BoxFollower()
        self.tiles = TileSweep(args.small_people)
        self.finder = AsyncFinder(detector, sync=args.sync_detect)
        self.show_still = args.show_still
        self.gen = 0
        self.reset()

    def close(self):
        self.finder.close()

    def _keep(self):
        """Seconds a box may go without a fresh detection: --keep, or long enough
        for 'Find small people' to come back round to its tile."""
        sweep = self.tiles.rounds() * max(self.finder.seconds, self.args.detect_every)
        return max(self.args.keep, 1.0, 1.5 * sweep if self.tiles.enabled else 0)

    def _take(self, out, now):
        r = self.finder.poll()
        if r is None:
            return
        dets, snap, (t0, gray0, s0, gen, tiles, fh) = r
        if gen != self.gen:
            return
        out.detections = (snap, dets)
        moved = [self.follower.carry(d, gray0, s0) for d in dets]
        self._match([d for d in moved if self.camera.hud_share(d) < 0.5], now, covered_by(tiles, fh))

    def _second_looks(self, w, h, most=2):
        """Close-ups centred on people seen only once, so the next check confirms
        them (or doesn't) without waiting for 'Find small people' to come round."""
        out = []
        for t in sorted((t for t in self.tracks if not t.hits and not t.moving), key=lambda t: -t.conf)[:most]:
            x1, y1, x2, y2 = t.vis
            side = int(min(w, h, max(320, 3 * max(x2 - x1, y2 - y1))))
            if side >= 0.8 * min(w, h):
                continue                    # big enough for the whole-picture pass
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            x0 = int(max(0, min(w - side, cx - side / 2)))
            y0 = int(max(0, min(h - side, cy - side / 2)))
            out.append((x0, y0, x0 + side, y0 + side))
        return out

    def reset(self):
        self.gen = getattr(self, "gen", 0) + 1
        self.camera.reset()
        self.follower.reset()
        self.tracks = []
        self.last_det = -1e9
        self.started = False

    def step(self, roi, now, ignore=()):
        a = self.args
        H, shift, motion = self.camera.update(roi, ignore, now)
        out = Step(motion=motion)
        if H is not None:
            # Where each person would be now if they stood still in the world:
            # follow the ground at their feet if we can see it, else the whole view.
            people = [b for t in self.tracks for b in (t.pred, t.shown(now))]
            # The ground check only matters while the view moves (parallax); skip it when it's steady.
            check = sorted(self.tracks, key=lambda t: t.pred[1] - t.pred[3])[:8] if shift > 1.0 else []
            found = dict(zip(map(id, check), self.camera.local_shifts([t.pred for t in check], people)))
            for t in self.tracks:
                d = found.get(id(t))
                if d is None:
                    t.pred = warp_box(t.pred, H)
                else:
                    t.pred = (t.pred[0] + d[0], t.pred[1] + d[1], t.pred[2] + d[0], t.pred[3] + d[1])
            out.status = "camera turning" if self.camera.ref_shift > 0.004 * roi.shape[1] else "camera steady"
        elif self.started:
            self.tracks = []                           # lost the camera (big flick, cut-scene): start fresh
            self.gen += 1
            out.status = "camera lost"
        self.started = True

        # Keep each box on its person between checks (what the picture inside it did).
        self.follower.update(roi)
        for t, (vis, ok) in zip(self.tracks, self.follower.follow_many([t.vis for t in self.tracks])):
            t.vis, t.lost = (vis, 0) if ok else (t.shown(now), t.lost + 1)

        self._take(out, now)
        if now - self.last_det >= a.detect_every and not self.finder.busy():
            h, w = roi.shape[:2]
            tiles = self.tiles.next(w, h) + self._second_looks(w, h)
            self.finder.submit(roi, motion, a.crops, tiles, (now, self.follower.cur, self.follower.s, self.gen,
                                                             tiles, h))
            self.last_det = now
            self._take(out, now)            # already there when detection runs inline (tests)

        # Keep people up to --keep seconds after the detector last saw them, as long
        # as the follower still has them; without the follower, only briefly.
        keep = self._keep()
        fh, fw = roi.shape[:2]
        self.tracks = [t for t in self.tracks if now - t.seen <= keep and t.missed < 4
                       and on_screen(t.vis, fw, fh) > 0.4]            # walked out of the picture
        for t in self.tracks:
            if t.locked or t.missed >= 2:
                continue                               # your own character / HUD portrait, or not seen lately
            moving = t.moving or now < t.moving_until
            if not (t.hits or moving):
                continue                               # seen once: wait for a second look before marking it
            out.people.append((tuple(int(round(v)) for v in t.vis), t.conf,
                               "moving" if moving else "still"))
            if moving and not t.announced:
                out.new_moving += 1
            t.announced = moving
        return out

    def _match(self, dets, now, covered=lambda b: True):
        pairs = []
        for ti, t in enumerate(self.tracks):
            shown = t.shown(now)
            for di, d in enumerate(dets):
                h = max(1.0, t.pred[3] - t.pred[1])
                r = (d[3] - d[1]) / h
                overlap = max(iou(t.vis, d), iou(shown, d), iou(t.pred, d), iou(t.box, d))
                # Fast movers can jump clear of their old box between checks, so
                # also accept the nearest same-size person within ~0.7 body heights.
                gap = math.hypot(*(a - b for a, b in zip(center(d), center(shown)))) / h
                near = 0.5 * max(0.0, 1.0 - gap / 1.2)
                score = max(overlap, near) * min(r, 1 / r) ** 2                       # similar size
                if score >= 0.2:
                    pairs.append((score, ti, di))
        used_t, used_d = set(), set()
        for _, ti, di in sorted(pairs, reverse=True):
            if ti not in used_t and di not in used_d:
                used_t.add(ti)
                used_d.add(di)
                self.tracks[ti].missed = 0
                self.tracks[ti].hits += 1
                self._update(self.tracks[ti], dets[di], now)
                self.tracks[ti].vis, self.tracks[ti].lost = tuple(float(v) for v in dets[di][:4]), 0
        for ti, t in enumerate(self.tracks):
            if ti not in used_t and covered(t.vis):
                t.missed += 1                     # the detector looked here and didn't see them
        for di, d in enumerate(dets):
            if di in used_d:
                continue
            t = Track(d, now)
            # A new box for someone already confirmed (size jump, re-found) needs no second look.
            if any(o.hits and same_person(t.box, o.vis) and similar_size(t.box, o.vis) for o in self.tracks):
                t.hits = 1
            self.tracks.append(t)
        # A box that drifted onto someone already found again is a leftover: drop it.
        fresh = [t for t in self.tracks if t.missed == 0]
        self.tracks = [t for t in self.tracks
                       if t.missed == 0 or not any(same_person(t.vis, f.vis) for f in fresh)]

    def _update(self, t, d, now):
        dt = max(1e-3, now - t.seen)
        size = (d[3] - d[1]) / max(1.0, t.pred[3] - t.pred[1])
        if not 0.8 < size < 1.25 and t.glitches < 2:
            # The box suddenly grew or shrank (partly hidden, detector hiccup).
            # Nobody changes size that fast - don't read it as movement.
            t.glitches += 1
            t.conf, t.seen = d[4], now
            return
        if t.glitches >= 2 and not 0.8 < size < 1.25:
            t.vx = t.vy = t.vs = 0.0           # it really did change (crouched, stepped out): start over
            t.over = 0
        t.glitches = 0
        h = max(8.0, ((d[3] - d[1]) + (t.pred[3] - t.pred[1])) / 2.0)
        cd, cp, cb = center(d), center(t.pred), center(t.box)
        cam_n = math.hypot(cp[0] - cb[0], cp[1] - cb[1]) / h        # the view moved past it
        scr_n = math.hypot(cd[0] - cb[0], cd[1] - cb[1]) / h        # it moved on screen
        vx, vy = (cd[0] - cp[0]) / (h * dt), (cd[1] - cp[1]) / (h * dt)
        vs = max(-1.0, min(1.0, math.log(size) / dt))
        if cam_n > 0.1 and scr_n < 0.35 * cam_n:
            vx = vy = vs = 0.0       # it moved *with* the camera (you, or someone you're following)
        t.updates += 1
        k = max(1.0 - math.exp(-dt / 0.3), 1.0 / (t.updates + 1))    # quick start, then smooth
        t.vx += k * (vx - t.vx)
        t.vy += k * (vy - t.vy)
        t.vs += k * (vs - t.vs)
        decay = math.exp(-dt / 4.0)
        t.cam_sum = t.cam_sum * decay + cam_n
        t.scr_sum = t.scr_sum * decay + scr_n
        if t.cam_sum > 1.5 and t.scr_sum < 0.25 * t.cam_sum:
            t.locked = True
        elif t.locked and t.scr_sum > 0.6 * t.cam_sum:
            t.locked = False
        speed = math.hypot(t.vx, t.vy) + 0.5 * abs(t.vs)
        need = self.args.move_speed
        t.over = t.over + 1 if speed > (0.6 * need if t.moving else need) else 0
        if t.locked:
            t.moving, t.moving_until = False, -1e9
        else:
            t.moving = t.over >= (1 if t.moving else 2)       # two checks in a row to start
            if t.moving:
                t.moving_until = now + 0.8                    # don't flicker off when they turn around
        t.box = t.pred = tuple(float(v) for v in d[:4])
        t.conf, t.seen = d[4], now


# --------------------------------------------------------------------------
# Worker thread: grab -> watcher -> result
# --------------------------------------------------------------------------
def open_screen():
    """mss 10+ calls it MSS; older versions call it mss."""
    return mss.MSS() if hasattr(mss, "MSS") else mss.mss()


def grab(sct, mon):
    img = np.asarray(sct.grab(mon))                 # BGRA
    return np.ascontiguousarray(img[:, :, :3])      # BGR


class Screen:
    """The monitor being captured. It can be reopened when capturing fails (a
    full-screen game starting, a resolution change, the lock screen or a
    Windows permission prompt) or the monitor's size changes."""

    def __init__(self, index):
        self.index, self.sct, self.mon = index, None, None
        self.open()

    def open(self):
        self.close()
        self.sct = open_screen()
        mons = self.sct.monitors
        self.mon = mons[self.index] if 0 < self.index < len(mons) else mons[1 if len(mons) > 1 else 0]

    def close(self):
        if self.sct is not None:
            try:
                self.sct.close()
            except Exception:
                pass
        self.sct = None

    def grab(self):
        if self.sct is None:
            self.open()
        return grab(self.sct, self.mon)

    def size(self):
        return (self.mon["width"], self.mon["height"]) if self.mon else (1920, 1080)


class Worker(QObject):
    result = Signal(object)
    alert = Signal(str)

    def __init__(self, args, region=None):
        super().__init__()
        self.args = args
        self.region_req = region
        self.running = True
        self.paused = False
        self.show_motion = (args.show_motion or not args.game) and not args.hide_motion
        self.show_still = args.show_still
        self.fps_cap = args.fps
        self.marker_on = bool(args.marker)
        self.overlay_captured = True        # set False when the overlay is hidden from capture
        self.timing = {}                    # ms per frame: capture, tracking, frame (for the status line)
        self.detector_name = ""
        self.screen_changed = False         # set by the window side when the monitor's size changes
        self.collected = 0                  # training frames saved this run
        self.capture_lost = False

    def stop(self):
        self.running = False

    @Slot()
    def run(self):
        self.watcher = None
        try:
            self._loop()
        except Exception as e:  # keep the overlay alive and say what went wrong
            traceback.print_exc()
            fw, fh = getattr(self, "_size", (1920, 1080))
            r = Result(fw, fh, (0, 0, fw, fh))
            self._hud(r, f"Error: {e}  (details in the terminal)", (255, 80, 80, 255))
            self.result.emit(r)
        finally:
            if self.watcher is not None:
                self.watcher.close()
            QThread.currentThread().quit()

    # -- helpers ------------------------------------------------------------
    def _hud(self, res, text, dot):
        if self.args.no_hud:
            return
        u = res.u
        w, h = label_size(text, HUD_PX, u)
        w += 22 * u                                   # room for the status dot
        x, y = 12 * u, 48 * u                         # below the macOS menu bar
        res.hud_text, res.hud_dot = text, dot
        res.hud_rect = (int(x), int(y), int(math.ceil(x + w)), int(math.ceil(y + h)))

    def _region(self, fw, fh):
        if self.region_req:
            x1, y1, x2, y2 = self.region_req
            x1, x2 = sorted((max(0, min(fw, x1)), max(0, min(fw, x2))))
            y1, y2 = sorted((max(0, min(fh, y1)), max(0, min(fh, y2))))
            if x2 - x1 >= 32 and y2 - y1 >= 32:
                return (x1, y1, x2, y2)
            print("! Region is too small or off-screen; watching the whole monitor.", flush=True)
        return (0, 0, fw, fh)

    def _snapshot(self, roi, step):
        out = roi.copy()
        u = max(1.0, roi.shape[0] / 720.0)
        for m in step.motion:
            cv2.rectangle(out, m[:2], m[2:4], (0, 200, 255), max(1, int(2 * u)))
        for box, conf, state in step.people:
            col = (55, 55, 255) if state == "moving" else (255, 200, 0)
            cv2.rectangle(out, box[:2], box[2:4], col, max(2, int(3 * u)))
            cv2.putText(out, f"person {conf:.0%}", (box[0], max(14, box[1] - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6 * u, col, max(1, int(2 * u)))
        folder = Path(self.args.save_dir).expanduser()
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"person_{datetime.now():%Y-%m-%d_%H-%M-%S}.jpg"
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if ok:
            buf.tofile(str(path))
        return path

    def _collect(self, roi, dets):
        """Save a clean frame plus the detector's boxes as YOLO labels, ready to
        be checked in a labelling tool and used to train a game-specific model."""
        root = Path(self.args.collect).expanduser().resolve()
        (root / "images").mkdir(parents=True, exist_ok=True)
        (root / "labels").mkdir(parents=True, exist_ok=True)
        yaml = root / "data.yaml"
        if not yaml.exists():
            yaml.write_text(f"path: {root.as_posix()}\ntrain: images\nval: images\nnames:\n  0: person\n")
        stem = f"frame_{datetime.now():%Y%m%d_%H%M%S_%f}"
        ok, buf = cv2.imencode(".jpg", roi, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if not ok:
            return
        buf.tofile(str(root / "images" / f"{stem}.jpg"))
        self.collected += 1
        h, w = roi.shape[:2]
        lines = [f"0 {(d[0] + d[2]) / 2 / w:.6f} {(d[1] + d[3]) / 2 / h:.6f} {(d[2] - d[0]) / w:.6f} {(d[3] - d[1]) / h:.6f}"
                 for d in dets]
        (root / "labels" / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))

    # -- main loop ----------------------------------------------------------
    def _wait_for_screen(self, screen, error, region=None):
        """Capturing failed: say so (once in the log, and on the overlay), wait a
        moment and reopen the capture. The caller tries again."""
        if not self.capture_lost:
            print(f"! Screen capture failed ({error}). A full-screen game starting, a resolution "
                  "change or the lock screen can do this. Retrying.", flush=True)
            self.capture_lost = True
        fw, fh = getattr(self, "_size", screen.size())
        r = Result(fw, fh, region or (0, 0, fw, fh))
        self._hud(r, "Can't see the screen right now (full-screen game starting, or the lock screen?) - "
                     "retrying…", (255, 200, 0, 255))
        self.result.emit(r)
        for _ in range(5):
            if not self.running:
                return
            time.sleep(0.2)
        try:
            screen.open()
        except Exception:
            screen.close()

    def _grab(self, screen, region=None):
        """One frame, or None if the screen can't be captured right now."""
        if self.screen_changed:
            self.screen_changed = False
            try:
                screen.open()                   # read the monitor's new size
            except Exception:
                screen.close()
        try:
            frame = screen.grab()
        except Exception as e:                  # mss.exception.ScreenShotError and the like
            self._wait_for_screen(screen, e, region)
            return None
        if self.capture_lost:
            print("Screen capture is working again.", flush=True)
            self.capture_lost = False
        return frame

    def _loop(self):
        screen = Screen(self.args.monitor)
        try:
            self._run(screen)
        finally:
            screen.close()

    def _run(self, screen):
        a = self.args
        frame = None
        while frame is None:
            if not self.running:
                return
            frame = self._grab(screen)
        fh, fw = frame.shape[:2]
        self._size = (fw, fh)
        region = self._region(fw, fh)
        full = region == (0, 0, fw, fh)

        r = Result(fw, fh, region, show_region=not full)
        self._hud(r, "Loading person detector…", (255, 200, 0, 255))
        self.result.emit(r)
        detector = build_detector(a)
        print(f"Person detector: {detector.name}" + ("  (game mode)" if a.game else ""), flush=True)
        self.detector_name = detector.name
        hud_fps, hud_at = 0.0, -1e9

        watcher = self.watcher = (GameWatcher if a.game else ClassicWatcher)(a, detector)
        last_event = last_collect = -1e9
        alert_until = 0.0
        warned_collect = False
        drawn = deque(maxlen=12)         # (time, shapes) of recent results
        fps, t_prev = 0.0, time.perf_counter()
        paused_shown = False
        black_since, warned_black = None, False

        while self.running:
            t0 = time.perf_counter()
            if self.paused:
                if not paused_shown:
                    r = Result(fw, fh, region, show_region=not full)
                    self._hud(r, "Paused", (160, 160, 160, 255))
                    self.result.emit(r)
                    drawn.append((time.monotonic(), r.shapes()))
                    paused_shown = True
                watcher.reset()
                time.sleep(0.2)
                continue
            paused_shown = False

            frame = self._grab(screen, region)
            if frame is None:
                watcher.reset()
                continue
            t_cap = time.perf_counter()
            # Some full-screen games can't be captured and come back all black.
            if frame[::16, ::16].max() < 8:
                black_since = time.monotonic() if black_since is None else black_since
                if time.monotonic() - black_since > 3 and not warned_black:
                    print("! The screen capture is all black. If a game is running in exclusive "
                          "full screen, set it to borderless or windowed.", flush=True)
                    warned_black = True
            else:
                black_since = None
            if frame.shape[:2] != (fh, fw):        # resolution changed
                fh, fw = frame.shape[:2]
                self._size = (fw, fh)
                region = self._region(fw, fh)
                full = region == (0, 0, fw, fh)
                watcher.reset()
            rx1, ry1, rx2, ry2 = region
            roi = frame[ry1:ry2, rx1:rx2]
            now = time.monotonic()

            # Ignore whatever the overlay drew recently (if it shows up in the capture at all).
            recent = [s for i, (t, shapes) in enumerate(drawn)
                      if now - t < 0.7 or i >= len(drawn) - 3 for s in shapes] if self.overlay_captured else []
            ignore = [(s[0], s[1] - rx1, s[2] - ry1, s[3] - rx1, s[4] - ry1, *s[5:]) for s in recent]
            watcher.show_still = self.show_still
            step = watcher.step(roi, now, ignore)
            t_step = time.perf_counter()

            if a.collect and step.detections is not None and now - last_collect >= a.collect_every:
                if self.overlay_captured and recent and not warned_collect:
                    print("! The overlay shows up in captured frames on this system. For clean training "
                          "images, turn Boxes and Marker off while collecting.", flush=True)
                    warned_collect = True
                self._collect(*step.detections)
                last_collect = now

            n_moving = sum(1 for _, _, st in step.people if st == "moving")
            n_still = len(step.people) - n_moving
            if step.new_moving and now - last_event >= a.cooldown:
                last_event, alert_until = now, now + ALERT_SECONDS
                msg = f"[{datetime.now():%H:%M:%S}] Person moving" + (f" ({n_moving})" if n_moving > 1 else "")
                if a.save_dir:
                    msg += f" - saved {self._snapshot(roi, step).name}"
                print(msg, flush=True)
                self.alert.emit(msg)

            # Build what the overlay should draw, in monitor pixels.
            r = Result(fw, fh, region, show_region=not full, alert=now < alert_until, marker=self.marker_on)
            u = r.u
            for box, conf, state in step.people:
                if state == "still" and not self.show_still:
                    continue
                b = (box[0] + rx1, box[1] + ry1, box[2] + rx1, box[3] + ry1)
                text = f"person {conf:.0%}" + ("" if state == "moving" else " · still")
                r.boxes.append(Box(*b, state, text, place_label(text, b, fw, u)))
            if self.show_motion:
                for m in step.motion:
                    if any(intersection(m, box) / max(1, area(m)) >= 0.7 for box, _, _ in step.people):
                        continue                  # already explained by a person box
                    r.boxes.append(Box(m[0] + rx1, m[1] + ry1, m[2] + rx1, m[3] + ry1, "motion"))

            t1 = time.perf_counter()
            fps = 1.0 / max(1e-3, t1 - t_prev) if fps == 0 else 0.85 * fps + 0.15 / max(1e-3, t1 - t_prev)
            t_prev = t1
            black = black_since is not None and time.monotonic() - black_since > 3
            parts = ["GAME" if a.game else None,
                     "screen capture is black: set the game to borderless or windowed" if black else None,
                     step.status or None,
                     "MOTION" if step.motion and not a.game else ("quiet" if not a.game else None),
                     f"moving people: {n_moving}"]
            if self.show_still:
                parts.append(f"still: {n_still}")
            if t1 - hud_at >= 0.5:               # the fps figure changes twice a second, not every frame
                hud_fps, hud_at = fps, t1
            parts += [f"{hud_fps:.0f} fps", detector.name]
            dot = (STYLE["moving"]["rgba"] if n_moving else
                   STYLE["motion"]["rgba"] if step.motion and not a.game else (90, 200, 90, 255))
            self._hud(r, "   ·   ".join(p for p in parts if p), dot)

            self.result.emit(r)
            if self.overlay_captured:
                drawn.append((now, r.shapes()))
            for key, ms in (("capture", (t_cap - t0) * 1000), ("tracking", (t_step - t_cap) * 1000),
                            ("frame", (time.perf_counter() - t0) * 1000)):
                self.timing[key] = ms if key not in self.timing else 0.85 * self.timing[key] + 0.15 * ms
            self.timing["detector"] = watcher.finder.seconds * 1000
            time.sleep(max(0.0, 1.0 / max(1.0, self.fps_cap) - (time.perf_counter() - t0)))


# --------------------------------------------------------------------------
# The overlay window
# --------------------------------------------------------------------------
def rgba(c):
    return QColor(c[0], c[1], c[2], c[3] if len(c) > 3 else 255)


class Overlay(QWidget):
    def __init__(self, screen):
        flags = (Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint | Qt.WindowType.Tool
                 | Qt.WindowType.WindowTransparentForInput | Qt.WindowType.WindowDoesNotAcceptFocus)
        super().__init__(None, flags)
        for attr in ("WA_TranslucentBackground", "WA_TransparentForMouseEvents",
                     "WA_ShowWithoutActivating", "WA_MacAlwaysShowToolWindow"):
            if hasattr(Qt.WidgetAttribute, attr):
                self.setAttribute(getattr(Qt.WidgetAttribute, attr))
        self.setGeometry(screen.geometry())
        self.res = None
        self.show_boxes = True
        self.marker = None           # QImage drawn above each person, or None
        self._painted = []           # widget rects drawn last time
        self._signature = None
        self._fonts = {}
        self.paint_ms = 0.0

    def set_marker(self, spec):
        """'builtin', a picture file, or None. Returns False if the picture couldn't be read."""
        rgba_img = load_marker(spec)
        if rgba_img is None:
            self.marker = None
            self.refresh()
            return not spec
        h, w = rgba_img.shape[:2]
        self.marker = QImage(rgba_img.data, w, h, 4 * w, QImage.Format.Format_RGBA8888).copy()
        self.refresh()
        return True

    def _rects(self, r):
        """Everything r would draw, as rectangles in this widget's pixels."""
        if r is None:
            return []
        sx, sy, u = self.width() / r.frame_w, self.height() / r.frame_h, r.u
        pad = 6 * u + 3
        out = []

        def add(x1, y1, x2, y2):
            out.append(QRect(int(x1 * sx - pad), int(y1 * sy - pad),
                             int((x2 - x1) * sx + 2 * pad) + 1, int((y2 - y1) * sy + 2 * pad) + 1))

        def outline(x1, y1, x2, y2):            # four thin strips, not the whole area
            add(x1, y1, x2, y1)
            add(x1, y2, x2, y2)
            add(x1, y1, x1, y2)
            add(x2, y1, x2, y2)
        if r.show_region or r.alert:
            outline(*r.region)
        for b in r.boxes:
            if self.show_boxes:
                outline(b.x1, b.y1, b.x2, b.y2)
                if b.label_rect:
                    add(*b.label_rect)
            if self.marker is not None and b.kind != "motion":
                top = min(b.y1, b.label_rect[1]) if (self.show_boxes and b.label_rect) else b.y1
                add(*marker_rect((b.x1, b.y1, b.x2, b.y2), u, r.frame_w, top))
        if r.hud_rect:
            add(*r.hud_rect)
        return out

    @Slot(object)
    def show_result(self, res):
        sig = (tuple((int(b.x1), int(b.y1), int(b.x2), int(b.y2), b.kind, b.label) for b in res.boxes),
               res.hud_text, res.alert, res.show_region, res.region, self.show_boxes, self.marker is not None)
        self.res = res
        if sig == self._signature:
            return                               # nothing visible changed: skip the repaint
        self._signature = sig
        new = self._rects(res)
        for rect in self._painted + new:         # clear where things were, draw where they are
            self.update(rect)
        self._painted = new

    def refresh(self):
        """Settings changed (boxes / marker): redraw everything."""
        self._signature = None
        self._painted = self._rects(self.res)
        self.update()

    def _font(self, px, bold=False):
        key = (px, bold)
        if key not in self._fonts:
            f = QFont()
            f.setPixelSize(px)
            f.setBold(bold)
            self._fonts[key] = f
        return self._fonts[key]

    def paintEvent(self, _event):
        r = self.res
        if r is None:
            return
        t0 = time.perf_counter()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.scale(self.width() / r.frame_w, self.height() / r.frame_h)   # draw in monitor pixels
        u = r.u
        x1, y1, x2, y2 = r.region

        if r.show_region:
            pen = QPen(QColor(255, 255, 255, 110), 2 * u, Qt.PenStyle.DashLine)
            p.setPen(pen)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(QRectF(x1, y1, x2 - x1, y2 - y1))
        if r.alert:
            p.setPen(QPen(rgba(STYLE["moving"]["rgba"]), 6 * u))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(QRectF(x1 + 3 * u, y1 + 3 * u, x2 - x1 - 6 * u, y2 - y1 - 6 * u))

        label_font = self._font(max(8, round(LABEL_PX * u)), True)
        for b in r.boxes:
            if not self.show_boxes:
                continue
            st = STYLE[b.kind]
            pen = QPen(rgba(st["rgba"]), st["width"] * u)
            if st["dash"]:
                pen.setStyle(Qt.PenStyle.DashLine)
            p.setPen(pen)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(QRectF(b.x1, b.y1, b.x2 - b.x1, b.y2 - b.y1))
            if b.label and b.label_rect:
                lx1, ly1, lx2, ly2 = b.label_rect
                rect = QRectF(lx1, ly1, lx2 - lx1, ly2 - ly1)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(rgba(st["rgba"]))
                p.drawRoundedRect(rect, 3 * u, 3 * u)
                p.setPen(rgba(st["text"]))
                p.setFont(label_font)
                p.drawText(rect.adjusted(4 * u, 0, -2 * u, 0),
                           Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, b.label)

        if self.marker is not None:                 # markers last, so nothing covers them
            iw, ih = self.marker.width(), self.marker.height()
            for b in r.boxes:
                if b.kind == "motion":
                    continue
                top = min(b.y1, b.label_rect[1]) if (self.show_boxes and b.label_rect) else b.y1
                mx1, my1, mx2, my2 = marker_rect((b.x1, b.y1, b.x2, b.y2), u, r.frame_w, top)
                k = min((mx2 - mx1) / iw, (my2 - my1) / ih)              # keep its shape
                p.setOpacity(1.0 if b.kind == "moving" else 0.7)
                p.drawImage(QRectF((mx1 + mx2) / 2 - iw * k / 2, my2 - ih * k, iw * k, ih * k), self.marker)
            p.setOpacity(1.0)

        if r.hud_rect:
            hx1, hy1, hx2, hy2 = r.hud_rect
            rect = QRectF(hx1, hy1, hx2 - hx1, hy2 - hy1)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(15, 15, 18, 185))
            p.drawRoundedRect(rect, rect.height() / 2, rect.height() / 2)
            d = 9 * u
            p.setBrush(rgba(r.hud_dot or (200, 200, 200, 255)))
            p.drawEllipse(QRectF(hx1 + 10 * u, hy1 + (rect.height() - d) / 2, d, d))
            p.setFont(self._font(max(8, round(HUD_PX * u))))
            p.setPen(QColor(240, 240, 240))
            p.drawText(rect.adjusted(26 * u, 0, -6 * u, 0),
                       Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, r.hud_text)
        p.end()
        ms = (time.perf_counter() - t0) * 1000
        self.paint_ms = ms if self.paint_ms == 0 else 0.85 * self.paint_ms + 0.15 * ms


def exclude_from_capture(widget):
    """Windows 10 (2004+) / 11: keep the overlay out of screenshots, including
    our own, so its boxes can never look like motion. Elsewhere the motion
    detector masks out what the overlay drew instead."""
    if sys.platform != "win32":
        return False
    try:
        import ctypes
        WDA_EXCLUDEFROMCAPTURE = 0x11
        return bool(ctypes.windll.user32.SetWindowDisplayAffinity(ctypes.c_void_p(int(widget.winId())),
                                                                   WDA_EXCLUDEFROMCAPTURE))
    except Exception:
        return False


# --------------------------------------------------------------------------
# Drag-a-box region picker
# --------------------------------------------------------------------------
class RegionSelector(QWidget):
    def __init__(self, screen, shot_bgr):
        super().__init__(None, Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint)
        self.setGeometry(screen.geometry())
        self.setCursor(Qt.CursorShape.CrossCursor)
        rgb = cv2.cvtColor(shot_bgr, cv2.COLOR_BGR2RGB)
        self.fh, self.fw = rgb.shape[:2]
        self.img = QImage(rgb.data, self.fw, self.fh, 3 * self.fw, QImage.Format.Format_RGB888).copy()
        self.start = self.end = None
        self.picked = None
        self.loop = QEventLoop()

    def pick(self):
        self.show()
        self.raise_()
        self.activateWindow()
        self.loop.exec()
        self.close()
        return self.picked

    def _sel(self):
        if not (self.start and self.end):
            return None
        x1, x2 = sorted((self.start.x(), self.end.x()))
        y1, y2 = sorted((self.start.y(), self.end.y()))
        return QRectF(x1, y1, x2 - x1, y2 - y1)

    def paintEvent(self, _):
        p = QPainter(self)
        p.drawImage(self.rect(), self.img)
        p.fillRect(self.rect(), QColor(0, 0, 0, 120))
        sel = self._sel()
        if sel:
            sx, sy = self.fw / self.width(), self.fh / self.height()
            src = QRectF(sel.x() * sx, sel.y() * sy, sel.width() * sx, sel.height() * sy)
            p.drawImage(sel, self.img, src)
            p.setPen(QPen(QColor(255, 255, 255), 2))
            p.drawRect(sel)
        f = QFont()
        f.setPixelSize(20)
        p.setFont(f)
        p.setPen(QColor(255, 255, 255))
        p.drawText(self.rect().adjusted(0, 60, 0, 0), Qt.AlignmentFlag.AlignHCenter,
                   "Drag a box around the area to watch  ·  Esc = whole screen")
        p.end()

    def mousePressEvent(self, e):
        self.start = self.end = e.position().toPoint()
        self.update()

    def mouseMoveEvent(self, e):
        self.end = e.position().toPoint()
        self.update()

    def mouseReleaseEvent(self, e):
        self.end = e.position().toPoint()
        sel = self._sel()
        if sel and sel.width() > 10 and sel.height() > 10:
            sx, sy = self.fw / self.width(), self.fh / self.height()
            self.picked = (int(sel.left() * sx), int(sel.top() * sy),
                           int(sel.right() * sx), int(sel.bottom() * sy))
            self.loop.quit()

    def keyPressEvent(self, e):
        if e.key() == Qt.Key.Key_Escape:
            self.picked = None
            self.loop.quit()



# --------------------------------------------------------------------------
# Settings window (shown when started without options, e.g. double-clicked)
# --------------------------------------------------------------------------
class SettingsForm(QWidget):
    def __init__(self, monitors):
        super().__init__()
        self.store = QSettings("MotionOverlay", "MotionOverlay")
        lay = QVBoxLayout(self)

        intro = QLabel("Draws boxes over your screen. <b style='color:#e33'>Red</b>: a person moving. "
                       "<b style='color:#c90'>Yellow</b>: other motion. <b style='color:#09c'>Cyan dashed</b>: "
                       "a person standing still.")
        intro.setWordWrap(True)
        lay.addWidget(intro)

        self.monitor = QComboBox()
        for i, m in enumerate(monitors[1:], start=1):
            self.monitor.addItem(f"Monitor {i}  ({m['width']}×{m['height']})" + ("  - main" if i == 1 else ""), i)
        self.monitor.setCurrentIndex(max(0, min(len(monitors) - 2, int(self.store.value("monitor", 1)) - 1)))
        lay.addWidget(self._group("Watch", [self.monitor]))

        self.normal = QRadioButton("Normal - the picture itself stays still (camera feeds, videos)")
        self.game = QRadioButton("Game mode - the camera moves (games)")
        (self.game if self._b("game", False) else self.normal).setChecked(True)
        self.whole = QRadioButton("The whole monitor")
        self.pick = QRadioButton("An area I pick after pressing Start")
        (self.pick if self._b("pick", False) else self.whole).setChecked(True)
        for pair in ((self.normal, self.game), (self.whole, self.pick)):
            grp = QButtonGroup(self)
            for b in pair:
                grp.addButton(b)
        lay.addWidget(self._group("Mode", [self.normal, self.game]))
        lay.addWidget(self._group("Area", [self.whole, self.pick]))

        self.boxes = QCheckBox("Draw boxes around people")
        self.boxes.setChecked(self._b("boxes", True))
        self.marker_on = QCheckBox("Show a marker above each person's head")
        self.marker_on.setChecked(self._b("marker", False))
        self.marker_path = str(self.store.value("marker_path", "") or "")
        if self.marker_path and not Path(self.marker_path).exists():
            self.marker_path = ""
        self.marker_name = QLabel()
        self.marker_name.setStyleSheet("color: gray")
        choose = QPushButton("Choose image…")
        builtin = QPushButton("Built-in arrow")
        choose.clicked.connect(self._choose_marker)
        builtin.clicked.connect(lambda: self._set_marker_path(""))
        pick_row = QWidget()
        row = QHBoxLayout(pick_row)
        row.setContentsMargins(22, 0, 0, 0)
        row.addWidget(self.marker_name, 1)
        row.addWidget(choose)
        row.addWidget(builtin)
        self._set_marker_path(self.marker_path)
        lay.addWidget(self._group("Look", [self.boxes, self.marker_on, pick_row]))

        self.fps = QComboBox()
        for n in (12, 20, 30, 60):
            self.fps.addItem(f"Up to {n} frames per second", n)
        want = int(self.store.value("fps", 30))
        self.fps.setCurrentIndex(max(0, self.fps.findData(want)))
        self.small = QCheckBox("Find small people (zooms in on parts of the screen - slower)")
        self.still = QCheckBox("Also box people standing still")
        self.motion = QCheckBox("Show plain motion boxes (normal mode)")
        self.beep = QCheckBox("Beep when someone starts moving")
        self.notify = QCheckBox("Desktop notification when someone starts moving")
        self.snap = QCheckBox(f"Save a snapshot when someone starts moving (to {snapshot_dir()})")
        for box, key, default in ((self.small, "small", False), (self.still, "still", False),
                                  (self.motion, "motion", True), (self.beep, "beep", False),
                                  (self.notify, "notify", False), (self.snap, "snap", False)):
            box.setChecked(self._b(key, default))
        lay.addWidget(self._group("Options", [self.fps, self.small, self.still, self.motion, self.beep,
                                              self.notify, self.snap]))

        # -- Train on your game: your own model, and frames to train it on ------
        self.model_path = str(self.store.value("model_path", "") or "")
        if self.model_path and not Path(self.model_path).exists():
            self.model_path = ""
        self.model_name = QLabel()
        choose_model = QPushButton("Choose model…")
        builtin_model = QPushButton("Built-in")
        choose_model.clicked.connect(self._choose_model)
        builtin_model.clicked.connect(lambda: self._set_model_path(""))
        self._set_model_path(self.model_path)
        model_row = self._row([self.model_name, choose_model, builtin_model], indent=0)

        self.collect = QCheckBox("Save training frames while running (one every 2 seconds)")
        self.collect.setChecked(self._b("collect", False))
        self.collect_dir = str(self.store.value("collect_dir", "") or "") or str(training_dir())
        self.collect_name = QLabel()
        self.collect_name.setStyleSheet("color: gray")
        self.collect_name.setMinimumWidth(1)       # a long path is clipped rather than widening the window
        self.collect_name.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        choose_dir = QPushButton("Folder…")
        choose_dir.clicked.connect(self._choose_collect_dir)
        fix = QPushButton("Check the boxes…")
        fix.clicked.connect(self._open_fixer)
        self._set_collect_dir(self.collect_dir)
        dir_row = self._row([self.collect_name, choose_dir, fix])
        how = QLabel(f'<a href="{TRAINING_HELP_URL}">How training works</a>')
        how.setOpenExternalLinks(True)
        lay.addWidget(self._group("Train on your game", [model_row, self.collect, dir_row, how]))
        self._fixer = None

        lay.setContentsMargins(0, 0, 0, 0)

    def _choose_marker(self):
        path, _ = QFileDialog.getOpenFileName(self, "Choose a marker image", str(Path.home()),
                                              "Images (*.png *.jpg *.jpeg *.bmp *.gif *.webp)")
        if path:
            if load_marker(path) is None:
                QMessageBox.warning(self, "Motion Overlay", "That picture couldn't be read.")
                return
            self._set_marker_path(path)
            self.marker_on.setChecked(True)

    def _set_marker_path(self, path):
        self.marker_path = path
        self.marker_name.setText(f"Marker: {Path(path).name}" if path else "Marker: built-in arrow")

    def _b(self, key, default):
        return str(self.store.value(key, default)).lower() in ("true", "1")

    @staticmethod
    def _row(widgets, indent=22):
        w = QWidget()
        row = QHBoxLayout(w)
        row.setContentsMargins(indent, 0, 0, 0)
        row.addWidget(widgets[0], 1)
        for x in widgets[1:]:
            row.addWidget(x)
        return w

    def _choose_model(self):
        frozen = getattr(sys, "frozen", False)      # the .exe reads .onnx models only
        path, _ = QFileDialog.getOpenFileName(self, "Choose a trained model", str(training_dir()),
                                              "YOLO model (*.onnx)" if frozen else "YOLO model (*.onnx *.pt)")
        if path:
            self._set_model_path(path)

    def _set_model_path(self, path):
        self.model_path = path
        self.model_name.setText(f"Person detector: <b>{Path(path).name}</b>" if path
                                else "Person detector: built-in")

    def _choose_collect_dir(self):
        path = QFileDialog.getExistingDirectory(self, "Save training frames in", self.collect_dir)
        if path:
            self._set_collect_dir(path)

    def _set_collect_dir(self, path):
        self.collect_dir = path
        self.collect_name.setText(f"In: {path}")
        self.collect_name.setToolTip(path)

    def _open_fixer(self):
        folder = Path(self.collect_dir)
        if not any(frame_files(folder)):
            QMessageBox.information(self, "Motion Overlay",
                                    f"There are no training frames in {folder} yet.\n\nTick 'Save training "
                                    "frames while running', press Start and play for 10-20 minutes in "
                                    "different places. Then come back here.")
            return
        self._fixer = FrameFixer(folder)
        self._fixer.show()

    @staticmethod
    def _group(title, widgets):
        g = QGroupBox(title)
        v = QVBoxLayout(g)
        for w in widgets:
            v.addWidget(w)
        return g

    def apply(self, args):
        args.monitor = int(self.monitor.currentData())
        args.game = self.game.isChecked()
        args.select_region = self.pick.isChecked()
        args.no_boxes = not self.boxes.isChecked()
        args.marker = (self.marker_path or "builtin") if self.marker_on.isChecked() else None
        self.store.setValue("boxes", self.boxes.isChecked())
        self.store.setValue("marker", self.marker_on.isChecked())
        self.store.setValue("marker_path", self.marker_path)
        args.small_people = self.small.isChecked()
        args.fps = float(self.fps.currentData())
        self.store.setValue("fps", int(args.fps))
        args.show_still = self.still.isChecked()
        args.hide_motion = not self.motion.isChecked()
        args.beep = self.beep.isChecked()
        args.notify = self.notify.isChecked()
        args.save_dir = str(snapshot_dir()) if self.snap.isChecked() else None
        args.model = self.model_path or "yolo11n.pt"
        args.collect = self.collect_dir if self.collect.isChecked() else None
        self.store.setValue("model_path", self.model_path)
        self.store.setValue("collect", self.collect.isChecked())
        self.store.setValue("collect_dir", self.collect_dir)
        for key, val in (("monitor", args.monitor), ("game", args.game), ("pick", args.select_region),
                         ("small", args.small_people), ("still", args.show_still),
                         ("motion", not args.hide_motion), ("beep", args.beep),
                         ("notify", args.notify), ("snap", self.snap.isChecked())):
            self.store.setValue(key, val)



# --------------------------------------------------------------------------
# Checking training frames: fix the detector's boxes before training on them
# --------------------------------------------------------------------------
def frame_files(folder):
    d = Path(folder) / "images"
    if not d.is_dir():
        return []
    return sorted(p for p in d.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))


def read_image(path):
    """cv2.imread that copes with any characters in the path."""
    try:
        data = np.fromfile(str(path), np.uint8)
    except OSError:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def read_labels(path, w, h):
    """Person boxes (pixels) from a YOLO label file."""
    boxes = []
    try:
        lines = Path(path).read_text().splitlines()
    except OSError:
        return boxes
    for line in lines:
        v = line.split()
        if len(v) >= 5 and v[0] == "0":
            cx, cy, bw, bh = (float(x) for x in v[1:5])
            boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
    return boxes


def write_labels(path, boxes, w, h):
    lines = []
    for b in boxes:
        x1, x2 = sorted((min(max(b[0], 0), w), min(max(b[2], 0), w)))
        y1, y2 = sorted((min(max(b[1], 0), h), min(max(b[3], 0), h)))
        if x2 - x1 >= 2 and y2 - y1 >= 2:
            lines.append(f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + ("\n" if lines else ""))


class BoxCanvas(QWidget):
    """A frame with its person boxes. Click a box to select it, drag it to move
    it, drag a corner to resize it, drag on empty picture to add one."""
    changed = Signal()
    GRAB = 9            # how near (screen pixels) a corner must be to grab it

    def __init__(self):
        super().__init__()
        self.img, self.boxes, self.sel, self.drag = None, [], None, None
        self.setMinimumSize(640, 360)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def set_frame(self, img, boxes):
        self.img, self.boxes, self.sel, self.drag = img, boxes, None, None
        self.update()

    def _fit(self):
        iw, ih = self.img.width(), self.img.height()
        s = min(self.width() / iw, self.height() / ih)
        return s, (self.width() - iw * s) / 2, (self.height() - ih * s) / 2

    def _to_img(self, p):
        s, ox, oy = self._fit()
        return (min(max((p.x() - ox) / s, 0), self.img.width()), min(max((p.y() - oy) / s, 0), self.img.height()))

    def _rect(self, b):
        s, ox, oy = self._fit()
        return QRectF(ox + b[0] * s, oy + b[1] * s, (b[2] - b[0]) * s, (b[3] - b[1]) * s)

    def _hit(self, p):
        if self.sel is not None:
            r = self._rect(self.boxes[self.sel])
            for k, c in enumerate((r.topLeft(), r.topRight(), r.bottomLeft(), r.bottomRight())):
                if abs(c.x() - p.x()) <= self.GRAB and abs(c.y() - p.y()) <= self.GRAB:
                    return "corner", self.sel, k
        inside = [i for i, b in enumerate(self.boxes) if self._rect(b).contains(QPointF(p))]
        if inside:
            return "move", min(inside, key=lambda i: (self.boxes[i][2] - self.boxes[i][0]) *
                               (self.boxes[i][3] - self.boxes[i][1])), None
        return None

    def paintEvent(self, e):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(24, 24, 28))
        if self.img is None:
            p.setPen(QColor(200, 200, 200))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "This frame couldn't be read.")
            p.end()
            return
        s, ox, oy = self._fit()
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.drawImage(QRectF(ox, oy, self.img.width() * s, self.img.height() * s), self.img)
        p.setBrush(Qt.BrushStyle.NoBrush)
        for i, b in enumerate(self.boxes):
            r = self._rect(b)
            if i == self.sel:
                p.setPen(QPen(QColor(255, 150, 0), 3))
                p.drawRect(r)
                p.setBrush(QColor(255, 150, 0))
                for c in (r.topLeft(), r.topRight(), r.bottomLeft(), r.bottomRight()):
                    p.drawRect(QRectF(c.x() - 4, c.y() - 4, 8, 8))
                p.setBrush(Qt.BrushStyle.NoBrush)
            else:
                p.setPen(QPen(QColor(40, 230, 90), 2))
                p.drawRect(r)
        if self.drag and self.drag[0] == "new":
            (x1, y1), (x2, y2) = self.drag[1], self.drag[2]
            p.setPen(QPen(QColor(40, 230, 90), 2, Qt.PenStyle.DashLine))
            p.drawRect(self._rect([min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]))
        p.end()

    def mousePressEvent(self, e):
        if self.img is None or e.button() != Qt.MouseButton.LeftButton:
            return
        pos = e.position()
        hit = self._hit(pos)
        x, y = self._to_img(pos)
        if hit and hit[0] == "corner":
            self.drag = ("corner", hit[1], hit[2])
        elif hit:
            self.sel = hit[1]
            self.drag = ("move", hit[1], (x, y, list(self.boxes[hit[1]])))
        else:
            self.sel = None
            self.drag = ("new", (x, y), (x, y))
        self.update()

    def mouseMoveEvent(self, e):
        if self.img is None:
            return
        pos = e.position()
        if not self.drag:
            hit = self._hit(pos)
            self.setCursor(Qt.CursorShape.SizeFDiagCursor if hit and hit[0] == "corner" else
                           Qt.CursorShape.SizeAllCursor if hit else Qt.CursorShape.CrossCursor)
            return
        x, y = self._to_img(pos)
        kind = self.drag[0]
        if kind == "new":
            self.drag = ("new", self.drag[1], (x, y))
        elif kind == "corner":
            b, k = self.boxes[self.drag[1]], self.drag[2]
            b[0 if k in (0, 2) else 2] = x
            b[1 if k in (0, 1) else 3] = y
        else:
            i, (x0, y0, b0) = self.drag[1], self.drag[2]
            w, h = self.img.width(), self.img.height()
            dx = min(max(x - x0, -b0[0]), w - b0[2])
            dy = min(max(y - y0, -b0[1]), h - b0[3])
            self.boxes[i] = [b0[0] + dx, b0[1] + dy, b0[2] + dx, b0[3] + dy]
        self.update()

    def mouseReleaseEvent(self, e):
        if not self.drag:
            return
        kind, changed = self.drag[0], False
        if kind == "new":
            (x1, y1), (x2, y2) = self.drag[1], self.drag[2]
            s = self._fit()[0]
            if abs(x2 - x1) * s >= 6 and abs(y2 - y1) * s >= 6:
                self.boxes.append([min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)])
                self.sel, changed = len(self.boxes) - 1, True
        elif kind == "corner":
            b = self.boxes[self.drag[1]]
            b[0], b[2] = sorted((b[0], b[2]))
            b[1], b[3] = sorted((b[1], b[3]))
            changed = True
        else:
            changed = self.boxes[self.drag[1]] != self.drag[2][2]
        self.drag = None
        self.update()
        if changed:
            self.changed.emit()

    def delete_selected(self):
        if self.sel is not None:
            del self.boxes[self.sel]
            self.sel = None
            self.update()
            self.changed.emit()


class FrameFixer(QWidget):
    """Go through saved training frames and fix the boxes, then pack the
    checked ones into a zip for training."""

    def __init__(self, folder):
        super().__init__(None, Qt.WindowType.Window)
        self.root = Path(folder)
        self.setWindowTitle(f"Check training boxes - {self.root}")
        self.resize(1200, 800)
        self.images = frame_files(self.root)
        self.checked_file = self.root / "checked.txt"
        try:
            self.checked = set(self.checked_file.read_text().split())
        except OSError:
            self.checked = set()

        lay = QVBoxLayout(self)
        self.info = QLabel()
        lay.addWidget(self.info)
        self.canvas = BoxCanvas()
        self.canvas.changed.connect(self._save)
        lay.addWidget(self.canvas, 1)
        hint = QLabel("Every person should have one snug box; nothing else should. Click a box and press "
                      "Delete to remove it. Drag on the picture to add one. Drag a box or its corners to fix "
                      "it. Next (→) marks a frame as checked. Use 'Remove frame' for menus and loading screens.")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: gray")
        lay.addWidget(hint)
        row = QHBoxLayout()
        self.back_btn = QPushButton("◀ Back")
        self.next_btn = QPushButton("Next ▶")
        del_box = QPushButton("Delete box")
        del_frame = QPushButton("Remove frame")
        zip_btn = QPushButton("Make training zip…")
        for w in (self.back_btn, self.next_btn, del_box, del_frame):
            row.addWidget(w)
        row.addStretch(1)
        row.addWidget(zip_btn)
        for b in (self.back_btn, self.next_btn, del_box, del_frame, zip_btn):
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)    # keys always go to the frame, never re-press a button
        lay.addLayout(row)
        self.back_btn.clicked.connect(self.back)
        self.next_btn.clicked.connect(self.next)
        del_box.clicked.connect(self.canvas.delete_selected)
        del_frame.clicked.connect(self.remove_frame)
        zip_btn.clicked.connect(self.make_zip)
        for keys, fn in (((Qt.Key.Key_Right, Qt.Key.Key_D, Qt.Key.Key_Space), self.next),
                         ((Qt.Key.Key_Left, Qt.Key.Key_A), self.back),
                         ((Qt.Key.Key_Delete, Qt.Key.Key_Backspace), self.canvas.delete_selected)):
            for k in keys:
                QShortcut(QKeySequence(k), self, fn)

        # start at the first frame not checked yet
        self.i = next((k for k, p in enumerate(self.images) if p.stem not in self.checked), 0)
        self.size_wh = (1, 1)
        self._load()

    def _label_path(self, img_path):
        return self.root / "labels" / f"{img_path.stem}.txt"

    def _load(self):
        if not self.images:
            self.canvas.set_frame(None, [])
            self.info.setText("No frames left in this folder.")
            return
        self.i = min(max(self.i, 0), len(self.images) - 1)
        path = self.images[self.i]
        bgr = read_image(path)
        if bgr is None:
            self.canvas.set_frame(None, [])
        else:
            h, w = bgr.shape[:2]
            self.size_wh = (w, h)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            img = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
            self.canvas.set_frame(img, read_labels(self._label_path(path), w, h))
        self._update_info()
        self.back_btn.setEnabled(self.i > 0)

    def _update_info(self):
        if not self.images:
            return
        path = self.images[self.i]
        state = "checked" if path.stem in self.checked else "not checked yet"
        self.info.setText(f"Frame {self.i + 1} of {len(self.images)} ({state})   ·   "
                          f"{len(self.canvas.boxes)} people boxed   ·   "
                          f"{sum(p.stem in self.checked for p in self.images)} frames checked")

    def _save(self):
        if self.images and self.canvas.img is not None:
            write_labels(self._label_path(self.images[self.i]), self.canvas.boxes, *self.size_wh)
        self._update_info()

    def _mark_checked(self):
        if self.images and self.canvas.img is not None:
            self._save()
            self.checked.add(self.images[self.i].stem)
            try:
                self.checked_file.write_text("\n".join(sorted(self.checked)) + "\n")
            except OSError:
                pass

    def next(self):
        if not self.images:
            return
        self._mark_checked()
        if self.i >= len(self.images) - 1:
            self._update_info()
            QMessageBox.information(self, "Motion Overlay", "That was the last frame. When you're happy with "
                                    "the boxes, press 'Make training zip…'.")
            return
        self.i += 1
        self._load()

    def back(self):
        if self.i > 0:
            self.i -= 1
            self._load()

    def remove_frame(self):
        """Move the frame out of the way (into 'removed') rather than deleting it."""
        if not self.images:
            return
        path = self.images.pop(self.i)
        gone = self.root / "removed"
        gone.mkdir(exist_ok=True)
        for f in (path, self._label_path(path)):
            if f.exists():
                try:
                    f.replace(gone / f.name)
                except OSError:
                    pass
        self.checked.discard(path.stem)
        self._load()

    def make_zip(self):
        frames = [p for p in self.images if p.stem in self.checked]
        if not frames:
            QMessageBox.information(self, "Motion Overlay", "No frames are checked yet. A frame counts as "
                                    "checked once you press Next on it.")
            return
        default = self.root.parent / f"{self.root.name} training.zip"
        path, _ = QFileDialog.getSaveFileName(self, "Save the training zip", str(default), "Zip file (*.zip)")
        if not path:
            return
        try:
            with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as z:     # JPEGs don't compress further
                z.writestr("data.yaml", "train: images\nval: images\nnames:\n  0: person\n")
                for p in frames:
                    z.write(p, f"images/{p.name}")
                    lab = self._label_path(p)
                    if lab.exists():
                        z.write(lab, f"labels/{p.stem}.txt")
                    else:
                        z.writestr(f"labels/{p.stem}.txt", "")
        except OSError as e:
            QMessageBox.warning(self, "Motion Overlay", f"Couldn't write the zip: {e}")
            return
        few = (f"\n\nOnly {len(frames)} frames: it will train, but a few hundred checked frames work "
               "much better.") if len(frames) < 150 else ""
        box = QMessageBox(self)
        box.setWindowTitle("Motion Overlay")
        box.setText(f"Saved {len(frames)} checked frames to:\n{path}{few}\n\nNext: open the training page, "
                    "upload this zip and run it. When it's done you download a model file; pick it with "
                    "'Choose model…' under 'Train on your game'.")
        open_btn = box.addButton("Open the training page", QMessageBox.ButtonRole.ActionRole)
        box.addButton(QMessageBox.StandardButton.Close)
        box.exec()
        if box.clickedButton() is open_btn:
            QDesktopServices.openUrl(QUrl(COLAB_URL))


class Running:
    """One run of the overlay: the see-through window plus the worker thread."""

    def __init__(self, app, args, notify=None):
        self.args = args
        region = None
        if args.region:
            x, y, w, h = (int(float(v)) for v in args.region.replace(" ", "").split(","))
            region = (x, y, x + w, y + h)
        with open_screen() as sct:
            monitors = sct.monitors
            if not 1 <= args.monitor < len(monitors):
                raise ValueError(f"There is no monitor {args.monitor}.")
            mon = monitors[args.monitor]
            shot = grab(sct, mon) if args.select_region else None
        screen = match_screen(mon)
        if args.select_region:
            region = RegionSelector(screen, shot).pick()
            if region:
                x1, y1, x2, y2 = region
                print(f"Watching {x2 - x1}x{y2 - y1} at ({x1}, {y1}). "
                      f"To reuse it next time: --region {x1},{y1},{x2 - x1},{y2 - y1}", flush=True)

        self.overlay = Overlay(screen)
        self.screen = screen
        screen.geometryChanged.connect(self._screen_changed)
        self.overlay.show_boxes = not args.no_boxes
        if not self.overlay.set_marker(args.marker):
            print(f"! Couldn't read the marker image {args.marker} - using the built-in arrow.", flush=True)
            self.overlay.set_marker("builtin")
        self.overlay.show()
        hidden = exclude_from_capture(self.overlay)
        if hidden:
            print("Overlay is hidden from screen capture (it won't show in screenshots or recordings).", flush=True)
        self.worker = Worker(args, region)
        self.worker.overlay_captured = not hidden
        self.thread = QThread()
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.result.connect(self.overlay.show_result)

        def on_alert(msg):
            if args.beep:
                QApplication.beep()
            if args.notify and notify:
                notify(msg)
        self.worker.alert.connect(on_alert)
        self.thread.start()

    def _screen_changed(self, geometry):
        # A game (or Windows) changed the resolution: resize the overlay, and
        # have the worker read the monitor's new size.
        self.overlay.setGeometry(geometry)
        self.worker.screen_changed = True

    def stop(self):
        try:
            self.screen.geometryChanged.disconnect(self._screen_changed)
        except (RuntimeError, TypeError):
            pass
        self.worker.stop()
        self.thread.quit()
        self.thread.wait(5000)
        self.overlay.close()
        self.overlay.deleteLater()


class ControlWindow(QWidget):
    """The window you get by double-clicking the app. It stays open while the
    overlay runs, so you can stop, pause or change settings from it."""

    def __init__(self, app, args, monitors):
        super().__init__()
        self.app, self.args, self.run = app, args, None
        self.setWindowTitle("Motion Overlay")
        self.setMinimumWidth(480)
        lay = QVBoxLayout(self)
        self.form = SettingsForm(monitors)
        lay.addWidget(self.form)

        self.status = QLabel("Stopped. Choose your settings and press Start.")
        self.status.setWordWrap(True)
        self.status.setStyleSheet("padding: 6px; background: #20222a; color: #eee; border-radius: 4px")
        lay.addWidget(self.status)

        row = QHBoxLayout()
        self.start = QPushButton("Start")
        self.start.setDefault(True)
        self.pause = QPushButton("Pause")
        self.pause.setCheckable(True)
        self.boxes_btn = QPushButton("Boxes: on")
        self.boxes_btn.setCheckable(True)
        self.marker_btn = QPushButton("Marker: off")
        self.marker_btn.setCheckable(True)
        quit_btn = QPushButton("Quit")
        for w in (self.start, self.pause, self.boxes_btn, self.marker_btn):
            row.addWidget(w)
        row.addStretch(1)
        row.addWidget(quit_btn)
        lay.addLayout(row)
        tip = QLabel("Closing this window stops the overlay. You can minimize it while the overlay runs. "
                     "For games, set the game to borderless windowed.")
        tip.setWordWrap(True)
        tip.setStyleSheet("color: gray")
        lay.addWidget(tip)

        self.start.clicked.connect(self.toggle)
        self.pause.toggled.connect(self._pause)
        self.boxes_btn.toggled.connect(self._boxes)
        self.marker_btn.toggled.connect(self._marker)
        quit_btn.clicked.connect(self.close)
        self.tray = self._make_tray()
        self._last_status = 0.0
        self._set_running(False)

    # -- tray icon (optional extra way to reach the same buttons) ---------------
    def _make_tray(self):
        if not QSystemTrayIcon.isSystemTrayAvailable():
            return None
        tray = QSystemTrayIcon(tray_icon(), self)
        tray.setToolTip("Motion Overlay")
        menu = QMenu()
        show = QAction("Show window", menu)
        show.triggered.connect(self.bring_to_front)
        self.tray_toggle = QAction("Start", menu)
        self.tray_toggle.triggered.connect(self.toggle)
        quit_act = QAction("Quit", menu)
        quit_act.triggered.connect(self.close)
        for act in (show, self.tray_toggle, quit_act):
            menu.addAction(act)
        tray.setContextMenu(menu)
        tray.activated.connect(lambda reason: self.bring_to_front()
                               if reason == QSystemTrayIcon.ActivationReason.Trigger else None)
        tray._menu = menu
        tray.show()
        return tray

    def bring_to_front(self):
        self.showNormal()
        self.raise_()
        self.activateWindow()

    # -- start / stop -------------------------------------------------------------
    def toggle(self):
        if self.run:
            self.stop()
        else:
            self.begin()

    def begin(self):
        self.form.apply(self.args)
        self.status.setText("Starting…")
        self.app.processEvents()
        try:
            self.run = Running(self.app, self.args, notify=self._notify)
        except Exception as e:
            traceback.print_exc()
            self.run = None
            self.status.setText(f"Couldn't start: {e}")
            return
        self.run.worker.result.connect(self._show_status)
        self.boxes_btn.setChecked(not self.args.no_boxes)
        self.marker_btn.setChecked(bool(self.args.marker))
        self._boxes(self.boxes_btn.isChecked())
        self._marker(self.marker_btn.isChecked())
        self._set_running(True)

    def stop(self):
        if self.run:
            self.run.stop()
            self.run = None
        self.pause.setChecked(False)
        self._set_running(False)
        self.status.setText("Stopped. Change settings if you like and press Start.")

    def _set_running(self, on):
        self.form.setEnabled(not on)
        self.start.setText("Stop" if on else "Start")
        self.pause.setEnabled(on)
        self.boxes_btn.setEnabled(on)
        self.marker_btn.setEnabled(on)
        self.setWindowTitle("Motion Overlay - running" if on else "Motion Overlay")
        if self.tray:
            self.tray_toggle.setText("Stop" if on else "Start")
            self.tray.setToolTip("Motion Overlay - running" if on else "Motion Overlay - stopped")

    def _pause(self, on):
        if self.run:
            self.run.worker.paused = on
        self.pause.setText("Resume" if on else "Pause")

    def _boxes(self, on):
        self.boxes_btn.setText("Boxes: on" if on else "Boxes: off")
        if self.run:
            self.run.overlay.show_boxes = on
            self.run.overlay.refresh()

    def _marker(self, on):
        self.marker_btn.setText("Marker: on" if on else "Marker: off")
        if self.run:
            self.run.overlay.set_marker((self.form.marker_path or "builtin") if on else None)
            self.run.worker.marker_on = on

    def _notify(self, msg):
        if self.tray:
            self.tray.showMessage("Person moving", msg, QSystemTrayIcon.MessageIcon.Warning, 4000)

    def _show_status(self, r):
        now = time.monotonic()
        if now - self._last_status < 0.5 or not self.run:     # twice a second is plenty
            return
        self._last_status = now
        text = r.hud_text or "Running"
        t = self.run.worker.timing
        detail = ""
        if t:
            detail = (f"\nPer frame: capture {t.get('capture', 0):.0f} ms · tracking {t.get('tracking', 0):.0f} ms · "
                      f"drawing {self.run.overlay.paint_ms:.0f} ms   |   detector {t.get('detector', 0):.0f} ms per check")
        if self.args.collect:
            detail += f"\nTraining frames saved this run: {self.run.worker.collected}"
        self.status.setText(("Paused - " if self.run.worker.paused else "Running - ") + text + detail)

    def closeEvent(self, e):
        self.stop()
        if self.tray:
            self.tray.hide()
        e.accept()
        self.app.quit()


INSTANCE_KEY = "MotionOverlay-" + (os.environ.get("USERNAME") or os.environ.get("USER") or "me")


def already_running():
    """If the app is already open, ask it to come to the front and return True."""
    sock = QLocalSocket()
    sock.connectToServer(INSTANCE_KEY)
    if sock.waitForConnected(300):
        sock.write(b"show")
        sock.waitForBytesWritten(300)
        sock.disconnectFromServer()
        return True
    return False


def listen_for_second_launch(window):
    QLocalServer.removeServer(INSTANCE_KEY)          # clean up after a crash
    server = QLocalServer(window)
    server.newConnection.connect(lambda: (server.nextPendingConnection(), window.bring_to_front()))
    server.listen(INSTANCE_KEY)
    return server


def snapshot_dir():
    return Path.home() / "Pictures" / "MotionOverlay"


def training_dir():
    return Path.home() / "Documents" / "MotionOverlay training"


REPO_URL = "https://github.com/zwei9497-ops/Motion-Detection-PC"
TRAINING_HELP_URL = REPO_URL + "#train-it-on-your-game"
COLAB_URL = ("https://colab.research.google.com/github/zwei9497-ops/Motion-Detection-PC/"
             "blob/main/training/train_in_colab.ipynb")


def app_dir():
    """Where the packaged app keeps its log."""
    d = Path(os.environ.get("LOCALAPPDATA") or Path.home() / ".local" / "share") / "MotionOverlay"
    d.mkdir(parents=True, exist_ok=True)
    return d


def self_test():
    """Used by the build: check that capture, the overlay window and the detector all work."""
    app = QApplication(sys.argv[:1])
    with open_screen() as sct:
        mon = sct.monitors[1]
        frame = grab(sct, mon)
    overlay = Overlay(match_screen(mon))
    overlay.show()
    window = ControlWindow(app, parse_args([]), [mon, mon])
    window.show()
    app.processEvents()
    window.stop()
    if window.tray:
        window.tray.hide()
    window.hide()
    overlay.close()
    det = build_detector(parse_args([]))
    test = np.full((720, 1280, 3), 90, np.uint8)
    det.detect(test)
    assert load_marker("builtin") is not None
    print(f"SELF-TEST OK: {det.name}, screen {frame.shape[1]}x{frame.shape[0]}", flush=True)
    return 0


# --------------------------------------------------------------------------
# Wiring
# --------------------------------------------------------------------------
def match_screen(mon):
    """Find the Qt screen that is the same monitor mss is capturing."""
    best, best_score = QGuiApplication.primaryScreen(), float("inf")
    for s in QGuiApplication.screens():
        g, dpr = s.geometry(), s.devicePixelRatio()
        size_off = abs(g.width() * dpr - mon["width"]) + abs(g.height() * dpr - mon["height"])
        size_off = min(size_off, abs(g.width() - mon["width"]) + abs(g.height() - mon["height"]))
        pos_off = min(abs(g.x() - mon["left"]) + abs(g.y() - mon["top"]),
                      abs(g.x() * dpr - mon["left"]) + abs(g.y() * dpr - mon["top"]))
        score = (0 if size_off <= 4 else 1e6) + pos_off
        if score < best_score:
            best, best_score = s, score
    return best


def tray_icon():
    pm = QPixmap(64, 64)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(QPen(QColor(255, 255, 255), 6))
    p.setBrush(rgba(STYLE["moving"]["rgba"]))
    p.drawEllipse(6, 6, 52, 52)
    p.end()
    return QIcon(pm)


def make_tray(app, worker, overlay, args):
    if not QSystemTrayIcon.isSystemTrayAvailable():
        print("(No system tray here - press Ctrl+C in this terminal to quit.)", flush=True)
        return None
    tray = QSystemTrayIcon(tray_icon())
    tray.setToolTip("Motion + person overlay")
    menu = QMenu()

    def toggle(text, checked, fn):
        act = QAction(text, menu)
        act.setCheckable(True)
        act.setChecked(checked)
        act.toggled.connect(fn)
        menu.addAction(act)
        return act

    toggle("Pause", False, lambda v: setattr(worker, "paused", v))
    toggle("Hide overlay", False, lambda v: overlay.setVisible(not v))

    def set_boxes(v):
        overlay.show_boxes = v
        overlay.refresh()
    toggle("Show boxes", not args.no_boxes, set_boxes)
    menu.addSeparator()
    toggle("Show motion boxes", worker.show_motion, lambda v: setattr(worker, "show_motion", v))
    toggle("Show people standing still", worker.show_still, lambda v: setattr(worker, "show_still", v))
    menu.addSeparator()
    quit_act = QAction("Quit", menu)
    quit_act.triggered.connect(app.quit)
    menu.addAction(quit_act)
    tray.setContextMenu(menu)
    tray._menu = menu          # keep a reference
    tray.show()
    return tray


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="Overlay your monitor with live motion + person detection.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    g = ap.add_argument_group("what to watch")
    g.add_argument("--monitor", type=int, default=1, help="monitor number (see --list-monitors); 1 = primary")
    g.add_argument("--list-monitors", action="store_true", help="print the monitors and exit")
    g.add_argument("--region", help="only watch x,y,width,height (monitor pixels; --select-region prints it)")
    g.add_argument("--select-region", action="store_true", help="drag a box on screen to pick the area to watch")
    g.add_argument("--game", action="store_true",
                   help="game mode: cancel out camera turning, ignore the HUD and your own character, "
                        "and only flag people moving through the game world")

    g = ap.add_argument_group("person detector")
    g.add_argument("--detector", default="auto",
                   help="'auto' (YOLO through PyTorch if installed, else ONNX Runtime on the graphics card or CPU), "
                        "'yolo', 'onnx' (ONNX Runtime, no PyTorch), 'opencv' (OpenCV's DNN), 'hog', "
                        "or path to your own .py")
    g.add_argument("--model", default="yolo11n.pt", help="YOLO weights (downloaded on first run)")
    g.add_argument("--person-class", type=int, default=0, help="class id of 'person' in the YOLO model")
    g.add_argument("--conf", type=float, default=0.40, help="minimum person confidence, 0-1")
    g.add_argument("--imgsz", type=int, default=640, help="YOLO input size; larger finds smaller people, slower")
    g.add_argument("--device", default=None, help="YOLO device: cpu, 0 (first NVIDIA GPU), mps (Apple)")
    g.add_argument("--no-crops", dest="crops", action="store_false",
                   help="don't re-check close-ups around motion (faster, misses small people)")

    g = ap.add_argument_group("motion")
    g.add_argument("--sensitivity", type=int, default=25, help="pixel change needed, 0-255; lower = more sensitive")
    g.add_argument("--min-area", type=float, default=0.0005, help="smallest motion, as a share of the watched area")
    g.add_argument("--fps", type=float, default=30, help="most frames per second to check")
    g.add_argument("--detect-every", type=float, default=0.2,
                   help="seconds between person checks (normal mode: only while there's motion)")
    g.add_argument("--hold", type=float, default=0.6, help="seconds to keep a box the follower has lost")
    g.add_argument("--keep", type=float, default=2.0,
                   help="seconds a box keeps following someone after the detector last saw them")
    g.add_argument("--small-people", action="store_true",
                   help="also check the picture in zoomed-in tiles (finds small people, slower)")
    g.add_argument("--move-speed", type=float, default=0.4,
                   help="game mode: how fast someone must move to count, in body heights per second")

    g = ap.add_argument_group("display and alerts")
    g.add_argument("--no-boxes", action="store_true", help="don't draw boxes around people (use with --marker)")
    g.add_argument("--marker", nargs="?", const="builtin", metavar="IMAGE",
                   help="draw a marker above each person's head: a picture file, or nothing for the built-in arrow")
    g.add_argument("--hide-motion", action="store_true", help="don't draw plain motion boxes")
    g.add_argument("--show-motion", action="store_true", help="draw plain motion boxes in game mode too")
    g.add_argument("--show-still", action="store_true", help="also box people who aren't moving")
    g.add_argument("--no-hud", action="store_true", help="hide the status bar")
    g.add_argument("--beep", action="store_true", help="beep when a moving person appears")
    g.add_argument("--notify", action="store_true", help="desktop notification when a moving person appears")
    g.add_argument("--save-dir", help="save a snapshot to this folder when a moving person appears")
    g.add_argument("--cooldown", type=float, default=10, help="seconds between alerts")

    g = ap.add_argument_group("training data for a game-specific model (see README)")
    g.add_argument("--collect", metavar="DIR", help="save frames + pre-filled person labels here")
    g.add_argument("--collect-every", type=float, default=2.0, help="seconds between saved frames")
    g.add_argument("--stop-after", type=float, help=argparse.SUPPRESS)   # for testing
    g.add_argument("--self-test", action="store_true", help=argparse.SUPPRESS)
    g.add_argument("--sync-detect", action="store_true", help=argparse.SUPPRESS)   # tests: detector inline
    g.add_argument("--settings", action="store_true", help="open the settings window first")
    return ap.parse_args(argv)


def main(argv=None):
    raw = sys.argv[1:] if argv is None else list(argv)
    args = parse_args(raw)
    if args.self_test:
        return self_test()
    use_launcher = not raw or args.settings      # double-clicked, or asked for it

    if args.list_monitors:
        with open_screen() as sct:
            for i, m in enumerate(sct.monitors[1:], start=1):
                note = "  (primary)" if i == 1 else ""
                print(f"{i}: {m['width']}x{m['height']} at ({m['left']}, {m['top']}){note}")
        return 0

    det = args.detector.lower()
    if det not in ("auto", "yolo", "onnx", "opencv", "hog") and not det.endswith(".py"):
        print("--detector should be auto, yolo, onnx, opencv, hog, or the path to your own .py file")
        return 2

    if args.region:
        try:
            x, y, w, h = (int(float(v)) for v in args.region.replace(" ", "").split(","))
        except ValueError:
            print("--region should look like 100,200,800,600 (x,y,width,height)")
            return 2

    # Linux on Wayland: draw through XWayland so the overlay can stay on top
    # (screen capture needs an X11 session anyway - see README).
    if sys.platform.startswith("linux") and os.environ.get("WAYLAND_DISPLAY") and os.environ.get("DISPLAY"):
        os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

    # Qt first, so it sets up high-DPI handling before the screen grabber does.
    app = QApplication(sys.argv[:1])
    app.setQuitOnLastWindowClosed(False)
    app.setWindowIcon(QIcon(str(resource("icon.png"))) if resource("icon.png").exists() else QIcon())

    signal.signal(signal.SIGINT, lambda *_: app.quit())
    ticker = QTimer()                       # lets Python notice Ctrl+C while Qt runs
    ticker.timeout.connect(lambda: None)
    ticker.start(250)
    if args.stop_after:
        QTimer.singleShot(int(args.stop_after * 1000), app.quit)

    if use_launcher:
        # Double-clicked: one window that stays open to start, stop and pause.
        if already_running():
            return 0
        with open_screen() as sct:
            window = ControlWindow(app, args, sct.monitors)
        window.show()
        exclude_from_capture(window)      # its changing text shouldn't count as motion
        server = listen_for_second_launch(window)
        app.aboutToQuit.connect(window.stop)
        if args.stop_after:               # for testing: start right away
            QTimer.singleShot(500, window.begin)
        code = app.exec()
        server.close()
        return code

    try:
        run = Running(app, args)
    except ValueError as e:
        print(f"{e} Run with --list-monitors to see them.")
        return 2
    tray = make_tray(app, run.worker, run.overlay, args)
    if tray and args.notify:
        run.worker.alert.connect(lambda msg: tray.showMessage("Person moving", msg,
                                                              QSystemTrayIcon.MessageIcon.Warning, 4000))
    app.aboutToQuit.connect(run.stop)
    print("Overlay running. Quit from the tray icon or press Ctrl+C here.", flush=True)
    return app.exec()


def run():
    frozen = getattr(sys, "frozen", False)
    if frozen and (sys.stdout is None or sys.stderr is None):
        # Packaged without a console: keep a log instead.
        log = open(app_dir() / "log.txt", "a", buffering=1, encoding="utf-8")
        sys.stdout = sys.stderr = log
        print(f"\n--- {datetime.now():%Y-%m-%d %H:%M:%S} ---")
    try:
        return main()
    except Exception as e:
        traceback.print_exc()
        if frozen:
            QApplication.instance() or QApplication(sys.argv[:1])
            QMessageBox.critical(None, "Motion Overlay", f"Something went wrong:\n\n{e}\n\n"
                                 f"Details are in {app_dir() / 'log.txt'}")
            return 1
        raise


if __name__ == "__main__":
    sys.exit(run())
