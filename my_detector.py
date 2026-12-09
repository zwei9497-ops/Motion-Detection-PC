"""
Template for plugging your own person detector into motion_overlay.py.

    python motion_overlay.py --detector my_detector.py

Replace the body of this class with your detector. Two rules:
  * load your model once, in __init__
  * detect(frame) gets a BGR numpy image (OpenCV's colour order) and returns
    a list of (x1, y1, x2, y2, confidence) boxes in that image's pixels.
    (x1, y1, x2, y2) without a confidence is fine too, and so is a list of
    dicts like {"box": [x1, y1, x2, y2], "conf": 0.9}.

A plain function  def detect(frame): ...  at module level also works.

As written, this file runs a YOLO model through ultralytics - the same as the
built-in default - so you can see the shape of a working plug-in.
"""
from ultralytics import YOLO


class PersonDetector:
    def __init__(self):
        self.model = YOLO("yolo11n.pt")       # or your own weights, e.g. "best.pt"

    def detect(self, frame):
        r = self.model.predict(frame, classes=[0], conf=0.4, verbose=False)[0]
        return [(*box, conf) for box, conf in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())]
