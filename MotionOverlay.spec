# PyInstaller recipe for a single-file app:  pyinstaller MotionOverlay.spec
# Uses YOLO through OpenCV (models/yolo11n.onnx), so PyTorch isn't bundled.
import sys

a = Analysis(
    ["motion_overlay.py"],
    datas=[("models/yolo11n.onnx", "models"), ("icon.png", ".")],
    excludes=["torch", "torchvision", "ultralytics", "tkinter", "matplotlib", "pandas", "scipy",
              "PySide6.QtWebEngineCore", "PySide6.QtQml", "PySide6.QtQuick", "PySide6.Qt3DCore",
              "PySide6.QtMultimedia", "PySide6.QtPdf", "PySide6.QtCharts", "PySide6.QtDataVisualization"],
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="MotionOverlay",
    console=False,
    icon="icon.ico" if sys.platform == "win32" else None,
    upx=False,
)
