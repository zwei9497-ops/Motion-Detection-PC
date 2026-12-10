# Motion + Person Overlay (PC)

Watches your monitor (or part of it), detects motion, checks the moving areas for people, and draws boxes on a transparent layer over everything. Clicks pass straight through the layer to whatever is underneath.

| On screen | Meaning |
|---|---|
| **Red box** + red flash around the edge | A person who is moving (this is the alert) |
| Yellow box | Something moved, no person found |
| Cyan dashed box | A person standing still (only with `--show-still`) |
| Pill in the top-left | Status: motion or quiet, people count, speed, detector |

Good for keeping an eye on a security-camera grid, a video call, or any video playing on screen. For games, where the camera itself moves, use **game mode** (`--game`, below).

## Easiest: the Windows app

Download **MotionOverlay.exe** from the repository's Releases page (the newest "Motion Overlay for Windows" build) and double-click it. Nothing else to install.

- It opens a window where you pick the monitor, normal or game mode, an area, beeps and snapshots, then press **Start**. It remembers your choices.
- The window stays open while the overlay runs. Use **Stop**, **Pause** or **Hide boxes** there, and close the window to quit. Opening the app again brings this window back instead of starting a second copy.
- **Find small people** zooms in on parts of the screen in turn, so it finds people who are small on screen. Expect it to run slower.
- **Look:** turn the boxes off or on, and show a marker above each person's head. The marker is the built-in arrow or any picture you choose; a solid background like a JPG's is made see-through. It stays a fixed size, at full strength for people moving and faded for people standing still. While it runs, the **Boxes** and **Marker** buttons switch them on and off.
- The person detector runs on your graphics card when it can (any DirectX 12 card: NVIDIA, AMD or Intel), otherwise on the CPU. The status line says which. It runs alongside the drawing, so boxes keep moving smoothly between checks.
- Under **Options**, *Up to … frames per second* sets how many frames a second it checks (12, 20, 30 or 60; 30 by default). Higher is smoother but uses more CPU. While it runs, the window shows how many milliseconds each frame takes to capture, track and draw, and how long each detector check takes.
- The first launch takes a few seconds while it unpacks itself.
- Windows may say "Windows protected your PC", because the app isn't signed by a known publisher. Click **More info → Run anyway**.
- Problems are logged to `%LOCALAPPDATA%\MotionOverlay\log.txt`.

For the command-line options below, use the Python version.

## Python version

Python 3.9 or newer.

```
pip install -r requirements.txt
```

Run `python motion_overlay.py` with no options to get the settings window, or use the options below. With `ultralytics` installed it uses PyTorch (and can use your GPU, and downloads its model on first run); without it, it uses the bundled OpenCV model.

## Run

```
python motion_overlay.py                    # settings window, then Start
python motion_overlay.py --monitor 1        # skip the window: whole primary monitor
python motion_overlay.py --select-region    # drag a box around what to watch
python motion_overlay.py --show-still --beep --save-dir snapshots
```

**To stop:** right-click the red tray icon and choose **Quit**, or press Ctrl+C in the terminal. The tray menu also has **Pause**, **Hide overlay**, and switches for motion boxes and still people.

`--select-region` prints a `--region x,y,w,h` value so you can reuse the same area next time without dragging.

## Game mode

```
python motion_overlay.py --game
```

In normal mode, turning the camera in a game counts as motion everywhere, and NPCs' idle animations (breathing, shifting weight) count too, so almost everyone gets flagged. Game mode changes how "moving" is decided:

- **Camera turning is cancelled out.** Each frame is lined up with the last one before comparing, so turning, flicking or zooming doesn't count as motion.
- **Movement means moving through the world.** Each person is tracked, and they're only flagged when they travel at least `--move-speed` body heights per second (default 0.4) for two checks in a row. Fidgeting in place doesn't count.
- **Strafing is handled at the feet.** A standing NPC moves exactly with the ground under them, even when nearby things slide past faster than the background. So each person is compared with the ground around their feet.
- **The HUD is learned and ignored.** After a few seconds of moving the camera, parts of the screen that never move with the world (health bar, minimap, often your weapon) are masked out.
- **Your own character is ignored.** In third person, anything that stays stuck to the screen while the world moves is treated as you and not boxed.
- **Plain motion boxes are off.** Turn them on with `--show-motion` or from the tray menu.

**Before you start:**
- Set the game to **borderless windowed** (sometimes called "windowed fullscreen"). In exclusive fullscreen, Windows usually gives screen capture a black image and the overlay can't draw on top.
- Use it in **single-player** games. In online multiplayer, an overlay that highlights players counts as a cheat under most games' rules, and anti-cheat can flag screen-capture overlays.

**What still trips it up:**
- Walking right past a nearby NPC can occasionally flag them.
- Partly hidden NPCs can do the same, now and then.
- If a flick is too fast to follow, tracking restarts, and for about half a second nobody is flagged.
- Someone you're following with the camera isn't flagged while you follow them, because they move with your view.
- If NPCs are flagged while barely moving, raise `--move-speed` to 0.6. If walkers are missed, lower it to 0.3.

## Train it on your game

The built-in AI (YOLO) learned from real photos. It works on realistic games but can miss stylized characters, or box statues and posters. Training it on screenshots from your game is the biggest accuracy gain.

1. **Collect frames while you play:**
   ```
   python motion_overlay.py --game --collect mygame
   ```
   This saves a frame every 2 seconds (`--collect-every`) to `mygame/images`, with the AI's boxes as starting labels in `mygame/labels` (YOLO format), plus a `mygame/data.yaml`. Play for 10–20 minutes in varied places. On Windows the overlay isn't in the saved frames. On Mac or Linux, hide it from the tray menu while collecting.
2. **Fix the labels.** Open the folder in a labelling tool that reads YOLO format, such as CVAT or Label Studio. Fix wrong boxes, add missed characters, and delete boxes on things that aren't people. A few hundred checked frames is a good start.
3. **Train** (a GPU makes this minutes instead of hours):
   ```
   yolo detect train data=mygame/data.yaml model=yolo11n.pt epochs=50 imgsz=640
   ```
4. **Use your model:**
   ```
   python motion_overlay.py --game --model runs/detect/train/weights/best.pt
   ```

`data.yaml` uses the same images for training and checking, which is fine for a first model. For a fairer score, move about 1 in 5 images (with their label files) into `images_val` / `labels_val` folders and set `val: images_val`.

## Useful options

| Option | What it does |
|---|---|
| `--game` | Game mode (see above) |
| `--move-speed 0.4` | Game mode: how fast someone must move to count, in body heights per second |
| `--monitor 2` | Watch another monitor (`--list-monitors` shows them) |
| `--region x,y,w,h` | Only watch part of the screen |
| `--select-region` | Pick that part by dragging |
| `--show-still` | Also box people who aren't moving |
| `--hide-motion` / `--show-motion` | Hide or show plain motion boxes |
| `--beep` / `--notify` | Beep, or show a desktop notification, when a moving person appears |
| `--save-dir DIR` | Save a snapshot with boxes drawn each time that happens |
| `--cooldown 10` | Seconds between alerts |
| `--sensitivity 25` | Lower = picks up smaller changes (0–255) |
| `--min-area 0.0005` | Ignore motion smaller than this share of the area |
| `--conf 0.4` | Minimum person confidence |
| `--device 0` | Run YOLO on an NVIDIA GPU (`mps` on Apple Silicon) |
| `--model yolo11s.pt` | A bigger, more accurate (slower) YOLO model |
| `--no-crops` | Faster, but misses people who are small on screen |
| `--marker [IMAGE]` | Draw a marker above each person's head: your picture, or the built-in arrow |
| `--no-boxes` | Don't draw boxes around people (with `--marker`, shows just the markers) |
| `--small-people` | Also check the picture in zoomed-in tiles: finds small people, but slower |
| `--keep 2` | Seconds a box keeps following someone after the detector last saw them |
| `--fps 30` | Most frames per second to check (higher is smoother, uses more CPU) |
| `--detector onnx` | YOLO through ONNX Runtime, on the graphics card if possible (what the Windows app uses) |
| `--detector opencv` | YOLO through OpenCV's DNN module (CPU) |
| `--detector hog` | OpenCV's older built-in detector (less accurate) |
| `--settings` | Open the settings window even when giving other options |
| `--collect DIR` | Save frames and labels for training (see above) |

`python motion_overlay.py --help` lists everything.

## Using your own person detector

```
python motion_overlay.py --detector my_detector.py
```

`my_detector.py` is a working template. Put your model loading in `__init__` and your detection in `detect(frame)`:

- `frame` is a BGR numpy image (OpenCV colour order).
- Return a list of `(x1, y1, x2, y2, confidence)` boxes in that image's pixels.
- `(x1, y1, x2, y2)` without a confidence also works, and so does a list of dicts like `{"box": [...], "conf": 0.9}`.
- A plain module-level `def detect(frame):` works too.

The overlay handles motion, crops, moving vs. still, drawing and alerts around whatever your detector returns.

## How normal mode works

1. Grabs the screen up to 30 times a second (`--fps`) and compares each frame with a running average of recent frames. A big sudden change, like switching windows or scrolling, is treated as a new scene rather than motion.
2. Keeps each box on its person between checks by following the picture inside it from frame to frame (optical flow), for up to `--keep` seconds after the detector last saw them.
3. Runs the person detector only while something is moving, about 5 times a second at most. It checks the whole picture and close-ups around each motion area, so small people in a camera tile are still found.
4. A person box that overlaps motion counts as a moving person and triggers the alert.
5. The overlay's own boxes are masked out of the motion check so they never trigger themselves. On Windows 10 (version 2004 or later) and Windows 11, the overlay is also hidden from screen capture, so it won't appear in your screenshots or recordings either.

## Platform notes

- **Windows:** works as is.
- **macOS:** the first run asks for **Screen Recording** permission for your terminal (System Settings → Privacy & Security). Grant it, then restart the terminal.
- **Linux:** needs an X11 session with a compositor (most desktops have one). On Wayland, screen capture returns black, so log in with "GNOME on Xorg" or similar.

## If something's off

- **Slow, or boxes trail behind people:** use `--device 0` if you have an NVIDIA GPU, watch a smaller `--region`, or add `--no-crops`. The status bar shows frames per second. Game mode works best at 10 or more. If the CPU is busy, a lower `--fps` leaves more for the game.
- **Full-screen games:** set the game's display mode to borderless ("windowed, no border") or windowed. In exclusive full screen, Windows may refuse to share the picture or hand back a black one, and nothing can be drawn over it. If the screen can't be captured for a moment (a game starting, a resolution change, the lock screen), the overlay says so and keeps retrying.
- **Too many yellow boxes** (clocks, blinking cursors, video noise): raise `--sensitivity` to 40 or `--min-area` to 0.002, or use `--hide-motion`.
- **People missed:** lower `--conf` to 0.3, or try `--model yolo11s.pt` or `--imgsz 960`.
- **Boxes in the wrong place with several monitors:** pass `--monitor` explicitly. Mixed display scaling across monitors is the usual cause.

## Credits

Person detection uses [YOLO11n](https://github.com/ultralytics/ultralytics) by Ultralytics (AGPL-3.0), run through OpenCV. The Android version lives in its own repository.
