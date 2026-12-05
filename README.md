# Minecraft Nametag

Uses your webcam to detect you and floats a Minecraft-style nametag above your head, following you as you move.

It uses [MediaPipe](https://ai.google.dev/edge/mediapipe) Pose Landmarker to find your face, OpenCV to show the video, and Pillow to draw the nametag text in a Minecraft font.

## Requirements

- Python 3
- A webcam
- A Minecraft-style `.ttf` font (see below)

Install the libraries:

```
pip install mediapipe opencv-python pillow numpy
```

## Font

The font file is not included in this repo. Download a Minecraft-style font, for example
[Minecraftia on DaFont](https://www.dafont.com/minecraftia.font), and put the `.ttf` file in the same folder as the script.

The script expects the file to be named `Minecraftia-Regular.ttf`. If yours is named differently, change this line near the bottom of the script:

```python
base_tag = draw_nametag("Niam", "Minecraftia-Regular.ttf")
```

## Run

```
python MinecraftUsernameFollower.py
```

- The pose model (`pose_landmarker_full.task`) is downloaded automatically the first time you run it.
- Press `q` in the video window to quit.

## Customize

| What | Where |
| --- | --- |
| Username on the tag | The first argument of `draw_nametag("Niam", ...)` |
| Tag size relative to your head | The `1.5` in `new_w = ... int(width_of_box * 1.5)` |
| Largest the tag can get (pixels) | `max_w = 400` |
| Background opacity | The `0.6` and `0.4` in `cv2.addWeighted(...)`; keep them adding up to 1 |
| Tag smoothness | The `0.8` and `0.2` in the smoothing block; raise `0.8` for smoother but laggier |
| Model accuracy vs speed | Swap `full` for `lite` (faster) or `heavy` (more accurate) in the model file name and URL |

## Notes

- The camera is opened with `cv2.CAP_DSHOW`, which is for Windows. On macOS or Linux, use `cv2.VideoCapture(0)` instead.
- If the video lags, try the `lite` model or a smaller camera resolution.
- If the model download fails, download the `.task` file manually from the
  [MediaPipe Pose Landmarker docs](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker?tab=Python)
  and place it next to the script.

## Credits

- [MediaPipe](https://ai.google.dev/edge/mediapipe) by Google
- Minecraftia font by Andrew Tyler
- Minecraft is a trademark of Mojang. This project is not affiliated with or endorsed by Mojang or Microsoft.
