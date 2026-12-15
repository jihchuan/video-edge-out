# Video Edge Out

Cut a presenter out of a video on a Mac, or clean up the flicker in an existing alpha channel. The command-line tool writes a straight-alpha ProRes 4444 movie. The Python library also works directly on frames from your own segmentation model.

| Input | Cutout over navy |
| --- | --- |
| ![Fictional presenter in a yellow shirt in a ceramics studio](docs/presenter.jpg) | ![The same presenter after Edge Out, composited over navy](docs/result.jpg) |

The source is an AI-generated portrait. The right image is an actual output frame from a short clip made from that portrait. This shows edge quality on a still subject. For temporal testing, see [how to check flicker](docs/quality.md).

## Choose an entry point

| I have | Use | Requires |
| --- | --- | --- |
| An ordinary video | `edgeout cut` | macOS 15+ on Apple Silicon, Apple Command Line Tools, FFmpeg |
| A straight-alpha movie | `edgeout refine` | FFmpeg |
| A finished ProRes cutout to inspect | `edgeout review` | FFmpeg |
| BGR frames and masks from my own model | `edgeout.stabilize` | Python, NumPy, OpenCV contrib |

The three commands print JSON to stdout. Video processing runs locally. The optional chair model is a separate download. No account, API key, or model service is required.

**Privacy warning** — A transparent movie can still contain the original room and people in its hidden colour channels. It can also carry the original audio. To share a redacted result, composite over an opaque background, flatten to a new video, and check the sound and picture.

## Install on macOS

Tested on Apple Silicon with Python 3.11, OpenCV contrib 5.1 and FFmpeg 9.1. Use a fresh virtual environment. If `xcrun --find swiftc` fails, install Apple's Command Line Tools with `xcode-select --install` first.

```sh
brew install python@3.11 ffmpeg
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install "git+https://github.com/jihchuan/video-edge-out.git"
edgeout --help
```

From a cloned checkout use `python -m pip install .` instead. Choose a recent FFmpeg build with `ffprobe`, `prores_ks` and `ffv1`. The frame filter and existing-alpha commands do not call Apple Vision. Other operating systems have not been tested.

## Make a cutout

```sh
edgeout cut "speaker.mp4" -o "speaker-alpha.mov"
edgeout review "speaker-alpha.mov"
```

Place the MOV above your new background in Final Cut Pro or another editor. Choose **Straight** if the editor asks how to interpret the alpha. The preview in a plain video player may look black behind the subject.

Use SDR Rec. 709 footage with square pixels, a constant frame rate and an ordinary timeline starting at zero. The tool reads the first video stream, copies the first audio stream when present and leaves the source untouched. It refuses to overwrite an output. Subtitles, chapters, additional tracks and most metadata are omitted. Allow several GB per minute for ProRes, plus temporary masks during a cut. Start with a short excerpt.

### Keep a supporting chair or sofa

By default the tool looks for people. For seating, download this specific [RF-DETR Seg Nano ONNX export](https://huggingface.co/PierreMarieCurie/rf-detr-onnx/blob/94f91976449c187be38e649863e3dadecc312437/rf-detr-seg-nano.onnx) once. The tool verifies the exact file before loading it.

```sh
mkdir -p models
curl -fL "https://huggingface.co/PierreMarieCurie/rf-detr-onnx/resolve/94f91976449c187be38e649863e3dadecc312437/rf-detr-seg-nano.onnx" -o models/seat.onnx
edgeout cut "interview.mp4" --seat-model models/seat.onnx -o "interview-alpha.mov"
```

This checks repeated detections, contact with the subject and, when visible, leg posture. It can miss cropped furniture or include a nearby chair. It does not select an individual speaker, keep every prop, or promise to retain a desk. See [model details and limitations](docs/quality.md).

### Clean up an existing cutout

```sh
edgeout refine "from-editor.mov" -o "clean.mov"
edgeout review "clean.mov"
```

Use a straight-alpha movie, ideally ProRes 4444 with original colours behind its alpha. The two commands use the colour data to tell motion from a possible mask error. A flattened MP4 has no alpha to repair. The final filter already runs inside `cut`, so one pass normally suffices.

## Python

```python
from edgeout import cutout, refine_movie, review

result = cutout("speaker.mp4", "speaker-alpha.mov")
print(review(result)["peaks"])

# For an independent cutout from another application
clean = refine_movie("from-editor.mov", "clean.mov")
```

To use the filter without video files or FFmpeg, pass one shot at a time. Each pair must contain an 8-bit BGR frame of shape `(H, W, 3)` and an 8-bit opacity mask of shape `(H, W)`. Zero means transparent. The iterator yields one mask per input in order, with up to two frames of lookahead.

```python
import numpy as np
from edgeout import stabilize

frame = np.full((90, 160, 3), 120, np.uint8)
solid = np.full(frame.shape[:2], 255, np.uint8)
hole = solid.copy()
hole[25:60, 50:80] = 0
masks = [solid, solid, hole, solid, solid]
fixed = list(stabilize((frame, mask) for mask in masks))
assert fixed[2][40, 60] == 255
```

## Use with Codex or Claude Code

In a project with the package installed, paste this request. Replace the two file names as needed.

> Run `edgeout cut "speaker.mp4" -o "speaker-alpha.mov"` locally. Keep all media out of Git. Run `edgeout review` on the output and inspect the top timestamps against dark and pale backgrounds. Check frame count, audio, fingers and hair. Report any remaining issues. Do not upload any footage.

[Agent instructions](AGENTS.md) include the command contract, verification steps and how to run the tests. [Quality notes](docs/quality.md) explain what the scores measure and where the method can fail.

## Use in your project

You may download, install and run Video Edge Out and call it as a dependency in your projects. This permission covers use of the tool. No broader license for redistributing its source has been selected. Third-party software and model weights have their own terms.
