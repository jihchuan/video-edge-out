# Video Edge Out

Cut people out of SDR videos on Mac or Windows and replace the background in your editor. Video Edge Out reduces edge flicker and can keep a chair or sofa supporting the person. It exports a transparent ProRes 4444 movie on your computer.

[Double-click the standalone tool](#start-with-a-double-click) · [Install the Codex or Claude Code skill](#use-with-codex-or-claude-code) · [Use the command line](#install-the-command-line-tool) · [Use Python](#python)

## Start with a double-click

1. [Download the ZIP](https://github.com/jihchuan/video-edge-out/archive/refs/heads/main.zip). Extract the entire folder to a writable location. Keep the launcher and its companion files together.
2. On **Mac**, double-click **Cut Out Person.command**. On **Windows**, double-click **Cut Out Person.cmd**.
3. Follow the first-run prompts below. Choose a short SDR video and leave the window open until it says **Finished**.
4. Find **Your video - Transparent.mov** in **Outputs** inside the extracted folder. Repeat runs add a number. The original stays untouched.

### First run

| Computer | Setup |
| --- | --- |
| Apple Silicon Mac, macOS 15 or later | Accept Apple's Command Line Tools prompt if needed. If Python or FFmpeg is missing, the launcher offers to install it with Homebrew. If you lack Homebrew, use the official [Homebrew .pkg installer](https://docs.brew.sh/Installation), then reopen the launcher. |
| Windows x64, experimental | The launcher offers to install missing Python and FFmpeg through [WinGet](https://learn.microsoft.com/windows/package-manager/winget/). Reopen the launcher after installation. For manual setup use [Python 3.11 or newer](https://www.python.org/downloads/windows/) and a [Windows FFmpeg build](https://ffmpeg.org/download.html). Put `ffmpeg`, `ffprobe` and either `python` or `py` on PATH. |

The launcher creates a private Python environment in `.edgeout-env` and asks before installing NumPy and OpenCV from PyPI. It also offers to download a 123 MB RF-DETR model from Hugging Face. Type **y** and press Enter to accept a download. Windows uses this model for people and seats. On Mac, decline it to cut people without checking for chairs and sofas. After setup, the same folder works offline. The launcher verifies the model before use.

The launcher scripts are unsigned. Your system may ask for permission to open them. Verify the source first. See [Apple's guidance for downloaded software](https://support.apple.com/en-us/102445). You can also use the [command line](#install-the-command-line-tool).

Use constant-frame-rate Rec. 709 video. HDR phone footage needs conversion first. Allow several GB of free space per minute for the output, plus temporary masks. If a video player shows black behind the person, check the MOV over another layer in a video editor. Choose **Straight** for the alpha channel.

**Privacy warning** — Transparent pixels can retain the original room and people in their hidden colour channels. The MOV can also carry the original audio. For a redacted result, flatten the composite over an opaque background and check the sound and picture.

## What it looks like on Mac

| Input | Cutout over navy |
| --- | --- |
| ![Fictional presenter in a yellow shirt in a ceramics studio](docs/presenter.jpg) | ![The same presenter after Edge Out, composited over navy](docs/result.jpg) |

The source is an AI-generated portrait. The right image is an actual output frame from a short clip made from that portrait. This shows edge quality on a still subject. For temporal testing, see [how to check flicker](docs/quality.md).

## How it works

- **Mac** uses Apple Vision's accurate person segmentation and a second foreground mask. With the optional model, the tool checks for a supporting chair or sofa using repeated detections, contact and visible body posture. [Vision selects its compute device](https://developer.apple.com/documentation/vision/vnrequest/setcomputedevice(_:for:)). The tool has no custom Metal kernels.
- **Windows** uses RF-DETR Seg Nano through OpenCV on the CPU. It checks contact with furniture without Apple's pose model. Hair, fingers and partially hidden seats can differ from the Mac result. Start with a short clip.
- **Both** use optical flow, colour comparisons and nearby frames to reduce flicker. FFmpeg writes the movie with the first audio stream when present. No chat model, API key, login or per-video fee is required. Repairing an existing alpha channel needs no AI model.

## Choose an entry point

| I have | Use | Requires |
| --- | --- | --- |
| An ordinary video on Mac | `edgeout cut` | macOS 15+ on Apple Silicon, Apple Command Line Tools, FFmpeg |
| An ordinary video on Windows or a CPU cut on Mac | `edgeout cut --portable-model models/seat.onnx` | RF-DETR Seg Nano, FFmpeg |
| A straight-alpha movie | `edgeout refine` | FFmpeg |
| A finished ProRes cutout to inspect | `edgeout review` | FFmpeg |
| BGR frames and masks from my own model | `edgeout.stabilize` | Python, NumPy, OpenCV contrib |

The three commands print JSON to stdout. The double-click launchers also show setup and progress messages.

## Install the command-line tool

Skip this section if you use the double-click launchers.

### macOS

Tested on Apple Silicon with Python 3.11, OpenCV contrib 5.1 and FFmpeg 9.1. Use a fresh virtual environment. If `xcrun --find swiftc` fails, install Apple's Command Line Tools with `xcode-select --install` first.

```sh
brew install python@3.11 ffmpeg
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install "git+https://github.com/jihchuan/video-edge-out.git"
edgeout --help
```

From an extracted or cloned checkout use `python -m pip install .` instead. Choose a recent FFmpeg build with `ffprobe`, `prores_ks` and `ffv1`.

### Windows

Run these commands in Command Prompt from the extracted folder with Python and FFmpeg installed. The last line uses the [model download](#keep-a-supporting-chair-or-sofa). If you used the launcher with the model, it already exists in `models`.

```bat
py -3 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install .
edgeout cut "speaker.mp4" --portable-model models/seat.onnx --keep-seat -o "speaker-alpha.mov"
```

Omit `--keep-seat` for people only. The portable model also works on Mac. Linux has no desktop launcher and has not been tested.

## Make a cutout

```sh
edgeout cut "speaker.mp4" -o "speaker-alpha.mov"
edgeout review "speaker-alpha.mov"
```

The Mac cut uses Apple Vision. The review runs without a model. Use square pixels and a timeline starting at zero. The tool reads the first video stream and refuses to overwrite an output. It omits subtitles, chapters, additional tracks and most metadata.

### Keep a supporting chair or sofa

The Mac CLI looks for people by default. For seating on Mac or any portable cut, save this specific [RF-DETR Seg Nano ONNX export](https://huggingface.co/PierreMarieCurie/rf-detr-onnx/blob/94f91976449c187be38e649863e3dadecc312437/rf-detr-seg-nano.onnx) as `models/seat.onnx`. The tool verifies the exact file before loading it. On Mac you can do this in Terminal.

```sh
mkdir -p models
curl -fL "https://huggingface.co/PierreMarieCurie/rf-detr-onnx/resolve/94f91976449c187be38e649863e3dadecc312437/rf-detr-seg-nano.onnx" -o models/seat.onnx
edgeout cut "interview.mp4" --seat-model models/seat.onnx -o "interview-alpha.mov"
```

Seating detection can miss cropped furniture or include a nearby chair. It does not select an individual speaker or promise to retain a desk. See [model details and limitations](docs/quality.md).

### Clean up an existing cutout

```sh
edgeout refine "from-editor.mov" -o "clean.mov"
edgeout review "clean.mov"
```

Use a straight-alpha movie, ideally ProRes 4444 with original colours behind its alpha. The two commands use the colour data to tell motion from a possible mask error. A flattened MP4 has no alpha to repair. The final filter already runs inside `cut`, so one pass normally suffices.

## Python

```python
from edgeout import cutout, cutout_portable, refine_movie, review

# Apple Vision on Mac
result = cutout("speaker.mp4", "speaker-alpha.mov")
print(review(result)["peaks"])

# Alternatively, on Windows or Mac
result = cutout_portable("speaker.mp4", "cpu-alpha.mov", "models/seat.onnx", keep_seat=True)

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

The [Video Edge Out skill](skills/video-edge-out/SKILL.md) teaches either agent to run the local tool, check the saved movie and flag possible flicker. The standalone launchers work independently. You can install the skill for one agent or both.

### Install once

1. [Download the ZIP](https://github.com/jihchuan/video-edge-out/archive/refs/heads/main.zip), extract it to a permanent folder and [run the launcher](#start-with-a-double-click) on a short clip to complete setup. Skip this step if you already have the current folder and a working engine.
2. Open the extracted folder in your agent and paste the install request below, or run the commands for your agent in a terminal **in the folder containing this README**. Both methods link to the same tool. Keep this folder in place.
3. Start a new local session in your video project. Type `$video-edge-out` in Codex or `/video-edge-out` in Claude Code. If it doesn't appear, restart the app and check that the link opens a folder containing `SKILL.md`.

**Install through chat**

```text
Install the Video Edge Out skill from this folder for the agent I'm using. Follow the README for my operating system. Preserve any existing installation. Check that the skill resolves to this folder and that the local engine, ffmpeg and ffprobe work. Ask before downloading anything. Do not open any videos.
```

**Mac · Terminal · Codex**

```sh
mkdir -p "$HOME/.agents/skills"
ln -s "$PWD/skills/video-edge-out" "$HOME/.agents/skills/"
```

**Mac · Terminal · Claude Code**

```sh
mkdir -p "$HOME/.claude/skills"
ln -s "$PWD/skills/video-edge-out" "$HOME/.claude/skills/"
```

**Windows · Command Prompt (cmd.exe) · Codex**

```bat
if not exist "%USERPROFILE%\.agents\skills" mkdir "%USERPROFILE%\.agents\skills"
mklink /J "%USERPROFILE%\.agents\skills\video-edge-out" "%CD%\skills\video-edge-out"
```

**Windows · Command Prompt (cmd.exe) · Claude Code**

```bat
if not exist "%USERPROFILE%\.claude\skills" mkdir "%USERPROFILE%\.claude\skills"
mklink /J "%USERPROFILE%\.claude\skills\video-edge-out" "%CD%\skills\video-edge-out"
```

These commands use the default personal skill folders for [Codex](https://developers.openai.com/codex/skills/) and [Claude Code](https://code.claude.com/docs/en/skills). If an entry already exists, check where it points before changing it. Updating the tool in place updates the linked skill. To uninstall, remove only the link or junction you created.

### Try it in a local chat

Replace the example filenames with your own. Use absolute paths for files outside the current project.

**Codex**

```text
$video-edge-out Cut the speaker out of "Interview 01.mp4". Keep the chair if they are sitting on it. Save a transparent MOV and report possible flicker with timestamps.
```

**Claude Code**

```text
/video-edge-out Cut the people out of "Studio.mp4" without furniture. Check the transparent MOV and confirm the audio is present.
```

For a review without another render, ask either agent to “Check my transparent ProRes 4444 movie for edge flicker and list the timestamps. Leave the file unchanged.”

**Privacy and quality.** The engine runs locally. Your agent may send prompts, file paths and command output to its provider. The skill asks for permission before sharing frames or audio for visual review. Use the standalone tool for fully offline work after setup. The skill uses the same cutout models. [Flicker scores](docs/quality.md) help locate problems and can miss persistent errors.

## License

Video Edge Out, including its launchers, Python library, Codex and Claude Code skill, and documentation, is available under the [MIT License](LICENSE). You can use, modify and redistribute it, including in commercial projects. Include the copyright and permission notices in all copies or substantial portions of the software.

Third-party software and [model weights](docs/quality.md) have their own terms. Check those terms before bundling them with your project.
