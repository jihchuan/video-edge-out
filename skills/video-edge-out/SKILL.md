---
name: video-edge-out
license: MIT
description: Cut people out of local videos for background replacement, optionally keep a supporting chair or sofa, export transparent ProRes 4444, or check and reduce edge flicker in existing video cutouts. Use for human video matting on Mac or Windows, not still images or object removal.
---

# Video Edge Out

Keep video processing on the local computer. Keep media, intermediate files and reports out of Git. Get explicit permission before exposing frames, crops or audio to a remote model, including through an agent's image viewer. Without that permission, use local numerical checks and tell the user which visual checks remain. A transparent movie can retain the room in hidden colour channels and carry the original sound.

## Locate the engine

Resolve this skill directory's real path through any link or junction. In the full download, its grandparent is the tool folder containing `edgeout/cli.py` and `launch.py`. Resolve media paths relative to the user's original working directory **before** changing folders.

- From that tool folder, substitute `.edgeout-env/bin/python -B -m edgeout` on Mac or `.edgeout-env\Scripts\python.exe -B -m edgeout` on Windows for `edgeout` below. The double-click setup installs dependencies without adding a global command.
- If there is no launcher environment, use an installed `edgeout` CLI or a compatible Python 3.11+ with NumPy and OpenCV contrib from the tool folder. Verify with `edgeout --help`. Check for `ffmpeg` and `ffprobe` on PATH.
- If setup is missing, follow the [installation guide](https://github.com/jihchuan/video-edge-out#first-run). Ask before installing software or downloading weights. Use only the verified RF-DETR Seg Nano file from the guide for `MODEL`, usually `models/seat.onnx` in the tool folder. Never silently drop requested seating or substitute a cloud service.

## Choose the operation

Use local files, quoted absolute paths and a fresh output name ending in `.mov`. Check duration, size, rotation, frame rate, colour and audio with `ffprobe -v error -show_streams -of json "INPUT"`. Use square-pixel, constant-rate SDR Rec. 709. Flag HDR or incompatible timing before rendering. Allow several GB per minute plus temporary storage.

| Request | Command |
| --- | --- |
| People on Apple Silicon Mac | `edgeout cut "INPUT" -o "OUTPUT.mov"` |
| People and supporting seat on Mac | `edgeout cut "INPUT" --seat-model "MODEL" -o "OUTPUT.mov"` |
| People on Windows x64 | `edgeout cut "INPUT" --portable-model "MODEL" -o "OUTPUT.mov"` |
| People and supporting seat on Windows | `edgeout cut "INPUT" --portable-model "MODEL" --keep-seat -o "OUTPUT.mov"` |
| Reduce flicker in an existing straight-alpha movie | `edgeout refine "INPUT.mov" -o "OUTPUT.mov"` |
| Inspect a YUVA cutout without rendering | `edgeout review "INPUT.mov"` |

Use the seat option for a seated interview when the furniture belongs with the person. Respect people-only requests. Detection can include multiple people and cannot isolate a named speaker. A flattened video needs a new cut. `cut` already includes stabilization, so avoid repeated refinement. For batches, keep separate outputs and report failures per file.

## Verify the result

1. Check exit status before reading JSON. For a render, use the returned `output` path. Compare the saved file with the input using ffprobe. Check displayed dimensions, rate, frame count, duration, ProRes 4444, alpha and the first audio stream if present.
2. Run `edgeout review "OUTPUT.mov"` after a render. Report `flagged_frames` and the most significant `peaks` by pixel count. Each peak gives a zero-based frame, seconds and fractional x/y from the top left. Real motion can trigger flags. A clean report can miss persistent holes or missing furniture.
3. When visual inspection is authorized, compare adjacent frames at peaks, a fast gesture and an unflagged moment over dark and pale backgrounds. Check hair, fingers, gaps and the seat. If the seat choice was wrong, try the other mode from the original in a new file when consistent with the request. Compare the same moments before selecting a result. Keep earlier renders.
4. Return the local path, checks performed, timecodes worth watching and any limitations. Use straight alpha when placing the MOV above a replacement background.
