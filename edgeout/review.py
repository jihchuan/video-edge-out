"""Locate suspicious one-frame alpha reversals for visual review."""

from collections import deque
from fractions import Fraction
from pathlib import Path
import subprocess as sp

import cv2 as cv
import numpy as np

from .media import _probe


def _planes(movie, width, height):
    graph = (
        "[0:v:0]extractplanes=y+a[y][a];"
        f"[y]scale={width}:{height}:in_range=tv:out_range=full:flags=area,format=gray[l];"
        f"[a]scale={width}:{height}:in_range=full:out_range=full:flags=area,format=gray[m];"
        "[l][m]vstack"
    )
    args = [
        "ffmpeg", "-nostdin", "-v", "error", "-threads", "4", "-i", movie,
        "-filter_complex_threads", "2", "-filter_complex", graph,
        "-fps_mode", "passthrough", "-pix_fmt", "gray", "-f", "rawvideo", "-",
    ]
    size = 2 * width * height
    with sp.Popen(args, stdout=sp.PIPE) as reader:
        try:
            while data := reader.stdout.read(size):
                if len(data) != size:
                    raise RuntimeError("Short read while checking alpha.")
                yield np.frombuffer(data, np.uint8).reshape(2, height, width)
            if reader.wait():
                raise RuntimeError("Could not read the alpha plane.")
        finally:
            reader.stdout.close()


def review(movie) -> dict:
    """Return a JSON-compatible report for a YUVA movie, with zero-based frame numbers."""
    src = _probe(Path(movie).expanduser().resolve(strict=True))
    fmt = sp.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=pix_fmt", "-of", "csv=p=0", src.path,
    ], text=True)
    if not fmt.startswith("yuva"):
        raise ValueError("Review needs YUVA video, such as a ProRes 4444 output.")
    scale = min(1, 480 / max(src.width, src.height))
    w, h = max(1, round(src.width * scale)), max(1, round(src.height * scale))
    rate = float(Fraction(src.rate))
    recent = deque(maxlen=3)
    events = []
    pixels = count = 0
    for count, pair in enumerate(_planes(src.path, w, h), 1):
        recent.append(pair)
        if len(recent) != 3:
            continue
        (x, a), (y, b), (z, c) = recent
        jump = cv.max(cv.subtract(cv.min(a, c), b), cv.subtract(b, cv.max(a, c)))
        steady = cv.max(cv.absdiff(x, y), cv.absdiff(y, z))
        flags = cv.bitwise_and(cv.inRange(steady, 0, 4), cv.inRange(jump, 64, 255))
        n = cv.countNonZero(flags)
        pixels += n
        if n >= max(12, round(.0002 * flags.size)):
            px, py = cv.minMaxLoc(cv.boxFilter(flags, cv.CV_32F, (14, 14)))[3]
            events.append((n, count - 2, px / w, py / h))
    if not count or src.count not in (None, count):
        raise RuntimeError("Frame count mismatch during review.")
    selected = []
    for n, frame, x, y in sorted(events, reverse=True):
        if all(abs(event["frame"] - frame) > rate * .45 for event in selected):
            selected.append(dict(frame=frame, seconds=round(frame / rate, 4),
                                 x=round(x, 4), y=round(y, 4), pixels=n))
            if len(selected) >= 10:
                break
    return dict(frames=count, fps=src.rate, analysis_size=[w, h], spikes=pixels,
                flagged_frames=len(events), peaks=sorted(selected, key=lambda event: event["frame"]))
