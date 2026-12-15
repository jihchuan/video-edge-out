"""Segment people with the local RF-DETR model on the CPU."""

from fractions import Fraction
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import cv2 as cv
import numpy as np

from .matte import LEVELS
from .process import FF, FFV1, polish, reader
from .seats import instance_matte, load_network, predict_instances


_PERSON = 1
_PERSON_MIN_LOGIT = -0.62  # A class probability of about 0.35.


def _person_matte(bgr, network):
    height, width = bgr.shape[:2]
    # RF-DETR can fade a cropped torso to transparent at the image boundary.
    y, x = round(height * .02), round(width * .02)
    padded = cv.copyMakeBorder(bgr, y, y, x, x, cv.BORDER_REPLICATE)
    scores, masks = predict_instances(padded, network)
    people = (scores[:, _PERSON] >= _PERSON_MIN_LOGIT) & (scores.argmax(axis=1) == _PERSON)
    alpha = np.zeros((height, width), dtype=np.uint8)
    for mask in masks[people]:
        if mask.max() >= 0:
            matte = instance_matte(mask, (width + 2 * x, height + 2 * y))
            np.maximum(alpha, matte[y:y+height, x:x+width], out=alpha)
    return cv.LUT(alpha, LEVELS)


def _make_mask(src, dst, w, h, rate, network):
    cmd = [
        *FF, "-n", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{w}x{h}",
        "-framerate", rate, "-i", "-", *FFV1, dst,
    ]
    count = 0
    try:
        with reader(src, w, h, rate) as frames, subprocess.Popen(cmd, stdin=subprocess.PIPE) as writer:
            for frame in frames:
                writer.stdin.write(_person_matte(frame, network).tobytes())
                count += 1
            writer.stdin.close()
            if writer.wait():
                raise RuntimeError("FFmpeg could not write the RF-DETR person mask.")
    except BrokenPipeError as error:
        raise RuntimeError("FFmpeg could not write the RF-DETR person mask.") from error
    if not count:
        raise RuntimeError("The source did not produce any video frames.")
    return count


def segment(
    src: Path, temp: Path, w: int, h: int, rate: str, model: Path, *, keep_seat: bool = False
) -> tuple[Path, int]:
    """Write the stabilized video-only FFV1 mask. The caller verifies the model."""
    if w < 1 or h < 1 or Fraction(rate) <= 0:
        raise ValueError("Segmentation needs positive video dimensions and frame rate.")
    src = src.resolve(strict=True)
    temp = temp.resolve(strict=True)
    mask = temp / "stabilized.mkv"
    if mask.exists():
        raise FileExistsError(f"Mask destination already exists: {mask}")
    network = load_network(model)
    with TemporaryDirectory(prefix="portable-", dir=temp) as directory:
        scratch = Path(directory)
        person = scratch / "person.mkv"
        frames = _make_mask(src, person, w, h, rate, network)
        result = scratch / mask.name
        polish(src, person, None, w, h, rate, frames, result, seat_network=network if keep_seat else None)
        cmd = [
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
            "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", result,
        ]
        if subprocess.check_output(cmd).strip() != str(frames).encode():
            raise RuntimeError("The saved stabilized mask has a different frame count.")
        result.replace(mask)
    return mask, frames
