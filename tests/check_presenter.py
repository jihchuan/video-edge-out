"""Check the 12-frame generated presenter clip used by the Windows workflow."""

import json
import subprocess
import sys

import numpy as np


def audio(path):
    return subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", path, "-map", "0:a:0", "-c:a", "copy",
        "-f", "hash", "-",
    ])


def check(source, output):
    probe = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_streams", "-of", "json", output,
    ])
    stream = json.loads(probe)["streams"][0]
    assert stream["codec_name"] == "prores" and stream["profile"] == "4444", stream
    assert stream["pix_fmt"].startswith("yuva") and stream["avg_frame_rate"] == "24/1", stream
    assert (stream["width"], stream["height"]) == (576, 384), stream
    assert audio(source) == audio(output), "Audio stream changed"
    plane = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", output, "-vf", "alphaextract,scale=in_range=full:out_range=full",
        "-pix_fmt", "gray", "-f", "rawvideo", "-",
    ])
    alpha = np.frombuffer(plane, np.uint8).reshape(12, 384, 576)
    assert alpha[:, 60:115, 260:300].mean() > 245, "Face missing"
    assert alpha[:, -1, 200:340].mean() > 240, "Shirt cut off at the bottom"
    assert alpha[:, :, :100].mean() < 3, "Background retained"
    print("12 frames, 24 fps, ProRes 4444. Face, shirt, transparent background and audio passed.")


if __name__ == "__main__":
    check(*sys.argv[1:])
