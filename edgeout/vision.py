"""Run Apple's local Vision models and write a lossless stabilized mask."""

from fractions import Fraction
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from .process import FF, FFV1, polish


def _check_requirements():
    if sys.platform != "darwin" or int(platform.mac_ver()[0].partition(".")[0] or "0") < 14:
        raise RuntimeError("Apple Vision segmentation requires macOS 14 or newer.")
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        raise RuntimeError("Install FFmpeg and make sure ffmpeg and ffprobe are on PATH.")
    if shutil.which("xcrun") is None:
        raise RuntimeError("Install Apple's Command Line Tools with xcode-select --install.")


def _compile(name: str, temp: Path) -> Path:
    source = Path(__file__).with_name(f"{name}.swift")
    binary = temp / name
    try:
        result = subprocess.run(
            ["xcrun", "swiftc", "-O", source, "-o", binary],
            capture_output=True, text=True,
        )
    except OSError as error:
        raise RuntimeError(
            "Swift is unavailable. Install Apple's Command Line Tools with xcode-select --install."
        ) from error
    if result.returncode:
        detail = result.stderr.strip() or "swiftc returned an error."
        raise RuntimeError(
            f"Could not build the {name} helper. Check the selected Apple developer tools "
            f"with xcode-select -p. Swift compiler output:\n{detail}"
        )
    return binary


def _frame_count(path: Path) -> int:
    command = [
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
        "-show_streams", "-of", "json", path,
    ]
    try:
        metadata = json.loads(subprocess.check_output(command))
        return int(metadata["streams"][0]["nb_read_packets"])
    except (subprocess.CalledProcessError, ValueError, TypeError, KeyError, IndexError) as error:
        raise RuntimeError(f"Could not count the mask frames in {path.name}.") from error


def _make_mask(src, engine, w, h, rate, dst, *, instances=False):
    decode = [
        *FF, "-i", src, "-map", "0:v:0", "-vf", f"fps={rate}", "-fps_mode", "passthrough",
        "-pix_fmt", "bgra", "-f", "rawvideo", "-",
    ]
    predict = [engine, str(w), str(h)]
    if instances:
        predict.append("--objects")
        mask_input = ["-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{w}x{h}", "-framerate", rate, "-i", "-"]
    else:
        mask_input = [
            "-f", "image2pipe", "-framerate", rate, "-vcodec", "pgm", "-i", "-",
            "-vf", f"scale={w}:{h}:flags=bilinear:in_range=full:out_range=full,setsar=1",
        ]
    encode = [*FF, "-n", *mask_input, "-pix_fmt", "gray", *FFV1, dst]
    with subprocess.Popen(decode, stdout=subprocess.PIPE) as decoder:
        with subprocess.Popen(predict, stdin=decoder.stdout, stdout=subprocess.PIPE) as vision:
            decoder.stdout.close()
            with subprocess.Popen(encode, stdin=vision.stdout) as encoder:
                vision.stdout.close()
                results = (encoder.wait(), vision.wait(), decoder.wait())
    if any(results):
        kind = "foreground instance" if instances else "person"
        raise RuntimeError(f"Could not generate the Apple Vision {kind} mask. See the process errors above.")


def segment(
    src: Path, temp: Path, w: int, h: int, rate: str, seat_model: Path | None
) -> tuple[Path, int]:
    """Write the stabilized video-only FFV1 mask into the caller's temporary directory."""
    _check_requirements()
    if w < 1 or h < 1 or Fraction(rate) <= 0:
        raise ValueError("Segmentation needs positive video dimensions and frame rate.")
    src = src.resolve(strict=True)
    temp = temp.resolve(strict=True)
    mask = temp / "stabilized.mkv"
    if mask.exists():
        raise FileExistsError(f"Mask destination already exists: {mask}")
    with TemporaryDirectory(prefix="vision-", dir=temp) as directory:
        scratch = Path(directory)
        engine = _compile("People", scratch)
        pose = _compile("SeatPose", scratch) if seat_model is not None else None
        person = scratch / "person.mkv"
        _make_mask(src, engine, w, h, rate, person)
        frames = _frame_count(person)
        if not frames:
            raise RuntimeError("The source did not produce any video frames.")
        objects = scratch / "instances.mkv"
        _make_mask(src, engine, w, h, rate, objects, instances=True)
        if _frame_count(objects) != frames:
            raise RuntimeError("The two Vision masks have different frame counts.")
        result = scratch / mask.name
        polish(src, person, objects, w, h, rate, frames, result, seat_model, pose)
        if _frame_count(result) != frames:
            raise RuntimeError("The saved stabilized mask has a different frame count.")
        result.replace(mask)
    return mask, frames
