"""Video file adapters. The array filter itself has no FFmpeg or Apple dependency."""

from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from functools import partial
import hashlib
import json
from pathlib import Path
import shutil
import subprocess as sp
from tempfile import TemporaryDirectory

import cv2 as cv
import numpy as np

from .refine import stabilize

_MODEL_SHA = "8d4ee9744d56cbdfe0de410bd248bbc95362c8709926c079e4ff44645f78df6e"
_FF = ["ffmpeg", "-nostdin", "-v", "error", "-n", "-threads", "4"]


@dataclass(frozen=True)
class _Video:
    path: Path
    width: int
    height: int
    rate: str
    count: int | None
    alpha: bool
    audio: bool


def _probe(path: Path) -> _Video:
    if not path.is_file():
        raise ValueError(f"Expected a local file at {path}")
    if not all(shutil.which(name) for name in ("ffmpeg", "ffprobe")):
        raise RuntimeError("Put ffmpeg and ffprobe on PATH first.")
    data = sp.check_output(["ffprobe", "-v", "error", "-show_streams", "-of", "json", path])
    tracks = json.loads(data).get("streams", [])
    stream = next((s for s in tracks if s["codec_type"] == "video"), None)
    if not stream or stream.get("disposition", {}).get("attached_pic"):
        raise ValueError("The first video stream must contain playable video.")
    w, h = stream["width"], stream["height"]
    for side in stream.get("side_data_list", []):
        angle = float(side.get("rotation", 0))
        if angle % 90:
            raise ValueError("Normalize arbitrary rotation before processing.")
        if angle % 180:
            w, h = h, w
    if stream.get("sample_aspect_ratio", "1:1") not in ("1:1", "N/A", "0:1"):
        raise ValueError("Convert anamorphic video to square pixels first.")
    if (stream.get("color_transfer") in ("smpte2084", "arib-std-b67")
            or stream.get("color_primaries") == "bt2020"):
        raise ValueError("Convert HDR or wide gamut footage to SDR Rec. 709 first.")
    try:
        rate = Fraction(stream["avg_frame_rate"])
    except (KeyError, ZeroDivisionError, ValueError) as exc:
        raise ValueError("Unknown frame rate. Convert to constant frame rate first.") from exc
    if not 0 < rate <= 240:
        raise ValueError("Expected a frame rate above zero and at most 240 fps.")
    if stream.get("r_frame_rate") not in (None, "0/0") and rate != Fraction(stream["r_frame_rate"]):
        raise ValueError("Frame rates disagree. Convert to constant frame rate first.")
    fmt = stream.get("pix_fmt", "")
    alpha = fmt.startswith(("yuva", "rgba", "bgra", "argb", "abgr", "gbrap", "ya", "ayuv"))
    if stream.get("alpha_mode") == "premultiplied":
        raise ValueError("Convert premultiplied alpha to straight alpha first.")
    count = stream.get("nb_frames", "")
    audio = any(s["codec_type"] == "audio" for s in tracks)
    return _Video(path, w, h, str(rate), int(count) if count.isdigit() else None, alpha, audio)


def _seat_model(path):
    if path is None:
        return None
    model = Path(path).expanduser().resolve(strict=True)
    with model.open("rb") as data:
        digest = hashlib.file_digest(data, "sha256").hexdigest()
    if digest != _MODEL_SHA:
        raise ValueError("Unexpected RF-DETR checksum. See the model download in the README.")
    return model


@contextmanager
def _decoded(src):
    args = [*_FF, "-i", src.path, "-map", "0:v:0", "-pix_fmt", "bgra",
            "-fps_mode", "passthrough", "-f", "rawvideo", "-"]
    with sp.Popen(args, stdout=sp.PIPE) as process:
        def frames():
            size = src.width * src.height * 4
            while raw := process.stdout.read(size):
                if len(raw) != size:
                    raise RuntimeError("Truncated colour or alpha frame.")
                image = np.frombuffer(raw, np.uint8).reshape(src.height, src.width, 4)
                yield cv.cvtColor(image, cv.COLOR_BGRA2BGR), cv.extractChannel(image, 3)
        try:
            yield frames()
            if process.stdout.read(1) or process.wait():
                raise RuntimeError("Failed to decode all source frames.")
        finally:
            process.stdout.close()


@contextmanager
def _pairs(src, mask):
    if mask is None:
        with _decoded(src) as frames:
            yield frames
    else:
        from .process import reader
        from .boundary import trim_spill
        with (reader(src.path, src.width, src.height, src.rate) as video,
              reader(mask, src.width, src.height) as masks):
            yield ((image, trim_spill(image, key)) for image, key in zip(video, masks, strict=True))


def _render(src, mask, movie):
    # Feed the corrected full-range gray plane directly into ProRes. Preserve
    # colour at the source bit depth until FFmpeg's 10-bit encoder conversion.
    options = sp.check_output(["ffmpeg", "-hide_banner", "-h", "filter=setparams"], text=True)
    mark = "alpha_mode" in options
    clock = f"setsar=1,settb=1/({src.rate}),setpts=N"
    graph = (
        f"[0:v:0]fps={src.rate},format=yuv444p10le,{clock}[base];"
        f"[1:v:0]scale=in_range=full:out_range=full:out_color_matrix=bt709,"
        f"format=yuv444p10le,setparams=range=limited,{clock}[key];"
        "[base][key]mergeplanes=map0s=0:map0p=0:map1s=0:map1p=1:"
        "map2s=0:map2p=2:map3s=1:map3p=0:format=yuva444p10le,"
        "setparams=" + ("alpha_mode=straight:" if mark else "") +
        "color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=limited[v]"
    )
    args = [
        *_FF, "-i", src.path, "-f", "rawvideo", "-pix_fmt", "gray",
        "-s", f"{src.width}x{src.height}", "-framerate", src.rate, "-i", "-",
        "-filter_complex", graph, "-map", "[v]", "-map", "0:a:0?",
        "-map_metadata", "-1", "-map_chapters", "-1", "-c:a", "copy",
        "-c:v", "prores_ks", "-threads", "6", "-r", src.rate, "-profile:v", "4444",
        "-pix_fmt", "yuva444p10le", "-alpha_bits", "16",
        *(["-alpha_mode", "straight"] if mark else []),
        "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
        "-color_range", "tv", "-movflags", "+write_colr", movie,
    ]
    count = 0
    with _pairs(src, mask) as frames, sp.Popen(args, stdin=sp.PIPE) as encoder:
        for alpha in stabilize(frames):
            encoder.stdin.write(alpha.tobytes())
            count += 1
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("Could not encode ProRes with the source audio. Check FFmpeg output.")
    saved = _probe(movie)
    if (not count or src.count not in (None, count) or saved.count != count
            or (saved.width, saved.height, saved.rate) != (src.width, src.height, src.rate)
            or not saved.alpha or src.audio != saved.audio):
        raise RuntimeError("The saved video failed validation. Check source timing and audio.")
    return count


def _run(video, output, segment=None):
    src = _probe(Path(video).expanduser().resolve(strict=True))
    if segment is None and not src.alpha:
        raise ValueError("Refine needs straight alpha. For an ordinary movie use 'edgeout cut'.")
    target = Path(output).expanduser().absolute()
    if target.suffix.lower() != ".mov":
        raise ValueError("Choose an output ending in .mov.")
    if target.is_symlink() or target.exists():
        raise FileExistsError(f"Choose a new output path. This one exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".edgeout-", dir=target.parent) as folder:
        temp = Path(folder)
        movie = temp / "result.mov"
        mask = expected = None
        if segment is not None:
            mask, expected = segment(src.path, temp, src.width, src.height, src.rate)
        count = _render(src, mask, movie)
        if expected is not None and count != expected:
            raise RuntimeError("Mask and output frame counts differ.")
        # Publish only a validated movie. A concurrent run must never overwrite it.
        try:
            target.hardlink_to(movie)
        except FileExistsError:
            raise
        except OSError:  # Some removable disks have no hard links.
            with target.open("xb") as dst:
                try:
                    with movie.open("rb") as data:
                        shutil.copyfileobj(data, dst)
                    dst.flush()
                except BaseException:
                    target.unlink(missing_ok=True)
                    raise
    return target


def cutout(video, output, *, seat_model=None) -> Path:
    """Segment people on macOS and optionally include a detected supporting seat."""
    from .vision import segment
    return _run(video, output, partial(segment, seat_model=_seat_model(seat_model)))


def cutout_portable(video, output, model, *, keep_seat=False) -> Path:
    """Segment people with the verified RF-DETR model on CPU, without Apple Vision."""
    from .portable import segment
    if model is None:
        raise ValueError("The portable cut requires the RF-DETR Seg Nano model.")
    return _run(video, output, partial(segment, model=_seat_model(model), keep_seat=keep_seat))


def refine_movie(video, output) -> Path:
    """Stabilize a straight-alpha movie without running a segmentation model."""
    return _run(video, output)
