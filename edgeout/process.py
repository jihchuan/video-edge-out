"""Decode aligned frames, find cuts, and stabilize each shot separately."""

from contextlib import closing, contextmanager, nullcontext
from fractions import Fraction
from pathlib import Path
import subprocess

import cv2 as cv
import numpy as np

from .matte import Stabilizer, combine, include_seat


FF = ("ffmpeg", "-v", "error", "-nostdin", "-threads", "4")
FFV1 = ("-c:v", "ffv1", "-level", "3", "-threads", "4")


@contextmanager
def reader(src, w, h, rate=None, sample=None):
    """Yield decoded BGR source frames or grayscale mask frames."""
    filters = [f"fps={rate}"] if rate else []
    if sample:
        step, w, h = sample
        if step > 1:
            filters.append(f"select=not(mod(n\\,{step}))")
        filters.append(f"scale={w}:{h}:flags=area")
    shape = (h, w, 3) if rate else (h, w)
    length = w * h * (3 if rate else 1)
    video_filter = ["-vf", ",".join(filters)] if filters else []
    cmd = [
        *FF, "-i", src, "-map", "0:v:0", *video_filter, "-fps_mode", "passthrough",
        "-pix_fmt", "bgr24" if rate else "gray", "-f", "rawvideo", "-",
    ]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as decoder:
        def frames():
            while data := decoder.stdout.read(length):
                if len(data) != length:
                    raise RuntimeError(f"Truncated decoded frame in {Path(src).name}.")
                yield np.frombuffer(data, np.uint8).reshape(shape)

        try:
            yield frames()
            if decoder.stdout.read(1):
                raise RuntimeError(f"Unexpected extra frames in {Path(src).name}.")
            if decoder.wait():
                raise RuntimeError(f"Could not decode {Path(src).name}.")
        finally:
            decoder.stdout.close()


def find_cuts(changes):
    """Return shot boundaries from luma differences, including the frame count."""
    if not len(changes):
        return [0]
    cuts = [0]
    for index in range(1, len(changes)):
        difference = changes[index]
        if difference < 14:
            continue
        adjacent = [
            *changes[max(index - 4, 1):index],
            *changes[index + 1:index + 5],
        ]
        if difference >= 38 or not adjacent or difference > max(14, 3 * np.median(adjacent)):
            cuts.append(index)
    return [*cuts, len(changes)]


def _shot_bounds(src, w, h, rate, expected_frames):
    changes = []
    previous = None
    with reader(src, w, h, rate, (1, 96, 96)) as video:
        for frame in video:
            gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
            changes.append(0.0 if previous is None else cv.mean(cv.absdiff(gray, previous))[0])
            previous = gray
    if len(changes) != expected_frames:
        raise RuntimeError("The source and masks contain different frame counts.")
    boundaries = find_cuts(changes)
    return list(zip(boundaries, boundaries[1:]))


def _seat_tracks(src, person, w, h, rate, shots, network, pose, *, max_samples=None):
    from .seats import analyse

    step = max(1, round(float(Fraction(rate)) * 0.6))
    ratio = min(640 / max(w, h), 1)
    sample = (step, max(1, round(w * ratio)), max(1, round(h * ratio)))
    with reader(src, w, h, rate, sample) as video, reader(person, w, h, sample=sample) as alpha:
        frame = 0
        for start, end in shots:
            while start < end:
                stop = end if max_samples is None else min(end, start + step * max_samples)
                group = []
                while frame < stop:
                    image = next(video, None)
                    matte = next(alpha, None)
                    if image is None or matte is None:
                        raise RuntimeError("A mask or source frame is missing from the support furniture survey.")
                    group.append((frame, image, matte))
                    frame += step
                yield stop, analyse(group, network, pose)
                start = stop


def polish(src, person, objects, w, h, rate, frames, dst, seat_model=None, pose=None, *, seat_network=None):
    shots = _shot_bounds(src, w, h, rate, frames)
    if seat_model is not None:
        from .seats import load_network

        seat_network = load_network(seat_model)
    if seat_network is None:
        tracks = ((end, None) for _, end in shots)
    else:
        # Limit the portable survey to short windows so a long uninterrupted
        # shot never accumulates all its sampled images and tracking anchors.
        max_samples = 16 if objects is None else None
        tracks = _seat_tracks(src, person, w, h, rate, shots, seat_network, pose, max_samples=max_samples)

    stabilizer = Stabilizer(w, h)
    cmd = [
        *FF, "-n", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{w}x{h}",
        "-framerate", rate, "-i", "-", *FFV1, dst,
    ]
    try:
        with (
            closing(tracks),
            reader(src, w, h, rate) as video,
            reader(person, w, h) as people,
            (reader(objects, w, h) if objects is not None else nullcontext()) as instances,
            subprocess.Popen(cmd, stdin=subprocess.PIPE) as writer,
        ):
            def inputs(start, end):
                while start < end:
                    stop, seat = next(tracks)
                    for index in range(start, stop):
                        image = next(video, None)
                        alpha = next(people, None)
                        if image is None or alpha is None:
                            raise RuntimeError("A source or mask frame is missing during stabilization.")
                        if instances is not None:
                            object_mask = next(instances, None)
                            if object_mask is None:
                                raise RuntimeError("A source or mask frame is missing during stabilization.")
                            base = combine(alpha, object_mask, expand_instance_support=seat_model is not None)
                            if seat is not None:
                                base = include_seat(seat, index, image, base, alpha, object_mask)
                            alpha = base
                        elif seat is not None:
                            alpha = seat(index, image, alpha)
                        yield stabilizer.frame(index, image, alpha)
                    start = stop

            written = 0
            for start, end in shots:
                for index, alpha in stabilizer.pass_shot(inputs(start, end)):
                    if index != written:
                        raise RuntimeError("A mask frame was returned out of order.")
                    writer.stdin.write(alpha.tobytes())
                    written += 1
            next(tracks, None)
            writer.stdin.close()
            if writer.wait() or written != frames:
                raise RuntimeError("Could not finish the stabilized mask.")
    except BrokenPipeError as error:
        raise RuntimeError("FFmpeg could not write the stabilized mask.") from error
    except cv.error as error:
        raise RuntimeError(f"OpenCV could not stabilize the masks: {error}") from error
