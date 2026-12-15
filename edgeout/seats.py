"""Find a repeated chair or couch in contact with the person, then track its matte."""

from bisect import bisect_left
from dataclasses import dataclass
from math import ceil
import subprocess
import warnings

import cv2 as cv
import numpy as np


_INPUT_SIZE = (312, 312)
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_SEAT_CLASSES = (62, 63)


@dataclass
class _Candidate:
    frame: int
    kind: int
    confidence: float
    matte: np.ndarray


@dataclass
class _Anchor:
    frame: int
    rect: tuple[int, int, int, int]
    matte: np.ndarray
    color: np.ndarray
    gray: np.ndarray
    corners: np.ndarray | None


def load_network(model):
    try:
        return cv.dnn.readNetFromONNX(str(model))
    except cv.error as error:
        raise RuntimeError(f"Could not load the RF-DETR model {model.name}.") from error


def _person_geometry(alpha):
    core = alpha >= 150
    x, y, width, height = cv.boundingRect(core.astype(np.uint8))
    if width < 20 or height < 40:
        return None
    return core, x, y, width, height


def _supports_person(matte, person, kind, confidence):
    core, x, y, width, height = person
    mx, my, mw, mh = cv.boundingRect((matte >= 128).astype(np.uint8))
    if mw < 12 or mh < 12 or my < y + 0.08 * height or my > y + 0.74 * height:
        return False

    # A headrest can be all that is visible in a close crop. Its boundary still
    # meets the shoulder or hair and the person's torso fills much of the frame.
    lower_y = y + int(0.79 * height)
    lower_width = np.median(core[lower_y:y + int(0.96 * height)].sum(axis=1))
    cropped_torso = width >= 0.58 * height and lower_width >= 0.11 * width
    broad_seat = (
        my + mh >= y + 0.56 * height
        and mx <= x + 0.68 * width
        and mx + mw >= x + 0.32 * width
    )
    chair_back = (
        kind == 62
        and cropped_torso
        and my <= y + 0.56 * height
        and 0.07 * height <= mh <= 0.80 * height
        and mw <= 0.70 * width
    )
    if not (broad_seat or chair_back):
        return False
    if broad_seat and not chair_back and confidence < (0.17 if kind == 62 else 0.27):
        return False
    # A narrow lower silhouette extending unusually far below the object is
    # more consistent with somebody standing in front of a seat.
    if not cropped_torso and y + height > my + mh + 0.22 * height:
        return False

    radius = max(4, round(height * 0.022))
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    near = cv.dilate(core.astype(np.uint8), kernel).astype(bool)
    visible = (matte >= 128) & ~core
    area = int(visible.sum())
    if area < max(70, int(core.sum() * 0.0025)):
        return False

    first = y + int(height * (0.20 if chair_back else 0.32))
    last = y + int(height * 0.81)
    contact = (visible & near)[first:last]
    return int(contact.sum()) >= max(16, int(area * (0.012 if chair_back else 0.018)))


def predict_instances(bgr, network):
    """Run the shared RF-DETR model and return class scores and mask logits."""
    rgb = cv.resize(bgr, _INPUT_SIZE, interpolation=cv.INTER_AREA)[:, :, ::-1]
    model_input = ((rgb.astype(np.float32) / 255 - _MEAN) / _STD).transpose(2, 0, 1)
    try:
        network.setInput(model_input[np.newaxis, ...])
        outputs = network.forward(network.getUnconnectedOutLayersNames())
    except cv.error as error:
        raise RuntimeError("OpenCV could not run the RF-DETR model.") from error
    # The exported box, class and mask tensors have different dimensions.
    scores = next((tensor[0] for tensor in outputs if tensor.ndim == 3 and tensor.shape[-1] == 91), None)
    masks = next((tensor[0] for tensor in outputs if tensor.ndim == 4), None)
    if scores is None or masks is None or len(scores) != len(masks):
        raise RuntimeError("The RF-DETR model must provide class scores and instance masks.")
    return scores, masks


def instance_matte(mask, size):
    logits = cv.resize(mask, size, interpolation=cv.INTER_LINEAR)
    return np.rint(255 / (1 + np.exp(-np.clip(2.0 * logits, -20, 20)))).astype(np.uint8)


def _candidates(frame, bgr, person, network):
    height, width = bgr.shape[:2]
    scores, masks = predict_instances(bgr, network)
    candidates = []
    for kind in _SEAT_CLASSES:
        indices = np.flatnonzero(scores[:, kind] >= (-3.12 if kind == 62 else -1.0))
        for index in indices:
            confidence = float(1 / (1 + np.exp(-scores[index, kind])))
            # Reject queries that strongly describe a different category.
            if scores[index, kind] < scores[index].max() - (1.7 if kind == 62 else 1.0):
                continue
            matte = instance_matte(masks[index], (width, height))
            if _supports_person(matte, person, kind, confidence):
                candidates.append(_Candidate(frame, kind, confidence, matte))
    return sorted(candidates, key=lambda candidate: candidate.confidence, reverse=True)


def _overlap(first, second):
    first_core = first.matte >= 128
    second_core = second.matte >= 128
    smaller = min(first_core.sum(), second_core.sum())
    return float(np.count_nonzero(first_core & second_core) / smaller) if smaller else 0.0


def _associate(tracks, candidates, interval):
    used = set()
    for candidate in candidates:
        best = None
        best_overlap = 0.30
        for index, track in enumerate(tracks):
            last = track[-1]
            if index in used or last.kind != candidate.kind:
                continue
            overlap = max(_overlap(candidate, reference) for reference in track[-3:])
            # After an occlusion, reconnect only when the seat returns to a
            # strongly overlapping position.
            if candidate.frame - last.frame > 6 * interval and overlap < 0.58:
                continue
            if overlap > best_overlap:
                best, best_overlap = index, overlap
        if best is None:
            best = len(tracks)
            tracks.append([])
        tracks[best].append(candidate)
        used.add(best)


def _anchor(candidate, image, alpha):
    original = candidate.matte
    sem_core = original >= 128
    x, y, width, height = cv.boundingRect(sem_core.astype(np.uint8))
    pad = 10
    left, top = max(0, x - pad), max(0, y - pad)
    right = min(image.shape[1], x + width + pad)
    bottom = min(image.shape[0], y + height + pad)
    roi = np.s_[top:bottom, left:right]
    matte = original[roi]
    bgr = image[roi]
    # GrabCut can pull the model's soft boundary onto visible picture edges.
    # Constrain it to a narrow band, with the person as a known occluder.
    fg = (matte >= 144).astype(np.uint8)
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (7, 7))
    inside = cv.erode(fg, kernel) > 0
    around = cv.dilate(fg, kernel) > 0
    person = alpha[roi] >= 220
    seed = np.full(matte.shape, cv.GC_BGD, dtype=np.uint8)
    seed[around] = cv.GC_PR_BGD
    seed[fg > 0] = cv.GC_PR_FGD
    seed[inside] = cv.GC_FGD
    seed[person] = cv.GC_BGD
    if np.any(seed == cv.GC_FGD) and np.any(seed == cv.GC_BGD):
        cv.grabCut(bgr, seed, None, np.zeros((1, 65)), np.zeros((1, 65)), 1, cv.GC_INIT_WITH_MASK)
        refined = (seed == cv.GC_FGD) | (seed == cv.GC_PR_FGD)
    else:
        refined = (fg > 0) & ~person
    # Feather one reduced-resolution pixel for a straight-alpha edge.
    matte = cv.GaussianBlur(refined.astype(np.uint8) * 255, (3, 3), 0.65)
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    corner_mask = np.zeros(gray.shape, dtype=np.uint8)
    corner_mask[roi] = cv.erode(refined.astype(np.uint8) * 255, np.ones((3, 3), np.uint8))
    corners = cv.goodFeaturesToTrack(gray, 48, 0.008, 4, mask=corner_mask)
    color = cv.GaussianBlur(image, (5, 5), 1.15)[roi].copy()
    return _Anchor(candidate.frame, (left, top, right, bottom), matte, color, gray, corners)


def _alignment(anchor, gray):
    transform = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32)
    if anchor.corners is None or len(anchor.corners) < 4:
        return transform

    params = dict(winSize=(19, 19), maxLevel=2)
    positions, good, _ = cv.calcOpticalFlowPyrLK(anchor.gray, gray, anchor.corners, None, **params)
    if positions is None:
        return transform
    back, good_back, _ = cv.calcOpticalFlowPyrLK(gray, anchor.gray, positions, None, **params)
    if back is None:
        return transform
    same_point = np.linalg.norm(back - anchor.corners, axis=2).ravel() < 1.25
    valid = good.ravel().astype(bool) & good_back.ravel().astype(bool) & same_point
    if valid.sum() < 4:
        return transform

    tracked, inliers = cv.estimateAffinePartial2D(
        anchor.corners[valid], positions[valid], ransacReprojThreshold=2.0
    )
    if tracked is None or np.count_nonzero(inliers) < max(4, ceil(valid.sum() * 0.60)):
        return transform

    scale = np.linalg.norm(tracked[:, 0])
    left, top, right, bottom = anchor.rect
    center = np.array([(left + right) / 2, (top + bottom) / 2])
    displacement = np.linalg.norm(tracked[:, :2] @ center + tracked[:, 2] - center)
    if 0.83 <= scale <= 1.19 and displacement <= max(gray.shape) * 0.15:
        return tracked
    return transform


def _contribution(anchor, gray, color, moved):
    height, width = gray.shape
    transform = _alignment(anchor, gray) if moved else np.eye(2, 3, dtype=np.float32)
    left, top, right, bottom = anchor.rect
    corners = np.array([[left, top], [left, bottom], [right, top], [right, bottom]])
    target = corners @ transform[:, :2].T + transform[:, 2]
    low = np.maximum(np.floor(target.min(axis=0)).astype(int), 0)
    high = np.minimum(np.ceil(target.max(axis=0)).astype(int), (width, height))
    if np.any(high <= low):
        return None
    x, y = low
    right, bottom = high
    rect = np.s_[y:bottom, x:right]
    transform[:, 2] += transform[:, :2] @ (left, top) - low
    size = (right - x, bottom - y)
    matte = cv.warpAffine(anchor.matte, transform, size)
    if moved:
        old_color = cv.warpAffine(anchor.color, transform, size)
        difference = np.max(cv.absdiff(color[rect], old_color), axis=2)
        # Optical flow can drift onto the background. Stop transferring opacity
        # at pixels whose current appearance has diverged from the tracked seat.
        difference = cv.medianBlur(difference, 5)
        gate = np.clip((42.0 - difference) / 20.0, 0, 1)
        matte = np.rint(matte * gate).astype(np.uint8)
    return rect, matte


def _has_upright_pose(track, images, pose):
    # Silhouette contact can also occur when an upright person is in front of an unrelated couch.
    count = min(5, len(track))
    positions = np.linspace(0, len(track) - 1, count, dtype=int)
    frames = [images[track[position].frame][0] for position in positions]
    height, width = frames[0].shape[:2]
    data = b"".join(cv.cvtColor(frame, cv.COLOR_BGR2BGRA).tobytes() for frame in frames)
    try:
        result = subprocess.run(
            [pose, str(width), str(height)],
            input=data, capture_output=True, check=True,
        )
        votes = result.stdout.split()
        if len(votes) == count and all(vote in (b"0", b"1") for vote in votes):
            return votes.count(b"1") > count / 2
    except (OSError, subprocess.CalledProcessError):
        pass
    warnings.warn(
        "The seat posture check was unavailable. Using the chair contact check.",
        RuntimeWarning,
        stacklevel=2,
    )
    return False


def analyse(samples, network, pose):
    """Return an alpha merger for one shot, or None if support is ambiguous.

    Samples are (absolute frame number, uint8 BGR, uint8 person alpha) in time
    order at equal reduced dimensions. The merger accepts full-size frames.
    """
    if not samples:
        return None
    sample_frames = [frame for frame, _, _ in samples]
    interval = int(np.median(np.diff(sample_frames))) if len(samples) > 1 else 1
    tracks = []
    images = {}
    for frame, bgr, alpha in samples:
        person = _person_geometry(alpha)
        if person is None:
            continue
        candidates = _candidates(frame, bgr, person, network)
        if candidates:
            images[frame] = (bgr, alpha)
            _associate(tracks, candidates, interval)

    # Low scores are expected when only a chair headrest sticks out. Require
    # corroboration across samples before accepting a low-scoring track.
    stable = [
        track for track in tracks if (
            sum(candidate.confidence >= 0.07 for candidate in track) >= 3
            and max(candidate.confidence for candidate in track) >= 0.09
        ) or (
            len(track) >= min(2, len(samples))
            and min(candidate.confidence for candidate in track) >= 0.55
        )
    ]
    if not stable:
        return None
    track = max(stable, key=lambda t: sum(c.confidence for c in t))
    if pose is not None and _has_upright_pose(track, images, pose):
        return None
    anchors = [_anchor(candidate, *images[candidate.frame]) for candidate in track]
    frames = [anchor.frame for anchor in anchors]
    max_gap = 5 * interval
    height, width = samples[0][1].shape[:2]

    def merge(frame, bgr, alpha):
        index = bisect_left(frames, frame)
        nearest = sorted(anchors[max(index - 1, 0):index + 1], key=lambda a: abs(a.frame - frame))
        if not nearest or abs(nearest[0].frame - frame) > max_gap:
            return alpha
        best_distance = abs(nearest[0].frame - frame)
        reduced_alpha = cv.resize(alpha, (width, height), interpolation=cv.INTER_AREA)
        person = _person_geometry(reduced_alpha)
        if person is None:
            return alpha
        reduced_bgr = cv.resize(bgr, (width, height), interpolation=cv.INTER_AREA)
        gray = cv.cvtColor(reduced_bgr, cv.COLOR_BGR2GRAY)
        color = cv.GaussianBlur(reduced_bgr, (5, 5), 1.15)
        seat = np.zeros((height, width), dtype=np.uint8)
        for anchor in nearest:
            if abs(anchor.frame - frame) > min(max_gap, best_distance + 2 * interval):
                continue
            contribution = _contribution(anchor, gray, color, anchor.frame != frame)
            if contribution is not None:
                roi, matte = contribution
                seat[roi] = np.maximum(seat[roi], matte)
        # The track has passed the support checks. A forearm can
        # temporarily obscure enough of the seat to fail the same shape test.
        half = max(3, round(min(height, width) * 0.032))
        kernel = np.ones((2 * half + 1,) * 2, np.uint8)
        near_person = cv.dilate(cv.inRange(reduced_alpha, 110, 255), kernel)
        contact = cv.bitwise_and(near_person, cv.inRange(seat, 128, 255))
        if cv.countNonZero(contact) < 12:
            return alpha
        # Repair just the narrow seam shared by the two masks. Closing the
        # entire silhouette would bridge finger gaps and loose strands.
        join = cv.max(reduced_alpha, seat)
        closed = cv.morphologyEx(join, cv.MORPH_CLOSE, kernel)
        seam = cv.min(near_person, cv.dilate(seat, kernel))
        seat = cv.max(seat, cv.min(closed, seam))
        full_seat = cv.resize(seat, (alpha.shape[1], alpha.shape[0]), interpolation=cv.INTER_LINEAR)
        return np.maximum(alpha, full_seat)

    return merge
