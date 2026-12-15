"""Two-sided, motion-checked rejection of short opacity outliers."""

from collections import deque
from dataclasses import dataclass
from typing import Iterable, Iterator

import cv2 as cv
import numpy as np


@dataclass
class _Frame:
    bgr: np.ndarray
    alpha: np.ndarray
    small: np.ndarray
    gray: np.ndarray


def _difference(a, b):
    blue, green, red = cv.split(cv.absdiff(a, b))
    return cv.max(blue, cv.max(green, red))


def _gather(image, coords):
    return cv.remap(image, coords, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)


class _Filter:
    def __init__(self, width, height):
        factor = min(1.0, 480 / max(width, height))
        w, h = max(1, round(width * factor)), max(1, round(height * factor))
        self.size = w, h
        self.scale = np.array([width / w, height / h], np.float32)
        self.grid = np.indices((h, w), np.float32)[::-1].transpose(1, 2, 0).copy()
        self.flow = None
        if min(w, h) >= 48:
            self.flow = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_ULTRAFAST)

    def frame(self, bgr, alpha):
        small = cv.resize(bgr, self.size, interpolation=cv.INTER_AREA)
        return _Frame(bgr.copy(), alpha.copy(), small, cv.cvtColor(small, cv.COLOR_BGR2GRAY))

    def vote(self, mid, other, xy, uv, reference, dt):
        # Prefer a stationary match whenever it explains the patch. In a
        # textureless area the estimated motion can come from a nearby hand.
        still = _difference(mid.small, other.small)
        cost = cv.blur(still, (3, 3)).astype(np.float32)
        coords = xy
        if self.flow is not None:
            forward = self.flow.calc(mid.gray, other.gray, None)
            reverse = self.flow.calc(other.gray, mid.gray, None)
            end = self.grid + forward
            residual = forward + _gather(reverse, end)
            error = cv.magnitude(*cv.split(residual))
            speed = cv.magnitude(*cv.split(forward))
            warped = _difference(mid.small, _gather(other.small, end))
            moved = cv.blur(warped, (3, 3)).astype(np.float32)
            # A disocclusion has no corresponding sample on the other side.
            valid = (error < 0.9 + 0.04 * speed) & (speed < 9 * dt)
            valid &= (end[:, :, 0] >= 0) & (end[:, :, 0] <= self.size[0] - 1)
            valid &= (end[:, :, 1] >= 0) & (end[:, :, 1] <= self.size[1] - 1)
            move = valid & (moved + 1.5 < cost)
            cost = np.where(move, moved + 1, cost)
            step = _gather(forward, uv) * self.scale
            shift = _gather(move.astype(np.uint8) * 255, uv) >= 128
            coords = xy + step * shift[:, :, None]

        patch = _gather(cost, uv)
        pixel = _difference(reference, _gather(other.bgr, coords)).astype(np.float32)
        # Test the full-resolution colour too. A fingertip can be narrower
        # than a single flow cell, even with a perfect round trip.
        trust = np.clip((16 - patch) / 11, 0, 1) * np.clip((26 - pixel) / 18, 0, 1)
        vote = _gather(other.alpha, coords).astype(np.float32)
        # Subpixel motion around contours can move a fingertip into a cell
        # of otherwise stable background. Prefer the unwarped measurement
        # when its actual pixel and local neighbourhood still match.
        direct = _difference(reference, _gather(other.bgr, xy)).astype(np.float32)
        near = _gather(cv.blur(still, (3, 3)), uv).astype(np.float32)
        static = np.clip((15 - direct) / 9, 0, 1) * np.clip((25 - near) / 17, 0, 1)
        use = static > trust
        return np.where(use, _gather(other.alpha, xy), vote), np.maximum(trust, static)

    def repair(self, frames, i):
        mid = frames[i]
        if i == 0 or i + 1 == len(frames):
            return mid.alpha.copy()
        before, after = frames[i - 1].alpha, frames[i + 1].alpha
        # Stable interior and stable fine hair are bit-exact. Compute the
        # statistics only at pixels with an observable temporal change.
        diff = cv.max(cv.absdiff(before, mid.alpha), cv.absdiff(after, mid.alpha))
        points = cv.findNonZero(cv.inRange(diff, 3, 255))
        result = mid.alpha.copy()
        if points is None:
            return result
        for start in range(0, len(points), 262144):
            block = points.reshape(-1, 2)[start:start + 262144]
            # Pack sparse coordinates in rows to fit OpenCV's remap limits.
            xy = np.zeros(((len(block) + 511) // 512, 512, 2), np.float32)
            xy.reshape(-1, 2)[:len(block)] = block
            uv = (xy + .5) / self.scale - .5
            center = _gather(mid.alpha, xy).astype(np.float32)
            reference = _gather(mid.bgr, xy)
            left, wl = self.vote(mid, frames[i - 1], xy, uv, reference, 1)
            right, wr = self.vote(mid, frames[i + 1], xy, uv, reference, 1)
            # A three-sample median cannot pull a monotonic edge backwards.
            target = np.clip(center, np.minimum(left, right), np.maximum(left, right))
            trust = np.minimum(wl, wr)
            # Do not fade in an isolated flash from either side. A two-frame
            # dropout needs four consistent bracketing observations.
            if 2 <= i < len(frames) - 2:
                outer_l, pl = self.vote(mid, frames[i - 2], xy, uv, reference, 2)
                outer_r, pr = self.vote(mid, frames[i + 2], xy, uv, reference, 2)
                outer = (outer_l + outer_r) * .5
                agreement = np.maximum(abs(left - outer), abs(right - outer))
                nearest = np.minimum(abs(left - outer), abs(right - outer))
                support = np.minimum(np.minimum(pl, pr), trust)
                matched = (abs(outer_l - outer_r) < 24) & (nearest < 22) & (agreement > 32)
                replace = matched & (support > .60) & (abs(center - outer) > 32)
                target = np.where(replace, outer, target)
                trust = np.where(replace, support, trust)
                # If the outer frames repeat the centre, a full median
                # would just invert an alternating pattern. Dampen it.
                distance = np.maximum(abs(outer_l - target), abs(outer_r - target))
                contradict = np.clip((distance - 10) / 48, 0, 1)
                trust *= 1 - .48 * contradict * np.minimum(pl, pr)
            change = (target - center) * trust
            new = np.clip(np.rint(center + change), 0, 255).astype(np.uint8)
            result[block[:, 1], block[:, 0]] = new.ravel()[:len(block)]
        return result


def stabilize(frames: Iterable[tuple[np.ndarray, np.ndarray]]) -> Iterator[np.ndarray]:
    """Yield corrected uint8 alpha masks for (BGR, alpha) frames in display order.

    Pass one continuous shot per call when edit boundaries are known. Obvious
    cuts also reset the window. The iterator buffers at most five input frames,
    with two frames of lookahead. Inputs may reuse their storage.
    """
    window = deque()
    cursor = 0
    engine = None
    for bgr, alpha in frames:
        if (not isinstance(alpha, np.ndarray) or not isinstance(bgr, np.ndarray)
                or alpha.ndim != 2 or bgr.shape != (*alpha.shape, 3)
                or alpha.dtype != np.uint8 or bgr.dtype != np.uint8 or not alpha.size):
            raise ValueError("Expected uint8 BGR (H,W,3) and alpha (H,W) with equal dimensions.")
        if max(alpha.shape) >= 32767:
            raise ValueError("Frame dimensions must be below 32767 pixels.")
        if engine is None:
            engine = _Filter(*alpha.shape[::-1])
        if window and alpha.shape != window[-1].alpha.shape:
            raise ValueError("Frame size changed inside the shot.")
        new = engine.frame(bgr, alpha)
        if window and cv.mean(cv.absdiff(new.gray, window[-1].gray))[0] > 24:
            while cursor < len(window):
                yield engine.repair(window, cursor)
                cursor += 1
            window.clear()
            cursor = 0
        window.append(new)
        if len(window) - cursor >= 3:
            yield engine.repair(window, cursor)
            cursor += 1
            if cursor == 3:
                window.popleft()
                cursor -= 1
    while cursor < len(window):
        yield engine.repair(window, cursor)
        cursor += 1
