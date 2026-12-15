"""Keep the opacity of the same visible surface consistent across a shot."""

from collections import deque
from dataclasses import dataclass

import cv2 as cv
import numpy as np


# Remaining weight for a matching patch, by maximum channel difference.
MATCH = np.exp(-np.square(np.maximum(0, np.arange(256) - 1) / 6.5)).astype(np.float32)
TAPS = ((1, 1.0), (2, 0.86), (4, 0.71), (7, 0.66), (10, 0.56), (13, 0.46))

_value = np.arange(256)
_quiet = np.rint(_value * np.clip((_value - 12) / 28, 0, 1)).astype(np.uint8)
_solid = 255 - _quiet[::-1].copy()


def suppress_echo(original, corrected):
    lower = cv.min(original, cv.LUT(corrected, _solid))
    upper = cv.max(original, cv.LUT(corrected, _quiet))
    return cv.max(lower, cv.min(corrected, upper))


@dataclass
class Sample:
    index: int
    bgr: np.ndarray
    luma: np.ndarray
    mask: np.ndarray
    full: np.ndarray


def _distance(first, second):
    blue, green, red = cv.split(cv.absdiff(first, second))
    difference = cv.max(cv.max(blue, green), red)
    return cv.max(cv.blur(difference, (3, 3)), cv.blur(difference, (9, 9)))


class Steady:
    def __init__(self, w, h):
        self.size = (w, h)
        ratio = min(1, 480 / max(w, h))
        small_w, small_h = max(1, round(w * ratio)), max(1, round(h * ratio))
        self.small = (small_w, small_h)
        self.work = (min(w, small_w * 2), min(h, small_h * 2))
        self.flow = (
            cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
            if min(self.small) >= 48 else None
        )
        self.grid = np.indices((small_h, small_w), np.float32)[::-1].transpose(1, 2, 0).copy()
        work_w, work_h = self.work
        self.work_grid = np.indices((work_h, work_w), np.float32)[::-1].transpose(1, 2, 0).copy()
        self.scale = (work_w / small_w, work_h / small_h, 0, 0)

    def frame(self, index, bgr, alpha):
        small_bgr = cv.resize(bgr, self.small, interpolation=cv.INTER_AREA)
        luma = cv.cvtColor(small_bgr, cv.COLOR_BGR2GRAY)
        mask = cv.resize(alpha, self.work, interpolation=cv.INTER_AREA)
        return Sample(index, small_bgr, luma, mask, alpha)

    def _estimate(self, mid, other, dt):
        cost = _distance(mid.bgr, other.bgr)
        if self.flow is None or dt > 2:
            return other.mask, cv.LUT(cost, MATCH)
        field = self.flow.calc(mid.luma, other.luma, None)
        track = cv.remap(other.bgr, self.grid + field, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
        error = _distance(mid.bgr, track)
        # Use motion where it explains a colour change better than a stationary surface.
        take = np.clip((cost.astype(np.float32) - error - 1) * 0.33, 0, 1)
        weight = cv.LUT(cv.min(cost, cv.add(error, 2)), MATCH)
        blend = cv.blur(take, (3, 3))
        field = cv.multiply(field, cv.merge((blend, blend)))
        displacement = cv.resize(cv.multiply(field, self.scale), self.work)
        coords = cv.add(self.work_grid, displacement)
        mask = cv.remap(other.mask, coords, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
        return mask, weight

    def _render(self, mid, window):
        w, h = self.work
        num = np.zeros((h, w), np.float32)
        den = np.zeros((h, w), np.float32)
        sides = []
        neighbours = []
        for sign in (-1, 1):
            total = np.zeros_like(num)
            for dt, amount in TAPS:
                other = window.get(mid.index + dt * sign)
                if other is None:
                    continue
                alpha, trust = self._estimate(mid, other, dt)
                weight = cv.resize(trust, self.work) * amount
                cv.accumulateProduct(weight, alpha.astype(np.float32), num)
                total += weight
                if dt == 1:
                    neighbours.append((alpha, weight))
            sides.append(total)
            den += total

        support = np.minimum(*sides)
        # Changing an opaque or transparent region requires evidence on both sides of the frame.
        mean = num / np.maximum(0.01, den)
        confidence = np.minimum(1, support * 1.18)
        centre = mid.mask.astype(np.float32)
        change = mean - centre
        strong = np.clip((np.abs(change) - 27) / 65, 0, 1)
        polar = np.clip((mean - 76) * 2.48, 0, 255)
        target = mean + (polar - mean) * strong
        delta = target - centre
        safe = np.minimum(1, np.minimum(centre, 255 - centre) * 0.08)
        evidence = np.clip((np.abs(change) - 20) * 0.016, 0, 1)
        gain = np.maximum(safe, evidence * confidence)
        correction = delta * gain * np.minimum(1, den * 0.72) * (0.38 + 0.60 * confidence)
        if len(neighbours) == 2:
            (before, before_weight), (after, after_weight) = neighbours
            agree = np.clip((np.minimum(before_weight, after_weight) - 0.15) * 2.4, 0, 1)
            closest = np.minimum(np.maximum(centre, cv.min(before, after)), cv.max(before, after)) - centre
            agree *= np.clip((np.abs(closest) - 14) * 0.023, 0, 1)
            correction += (closest - correction) * agree
        return cv.add(mid.full, cv.resize(correction, self.size), dtype=cv.CV_8U)

    def shot(self, samples):
        window = {}
        queue = deque()
        radius = TAPS[-1][0]

        def final(mid):
            alpha = suppress_echo(mid.full, self._render(mid, window))
            return mid.index, alpha

        for sample in samples:
            window[sample.index] = sample
            queue.append(sample)
            if len(queue) > radius:
                mid = queue.popleft()
                yield final(mid)
                window.pop(mid.index - radius, None)
        while queue:
            yield final(queue.popleft())
