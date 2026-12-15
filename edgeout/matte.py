"""Fuse two Vision masks in a moving five-frame window."""

from collections import deque
from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .steady import Steady


LEVELS = np.clip((np.arange(256) - 11) * (255 / 232), 0, 255).astype(np.uint8)
CORE = np.clip((np.arange(256) - 192) * (255 / 60), 0, 255).astype(np.uint8)
WEIGHT = np.round(255 * np.exp(-(np.arange(256) / 10.0) ** 2)).astype(np.uint8)


def thumbnail(mask, size):
    return cv.resize(mask, size, interpolation=cv.INTER_AREA)


def combine(people, objects, *, expand_instance_support=False):
    h, w = people.shape
    size = (max(1, w // 4), max(1, h // 4))
    person_small = thumbnail(people, size)
    objects_small = thumbnail(objects, size)
    person_mass = cv.sumElems(person_small)[0]
    object_mass = cv.sumElems(objects_small)[0]
    shared = cv.sumElems(cv.min(person_small, objects_small))[0]
    if shared < max(1, min(0.67 * person_mass, 0.91 * object_mass), 0.60 * object_mass, 0.51 * person_mass):
        return cv.LUT(people, LEVELS)

    # Use instance boundaries near the person. Other salient objects can also appear in the instance mask.
    reach = max(3, round(max(size) * 0.042))
    kernel = cv.getStructuringElement(cv.MORPH_RECT, (reach * 2 + 1,) * 2)
    near = cv.dilate(cv.inRange(person_small, 40, 255), kernel)
    if expand_instance_support and shared / object_mass > 0.93:
        near = cv.dilate(near, np.ones((reach, reach), np.uint8))
    support = cv.resize(cv.blur(near, (7, 7)), (w, h))
    subject = cv.min(objects, support)

    blurred_objects = cv.dilate(cv.inRange(objects_small, 96, 255), np.ones((7, 7), np.uint8))
    margin = cv.resize(cv.blur(blurred_objects, (5, 5)), (w, h))
    crisp = cv.LUT(people, CORE)
    base = cv.max(subject, cv.min(crisp, cv.erode(margin, np.ones((9, 9), np.uint8))))

    # Preserve partial hair coverage from the soft mask near the top of the frame.
    head = int(h * 0.49)
    if head:
        upper = cv.addWeighted(people[:head], 0.72, subject[:head], 0.28, 0)
        cv.max(upper, cv.min(crisp[:head], margin[:head]), dst=upper)
        fading = min(head, max(2, h // 12))
        base[:head - fading] = upper[:head - fading]
        ramp = np.linspace(1, 0, fading, dtype=np.float32)[:, None]
        base[head - fading:head] = np.rint(
            upper[-fading:] * ramp + base[head - fading:head] * (1 - ramp)
        )
    return cv.LUT(base, LEVELS)


def include_seat(merge, index, image, alpha, people, objects):
    """Join a tracked supporting seat to the subject."""
    h, w = people.shape
    size = (max(1, w // 4), max(1, h // 4))
    person_small = thumbnail(people, size)
    objects_small = thumbnail(objects, size)
    person_mass = cv.sumElems(person_small)[0]
    object_mass = cv.sumElems(objects_small)[0]
    shared = cv.sumElems(cv.min(person_small, objects_small))[0]
    # Recover the instance closest to a faint person mask in a wide shot.
    if person_mass > 2.55 * person_small.size and shared > 0.85 * person_mass and shared > 0.58 * object_mass:
        radius = max(3, round(min(size) * 0.055))
        zone = cv.dilate(cv.inRange(person_small, 26, 255), np.ones((radius * 2 + 1,) * 2, np.uint8))
        nearby = cv.resize(cv.blur(zone, (5, 5)), (w, h))
        subject = cv.min(objects, nearby)
        if object_mass > 1.22 * person_mass:
            alpha = cv.min(alpha, cv.dilate(subject, np.ones((7, 7), np.uint8)))
        alpha = cv.max(alpha, subject)
    return merge(index, image, alpha)


@dataclass
class Frame:
    index: int
    full: np.ndarray
    gray: np.ndarray
    small: np.ndarray
    alpha: np.ndarray
    source: np.ndarray


class Stabilizer:
    def __init__(self, w, h):
        self.size = (w, h)
        ratio = min(1, 480 / max(w, h))
        low_w, low_h = max(1, round(w * ratio)), max(1, round(h * ratio))
        self.low = (low_w, low_h)
        self.grid = np.indices((low_h, low_w), np.float32)[::-1].transpose(1, 2, 0).copy()
        self.flow = (
            cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
            if min(self.low) >= 48 else None
        )
        self.window = deque(maxlen=5)
        self.steady = Steady(w, h)

    def frame(self, index, bgr, alpha):
        gray = cv.cvtColor(bgr, cv.COLOR_BGR2GRAY)
        return Frame(index, alpha, gray, thumbnail(gray, self.low), thumbnail(alpha, self.low), bgr)

    def _neighbour(self, mid, other):
        field = self.flow.calc(mid.small, other.small, None)
        coords = cv.add(self.grid, field)
        warped = cv.remap(other.alpha, coords, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
        gray = cv.remap(other.small, coords, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
        difference = cv.absdiff(gray, mid.small)
        cost = cv.max(difference, cv.blur(difference, (3, 3)))
        # Motion and poor alignment both reduce trust in the neighbouring mask.
        motion = cv.blur(cv.absdiff(mid.small, other.small), (5, 5))
        weight = cv.LUT(cv.max(cost, motion), WEIGHT)
        return warped, weight

    def _render(self, mid):
        if self.flow is None or len(self.window) < 2:
            return mid.full
        num = np.zeros_like(mid.alpha, dtype=np.float32)
        low = np.full_like(mid.alpha, 255)
        high = np.zeros_like(mid.alpha)
        den = np.zeros_like(num)
        motion = np.zeros_like(mid.alpha)
        for other in self.window:
            distance = abs(other.index - mid.index)
            if distance == 0 or distance > 2:
                continue
            warped, weight = self._neighbour(mid, other)
            weight = weight.astype(np.float32) * (1 / 255 if distance == 1 else 0.66 / 255)
            if distance == 1:
                cv.min(low, warped, dst=low)
                cv.max(high, warped, dst=high)
                cv.max(motion, cv.absdiff(mid.small, other.small), dst=motion)
            num += weight * warped
            den += weight

        estimate = (num + mid.alpha * 1.05) / (den + 1.05)
        # Require agreement between immediate neighbours for large changes to the mask.
        middle = mid.alpha.astype(np.float32)
        upper = np.maximum(low, middle + 10.0)
        lower = np.minimum(high, middle - 10.0)
        delta = np.clip(estimate, lower, upper) - middle
        moving = cv.blur(motion, (9, 9))
        delta *= cv.LUT(moving, WEIGHT).astype(np.float32) / 255.0
        delta = np.clip(delta, -74, 74)

        corrected = cv.add(mid.full, cv.resize(delta, self.size), dtype=cv.CV_8U)
        radius = max(2, round(max(self.size) / 330))
        guided = cv.ximgproc.guidedFilter(mid.gray, corrected, radius, 75, scale=0.5)
        return cv.LUT(cv.addWeighted(guided, 0.6, corrected, 0.4, 0), LEVELS)

    def pass_shot(self, frames):
        yield from self.steady.shot(self._fuse(frames))

    def _fuse(self, frames):
        self.window.clear()
        last = -1
        for frame in frames:
            self.window.append(frame)
            if len(self.window) >= 3:
                mid = self.window[-3]
                yield self.steady.frame(mid.index, mid.source, self._render(mid))
                last = mid.index
        for mid in self.window:
            if mid.index > last:
                yield self.steady.frame(mid.index, mid.source, self._render(mid))
