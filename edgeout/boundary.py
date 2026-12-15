"""Use the original background as evidence only when it is actually available."""

import cv2 as cv
import numpy as np


def trim_spill(bgr, alpha):
    """Reduce semitransparent spill where colour agrees with the local background.

    A mixed pixel follows C = a F + (1-a) B. Fit a on this colour line
    using nearby nearly opaque and nearly transparent samples. Reject poor
    fits and low contrast. Never expand the matte or shrink a solid pixel.
    """
    h, w = alpha.shape
    scale = min(1, 800 / max(w, h))
    size = max(1, round(w * scale)), max(1, round(h * scale))
    image = cv.resize(bgr, size, interpolation=cv.INTER_AREA).astype(np.float32)
    mask = cv.resize(alpha, size, interpolation=cv.INTER_AREA)
    radius = max(4, round(max(size) / 72))
    kernel = (2 * radius + 1,) * 2
    band = cv.findNonZero(cv.inRange(alpha, 1, 244))
    if band is None:
        return alpha

    def mean_color(good):
        weight = good.astype(np.float32)
        mass = cv.blur(weight, kernel)
        color = cv.blur(image * weight[:, :, None], kernel)
        return color / np.maximum(.01, mass[:, :, None]), mass

    foreground, inside = mean_color(mask >= 248)
    background, outside = mean_color(mask <= 6)
    evidence = np.clip((np.minimum(inside, outside) - .03) * 10, 0, 1)
    x, y = band.reshape(-1, 2).T
    u, v = np.minimum((x * scale).astype(int), size[0]-1), np.minimum((y * scale).astype(int), size[1]-1)
    bg = background[v, u]
    line = foreground[v, u] - bg
    current = bgr[y, x].astype(np.float32) - bg
    power = np.sum(line * line, axis=1)
    coverage = np.clip(np.sum(line * current, axis=1) / np.maximum(power, 1), 0, 1)
    residual = np.linalg.norm(current - coverage[:, None] * line, axis=1)
    confidence = evidence[v, u] * np.clip((np.sqrt(power) - 38) / 55, 0, 1)
    confidence *= np.clip((40 - residual) / 26, 0, 1)
    old = alpha[y, x].astype(np.float32)
    confidence *= np.clip((245 - old) / 90, 0, 1)
    result = alpha.copy()
    result[y, x] = np.rint(old - .92 * confidence * np.maximum(old - 255 * coverage, 0))
    return result
