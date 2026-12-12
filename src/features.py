"""Fixed image descriptors for the cat/dog classifier."""

from pathlib import Path

import cv2
import numpy as np
from sklearn.svm import SVC


# Window, block, stride and cell sizes, followed by the number of edge directions.
_HOG = cv2.HOGDescriptor((64, 64), (16, 16), (8, 8), (8, 8), 9)


def _texture_bins():
    # Keep a separate bin for each uniform local binary pattern; group the rest.
    lookup = np.zeros(256, dtype=np.uint8)
    next_bin = 1
    for pattern in range(256):
        rotated = ((pattern << 1) & 255) | (pattern >> 7)
        if (pattern ^ rotated).bit_count() <= 2:
            lookup[pattern] = next_bin
            next_bin += 1
    return lookup


_LBP_BINS = _texture_bins()


def _histogram(values, bins):
    counts = np.bincount(values.ravel(), minlength=bins)
    return np.sqrt(counts / values.size)


def _texture(gray):
    center = gray[1:-1, 1:-1]
    codes = np.zeros(center.shape, dtype=np.uint8)
    neighbors = [(0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (1, 0)]
    height, width = center.shape
    for bit, (y, x) in enumerate(neighbors):
        neighbor = gray[y : y + height, x : x + width]
        codes |= (neighbor >= center).astype(np.uint8) << bit
    labels = _LBP_BINS[codes]
    return np.concatenate([
        _histogram(cell, 59)
        for row in np.array_split(labels, 3)
        for cell in np.array_split(row, 3, axis=1)
    ])


def _unit(values):
    return values / max(np.linalg.norm(values), 1e-8)


def extract_features(path: Path):
    """Describe edge directions, fine textures and regional colors of one photo."""
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    patch = cv2.resize(image, (96, 96), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
    # Pool the two orientations so horizontally mirrored shapes share a descriptor.
    edges = _HOG.compute(small).ravel() + _HOG.compute(cv2.flip(small, 1)).ravel()
    coarse = cv2.resize(gray, (48, 48), interpolation=cv2.INTER_AREA)
    texture = np.concatenate([_texture(gray), _texture(coarse)])
    lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB) // 16
    color = np.concatenate([
        _histogram(cell[:, :, channel], 16)
        for row in np.split(lab, 2)
        for cell in np.split(row, 2, axis=1)
        for channel in range(3)
    ])
    return np.concatenate([_unit(edges), _unit(texture), _unit(color)]).astype(np.float32)


def make_estimator(c=5.0, gamma=2.0):
    return SVC(kernel="rbf", C=c, gamma=gamma, cache_size=400)
