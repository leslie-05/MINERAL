"""Shared normalization, CLAHE and compiled OpenCV ORB."""
import cv2
import numpy as np

from mineral.config import IMAGE_SIZES

# The MINERAL2 permutation is part of database format v1.
BIT_ORDER = np.random.default_rng(331271).permutation(256)
BYTE_POPCOUNT = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)


def prepare(image, size):
    if size not in IMAGE_SIZES or image.shape[0] != image.shape[1] or image.dtype != np.uint8:
        raise ValueError("Expected a square uint8 observation and a supported processing resolution")
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if image.shape[0] < size:
        raise ValueError("Processing resolution exceeds the input resolution")
    return image if image.shape[0] == size else cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)


def enhance(image, valid=None):
    step = max(1, round(np.sqrt(image.size / 16384)))
    sample = image[::step, ::step]
    if valid is not None:
        sample = sample[valid[::step, ::step]]
    if not sample.size:
        return np.zeros_like(image)
    low, high = np.percentile(sample, [1, 99])
    lut = np.clip(np.rint((np.arange(256) - low) * (255 / max(high-low, 1))), 0, 255).astype("u1")
    normalized = cv2.LUT(image, lut)
    if valid is not None and not valid.all():
        normalized[~valid] = lut[int(np.median(sample))]
    grid = tuple(max(1, round(dim / 128)) for dim in image.shape[::-1])
    return cv2.createCLAHE(clipLimit=5.0, tileGridSize=grid).apply(normalized)


def orb_features(image, limit=1100, valid=None, margin=32):
    mask = None
    if valid is not None:
        k = 2 * margin + 1
        mask = cv2.erode(valid.astype("u1"), np.ones((k, k), "u1"),
                         borderType=cv2.BORDER_CONSTANT, borderValue=0)
    detector = cv2.ORB_create(nfeatures=limit, nlevels=5, scaleFactor=1.2,
                              fastThreshold=13, edgeThreshold=24)
    points, descriptors = detector.detectAndCompute(image, mask)
    coordinates = np.asarray([p.pt for p in points], "f4").reshape(-1, 2)
    if descriptors is None:
        descriptors = np.empty((0, 32), "u1")
    return coordinates, descriptors, np.asarray([p.response for p in points], "f4")


def compress(descriptors, bits):
    if descriptors.ndim != 2 or descriptors.shape[1] != 32 or bits not in (96, 128, 256):
        raise ValueError("Expected standard ORB rows and a supported descriptor length")
    return np.packbits(np.unpackbits(descriptors, axis=1, bitorder="big")[:, BIT_ORDER[:bits]],
                       axis=1, bitorder="big")


def hamming(first, second):
    return BYTE_POPCOUNT[np.bitwise_xor(first, second)].sum(axis=-1)
