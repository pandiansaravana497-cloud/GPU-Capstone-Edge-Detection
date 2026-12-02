"""Shared helpers for the tests."""

import numpy as np


def step_edge_image(h=32, w=48, left=30, right=220, vertical=True):
    """BGR image with a sharp step edge (vertical edge in the middle, or horizontal)."""
    img = np.full((h, w, 3), left, dtype=np.uint8)
    if vertical:
        img[:, w // 2:] = right
    else:
        img[h // 2:, :] = right
    return img


def random_image(h=48, w=64, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.random((h, w, 3)) * 255).astype(np.uint8)
