"""Exact set of display colours from an 8-bit JPEG YCbCr decoder."""
from functools import lru_cache
import numpy as np


@lru_cache(maxsize=1)
def valid_colours():
    # Enumerate all possible integer decoder inputs, including output clipping.
    u = np.arange(-128, 128, dtype=np.int32)[None, :, None]
    v = np.arange(-128, 128, dtype=np.int32)[None, None, :]
    red = (91881*v + 32768) >> 16
    green = (-22554*u - 46802*v + 32768) >> 16
    blue = (116130*u + 32768) >> 16
    lut = np.zeros(2**24, dtype=np.uint8)
    for i in range(0, 256, 8):
        y = np.arange(i, i+8, dtype=np.int32)[:, None, None]
        rgb = (np.clip(y+red, 0, 255) + 256*np.clip(y+green, 0, 255)
               + 65536*np.clip(y+blue, 0, 255))
        lut[rgb] = 1
    return lut


def evidence(rgb):
    """A 1 is evidence against this specific decoder, not a conclusive AI label."""
    idx = rgb[..., 2].astype(np.int32)
    idx <<= 8
    idx += rgb[..., 1]
    idx <<= 8
    idx += rgb[..., 0]
    return 1 - valid_colours()[idx]

