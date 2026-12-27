"""Buffers for sound, and curves with a number for every block.

A block is BLOCK frames of sound, the step at which envelopes, filters and automation are updated.
A curve is a ctypes array of floats with one number for each block of the song.
"""

import ctypes
from itertools import pairwise

from ..native import compiled, stereo
from .formulas import BLOCK


def audio_buffer(frames):
    """A silent Stereo.

    Args:
        frames: How many frames of sound it holds.

    Returns:
        A Stereo of that many silent frames.
    """
    return stereo(frames=frames)


def curve(points, frames):
    """One number for every block of the song, from points of (frame, number) in time order.

    Each number holds from its point's block until the next point; blocks before the first point
    stay 0.

    Args:
        points: Pairs of a frame and a number, in time order.
        frames: The length of the song in frames.

    Returns:
        A ctypes array of floats, one for every block and one more.
    """
    out = (ctypes.c_float * (frames // BLOCK + 1))()
    # A last point at the end closes the run of the last number
    points = [(frame // BLOCK, amount) for frame, amount in points] + [(len(out), 0)]
    for (start, amount), (end, _) in pairwise(points):
        for block in range(start, min(end, len(out))):
            out[block] = amount
    return out


def add(first, second):
    """The sum of two curves, either of which may be None.

    Args:
        first: A curve, or None.
        second: A curve, or None.

    Returns:
        The sum, the other curve when one is None, or None when both are.
    """
    return compiled("buffers").add(first, second)


def scaled(numbers, scale):
    """A curve times a number. It may be None.

    Args:
        numbers: A curve, or None.
        scale: The number to multiply by.

    Returns:
        The scaled curve, or None when numbers is None.
    """
    return compiled("buffers").scaled(numbers, scale)
