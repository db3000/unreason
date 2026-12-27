"""Samples, decoded to 24-bit audio.

A sample is a recording that an instrument plays at different pitches. Reason keeps them packed
in a format of its own, DWOP (see native/unpack.pyx), inside ReFills, the .rfl sound banks, or
inside a song that has its samples with it.
"""

import ctypes
import struct
from dataclasses import dataclass

from . import native

HEADER = 26  # bytes of the header in front of the packed audio


@dataclass
class Sample:
    """A sample that is ready to play.

    Attributes:
        audio: The values as 24-bit whole numbers, with left and right in turn.
        frames: How many frames it has.
        channels: 1 for mono, 2 for stereo.
        rate: The sample rate in Hz.
        root: The root key that the file gives, as a MIDI note number.
        loop: The first frame and the end of the loop, or None if it does not loop.
    """

    audio: ctypes.Array  # 24-bit whole numbers, with left and right in turn
    frames: int
    channels: int
    rate: int
    root: int = 60
    loop: tuple | None = None


def unpack(data, frames, channels, bits):
    """The audio of a packed sample, as 24-bit whole numbers.

    Args:
        data: The packed audio (bytes).
        frames: How many frames it has.
        channels: 1 for mono, 2 for stereo.
        bits: How many bits each value has in the file. Fewer than 24 are shifted up.

    Returns:
        A ctypes array of int32, with left and right in turn.

    Raises:
        ValueError: When the data ends before all frames are read, or the numbers that
            describe it cannot be right.
    """
    if channels not in (1, 2) or not 1 <= bits <= 24:
        raise ValueError("A sample has a damaged header")
    # Every value takes at least one bit, so more frames than that only come from a damaged
    # header, which must not make a huge buffer. The unpacker reads 64 bits past the end.
    if frames * channels > 8 * len(data) + 64:
        raise ValueError("The audio of a sample ends too early")
    audio = (ctypes.c_int32 * (frames * channels))()
    if native.unpack.unpack_sample(data, channels, 24 - bits, audio) < 0:
        raise ValueError("The audio of a sample ends too early")
    return audio


def read_sample(data):
    """Decode a sample from a ReFill or from inside a song.

    Args:
        data: The bytes of a DWOP sample, with its header of 26 bytes.

    Returns:
        A Sample.

    Raises:
        ValueError: When the header is damaged or the audio ends too early.
    """
    if len(data) < HEADER:
        raise ValueError("A sample is too short to have a header")
    # The header: frames, root key, a byte not used here, the loop switch, channels, the loop's
    # start and end, the rate and the bits of each value.
    frames, root, _, looped, channels, start, end, rate, bits = struct.unpack(
        ">I4B3IB", data[5:HEADER]
    )
    if not frames or not rate:
        raise ValueError("A sample has a damaged header")
    # A loop has to lie inside the sample, which the audio code takes on trust.
    end = min(end, frames)
    return Sample(
        unpack(data[HEADER:], frames, channels, bits),
        frames,
        channels,
        rate,
        root,
        (start, end) if looped and start < end else None,
    )
