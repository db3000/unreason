"""The graintables of the Malstrom, which are part of the Reason program itself.

A graintable is a short recorded sound cut into a row of tiny pieces, the grains, together with
the numbers that say how to play them. An oscillator of the Malstrom plays the grains over and
over at the pitch of the note, while it moves through the row at a speed of its own, looping it or
going back and forth in it. Each graintable holds its sound in 17 versions, one for each range of
pitches.

The graintables are in the file Reason.rpcp, which disc.py takes out of the installer of Reason 3.
Each one is a record that starts with the tag XWAV, its size and its name.
"""

import ctypes
import math
import re
import struct

from .native import settings
from .samples import unpack

TAG = b"XWAV"
MAGIC = 0x91AC003C
RANGES, FADES = 17, 256  # there is a pair of weights for each of 128 steps
HEAD = 0x12A  # bytes in front of the first range
RANGE = 0x23C  # bytes of each range: 60 of numbers, then its fades
BITS = 16
MARGIN = 4096  # silent frames after the sound, for a grain that reads past its end

# The structures that native/malstrom.pyx defines: a Grains has a Range for each of the 17 versions.
Range = settings("malstrom", "Range")
Grains = settings("malstrom", "Grains")


def find_records(data):
    """The place of every graintable in the archive, by its name.

    Args:
        data: The whole of Reason.rpcp (bytes).

    Returns:
        A dictionary of the records of the graintables (bytes, after the name and the magic
        number), by name.
    """
    records = {}
    # Each record is XWAV, its size and the length of its name, the name and the magic number.
    # A short name followed by the magic number tells a record from other bytes that read XWAV.
    for match in re.finditer(TAG, data):
        size, length = struct.unpack_from(">2I", data, match.end())
        name = data[match.end() + 8 :][:length]
        if length < 64 and data[match.end() + 8 + length :][:4] == MAGIC.to_bytes(4, "big"):
            start = match.end() + 12 + length
            records[name.decode("latin-1")] = data[start : match.end() + 4 + size]
    return records


def extended(data):
    """An 80-bit number, rounded to 32 bits as Reason does.

    Without the rounding, the grains of the Malstrom drift away from those that Reason plays.

    Args:
        data: The ten bytes of an 80-bit extended float, big-endian.

    Returns:
        The number as a Python float that holds a 32-bit float's value.
    """
    exponent, mantissa = struct.unpack(">HQ", data)
    sign = -1 if exponent >> 15 else 1
    value = sign * math.ldexp(mantissa, (exponent & 0x7FFF) - 16383 - 63)
    return struct.unpack("f", struct.pack("f", value))[0]


def read_graintable(record):
    """Return the settings of a graintable and its sound.

    Args:
        record: A record of a graintable, as find_records() gives it (bytes).

    Returns:
        A tuple of the Grains, with its 17 ranges filled in, and the sound as a ctypes array of
        16-bit samples, with MARGIN silent frames at the end.
    """
    grains = Grains(
        extended(record[0x100:0x10A]),
        extended(record[0x10A:0x114]),
        *struct.unpack(">3I", record[0x114:0x120]),
        extended(record[0x120:0x12A]),
    )
    for number in range(RANGES):
        row = record[HEAD + number * RANGE :][:RANGE]
        start, length, _, ratio, first, step, shift, speed, _ = struct.unpack(
            ">2I10s10s2I10s10sI", row[:60]
        )
        fade = struct.unpack(f">{FADES}h", row[60:])
        grains.ranges[number] = Range(
            start, length, extended(ratio), first, step, extended(shift), extended(speed)
        )
        grains.ranges[number].fade[: len(fade)] = fade
    place = HEAD + RANGES * RANGE
    frames = int.from_bytes(record[place : place + 4], "big")
    # The sound starts with four bytes that are the same in all graintables.
    sound = unpack(record[place + 8 :], frames, 1, BITS)  # as 24-bit numbers, hence the >> 8
    # A grain can read a little past the end.
    return grains, (ctypes.c_int16 * (frames + MARGIN))(*(value >> 8 for value in sound))
