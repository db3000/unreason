# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
"""A gain that follows a curve, and the equalizer of the mixer.

Used by render/mixer.py, and follow_gain for panel.py and rv7000.py.

Both change a Stereo in place, from its first frame to its last. Adding sounds together is done
by the methods of Stereo, in buffers.pyx.

The equalizer of a channel is two shelves. A shelf turns everything below a corner frequency, for
the bass, or above one, for the treble, up or down by about the same amount.
"""

from libc.math cimport fmax

from .buffers cimport Stereo
from .parts cimport BLOCK, Smooth, aim, follow, whole

__all__ = ["follow_gain", "mixer_eq"]


def follow_gain(Stereo sound, long first, long last, const float[::1] gains not None):
    """Give a sound a gain that gets from the number of one block to that of the next within
    the block.

    The curve has a number more than the sound has blocks.

    Args:
        sound: The Stereo, which is changed in place.
        first: The first frame to change.
        last: The end, which is not changed.
        gains: The curve, with a gain for the start of every block.

    Raises:
        ValueError: When the curve is too short for the frames.
    """
    cdef float[:, ::1] frames = sound.frames
    cdef float here, after, gain
    cdef long i
    cdef int c
    if (last - 1) // BLOCK + 1 >= gains.shape[0] and last > first:
        raise ValueError(f"A curve of {gains.shape[0]} numbers for {last} frames")
    for i in range(first, last):
        here = gains[i // BLOCK]
        after = gains[i // BLOCK + 1]
        gain = here + (after - here) * (i % BLOCK) / BLOCK     # all in floats
        for c in range(2):
            frames[i, c] *= gain


# ---- Mixer EQ: a bass and a treble shelf, each a first-order filter ----

# The knobs go from -0.9 to 0.9. The poles are where the filters stand with both at 0.
ctypedef struct MixerEq:
    double start
    whole on
    double bass, treble, low_pole, high_pole

# For native.settings, which makes the same structure for Python: an empty one, and its size.
cdef MixerEq _mixer_eq
SETTINGS = {"MixerEq": (_mixer_eq, sizeof(MixerEq))}

cdef enum:
    READ_KNOBS = 5                          # the block among each eight in which they are read

ctypedef struct Shelves:
    double zero, pole                       # of the bass
    double high_zero, high_pole             # of the treble
    double gain                             # that keeps the treble at the same level

ctypedef struct ShelfState:
    double x                                # the last input
    double y                                # what came out of the bass
    double out                              # what came out of the treble


cdef inline const MixerEq *_settings_at(const MixerEq *row, long t) noexcept nogil:
    """The row that counts at a frame, looking from a row on."""
    while t >= row[1].start:
        row += 1
    return row


def mixer_eq(Stereo sound, long first, long last, const MixerEq[::1] rows):
    """The bass and the treble of a channel.

    The knobs glide to where they are turned, and the sound passes as it is while the switch is
    off.

    Args:
        sound: The Stereo, which is changed in place.
        first: The first frame to change.
        last: The end, which is not changed.
        rows: The MixerEq settings, each with the frame from which it counts, and a last row
            that is never reached.
    """
    cdef float[:, ::1] frames = sound.frames
    cdef const MixerEq *s = _settings_at(&rows[0], first)
    cdef Smooth bass, treble
    cdef ShelfState past[2]                 # for each side
    cdef Shelves f
    cdef ShelfState *z
    cdef double by, more, x, y, out
    cdef long t, i
    cdef int c
    bass.now = bass.target = s.bass
    treble.now = treble.target = s.treble
    bass.keep = treble.keep = 0
    for c in range(2):
        past[c].x = past[c].y = past[c].out = 0
    t = first
    while t < last:  # a block at a time
        s = _settings_at(s, t)
        if t // BLOCK % 8 == READ_KNOBS:
            aim(&bass, s.bass, 0.2)
            aim(&treble, s.treble, 0.2)
        follow(&bass, 2)
        follow(&treble, 2)
        if s.on:
            # Where the filters stand for the knobs. A boost moves the pole of the bass and the
            # zero of the treble, and a cut the others.
            by = bass.now * (1 - s.low_pole)
            more = treble.now * (1 - s.high_pole)
            f.zero = s.low_pole + fmax(-by, 0)
            f.pole = s.low_pole + fmax(by, 0)
            f.high_zero = s.high_pole + fmax(more, 0)
            f.high_pole = s.high_pole + fmax(-more, 0)
            f.gain = (1 - f.high_pole) / (1 - f.high_zero)
            for c in range(2):
                z = &past[c]
                for i in range(t, min(t + BLOCK, last)):
                    x = frames[i, c]            # through both shelves
                    y = x - f.zero * z.x + f.pole * z.y
                    out = y - f.high_zero * z.y + f.high_pole * z.out
                    z.x = x
                    z.y = y
                    z.out = out
                    frames[i, c] = out * f.gain
        t += BLOCK
