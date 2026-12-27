# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
"""The RV-7 reverb.

Used by render/effects/reverb.py.

The ten algorithms are built from delay lines in six different ways. A line that is used as a
diffuser lets every pitch through at the same level. The lines keep floats, and what comes out of
them is worked on as doubles.

The RV-7 is the smaller of Reason's two reverbs, a half-rack effect: one of the effects of half
the height of a full device. A diffuser is what is also called an all-pass filter: a delay line
that takes a share of what comes out of it from what goes in, and adds the same share of what
goes in to what comes out. An echo here is a delay line that feeds back on itself through a
one-pole low-pass filter.
"""

from libc.stdlib cimport calloc, free
from libc.string cimport memcmp, memset

from .buffers cimport LEFT, RIGHT, Stereo
from .parts cimport whole

__all__ = ["reverb"]

cdef enum:
    LINES = 12                              # delay lines at most, which the gated algorithm uses

# How the lines are connected. The ten algorithms of reverb.py use these six.
cdef enum Plan:
    HALL, HALL_2, ECHOES, LARGE_HALL, LARGE_ROOM, GATED


# The settings from a frame on, a row of the table that knobs.py makes.
ctypedef struct Reverb:
    double start                            # the frame from which the row counts
    whole plan
    whole length[LINES]                     # frames in each line
    double input                            # the gain of the sum of left and right
    double diffusion[LINES]                 # how much each line diffuses
    double keep, feedback, damping, dry, wet  # keep, damping: what low-passes keep

# For native.settings, which makes the same structure for Python: an empty one, and its size.
cdef Reverb _reverb
SETTINGS = {"Reverb": (_reverb, sizeof(Reverb))}


cdef inline const Reverb *_settings_at(const Reverb *row, long t) noexcept nogil:
    """The row that counts at a frame, looking from a row on.

    The last row of a table starts at infinity, so the search always ends.
    """
    while t >= row[1].start:
        row += 1
    return row


# A delay line of one more float than its length, and a place in it that goes round.
ctypedef struct Line:
    float *data
    long length, at
    double amount                           # how much it diffuses
    double low                              # for an echo, what it has kept of the sound


cdef inline float *_slot_of(Line *l) noexcept nogil:
    """Where the oldest value is, and the next one goes."""
    return &l.data[l.at]


cdef inline void _step_line(Line *l) noexcept nogil:
    """Move the place in a line on by one, back to the start after its last float."""
    l.at = 0 if l.at + 1 > l.length else l.at + 1


cdef inline double _hold_back(Line *l, double x) noexcept nogil:
    """A plain delay: put a value in, and take the oldest one out."""
    cdef float *slot = _slot_of(l)
    cdef float oldest = slot[0]
    slot[0] = x
    _step_line(l)
    return oldest


cdef inline double _diffuse_with(Line *l, double x, double late) noexcept nogil:
    """Run a sound through a diffuser that has other lines in its loop, where late is what those
    lines made of the oldest value.
    """
    cdef double v = x - l.amount * late
    _slot_of(l)[0] = v
    _step_line(l)
    return late + l.amount * v


cdef inline double _diffuse(Line *l, double x) noexcept nogil:
    """Run a sound through a diffuser."""
    return _diffuse_with(l, x, _slot_of(l)[0])


cdef int _set_up(Line *lines, const Reverb *s) except -1:
    """Make empty lines for the algorithm and the size of a row."""
    cdef int k
    for k in range(LINES):
        free(lines[k].data)
        lines[k].data = <float *>calloc(s.length[k] + 1, sizeof(float))
        if lines[k].data == NULL:
            raise MemoryError()
        lines[k].length = s.length[k]
        lines[k].at = 0
        lines[k].amount = s.diffusion[k]
        lines[k].low = 0
    return 0


cdef inline double _diffuse_all(Line *lines, int start, int end, double x) noexcept nogil:
    """Through the diffusers from one line to the one before an end, one after the other."""
    cdef int k
    for k in range(start, end):
        x = _diffuse(&lines[k], x)
    return x


cdef inline double _echoes(Line *lines, int start, int end, double x, double keep,
                           double feedback) noexcept nogil:
    """The sum of the echoes from one line to the one before an end, which all hear the same."""
    cdef double total = 0, out
    cdef float *slot
    cdef Line *l
    cdef int k
    for k in range(start, end):
        # An echo that loses treble each time around. low is the state of a one-pole low-pass
        # on what the line puts out, and keep here is the leak of reverb, 1 - Reverb.keep.
        l = &lines[k]
        slot = _slot_of(l)
        out = l.low * keep
        l.low += slot[0] - out
        slot[0] = feedback * out + x
        _step_line(l)
        total += out
    return total


def reverb(Stereo sound, long first, long last, const Reverb[::1] rows):
    """Put reverb on a stretch of a sound, in place.

    Both sides are summed into the reverb, which puts out a left and a right of its own.

    Args:
        sound: The Stereo, which is changed.
        first: The first frame of the stretch.
        last: The frame after the stretch.
        rows: The table of settings, as Knobs.table makes it, whose last row starts at infinity.
    """
    cdef float[:, ::1] frames = sound.frames
    cdef const Reverb *s = _settings_at(&rows[0], first)
    cdef const Reverb *before
    cdef Line lines[LINES]
    cdef double loop[4]                     # the end that is fed back to the start, in turns
    cdef double damped = 0, leak, back, in_l, in_r, x, left, right, late
    cdef double *around
    cdef long i
    cdef int k
    memset(lines, 0, sizeof(lines))
    memset(loop, 0, sizeof(loop))
    try:
        _set_up(lines, s)
        for i in range(first, last):
            before = s
            s = _settings_at(s, i)
            # Another algorithm or size starts with empty lines.
            if before.plan != s.plan or memcmp(before.length, s.length, sizeof(s.length)):
                _set_up(lines, s)
            leak = 1 - s.keep
            back = -0.6 - 0.4 * s.feedback  # the echoes feed back with a gain from -0.6 to -1
            in_l = frames[i, LEFT]
            in_r = frames[i, RIGHT]
            x = (in_l + in_r) * s.input
            left = right = 0
            # What was fed back four frames ago, and the place for what is fed back now.
            around = &loop[i % 4]
            # These three feed their end back to their start, through a low-pass filter.
            if ECHOES <= s.plan <= LARGE_ROOM:
                damped = (x + around[0] * s.feedback) * leak + damped * s.keep
                x = damped
            if s.plan == HALL:
                damped = x * 0.3 * (1 - s.damping) + damped * s.damping
                x = _diffuse_all(lines, 0, 4, damped)
                left = _echoes(lines, 4, 8, x, leak, back)
                right = _echoes(lines, 8, 12, x, leak, back)
            elif s.plan == HALL_2:
                x *= 0.3
                left = _echoes(lines, 0, 4, x, leak, back)
                x = _diffuse_all(lines, 4, 6, left + x)
                left = _diffuse_all(lines, 7, 9, _hold_back(&lines[6], x))
                right = _diffuse_all(lines, 9, 11, x)
            elif s.plan == ECHOES:
                x = _diffuse(&lines[0], x)
                left = _diffuse(&lines[1], x)
                right = _diffuse(&lines[2], x)
                around[0] = _hold_back(&lines[3], right)
            elif s.plan == LARGE_HALL:
                x = _diffuse_all(lines, 0, 3, x)
                x = _diffuse_with(&lines[4], x, _diffuse(&lines[3], _slot_of(&lines[4])[0]))
                late = _slot_of(&lines[7])[0]
                left = _diffuse_all(lines, 5, 7, late)
                x = _diffuse_with(&lines[7], x, left)
                around[0] = _hold_back(&lines[8], x)
                right = 0.8 * around[0] + 0.6 * late
            elif s.plan == LARGE_ROOM:
                x = _diffuse_with(&lines[3], x, _diffuse_all(lines, 0, 3, _slot_of(&lines[3])[0]))
                late = _slot_of(&lines[7])[0]
                left = _diffuse_all(lines, 5, 7, late)
                x = _diffuse_with(&lines[7], x, left)
                around[0] = _hold_back(&lines[8], x)
                right = 0.7 * around[0] + 0.4 * late
            elif s.plan == GATED:
                damped = x * (1 - s.damping) + damped * s.damping
                x = _hold_back(&lines[7], _diffuse_all(lines, 0, 7, damped))
                left = _diffuse_all(lines, 8, 10, x)
                right = _diffuse_all(lines, 10, 12, x)
            frames[i, LEFT] = in_l * s.dry + left * s.wet
            frames[i, RIGHT] = in_r * s.dry + right * s.wet
    finally:
        for k in range(LINES):
            free(lines[k].data)
