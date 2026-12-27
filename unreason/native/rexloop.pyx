# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
"""Rendering the slices of a REX2 loop, as Reason does it, and the equaliser of a loop.

Used by rex.py.

A REX2 loop, made with ReCycle, is a recording cut into slices, so that the loop can follow any
tempo (see rex.py). Each slice is played on its own, and may last longer than it does in the loop.

A slice is played up to a turning point near its end. From there it goes back and forth between
that point and one about halfway, while it fades out.

The audio of a loop is mono, or stereo with left and right in turn, as whole numbers when it is
unpacked and as floats when it is rendered. The structures here have the same fields in the same
order as the ones that rex.py gets from native.settings.
"""

from libc.math cimport fmax, fmin
from libc.stdint cimport int32_t
from libc.stdlib cimport abs as int_abs
from libc.string cimport memset

from .parts cimport BLOCK, whole

__all__ = ["render_slice", "loop_eq"]

cdef enum:
    WINDOW = 400                            # frames searched for a turning point
    FARTHEST = 20000                        # frames between the turning points
    LEAD = 2                                # the first frames of a slice are lost

ctypedef struct Slice:
    double gain, attack, decay
    whole tail                              # frames after the slice
    whole shaped                            # whether the transient shaper is on
    double threshold, ratio, shaper_attack, shaper_decay

ctypedef struct LoopEq:
    double band_gain[2]
    double a[2]
    double b1[2]
    double b2[2]
    double low_in, low_b1, low_b2, high_in, high_b1, high_b2

# For native.settings, which makes the same structures for Python: an empty one of each, and its size.
cdef Slice _slice
cdef LoopEq _loop_eq
SETTINGS = {
    "Slice": (_slice, sizeof(Slice)),
    "LoopEq": (_loop_eq, sizeof(LoopEq)),
}


def _one_row(structure):
    """A ctypes structure as an array of one, which Cython checks against its own structure."""
    return (type(structure) * 1)(structure)


cdef inline long _frames_of(Py_ssize_t numbers, int channels) except -1:
    """The number of frames in a buffer of mono or stereo audio."""
    if channels < 1:
        raise ValueError("A loop has one channel or more")
    return numbers // channels


# ---- the slices ----

ctypedef struct Turns:
    long turn                               # the turning point near the end
    long back                               # the one about halfway
    double evening                          # the level at the far point, for that at the near one

ctypedef struct Envelopes:                  # of the slice, and of the transient shaper
    double level, shaper
    bint rising, shaper_rising
    double before, goal                     # the gain goes from one goal to the next in a block
    double limit                            # how fast it may go while it fades in, or 0

ctypedef struct Head:                       # where the slice is played
    long at
    bint forward, turned
    double fade, even                       # the fade out, and what evens out the two points


cdef inline long _peak_before(const int32_t *audio, long end, int channels) noexcept nogil:
    """The loudest frame of the window that ends at a frame. In a stereo loop only the left side
    counts."""
    cdef long best = end, i
    for i in range(end - 1, max(end - WINDOW, -1), -1):
        if int_abs(audio[i * channels]) > int_abs(audio[best * channels]):
            best = i
    return best


cdef inline double _shaper_gain(const Slice *s, double level) noexcept nogil:
    """The gain of the transient shaper. It has an envelope of its own, which starts with the
    slice and does not depend on how loud the sound is."""
    if not s.shaped:
        return 1
    return 1 / (1 - s.ratio + 2 * s.ratio * fmax(level, s.threshold) + 0.001)


cdef inline void _next_block(Envelopes *e, const Slice *s) noexcept nogil:
    """Move both envelopes on by a block, and set the gain that the block goes to."""
    e.limit = s.attack / fmax(s.gain, 1e-6) if e.rising else 0
    e.level = fmin(1, e.level + s.attack) if e.rising else e.level * s.decay
    e.rising = e.rising and e.level < 1
    if e.shaper_rising:
        e.shaper = fmin(1, e.shaper + s.shaper_attack)
    else:
        e.shaper = e.shaper * s.shaper_decay
    e.shaper_rising = e.shaper_rising and e.shaper < 1
    e.before = e.goal
    e.goal = e.level * _shaper_gain(s, e.shaper)


cdef inline void _move(Head *h, const Turns *turns, double fade_step,
                       double even_step) noexcept nogil:
    """Go on to the next frame, and back and forth once the slice has turned."""
    if h.turned:
        h.fade = fmax(0, h.fade - fade_step)
        h.even += even_step if h.forward else -even_step
    # The frame before the first turning point is played twice.
    if h.forward and h.at + 1 >= turns.turn:
        h.forward = False
        h.turned = True
    elif not h.forward and h.at <= turns.back:
        h.forward = True
        h.at += 1
    else:
        h.at += 1 if h.forward else -1


def render_slice(const int32_t[::1] audio, int channels, shape, float[::1] out):
    """Write a slice with the Slice shape into out, which holds the tail after the slice.

    Args:
        audio: The unpacked audio of the slice, as 24-bit whole numbers.
        channels: 1 for mono, 2 for stereo.
        shape: The Slice structure, with the gain, the envelope and the transient shaper.
        out: Where the slice is written, as long as the slice and its tail. Frames past the end
            of the audio stay silent.

    Raises:
        ValueError: When channels is less than 1.
    """
    cdef const Slice[::1] row = _one_row(shape)
    cdef const Slice *s = &row[0]
    cdef long frames = _frames_of(audio.shape[0], channels)
    cdef long out_frames = _frames_of(out.shape[0], channels)
    cdef const int32_t *source = &audio[0] if audio.shape[0] else NULL
    cdef Turns turns
    cdef double fade_step, even_step = 0, far
    cdef Envelopes e
    cdef Head h
    cdef double level, gain
    cdef long i, step
    cdef int c
    # The turning points. A short slice has none, and is played as it is.
    turns.turn = frames
    turns.back = 0
    turns.evening = 1
    if frames >= 3 * WINDOW:
        turns.turn = _peak_before(source, frames - WINDOW, channels)
        turns.back = _peak_before(source, turns.turn - min(turns.turn // 2, FARTHEST), channels)
        far = int_abs(source[turns.back * channels])
        if far > 0:
            turns.evening = int_abs(source[turns.turn * channels]) / far
    fade_step = 1 / fmax(1, <double>s.tail * turns.turn / frames + frames - turns.turn)
    if turns.turn > turns.back:
        even_step = (1 - turns.evening) / (turns.turn - turns.back)
    # The envelopes, of the slice and of the transient shaper, start with the slice.
    e.rising = s.attack > 0
    e.shaper_rising = s.shaper_attack > 0
    e.level = 0 if e.rising else 1
    e.shaper = 0 if e.shaper_rising else 1
    e.before = 0
    e.goal = e.level * _shaper_gain(s, e.shaper)
    e.limit = 0
    h.at = LEAD
    h.forward = True
    h.turned = False
    h.fade = h.even = 1
    for i in range(out_frames):
        if i % BLOCK == 0:
            _next_block(&e, s)
        # The gain of the envelopes at this frame of the block. While the sound fades in, it goes
        # at the speed of the attack and stops at the goal. That speed does not depend on the gain,
        # so a soft loop gets to the goal sooner.
        step = i % BLOCK
        if e.limit > 0 and e.goal - e.before < e.limit:
            level = fmin(e.goal, e.before + e.limit * step / BLOCK)
        else:
            level = e.before + (e.goal - e.before) * step / BLOCK
        gain = s.gain * level * h.fade * h.even
        for c in range(channels):
            out[i * channels + c] = source[h.at * channels + c] * gain if h.at < frames else 0
        _move(&h, &turns, fade_step, even_step)


# ---- the equaliser ----

ctypedef struct TwoBack:
    double one, two                         # the last value of a filter, and the one before


cdef inline void _remember(TwoBack *past, double x) noexcept nogil:
    """Keep a new value, and the one before it."""
    past.two = past.one
    past.one = x


def loop_eq(float[::1] sound, int channels, eq):
    """Two bands, a low cut and a high cut, with the LoopEq eq.

    The sound is changed in place, each channel on its own.

    Args:
        sound: The rendered audio, as floats, with left and right in turn if it is stereo.
        channels: 1 for mono, 2 for stereo.
        eq: The LoopEq structure, with the numbers of the filters.

    Raises:
        ValueError: When channels is less than 1.
    """
    cdef const LoopEq[::1] row = _one_row(eq)
    cdef const LoopEq *s = &row[0]
    cdef long frames = _frames_of(sound.shape[0], channels), i
    cdef TwoBack sound_in, low, high
    cdef TwoBack bands[2]
    cdef double x, total, y, v
    cdef int c, k
    for c in range(channels):
        memset(&sound_in, 0, sizeof(sound_in))
        memset(bands, 0, sizeof(bands))
        memset(&low, 0, sizeof(low))
        memset(&high, 0, sizeof(high))
        for i in range(frames):
            x = sound[i * channels + c]
            total = x
            # The two bands are added to the sound, and the sum goes through the low and high cut.
            for k in range(2):
                y = (x - sound_in.two) * s.a[k] + bands[k].one * s.b1[k] - bands[k].two * s.b2[k]
                _remember(&bands[k], y)
                total += y * s.band_gain[k]
            _remember(&sound_in, x)
            v = total * s.low_in + low.one * s.low_b1 - low.two * s.low_b2
            y = ((v - 2 * low.one + low.two) * s.high_in
                 + high.one * s.high_b1 - high.two * s.high_b2)
            _remember(&low, v)
            _remember(&high, y)
            sound[i * channels + c] = y
