# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
"""The MClass devices of Reason 3: equalizer, compressor, maximizer and stereo imager.

Used by render/effects/mclass.py.

Each one changes a Stereo in place, from its first frame to its last. The two sides of a sound do
not touch each other, except in the imager. The settings come as rows, as for the half-rack
effects, and the structures here are the ones that effects/mclass.py fills in.

MClass is the set of mastering effects of Reason 3 (see render/effects/mclass.py). A row of the
settings counts from the frame in its start, and the last row is never reached.
"""

from libc.math cimport exp, fabs, fmax
from libc.string cimport memset

from .buffers cimport LEFT, RIGHT, Stereo
from .parts cimport BLOCK, Smooth, aim, clamp, follow, whole

__all__ = ["shelf", "low_cut", "bell", "squeeze", "maximize", "widen_bands"]



ctypedef struct Shelf:
    double start, speed, damping, low, high

ctypedef struct LowCut:
    double start, speed, damping
    whole on

ctypedef struct Bell:
    double start, b1, b2, gain

ctypedef struct Squeeze:
    double start, input, output, threshold, slope
    double attack, release                  # in seconds
    double rate
    whole soft, listen, adapt

ctypedef struct Maximizer:
    double start, input, output
    whole limiter, automatic, clip
    whole ahead                             # frames that the limiter looks ahead, or 0
    double ceiling, attack, release, amount, rate

ctypedef struct Imager:
    double start, b1, b2, low_width, high_width
    whole solo                              # 0 for both bands, 1 for the low, 2 for the high one
    whole apart                             # the band that goes to the separate output

# For native.settings, which makes the same structures for Python: an empty one of each, and its
# size.
cdef Shelf _shelf
cdef LowCut _low_cut
cdef Bell _bell
cdef Squeeze _squeeze
cdef Maximizer _maximizer
cdef Imager _imager
SETTINGS = {
    "Shelf": (_shelf, sizeof(Shelf)),
    "LowCut": (_low_cut, sizeof(LowCut)),
    "Bell": (_bell, sizeof(Bell)),
    "Squeeze": (_squeeze, sizeof(Squeeze)),
    "Maximizer": (_maximizer, sizeof(Maximizer)),
    "Imager": (_imager, sizeof(Imager)),
}

ctypedef fused Settings:
    Shelf
    LowCut
    Bell
    Squeeze
    Maximizer
    Imager


cdef inline const Settings *_settings_at(const Settings *row, long t) noexcept nogil:
    """The row that counts at a frame, looking from a row on."""
    while t >= row[1].start:
        row += 1
    return row


cdef inline double _pace(double seconds, double rate) noexcept nogil:
    """How much of the way to a goal is left after a frame, if 1% is left after some seconds."""
    return 1 - exp(-4.6 / (seconds * rate))


cdef inline double _on_its_way(double goal, double now, double up, double down) noexcept nogil:
    """A step towards a goal, at one pace going up and another going down."""
    return (goal - now) * (up if goal > now else down)


cdef inline double _more_release(double slower, double leak, double over, double by) noexcept nogil:
    """How much longer the release of a compressor gets for a sound that stays loud."""
    return clamp((slower * (1 - leak) * (1 - leak) - over) * by, 0, 0.3)


# ---- Equalizer: a low cut, two bells and two shelves, whose numbers move slowly ----

# A number that goes a sixteenth of the way to its goal in every block, in a straight line.
ctypedef struct Drift:
    double base, now, step


cdef inline Drift _settled(double x) noexcept nogil:
    """A number that stands at x and does not move."""
    cdef Drift d
    d.base = d.now = x
    d.step = 0
    return d


cdef inline void _next_block(Drift *d, double goal) noexcept nogil:
    """Go a sixteenth of the way to a goal in the coming block."""
    d.base += (goal - d.base) / 16
    d.now = d.base
    d.step = (goal - d.base) / 16 / BLOCK


cdef inline void _drift(Drift *d) noexcept nogil:
    """Take the step of a frame."""
    d.now += d.step


# The state of a filter of two poles, for each side: its low and its band part.
ctypedef struct TwoPoles:
    double low[2]
    double band[2]


cdef inline double _high_part(TwoPoles *f, int side, double x, double speed,
                              double damping) noexcept nogil:
    """Take a value in, and give the high part of it. The low part is left in the state."""
    cdef double high
    f.low[side] += speed * f.band[side]
    high = x - f.low[side] - damping * f.band[side]
    f.band[side] += speed * high
    return high


def shelf(Stereo sound, long first, long last, const Shelf[::1] rows):
    """Two poles, whose state is a low and a band part. A shelf adds one of its outputs.

    The low part and the high part are added to the sound, each with its own gain.

    Args:
        sound: The Stereo that is changed.
        first: The first frame that is changed.
        last: The frame after the last one that is changed.
        rows: The settings, a row for each change.
    """
    cdef float[:, ::1] frames = sound.frames
    cdef const Shelf *s = _settings_at(&rows[0], first)
    cdef Drift speed = _settled(s.speed), damping = _settled(s.damping)
    cdef Drift low_gain = _settled(s.low), high_gain = _settled(s.high)
    cdef TwoPoles f
    cdef double high
    cdef long i
    cdef int c
    f.low[0] = f.low[1] = f.band[0] = f.band[1] = 0
    for i in range(first, last):
        if i % BLOCK == 0:
            s = _settings_at(s, i)
            _next_block(&speed, s.speed)
            _next_block(&damping, s.damping)
            _next_block(&low_gain, s.low)
            _next_block(&high_gain, s.high)
        for c in range(2):
            high = _high_part(&f, c, frames[i, c], speed.now, damping.now)
            frames[i, c] += f.low[c] * low_gain.now + high * high_gain.now
        _drift(&speed)
        _drift(&damping)
        _drift(&low_gain)
        _drift(&high_gain)


def low_cut(Stereo sound, long first, long last, const LowCut[::1] rows):
    """The high part of such a filter. It has a switch only, and waits when off.

    Args:
        sound: The Stereo that is changed.
        first: The first frame that is changed.
        last: The frame after the last one that is changed.
        rows: The settings, a row for each change.
    """
    cdef float[:, ::1] frames = sound.frames
    cdef const LowCut *s = &rows[0]
    cdef TwoPoles f
    cdef long i
    cdef int c
    f.low[0] = f.low[1] = f.band[0] = f.band[1] = 0
    for i in range(first, last):
        s = _settings_at(s, i)
        if s.on:
            for c in range(2):
                frames[i, c] = _high_part(&f, c, frames[i, c], s.speed, s.damping)


def bell(Stereo sound, long first, long last, const Bell[::1] rows):
    """A parametric band: a filter of two poles around a frequency, whose output is added.

    Args:
        sound: The Stereo that is changed.
        first: The first frame that is changed.
        last: The frame after the last one that is changed.
        rows: The settings, a row for each change.
    """
    cdef float[:, ::1] frames = sound.frames
    cdef const Bell *s = _settings_at(&rows[0], first)
    cdef Drift b1 = _settled(s.b1), b2 = _settled(s.b2), gain = _settled(s.gain)
    cdef double past[2][2]                  # for each side, its last two values
    cdef double y
    cdef double *z
    cdef long i
    cdef int c
    memset(past, 0, sizeof(past))
    for i in range(first, last):
        if i % BLOCK == 0:
            s = _settings_at(s, i)
            _next_block(&b1, s.b1)
            _next_block(&b2, s.b2)
            _next_block(&gain, s.gain)
        for c in range(2):
            z = past[c]
            y = frames[i, c] * gain.now + b1.now * z[0] - b2.now * z[1]
            frames[i, c] += y - z[1]
            z[1] = z[0]
            z[0] = y
        _drift(&b1)
        _drift(&b2)
        _drift(&gain)


# ---- Compressor ----

def squeeze(Stereo sound, long first, long last, const Squeeze[::1] rows, Stereo side_chain,
            float[::1] reduction=None):
    """The side chain is the sound that the compressor listens to.

    Each side listens to two frames at a time, and changes both. The reduction is a curve with a
    number for every block, which is filled in, or None.

    Args:
        sound: The Stereo that is changed.
        first: The first frame that is changed.
        last: The frame after the last one that is changed.
        rows: The settings, a row for each change.
        side_chain: The Stereo that the compressor listens to, which may be a copy of the sound.
        reduction: A curve for how much of the gain is taken away, from the left side, or None.
            Defaults to None.
    """
    cdef float[:, ::1] frames = sound.frames
    cdef float[:, ::1] heard = side_chain.frames
    cdef const Squeeze *s
    cdef double leak = exp(-10 / rows[0].rate)
    cdef double gain, slow, slower, attack, release, x, over, goal
    cdef long n
    cdef int c, k
    for c in range(2):
        s = &rows[0]
        gain, slow, slower, attack, release = 1, 0, 0, 0, 0
        for n in range(first, last, 2):     # two frames at a time
            if n % BLOCK == 0:
                s = _settings_at(s, n)
                attack = _pace(s.attack, s.rate)
                if reduction is not None and c == LEFT:
                    reduction[n // BLOCK] = 1 - gain / (s.input * s.output)
                release = _pace(s.release + (_more_release(slower, leak, 0.1, 0.3)
                                             if s.adapt else 0), s.rate)
            x = (fabs(<double>heard[n, c]) + fabs(<double>heard[n + 1, c])) / 2 * s.input
            slow = slow * leak + x
            slower = slower * leak + slow
            over = (x - s.threshold) * s.slope
            goal = 1
            if over >= 0:
                goal = 1 / (over + 1) if s.soft else (over + s.threshold) / x
            goal *= s.input * s.output
            for k in range(2):
                gain += _on_its_way(goal, gain, release, attack)
                frames[n + k, c] = heard[n + k, c] if s.listen else frames[n + k, c] * gain


# ---- Maximizer ----

cdef enum:
    FARTHEST_AHEAD = 512                    # frames that the limiter can look ahead
    READ_KNOBS = 5                          # the block of eight in which the knobs are read


cdef inline double _bowl(double x) noexcept nogil:
    """A straight line with round corners comes from the difference of two of these."""
    return fabs(x) + 1.5 if fabs(x) > 1 else x * x / 2 + 2


# A gain that a knob sets, which glides from frame to frame within a block.
ctypedef struct Gliding:
    Smooth knob
    double now, step


cdef inline void _start_gliding(Gliding *g, double value) noexcept nogil:
    g.knob.now = g.knob.target = value
    g.knob.keep = 0
    g.now = g.step = 0


cdef inline void _glide_block(Gliding *g) noexcept nogil:
    """Let the knob take its step of a block, which the gain takes in steps of a frame."""
    g.now = g.knob.now
    follow(&g.knob, 2)
    g.step = (g.knob.now - g.now) / BLOCK


# The frames that a limiter has not let out yet, in a circle.
ctypedef struct LookAhead:
    float late[FARTHEST_AHEAD + 1]
    int at


cdef inline double _look_ahead(LookAhead *a, int ahead, double *x) noexcept nogil:
    """Put a value in, and take the one from some frames ago out. Gives what is in the middle."""
    cdef double now = x[0]
    cdef int middle = a.at - ahead // 2
    x[0] = a.late[a.at]
    a.late[a.at] = now
    middle = middle + ahead if middle < 0 else middle
    a.at = 0 if a.at + 1 > ahead else a.at + 1
    return a.late[middle]


def maximize(Stereo sound, long first, long last, const Maximizer[::1] rows):
    """The maximizer: a gain in, a limiter that may look ahead, a gain out and a soft clip.

    The gains in and out follow their knobs slowly, and the knobs are read in one block of eight.

    Args:
        sound: The Stereo that is changed.
        first: The first frame that is changed.
        last: The frame after the last one that is changed.
        rows: The settings, a row for each change.
    """
    cdef float[:, ::1] frames = sound.frames
    cdef const Maximizer *s
    cdef double fall = _pace(0.08, rows[0].rate), leak = exp(-10 / rows[0].rate)
    cdef Gliding input, output
    cdef LookAhead delayed
    cdef double gain, level, slow, slower, release, x, loud, goal
    cdef long i
    cdef int c, ahead
    for c in range(2):
        s = &rows[0]
        _start_gliding(&input, s.input)
        _start_gliding(&output, s.output)
        memset(&delayed, 0, sizeof(delayed))
        gain, level, slow, slower, release = 1, 0, 0, 0, 0
        for i in range(first, last):
            ahead = s.ahead
            if i % BLOCK == 0:
                s = _settings_at(s, i)
                if i // BLOCK % 8 == READ_KNOBS:
                    aim(&input.knob, s.input, 0.2)
                    aim(&output.knob, s.output, 0.2)
                _glide_block(&input)
                _glide_block(&output)
            x = frames[i, c] * input.now
            input.now += input.step
            if s.limiter:
                if i % BLOCK == 0:
                    release = _pace(s.release + (_more_release(slower, leak, 0.4, 0.4)
                                                 if s.automatic else 0), s.rate)
                loud = fabs(x)
                if s.automatic:
                    slow = slow * leak + loud
                    slower = slower * leak + slow
                if ahead:
                    loud = fmax(loud, fabs(_look_ahead(&delayed, ahead, &x)))
                level = loud if loud > level else level + (loud - level) * fall
                goal = 1 if level < s.ceiling else s.ceiling / level
                gain += _on_its_way(goal, gain, release, _pace(s.attack, s.rate))
                x *= gain * output.now
            output.now += output.step
            if s.clip:
                x = (_bowl(x + s.amount) - _bowl(x - s.amount)) * 0.49 / s.amount
            frames[i, c] = x


# ---- Stereo Imager ----

cdef inline void _widen(const double into[2], double width, double out[2]) noexcept nogil:
    """With a width above zero the difference of the sides gets louder, below it they get mixed."""
    cdef double half = width / 2
    cdef int c
    for c in range(2):
        if width > 0:
            out[c] = into[c] * (1 - half) + (into[c] - into[1 - c]) * width
        else:
            out[c] = into[c] * (1 + half) - into[1 - c] * half


def widen_bands(Stereo sound, long first, long last, const Imager[::1] rows,
                Stereo separate=None):
    """The band that goes to the separate output is put into that Stereo, if there is one.

    The sound is split into a low band and the rest, and each is made narrower or wider.

    Args:
        sound: The Stereo that is changed.
        first: The first frame that is changed.
        last: The frame after the last one that is changed.
        rows: The settings, a row for each change.
        separate: The Stereo for the separate output, or None. Defaults to None.
    """
    cdef float[:, ::1] frames = sound.frames
    cdef float[:, ::1] other = separate.frames if separate is not None else None
    cdef const Imager *s = &rows[0]
    cdef double y1[2]                       # for each side, the last two values of the low part
    cdef double y2[2]
    cdef double low[2]
    cdef double rest[2]
    cdef double bands[2][2]                 # the low and the high band, for each side
    cdef long i
    cdef int c
    y1[0] = y1[1] = y2[0] = y2[1] = 0
    for i in range(first, last):
        s = _settings_at(s, i)
        for c in range(2):
            low[c] = frames[i, c] * (1 - s.b1 + s.b2) + y1[c] * s.b1 - y2[c] * s.b2
            y2[c] = y1[c]
            y1[c] = low[c]
            rest[c] = frames[i, c] - low[c]
        _widen(low, s.low_width, bands[0])
        _widen(rest, s.high_width, bands[1])
        for c in range(2):
            if other is not None:
                other[i, c] = bands[s.apart][c]
            frames[i, c] = bands[0][c] + bands[1][c] if s.solo == 0 else bands[s.solo == 2][c]
