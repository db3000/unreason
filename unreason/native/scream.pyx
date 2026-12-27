# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
"""The Scream 4: ten kinds of distortion, an equalizer with three bands, and a body that rings
like a box.

Used by render/effects/scream.py.

It works a block at a time, and on each side by itself. The three parts can be switched, and fade
in and out. The structures of settings here are the ones that effects/scream.py fills in.

The Scream 4 is Reason's distortion effect, and Reason calls its three parts damage, cut and body.
"""

cimport cython
from libc.math cimport cos, fabs, fmax, fmin, rint
from libc.string cimport memcpy, memset

from .buffers cimport Stereo
from .parts cimport BLOCK, Smooth, aim, as_float, follow, whole

__all__ = ["scream"]

cdef enum Damage:
    OVERDRIVE, DISTORTION, FUZZ, TUBE, TAPE, FEEDBACK, MODULATE, WARP, DIGITAL, SCREAM

cdef enum:
    ECHO = 512                              # floats in the line of the body, and of the feedback
    SHORT_ECHO = 128                        # in the diffusers of the body
    READ_KNOBS = 6                          # the block of eight in which the knobs are read
    FADE = 10                               # readings of the knobs for another type

cdef double SPEED = 0.2                     # of all knobs but the master level
cdef double WIDTHS[3]                       # of the three bands of the equalizer
WIDTHS[:] = [0.018, 0.14, 1.4]


# The shape of a body: what goes around, how much the two diffusers diffuse, how loud they are,
# and the lengths of the diffusers and the echo.
ctypedef struct Shape:
    double loss, first, second, by_second, by_first
    double delay[3]

ctypedef struct Scream:
    double start
    whole damage, type                      # whether there is damage, and its kind
    double drive, p1, p2
    double tone_b1, tone_b2, tone_gain      # a low pass, for the types that have one
    whole cut                               # whether the equalizer is on
    double cuts[3]                          # how much its bands add
    whole body                              # whether the body is on
    double resonance, scale, automatic
    Shape shape                             # of the body
    double master, sample_rate
    whole mono

# For native.settings, which makes the same structures for Python: an empty one of each, and its
# size.
cdef Shape _shape
cdef Scream _scream
SETTINGS = {"Shape": (_shape, sizeof(Shape)), "Scream": (_scream, sizeof(Scream))}


cdef inline const Scream *_settings_at(const Scream *row, long t) noexcept nogil:
    """The row that counts at a frame, looking from a row on."""
    while t >= row[1].start:
        row += 1
    return row


# ---- the damage ----

# A peak, from two poles.
ctypedef struct Band:
    double b1, b2, gain

# What each type of damage remembers. Most use only some of it.
ctypedef struct Ruin:
    double high                             # a leaky sum of the input, for _differ()
    double r[2]                             # the low peak
    double s[2]                             # the middle peak
    double tone[2][2]                       # two low passes in a row
    double amount, slow, band, env, last, left_over
    long count
    int at
    float line[ECHO]


cdef inline Band _peak(double w, double q, double gain) noexcept nogil:
    """The fixed peaks in overdrive, distortion and fuzz."""
    cdef double beta = (q - w / 2) / (2 * q + w)
    cdef Band b
    b.b1 = 2 * cos(w) * (beta + 0.5)
    b.b2 = 2 * beta
    b.gain = (0.5 - beta) * gain
    return b


cdef inline double _ring_out(const Band *b, double state[2], double x) noexcept nogil:
    """One value through a peak, which keeps the two values before in state."""
    cdef double y = x + b.b1 * state[0] - b.b2 * state[1]
    cdef double out = y - state[1]
    state[1] = state[0]
    state[0] = y
    return out * b.gain


cdef inline double _tone(const Scream *s, double state[2], double x) noexcept nogil:
    """The low pass of a row."""
    cdef double y = s.tone_gain * x + s.tone_b1 * state[0] - s.tone_b2 * state[1]
    state[1] = state[0]
    state[0] = y
    return y


cdef inline double _two_tones(const Scream *s, Ruin *d, double x) noexcept nogil:
    """Through the low pass twice."""
    return _tone(s, d.tone[1], _tone(s, d.tone[0], x))


cdef inline double _within(double x, double most) noexcept nogil:
    """A value cut off at most on either side of 0."""
    return -most if x < -most else most if x > most else x


cdef inline double _squash(double x, double knee) noexcept nogil:
    """A soft limit, which keeps a value between -1 and 1 and bends it less, the larger the knee."""
    return x / (fabs(x) + knee)


cdef inline double _differ(Ruin *d, double x, double keep) noexcept nogil:
    """What is left of a sound without its lowest part, as the difference of a leaky sum."""
    cdef double before = d.high
    d.high = before * keep + x
    return d.high - before


cdef inline double _hump(double x) noexcept nogil:
    """A hump that lets a sound through best around a quarter turn."""
    x = _within(x, 0.25) + 0.25
    x *= x
    return ((61.57175446 - 61.00111008 * x) * x - 19.58936882) * x + 0.998714


cdef inline void _follow_level(Ruin *d, double y, double up, double down) noexcept nogil:
    """The envelope of some types, which rises at one pace and falls at another."""
    d.env += (fabs(y) - d.env) * (up if fabs(y) > d.env else down)


cdef inline double _resonate(Ruin *d, double x, double b, double damping) noexcept nogil:
    """A filter whose low part is slow, and whose band part it gives."""
    d.slow += b * d.band
    d.band += b * (x - d.slow - damping * d.band)
    return d.band


cdef inline void _start_damage(Ruin *d, int type) noexcept nogil:
    """Forget what a type of damage remembers, and set it up as that type starts."""
    memset(d, 0, sizeof(Ruin))
    d.amount = type == OVERDRIVE
    d.env = 0 if type == FEEDBACK else 10 if type == MODULATE else 1


# ---- the body ----

# Two diffusers and an echo in a circle, with lines of floats.
ctypedef struct Body:
    float a[SHORT_ECHO]
    float b[SHORT_ECHO]
    float c[ECHO]
    double low
    double delay[3]
    int at


cdef inline double _late(const float *line, int size, int at, double delay) noexcept nogil:
    """A line some way back, between two of its floats."""
    cdef int whole = <int>delay
    cdef double part = delay - whole
    return line[(at - whole) & (size - 1)] * (1 - part) + line[(at - whole - 1) & (size - 1)] * part


cdef inline double _all_pass(float *line, int at, double delay, double amount,
                             double x) noexcept nogil:
    """One value through a diffuser of the body, an all-pass filter on a short line."""
    cdef double old = _late(line, SHORT_ECHO, at, delay)
    cdef double y = x - old * amount
    line[at & (SHORT_ECHO - 1)] = y
    return y * amount + old


# ---- what moves slowly after a knob was turned ----

ctypedef struct Moving:
    Smooth drive, p1, p2, master
    Smooth cuts[3]
    Smooth scale, resonance


cdef inline void _settle(Smooth *s) noexcept nogil:
    """Put a knob at its goal at once."""
    s.now = s.target


# ---- the equalizer ----

cdef inline Band _cut_band(double gain, double width) noexcept nogil:
    """A band of the equalizer. Its gain is what it adds to the sound."""
    cdef double pole = 1 + fmin(gain, 0)
    cdef double beta = (pole - width / 2) / (2 * pole + width)
    cdef Band b
    b.b1 = 2 * (beta + 0.5) * cos(width)
    b.b2 = 2 * beta
    b.gain = (0.5 - beta) * gain
    return b


# ---- the parts that fade in and out ----

cdef inline bint _heard(double level, int on) noexcept nogil:
    """A part has a level between 0 and 1, and counts as switched on or off when it is within a
    hundredth of that."""
    return level + on > 0.01


cdef void _blend(float *to, const float *dry, double *level, int on) noexcept nogil:
    """Mix a block that went through a part with the block before, as far as the part is heard."""
    cdef double wet, step
    cdef int i
    if level[0] + on >= 1.99:
        return
    wet = level[0]
    level[0] = 0.9 * level[0] + 0.1 * on
    step = (level[0] - wet) / (BLOCK // 2)
    for i in range(BLOCK):
        to[i] = to[i] * wet + dry[i] * (1 - wet)
        if i & 1:
            wet += step


# ---- the device ----

# What each side of the sound has for itself.
ctypedef struct Side:
    Ruin ruin
    Body body
    double cuts[3][2]                       # the state of each band of the equalizer
    double env                              # how loud it is


@cython.final
cdef class _Scream:
    """What the Scream remembers while it plays, with its stages. The two sides share the knobs and
    the levels of the parts, and each has a Side for itself. It starts out all zeros."""

    cdef Side sides[2]
    cdef Moving before, now
    cdef double cuts[3]                     # the gains of the bands, after the last block
    cdef double damaged, cut, bodied        # the levels of the three parts
    cdef int type, fading
    cdef Band low, middle                   # the fixed peaks of the damage

    cdef void _start(self, const Scream *s) noexcept nogil:
        """Set the parts, the damage and the knobs where the first row has them."""
        cdef Moving *knobs = &self.now
        cdef int c, k
        self.damaged = s.damage
        self.cut = s.cut
        self.bodied = s.body
        self.type = s.type
        for c in range(2):
            _start_damage(&self.sides[c].ruin, self.type)
            for k in range(3):
                self.sides[c].body.delay[k] = (fmax(2, 16383 * s.scale * s.shape.delay[k])
                                               if s.body else 2)
        self._read_knobs(s, True, False)
        # Let all knobs be where they should be.
        _settle(&knobs.drive)
        _settle(&knobs.p1)
        _settle(&knobs.p2)
        _settle(&knobs.master)
        for k in range(3):
            _settle(&knobs.cuts[k])
        _settle(&knobs.scale)
        _settle(&knobs.resonance)
        if s.cut:
            for k in range(3):
                self.cuts[k] = _cut_band(s.cuts[k], WIDTHS[k]).gain

    cdef inline void _read_knobs(self, const Scream *s, bint same_type,
                                 bint fading) noexcept nogil:
        """Take new goals from the knobs. Another type of damage waits until the sound has faded
        out."""
        cdef Moving *m = &self.now
        cdef int k
        aim(&m.drive, s.drive, SPEED)
        if same_type:
            aim(&m.p1, s.p1, SPEED)
            aim(&m.p2, as_float(s.p2), SPEED)
        aim(&m.master, 0 if fading else s.master, 2)
        for k in range(3):
            aim(&m.cuts[k], s.cuts[k], SPEED)
        aim(&m.scale, s.scale, SPEED)
        aim(&m.resonance, s.resonance, SPEED)

    cdef void _turn_knobs(self, const Scream *s) noexcept nogil:
        """Take the new positions of the knobs, where another type of damage waits for silence."""
        cdef int c
        if self.type != s.type and not self.fading:
            self.fading = FADE
        if self.fading:
            self.fading -= 1
            if self.fading == FADE // 2:
                self.type = s.type
                for c in range(2):
                    _start_damage(&self.sides[c].ruin, self.type)
                self.now.p1.now = self.now.p1.target = s.p1
                self.now.p2.now = self.now.p2.target = s.p2
        self._read_knobs(s, self.type == s.type, self.fading)

    cdef double _damage(self, const Scream *s, double drive, double a, double b, Ruin *d,
                        double x) noexcept nogil:
        """One value through the type of damage, with its two parameters a and b."""
        cdef double per = 44100 / s.sample_rate
        cdef double y = x * drive, v
        cdef int type = self.type
        if type == OVERDRIVE:
            y = _differ(d, y / 2, 1 - 0.06 * per)
            y = _within(y + b * _ring_out(&self.low, d.r, y), 10) * fmax(d.amount + 3, 0)
            d.amount = 0.96 * d.amount - 0.12 * fmax(fabs(y), 0.5)
            d.slow = y * a + d.slow * (1 - a)
            return d.slow / 2
        if type == DISTORTION:
            y = _differ(d, y, 1 - 0.04 * per)
            y += b * _ring_out(&self.low, d.r, y)
            y = _squash(y, 0.5) * (1 if y > 0 else 2)
            d.slow = (x + y) * a + d.slow * (1 - a)
            return d.slow / 4
        if type == FUZZ:
            y = _differ(d, y, 1 - 0.05 * per)
            y = _squash(y + b * _ring_out(&self.low, d.r, y), 0.1)
            y += _ring_out(&self.middle, d.s, y)
            return _two_tones(s, d, y) / 4
        if type == TUBE:
            y = _hump(0.15 * _differ(d, y / 2, 1 - a)) * fmax(d.amount + 2, 0)
            d.amount = 0.9 * d.amount + 0.4 * y * (1 - b if y < 0 else -b)
            return y / 2
        if type == TAPE:
            _follow_level(d, y, 0.01, 0.001)
            y = _hump(0.1 * y / (b * d.env + 1))
            return 0.498 * _two_tones(s, d, y)
        if type == FEEDBACK:
            x *= 300
            d.env = d.env * (1 - 0.1 * per) + fabs(x) * 0.3 * per
            x += d.line[(d.at - <int>a) & (ECHO - 1)] * (d.env + 2)
            v = d.last
            d.last = _squash(x, 128 / drive + 10) + (1 - 0.01 * per) * v
            v = d.last - v
            _resonate(d, v, b, 0.8)
            d.line[d.at] = d.slow
            d.at = (d.at + 1) & (ECHO - 1)
            return v / 4
        if type == MODULATE:
            _follow_level(d, y, 0.01, 0.001)
            return _squash(y * _resonate(d, y / (d.env + 0.01), b, a), 0.25) / 4
        if type == WARP:
            d.env += (fabs(y) - d.env) * a
            y /= d.env + 0.5
            v = d.last
            d.last = 1 / ((b + y) * y + 1) - 1 + 0.99 * v
            return d.last - v
        if type == DIGITAL:
            d.count += <long>b
            if d.count > 0xffff:            # time for a new value
                d.count &= 0xffff
                y = _within(y, 1) * a
                v = d.last
                d.last = as_float(rint(as_float(y + 0.5 if y > 0 else y - 0.5)) / a
                                  + v * (1 - 0.001 * per))
                d.left_over = d.last - v
            return d.left_over / 4
        y = _differ(d, y, 1 - 0.05 * per)    # the scream
        y = _squash(y + _resonate(d, y, b, 0.15), 0.1)
        return _two_tones(s, d, y) / 4

    cdef void _ring_body(self, const Scream *s, Body *b, float *x, double env) noexcept nogil:
        """A block through the body. The louder the sound, the shorter its lines get."""
        cdef const Moving *m = &self.now
        cdef double damp = 0.5 * 44100 / s.sample_rate
        cdef double room = 16383 * (m.scale.now - s.automatic * env)
        cdef const Shape *shape = &s.shape
        cdef double step[3]
        cdef double y
        cdef int i, k
        for k in range(3):
            step[k] = (fmax(2, room * shape.delay[k]) - b.delay[k]) / BLOCK
        for i in range(BLOCK):
            y = x[i] + m.resonance.now * shape.loss * b.low
            y = _all_pass(b.a, b.at, b.delay[0], shape.first, y)
            y = (y * shape.by_first
                 + _all_pass(b.b, b.at, b.delay[1], shape.second, y) * shape.by_second)
            x[i] = y
            b.c[b.at & (ECHO - 1)] = y
            b.low += (_late(b.c, ECHO, b.at, b.delay[2]) - b.low) * damp
            for k in range(3):
                b.delay[k] += step[k]
            b.at += 1

    cdef void _play_block(self, const Scream *s, Side *side, float *x) noexcept nogil:
        """One block of one side."""
        cdef const Moving *before = &self.before    # the knobs at the start of the block
        cdef const Moving *after = &self.now        # and at its end
        cdef float dry[BLOCK]
        cdef double e = side.env / 20, drive, step, gain
        cdef Band band
        cdef int i, k
        # How loud the side is, which moves the body.
        for i in range(0, BLOCK, 4):
            e += (fabs(<double>x[i] + x[i + 2]) - e) * 0.002 * 44100 / s.sample_rate
        side.env = fmin(e * 20, 10)
        if _heard(self.damaged, s.damage):
            drive = after.drive.now if self.type == FEEDBACK else before.drive.now
            step = (after.drive.now - drive) / BLOCK
            memcpy(dry, x, sizeof(dry))
            for i in range(BLOCK):
                x[i] = self._damage(s, drive, after.p1.now, after.p2.now, &side.ruin, x[i])
                drive += step
            _blend(x, dry, &self.damaged, s.damage)
        if _heard(self.cut, s.cut):
            memcpy(dry, x, sizeof(dry))
            # The gain of a band glides from the last block to this one, and the peak itself runs
            # at a gain of 1.
            for k in range(3):
                band = _cut_band(after.cuts[k].now, WIDTHS[k])
                gain = self.cuts[k]
                step = (band.gain - gain) / BLOCK
                band.gain = 1
                for i in range(BLOCK):
                    x[i] += _ring_out(&band, side.cuts[k], x[i]) * gain
                    gain += step
            _blend(x, dry, &self.cut, s.cut)
        if _heard(self.bodied, s.body):
            memcpy(dry, x, sizeof(dry))
            self._ring_body(s, &side.body, x, side.env)
            _blend(x, dry, &self.bodied, s.body)
        gain = before.master.now
        step = (after.master.now - gain) / (BLOCK // 2)
        for i in range(BLOCK):
            x[i] *= gain
            if i & 1:
                gain += step

    cdef void _play(self, float[:, ::1] frames, long first, long last, const Scream *rows,
                    float[::1] loudness) noexcept:
        """Run the rows over the frames, a block at a time, and fill in the loudness if it is not
        None."""
        cdef const Scream *s = rows
        cdef double per = 44100 / s.sample_rate
        cdef float x[BLOCK]
        cdef bint cut, bodied
        cdef long t
        cdef int c, i, k
        self.low = _peak(0.3 * per, 0.7, 1)
        self.middle = _peak(0.122428 * per, 1.6561, -0.5665)
        s = _settings_at(s, first)
        self._start(s)
        t = first
        while t + BLOCK <= last:  # a block at a time
            s = _settings_at(s, t)
            if t // BLOCK % 8 == READ_KNOBS:
                self._turn_knobs(s)
            self.before = self.now
            cut = _heard(self.cut, s.cut)
            bodied = _heard(self.bodied, s.body)
            # The knobs of a part that is switched off wait until it is heard again.
            follow(&self.now.drive, 2)
            follow(&self.now.p1, 2)
            follow(&self.now.p2, 2)
            follow(&self.now.master, 1)
            if cut:
                for k in range(3):
                    follow(&self.now.cuts[k], 2)
            if bodied:
                follow(&self.now.scale, 2)
                follow(&self.now.resonance, 2)
            for c in range(2):
                if c == 1 and s.mono:       # the same as on the left
                    for i in range(t, t + BLOCK):
                        frames[i, 1] = frames[i, 0]
                    continue
                for i in range(BLOCK):
                    x[i] = frames[t + i, c]
                self._play_block(s, &self.sides[c], x)
                for i in range(BLOCK):
                    frames[t + i, c] = x[i]
            if loudness is not None:
                loudness[t // BLOCK] = self.sides[0].env
            if cut:
                for k in range(3):
                    self.cuts[k] = _cut_band(self.now.cuts[k].now, WIDTHS[k]).gain
            t += BLOCK


def scream(Stereo sound, long first, long last, const Scream[::1] rows, float[::1] loudness=None):
    """A sound through the Scream 4, changed in place from the first frame to the last.

    The loudness, which moves the body, is a curve with a number for every block, which is filled
    in, or None. A last part of less than a block is left as it is.

    Args:
        sound: The Stereo to change.
        first: The first frame.
        last: The frame after the last one.
        rows: The settings, a Scream for every change, as Knobs.table makes them.
        loudness: A curve for how loud the left side is, to fill in, or None. Defaults to None.
    """
    cdef _Scream device = _Scream()
    device._play(sound.frames, first, last, &rows[0], loudness)
