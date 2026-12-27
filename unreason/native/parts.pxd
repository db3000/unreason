# What the instruments and effects share: envelopes, LFOs, the filter, the pitch, knobs that take a
# while to follow, and the weights for reading between two frames.
#
# The functions here are inline, so each module that cimports them gets its own copy, as it would
# from a C header. Integers divide as in C, whatever the module says.
#
# An envelope is a level that a note starts: it waits, rises, holds, falls to the sustain level
# while the key is down, and dies away in the release. An LFO is a slow wave that moves a setting
# such as the pitch or the filter. The filter table has 1024 steps of frequency, 96 to an octave.

cimport cython
from libc.math cimport M_PI, cos, exp, exp2, fabs, floor, fmin, lrint, pow, rint, sin, sqrt
from libc.stdint cimport uint32_t


cdef extern from "<stdlib.h>" nogil:
    int rand_r(unsigned *seed)
    enum: RAND_MAX

# Numbers that every module uses. The ones that are not whole numbers are C constants, so that the
# compiler works with them as it did in the C code, whatever rounding a device sets.
cdef extern from *:
    """
    #define UNREASON_SILENT 0.001
    #define UNREASON_CUT 0.004
    #define UNREASON_CYCLE 4294967296.0
    #define UNREASON_LOWEST 8.175798915643707
    """
    const double SILENT "UNREASON_SILENT"   # a gate up to this is closed, a lower level silent
    const double CUT "UNREASON_CUT"         # seconds to a quarter for a note that is cut
    const double CYCLE "UNREASON_CYCLE"     # a turn of an oscillator, which counts in 32 bits
    const double LOWEST "UNREASON_LOWEST"   # the frequency of key 0 in Hz

cdef enum:
    BLOCK = 64                              # frames between updates of envelopes and filters
    OCTAVE = 96                             # steps of the filter table

cdef enum:                                  # the kinds of filter
    NOTCH, HP12, BP12, LP6, LP12, LP24


# A whole number or a flag in a structure of settings. It is as wide as a double, so that such a
# structure has no gaps between its fields: the ctypes of Python 3.11 leaves the gaps out of the
# layout that Cython checks.
ctypedef long long whole


cdef inline float as_float(double x) noexcept nogil:
    """A number rounded to a float, as Reason keeps it. Where a device does this on purpose, the
    sound depends on it.

    Args:
        x: The number.

    Returns:
        The nearest float.
    """
    return <float>x


cdef inline double clamp(double x, double low, double high) noexcept nogil:
    """A number kept between a lowest and a highest one.

    Args:
        x: The number.
        low: The lowest it may be.
        high: The highest it may be.

    Returns:
        x, or the limit that it passes.
    """
    return low if x < low else high if x > high else x


# ---- The weights for reading between two frames ----
#
# How much of the frames around it a place between two frames gets, for PHASES places between two
# frames. A module that reads between frames keeps a kernel of its own and fills it when it is
# loaded, with `cdef Weights kernel[PHASES + 1]` and `make_kernel(kernel)`.

cdef enum:
    TAPS = 6
    PHASES = 256

ctypedef float Weights[TAPS]


@cython.cdivision(True)
cdef inline void make_kernel(Weights *kernel) noexcept nogil:
    """Fill a kernel with the weights for every place between two frames.

    The weights are a sinc curve under a Hamming window, and each row is made to add up to 1.

    Args:
        kernel: PHASES + 1 rows of TAPS weights, for the places from 0 to 1.
    """
    cdef double total, x, v
    cdef int p, i
    for p in range(PHASES + 1):
        total = 0
        for i in range(TAPS):
            x = i - TAPS // 2 + 1 - p / <double>PHASES
            v = 1 if fabs(x) < 1e-9 else sin(M_PI * x) / (M_PI * x)
            kernel[p][i] = v * (0.54 + 0.46 * cos(2 * M_PI * x / TAPS))
            total += kernel[p][i]
        for i in range(TAPS):
            kernel[p][i] += (1 - total) / TAPS


# ---- Knobs that take a while to follow ----
#
# A knob that takes a while to follow moves faster if it has to go far. The pace is set again with
# every reading, unless the target is a number that fits a float, because the comparison is made
# with doubles. The way a knob glides depends on this, so the targets are worked out as the engine
# does it, with single() in formulas.py where it matters.

ctypedef struct Smooth:
    float now, target, keep


cdef inline void aim(Smooth *s, double target, double speed) noexcept nogil:
    """Give a knob that takes a while to follow a new target, and its pace for the way there.

    Args:
        s: The knob.
        target: Where it is to go.
        speed: How much the distance speeds it up.
    """
    if target == s.target:
        return
    s.target = target
    s.keep = clamp(1 - fabs(<double>s.now - s.target) * speed, 0.75, 0.9999)


cdef inline void follow(Smooth *s, double span) noexcept nogil:
    """Move a knob that takes a while to follow one step towards its target.

    Args:
        s: The knob.
        span: The range of the knob. Within a tiny part of it, the knob jumps to its target.
    """
    if s.target == s.now:
        return
    cdef double keep = s.keep
    s.now = (1 - keep) * s.target + keep * s.now
    if fabs(<double>s.now - s.target) < span * 1e-5:
        s.now = s.target


cdef inline void glide(double *now, double goal) noexcept nogil:
    """Many knobs of the older devices move a fifth of the way to their goal in every block.

    Args:
        now: Where the knob stands, which is moved.
        goal: Where it is going.
    """
    now[0] = 0.8 * now[0] + 0.2 * goal


cdef inline double one_pole(double step, double rate) noexcept nogil:
    """How much a one-pole filter keeps of its last value, for a step of the filter table.

    Args:
        step: The step, where 1023 is the top at 17,640 Hz.
        rate: The sample rate.

    Returns:
        The part kept, from 0 to 1.
    """
    return exp(-2 * M_PI * 17640 / rate * exp2((step - 1023) / OCTAVE))


@cython.cdivision(True)
cdef inline double own_cents(const float *cents, long t, double stop) noexcept nogil:
    """The pitch of a slot in a block, which belongs to the next note from the frame on where
    this one is cut.

    Args:
        cents: The pitch for every block, or NULL for none.
        t: The frame.
        stop: The frame where the note is cut. From there on it keeps the pitch of the block
            before.

    Returns:
        The pitch in cents, or 0 without a curve.
    """
    if cents == NULL:
        return 0
    return cents[(t if t < stop else <long>stop - BLOCK) // BLOCK]


# ---- Envelopes ----

ctypedef struct Envelope:                   # times in seconds, the sustain as a level
    double delay, attack, hold, decay, sustain, release

cdef enum:                                  # the stages of an envelope
    DELAY, ATTACK, HOLD, DECAY, RELEASE, REST

ctypedef struct EnvState:
    const Envelope *e
    double level, rate, up, fall, drop
    long left
    int stage


cdef inline double quarter(double seconds, double rate) noexcept nogil:
    """How much is kept in a frame of what falls to a quarter in some seconds.

    Args:
        seconds: The time to fall to a quarter.
        rate: The frames in a second.

    Returns:
        The part kept, or 0 for a time of 0, which falls at once.
    """
    return pow(0.25, 1 / (seconds * rate)) if seconds > 0 else 0


cdef inline void env_pace(EnvState *s, const Envelope *e, double rate) noexcept nogil:
    """Take the speeds from other settings, without a new start.

    Args:
        s: The state of the envelope.
        e: The settings.
        rate: The steps of the envelope in a second.
    """
    s.e = e
    s.rate = rate
    s.up = 1 / (e.attack * rate) if e.attack > 0 else 2
    s.fall = quarter(e.decay, rate)
    s.drop = quarter(e.release, rate)


cdef inline void env_start(EnvState *s, const Envelope *e, double rate) noexcept nogil:
    """Start an envelope from 0, with its delay.

    Args:
        s: The state of the envelope.
        e: The settings.
        rate: The steps of the envelope in a second.
    """
    env_pace(s, e, rate)
    s.level = 0
    s.stage = DELAY
    s.left = lrint(e.delay * rate)
    if s.left:
        s.left += 1


cdef inline bint _count_down(EnvState *s) noexcept nogil:
    """Count one more frame of a stage, and say whether its frames had already gone by."""
    s.left -= 1
    return s.left + 1 <= 0


cdef inline double env_next(EnvState *s, bint released) noexcept nogil:
    """The level of an envelope after one more step.

    Args:
        s: The state of the envelope.
        released: Whether the note has ended, which starts the release.

    Returns:
        The level, from 0 to 1.
    """
    if released:
        s.stage = RELEASE
    if s.stage == DELAY and _count_down(s):
        s.stage = ATTACK
    if s.stage == ATTACK:
        s.level += s.up
        if s.level >= 1:
            s.level = 1
            s.left = lrint(s.e.hold * s.rate)
            s.stage = HOLD if s.left > 0 else DECAY
    elif s.stage == HOLD:
        if _count_down(s):
            s.stage = DECAY
    elif s.stage == DECAY:
        s.level = s.level * s.fall + (1 - s.fall) * s.e.sustain
    elif s.stage == RELEASE:
        s.level *= s.drop
    return s.level


cdef inline void env_start_gated(EnvState *s, const Envelope *e, const float *gate,
                                 double rate) noexcept nogil:
    """An envelope that a gate starts instead of the note, if there is one. The gate has a number
    for every block, and a new start goes on from the present level.

    Args:
        s: The state of the envelope.
        e: The settings.
        gate: The gate, or NULL to start with the note.
        rate: The steps of the envelope in a second.
    """
    env_start(s, e, rate)
    if gate != NULL:
        s.stage = REST


@cython.cdivision(True)
cdef inline long wait_for_gate(const float *gate, long t, long end) noexcept nogil:
    """The first block from a frame on in which a gate opens. A voice stands still until its
    level envelope has started.

    Args:
        gate: The gate, with a number for every block, or NULL.
        t: The frame to look from.
        end: The frame to stop at.

    Returns:
        The frame in the block where the gate opens, t without a gate, or end if it stays shut.
    """
    cdef long block
    if gate == NULL:
        return t
    while t < end:
        block = t // BLOCK
        if gate[block] > SILENT and not (block and gate[block - 1] > SILENT):
            break
        t += BLOCK
    return t if t < end else end


cdef inline void _env_restart(EnvState *s) noexcept nogil:
    """Start again, but from the present level."""
    cdef double level = s.level
    env_start(s, s.e, s.rate)
    s.level = level


cdef inline double env_next_gated(EnvState *s, const float *gate, long block,
                                  bint released) noexcept nogil:
    """The level of an envelope after one more step, which a gate starts and releases.

    Where the gate opens, the envelope starts again from its present level, and where it closes,
    the release begins.

    Args:
        s: The state of the envelope.
        gate: The gate, with a number for every block, or NULL to follow the note.
        block: The block of this step.
        released: Whether the note has ended.

    Returns:
        The level, from 0 to 1.
    """
    cdef bint opened, before
    if gate != NULL and not released:
        opened = gate[block] > SILENT
        before = block > 0 and gate[block - 1] > SILENT
        if opened and not before:
            _env_restart(s)
        if not opened and before and s.stage != REST:
            s.stage = RELEASE
        released = s.stage == RELEASE
    return env_next(s, released)


# ---- LFOs ----

ctypedef struct Lfo:                        # the rate in Hz, the delay in seconds
    double shape, rate, delay, phase


cdef inline double triangle(double phase) noexcept nogil:
    """A triangle wave from 1 down to -1 and back, for a phase from 0 to 1.

    Args:
        phase: Where in the wave, from 0 to 1.

    Returns:
        The wave, from -1 to 1.
    """
    return 1 - 4 * phase if phase < 0.5 else 4 * phase - 3


cdef inline uint32_t next_seed(uint32_t seed) noexcept nogil:
    """The random numbers of the UN-16 and the RV7000, which each take the last one as their
    seed.

    Args:
        seed: The last number.

    Returns:
        The next number.
    """
    return seed * 0xbb38435u + 0x3619636bu


cdef inline double lfo_at(const Lfo *l, double t, unsigned *seed, double *held,
                          long *cycle) noexcept nogil:
    """An LFO at a time. The random shapes hold two numbers, and the cycle in which they were
    drawn.

    Args:
        l: The settings of the LFO.
        t: The time since it started, in seconds.
        seed: The seed of the random numbers.
        held: The two random numbers, the last and the new one.
        cycle: The half cycle in which they were drawn.

    Returns:
        The wave from -1 to 1, which fades in during its delay.
    """
    cdef double x, p, v, depth
    cdef int shape = <int>l.shape
    if l.rate <= 0:
        return 0
    x = l.phase + t * l.rate
    p = x - floor(x)
    # Triangle, saw up, saw down and square; then random steps, and random but smooth.
    if shape == 0:
        v = triangle(p)
    elif shape == 1:
        v = 2 * p - 1
    elif shape == 2:
        v = 1 - 2 * p
    elif shape == 3:
        v = 1 if p < 0.5 else -1
    else:
        if <long>(2 * x) != cycle[0]:
            cycle[0] = <long>(2 * x)
            held[0] = held[1]
            held[1] = rand_r(seed) / <double>RAND_MAX * 2 - 1
        p = 2 * x - floor(2 * x)
        if l.shape == 4:
            v = held[1]
        else:
            v = held[0] + (held[1] - held[0]) * (0.5 - 0.5 * cos(M_PI * p))
    depth = 2 * t / l.delay - 1 if l.delay > 0 else 1  # 0 to 1 in the delay's second half
    return v * (0 if depth < 0 else 1 if depth > 1 else depth)


# ---- The filter ----

ctypedef struct Filter:                     # a row of the filter table
    double b1, b2, low, band                # y = gain * x + b1 * y1 - b2 * y2

ctypedef struct FilterState:
    double x1, x2, y1, y2, z1, z2


cdef inline Filter filter_row(double resonance, double step, double rate) noexcept nogil:
    """The row of the filter table for a resonance and a step of frequency.

    Args:
        resonance: The resonance, from 0 to 31.
        step: The step, from 0 to 1023, where 1023 is 17,640 Hz.
        rate: The sample rate.

    Returns:
        The Filter.
    """
    cdef double r = clamp(rint(resonance), 0, 31)
    cdef double i = clamp(rint(step), 0, 1023)
    cdef double f = fmin(0.49, 17640 / rate * exp2((i - 1023) / 96))
    cdef double q = (1 - i / 1024) * 0.5 + i / 1024 * 0.5 * pow(1.4142, r / 2)
    cdef double w = M_PI * f
    cdef double b2 = exp(-2 * w / q), b1 = 2 * exp(-w / q) * cos(2 * w)
    cdef double scale = 4.25 / (q + 8) + 0.5
    cdef Filter row
    row.b1 = b1
    row.b2 = b2
    row.low = (1 - b1 + b2) * scale
    row.band = 2 * scale * cos(w) * sqrt(1 - b1 + b2)
    return row


cdef inline double filter_next(FilterState *s, const Filter *f, int type, double leak,
                               double x) noexcept nogil:
    """A value through a filter of some kind.

    Args:
        s: What the filter remembers.
        f: The row of the filter table.
        type: The kind of filter, such as LP12.
        leak: How much LP6 keeps of its last value, as one_pole gives it. The others ignore it.
        x: The value that goes in.

    Returns:
        The value that comes out.
    """
    cdef double y, z
    cdef bint notch = False
    if type == NOTCH:
        y = f.b2 * x - f.b1 * s.x1 + s.x2
        notch = True
    elif type == HP12:
        y = x - 2 * s.x1 + s.x2
    elif type == BP12:
        y = f.band * (x - s.x1)
    elif type == LP6:                       # one pole only
        s.y1 = x + (s.y1 - x) * leak
        return s.y1
    else:
        y = f.low * x
    y += f.b1 * s.y1 - f.b2 * s.y2
    s.x2 = s.x1
    s.x1 = x
    s.y2 = s.y1
    s.y1 = y
    if type == LP24:                        # a second LP12 after the first
        z = f.low * y + f.b1 * s.z1 - f.b2 * s.z2
        s.z2 = s.z1
        s.z1 = z
        return z
    return x + y if notch else y


# ---- Pitch ----

cdef inline double increment(double cents, double rate) noexcept nogil:
    """How far an oscillator moves in a frame, for a pitch in cents above key 0.

    Args:
        cents: The pitch, which is rounded and kept within the range of the engine.
        rate: The sample rate.

    Returns:
        The step, where CYCLE is a whole turn.
    """
    cents = clamp(rint(cents + 6000), 0, 19199) - 6000
    return floor(LOWEST * exp2(cents / 1200) / rate * CYCLE)
