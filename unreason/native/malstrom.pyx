# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
"""The Malstrom: two oscillators that play grains of a recorded sound, two modulators, a shaper
and two filters.

A graintable (see graintables.py) is a short recorded sound cut into tiny pieces, the grains. An
oscillator plays two grains at a time, which overlap and are mixed by a cosine, at the pitch of the
note. The index is where in the graintable it plays, the motion is the speed at which it moves on
through it, and the shift changes how fast the grains themselves are read, and so their tone,
while the pitch stays. The modulators are curves like LFOs, the shaper bends the shape of the
wave, and the sweep is the envelope of the filters.

Used by render/instruments/malstrom.py.

Reason keeps the numbers of the Malstrom as floats, calculates with doubles and rounds towards
zero, and the same is done here: play_malstrom() sets that rounding for the whole sound. Without
it, the grains drift away from those that Reason plays. Where Reason keeps a number as a float it
is a float here too, and as_float() marks where one is rounded on purpose. Pitches, frequencies and
the speed of the motion are in octaves, and levels in dB.

Reason has the parts of a voice in the order B, A: the first oscillator and filter of a voice are
those of B. Only the modulators go A, B.

Integers divide as in C (cdivision). Cython writes a float times a whole number as a product of
doubles, where C keeps it a float, so as_float() is there too where such a float is used further.
"""

cimport cython
from libc.math cimport (
    M_PI,
    cos,
    exp,
    exp2,
    fabs,
    fmax,
    fmin,
    fmod,
    log,
    log2,
    pow,
    round,
    sin,
    sqrt,
    tan,
    trunc,
)
from libc.stdint cimport int16_t, uint32_t
from libc.stdlib cimport calloc, free
from libc.string cimport memcpy, memmove, memset

from .buffers cimport Curve, Stereo, at, curve_of
from .parts cimport BLOCK, SILENT, Smooth, aim, as_float, clamp, follow, whole

__all__ = ["play_malstrom"]

cdef extern from "<fenv.h>":
    int FE_TOWARDZERO
    int fegetround()
    int fesetround(int rounding)

# Numbers that the C compiler sees as they are, so that it works out what is made of them alone with
# the usual rounding, as it did in the C code, and not towards zero.
cdef extern from *:
    """
    #define TINY 1e-8
    #define FADED 1e-5
    #define MIDDLE_C 261.6255798339844
    #define GAIN_FLOOR -59.99
    #define FIRST_SEED 0x94941313u
    static const float PER_STEP = 1 / 127.0f;      /* a step of a knob from 0 to 127 */
    static const float PER_STEP_UP = 1 / 63.0f;    /* a step up of a knob from -64 to 63 */
    static const double SHORT = 11 / 127.0f;       /* attacks below this start above zero */
    """
    const double TINY, FADED, MIDDLE_C, GAIN_FLOOR, SHORT
    const float PER_STEP, PER_STEP_UP
    const uint32_t FIRST_SEED

cdef enum:
    RANGES = 17                             # versions of the sound in a graintable
    FADES = 256                             # a pair of weights for each of 128 steps
    SHAPES = 32                             # curves that a modulator can have
    KNOBS = 96
    SPARE = 4                               # voices for notes that are fading out
    MOST = 16 + SPARE
    WAITING = 16                            # keys that a legato voice remembers
    TURN = 8                                # blocks between readings of the knobs
    FILTER_STEPS = 241                      # 24 to an octave, from three octaves below C
    COMB = 2048
    NOISE_SIZE = 1027
    OUTSIDE_GAIN = 10                       # of the audio inputs

cdef enum:
    NOTE_ON, NOTE_OFF, KNOB                 # the kinds of event

# The knobs, by the number they have in a song.
cdef enum:
    MOD_A = 0                               # six switches and sliders, then the amounts
    MOD_B = 9
cdef enum:                                  # from the first knob of one
    MOD_ON, MOD_CURVE, MOD_RATE, MOD_ONCE, MOD_SYNC, MOD_TARGET
cdef enum:
    A_PITCH = 6, A_INDEX, A_SHIFT
    B_LEVEL = 15, B_FILTER, B_MOD_A, B_MOTION
cdef enum:
    OSC_B = 19
    OSC_A = 31
cdef enum:                                  # from the first knob of one
    OSC_ON, OSC_INDEX, OSC_MOTION, OSC_OCTAVE, OSC_SEMI, OSC_CENT, OSC_SHIFT, OSC_ATTACK
    OSC_GAIN = 11
cdef enum:
    FILTER_B = 43
    FILTER_A = 55
cdef enum:                                  # from the first knob of one
    FILTER_ON, FILTER_MODE, FILTER_FREQ, FILTER_RES
cdef enum:
    SWEEP_ATTACK = 47
    FILTER_B_KEYS = 51, SWEEP_AMOUNT, SWEEP_INVERT, FILTER_B_SWEEP
    FILTER_A_SWEEP = 59, FILTER_A_KEYS, SHAPER_ON, SHAPER_MODE, SHAPER_AMOUNT
    VELOCITY_TARGET, VELOCITY_LEVEL_B, VELOCITY_LEVEL_A, VELOCITY_SWEEP, VELOCITY_ATTACK
    VELOCITY_SHIFT, VELOCITY_MOD, WHEEL_TARGET, WHEEL_INDEX, WHEEL_SHIFT, WHEEL_FILTER, WHEEL_MOD
    B_TO_FILTER_B, A_TO_FILTER_B, A_TO_SHAPER, FILTER_B_TO_SHAPER
    POLYPHONY, PORTAMENTO, LEGATO, BEND_RANGE, MASTER, SPREAD, CV_TARGETS
    WHEEL = 92
    BEND = 95

# What the cables bring, in the order of the CV targets among the knobs. Each can be for one
# oscillator or both, which those knobs say.
cdef enum:
    CV_PITCH, CV_FILTER, CV_INDEX, CV_SHIFT, CV_LEVEL, CV_AMOUNT, CV_KINDS


# ---------------------------------------------------------------- what Python gives

ctypedef struct Event:
    double frame                            # may be infinite, for a note that is never let go
    whole kind, id
    double value

# A graintable has the sound in 17 versions, each for its own range of pitches.
ctypedef struct Range:
    whole start, length
    double ratio
    whole first, step
    double shift, speed
    whole fade[FADES]                       # how two neighbouring grains are mixed

ctypedef struct Grains:
    double root, gain
    whole count, loop, bounce
    double tune
    Range ranges[RANGES]

# For native.settings, which makes the same structures for Python: an empty one of each, and its size.
cdef Event _event
cdef Range _range
cdef Grains _grains
SETTINGS = {
    "Event": (_event, sizeof(Event)),
    "Range": (_range, sizeof(Range)),
    "Grains": (_grains, sizeof(Grains)),
}

# What an oscillator plays: the numbers of a Grains, its ranges and its sound. The Grains above
# is only for Python, which hands its ranges over as an array of their own.
ctypedef struct Graintable:
    double root, gain, tune
    int count, loop, bounce
    const Range *ranges
    const int16_t *audio

# One of the curves that a modulator can have: points of x and y in turn, which it goes through
# in steps or smoothly.
ctypedef struct ModShape:
    bint both_ways, smooth
    int count
    const float *points

# What the cables bring, each a number for every block, or nothing.
ctypedef struct Cables:
    Curve kinds[CV_KINDS]
    Curve wheel, osc_gate, sweep_gate
    double level_trim, amount_trim          # these two trims work in a way of their own


cdef inline double _decibels(double x) noexcept nogil:
    return pow(10, x / 20)


cdef inline int _near(double x) noexcept nogil:
    """The nearest whole number, as Reason finds it."""
    return <int>as_float(x + 0.49999)


cdef inline double _blend(double a, double b, double part) noexcept nogil:
    return (b - a) * part + a


cdef inline double _loud(double x) noexcept nogil:
    """A gain for a level in dB, in steps of a tenth of a dB."""
    return _decibels(_near((clamp(x, -96, 96) + 96) * 10) / 10.0 - 96)


cdef inline uint32_t _shuffle(uint32_t x) noexcept nogil:
    """The random numbers of the shaper's noise, which each take the last one as their seed."""
    x = x * 0x569cf9f3u - 0x6dc3e2fu
    return (x << 1) | (x >> 31)


# ---------------------------------------------------------------- tables

ctypedef struct Row:                        # a row of the table of the two-pole filters
    float b1, b2, gain, band
    float keep                              # how much of the sound a comb filter keeps
ctypedef struct Tone:                       # a step of the filter frequency
    float freq, sine, cosine, tangent
    int delay                               # of a comb filter, in 1/32768 of a frame

ctypedef struct Tables:
    double rate                             # the sample rate they are for
    Tone tones[FILTER_STEPS + 1]
    Row rows[32][FILTER_STEPS + 1]          # for each step of the resonance
    float noise[NOISE_SIZE]

cdef Tables tables


cdef void _make_tables(double rate) noexcept nogil:
    """Work out the tables of the filters and the shaper's noise for a sample rate, once."""
    cdef double octave, hertz, freq, held, w, res, q, gain, b1, b2, rest
    cdef Tone *tone
    cdef Row *row
    cdef uint32_t seed = 0x12481248
    cdef int i, r, k
    if tables.rate == rate:
        return
    tables.rate = rate
    # For each step of the frequency: the numbers of the tone, and a row for each resonance
    for i in range(FILTER_STEPS + 1):
        octave = fmin(i, FILTER_STEPS - 1) / 24 - 3
        hertz = exp2(octave) * MIDDLE_C
        freq = hertz / rate
        held = fmin(freq, 0.4)
        w = M_PI * held
        tone = &tables.tones[i]
        tone.freq = held
        tone.sine = sin(2 * w)
        tone.cosine = cos(2 * w)
        tone.tangent = tan(w)
        tone.delay = <int>clamp(round(rate / hertz * 32768), 32768, 0x3ffffff)
        for r in range(32):
            res = r / 31.0
            q = fmax(0.5, exp2(12 * res * (1 - exp(2 * (freq - 2 / 3.0))) - 1))
            gain = _decibels((14 - clamp(octave, -4, 6)) * (0.25 - fmax(res, 0.25)))
            b1 = 2 * exp(-w / q) * cos(2 * w)
            b2 = -exp(-2 * w / q)
            rest = 1 - b1 - b2
            row = &tables.rows[r][i]
            row.b1 = b1
            row.b2 = b2
            row.gain = rest * gain
            row.band = 2 * cos(w) * sqrt(rest) * gain
            row.keep = pow(1 - exp(-4 * res), hertz * BLOCK / rate)
    for i in range(NOISE_SIZE):
        for k in range(32):
            seed = _shuffle(seed)
        tables.noise[i] = seed * 4.656612873e-10 - 1  # 2 / 2**32: from -1 to 1


# ---------------------------------------------------------------- signals

# A block of sound with the gain it still has to get, at its start and at its end.
ctypedef struct Signal:
    float data[BLOCK + 2]
    float start, end


cdef inline bint _silent(const Signal *s) noexcept nogil:
    return s.start == 0 and s.end == 0


cdef inline void _hush(Signal *s) noexcept nogil:
    s.start = s.end = 0


cdef inline float _tidy(double x) noexcept nogil:
    return 0 if x < FADED * 1e-3 else x


cdef inline void _scale(Signal *s, double start, double end) noexcept nogil:
    s.start = _tidy(s.start * start)
    s.end = _tidy(s.end * end)


cdef void _settle(Signal *s) noexcept nogil:
    """Work the gain into the sound. It moves with every second frame."""
    cdef double gain = s.start, step = as_float((s.end - gain) / 32)
    cdef int i
    if _silent(s):
        memset(s.data, 0, sizeof(s.data))
    else:
        for i in range(BLOCK):
            s.data[i] *= gain
            if i & 1:
                gain += step
    s.start = s.end = 1


cdef void _add(const Signal *source, double start, double end, Signal *out) noexcept nogil:
    """Add a signal to another, with a gain that goes from start to end."""
    cdef float a = _tidy(source.start * start), b = _tidy(source.end * end)
    cdef double gain, step
    cdef int i
    if a == 0 and b == 0:
        return
    if _silent(out):
        memcpy(out.data, source.data, sizeof(source.data))
        out.start = a
        out.end = b
        return
    _settle(out)
    gain = a
    step = as_float((b - gain) / 32)
    for i in range(BLOCK):
        out.data[i] += gain * source.data[i]
        if i & 1:
            gain += step


# ---------------------------------------------------------------- settings

ctypedef struct Stages:                     # the knobs of an envelope, from 0 to 1
    float attack, decay, sustain, release

ctypedef struct OscSettings:
    bint on
    double motion, pitch
    Smooth index, shift, gain
    Stages env
    const Graintable *grains

ctypedef struct FilterSettings:
    int mode                                # -1 if it is off
    bint sweep, keys                        # whether the envelope and the keys move it
    Smooth freq, res

ctypedef struct ModSettings:
    int on, curve, rate, once, sync, target

# What an oscillator and its filter get from the cables in a block.
ctypedef struct Added:
    float pitch, filter, index, shift, level, amount

ctypedef struct Settings:
    double knob[KNOBS]
    Added added[2]
    float wheel_added
    ModSettings mod[2]                      # A, B
    OscSettings osc[2]                      # B, A, the order in which Reason has them
    FilterSettings filter[2]                # B, A
    Stages sweep
    Smooth sweep_amount, shape, master, spread, wheel, bend
    const ModShape *shapes


cdef inline double _signed_knob(const Settings *s, int id) noexcept nogil:
    """A knob that goes both ways, as a number from -1 to 1."""
    cdef double x = s.knob[id]
    return x * PER_STEP_UP if x > 0 else x / 64


cdef inline double _squared(double x) noexcept nogil:
    return x * fabs(x)


cdef Stages _read_stages(const Settings *s, int id) noexcept nogil:
    cdef Stages stages
    stages.attack = s.knob[id] / 127
    stages.decay = s.knob[id + 1] / 127
    stages.sustain = s.knob[id + 2] / 127
    stages.release = s.knob[id + 3] / 127
    return stages


cdef void _read_mod(ModSettings *m, const double *k) noexcept nogil:
    m.on = <int>k[MOD_ON]
    m.curve = <int>k[MOD_CURVE]
    m.rate = <int>k[MOD_RATE]
    m.once = <int>k[MOD_ONCE]
    m.sync = <int>k[MOD_SYNC]
    m.target = <int>k[MOD_TARGET]


cdef void _read_osc(Settings *s, OscSettings *o, int id) noexcept nogil:
    cdef const double *k = s.knob + id
    o.on = k[OSC_ON] != 0
    o.motion = 6 * _signed_knob(s, id + OSC_MOTION)
    o.pitch = k[OSC_OCTAVE] - 4 + k[OSC_SEMI] / 12 + k[OSC_CENT] / 1200
    o.env = _read_stages(s, id + OSC_ATTACK)
    aim(&o.index, k[OSC_INDEX] * PER_STEP, 0.4 / 1)
    aim(&o.shift, 3 * _signed_knob(s, id + OSC_SHIFT), 0.4 / 6)
    aim(&o.gain, k[OSC_GAIN] * PER_STEP * 84 - 60, 0.4 / 60)


cdef void _read_filter(Settings *s, FilterSettings *f, int id, int sweep, int keys) noexcept nogil:
    cdef const double *k = s.knob + id
    f.mode = <int>k[FILTER_MODE] if k[FILTER_ON] else -1
    f.sweep = s.knob[sweep] != 0
    f.keys = s.knob[keys] != 0
    aim(&f.freq, k[FILTER_FREQ] / 16 - 3, 0.4 / 8)
    aim(&f.res, k[FILTER_RES] * PER_STEP, 0.4 / 1)


cdef inline void _move_knob(Smooth *knob, double span, bint jump) noexcept nogil:
    """Move a smoothed knob, or with jump set it to where it is going."""
    if jump:
        knob.now = knob.target
    else:
        follow(knob, span)


# ---------------------------------------------------------------- envelopes

# The stages of an envelope: waiting for a gate, attack, decay, sustain, release and done.
cdef enum:
    STARTING, RISING, FALLING, HOLDING, LEAVING, OVER

ctypedef struct Env:
    int stage
    float level, step, sustain


cdef inline double _blocks(double x, double seconds) noexcept nogil:
    return seconds * pow(x * 0.6 + 0.4, 10) * tables.rate / BLOCK


cdef inline double _rise_of(int knob) noexcept nogil:
    cdef double x = (knob / 128.0 - SHORT) / (1 - SHORT)
    return 1 if x <= 0 or knob == 0 else fmin(1, 1 / _blocks(x, 30))


cdef inline double _fall_of(int knob) noexcept nogil:
    return 1 if knob == 127 else pow(_decibels(48), -1 / _blocks(knob / 128.0, 60))


cdef inline double _sustain_of(int knob) noexcept nogil:
    if knob == 127:
        return 1
    return 0 if knob == 0 else _decibels(-48 * (1 - knob / 128.0))


cdef inline int _step_of(float knob) noexcept nogil:
    """A knob of an envelope from 0 to 1, as a step from 0 to 127."""
    return _near(as_float(knob * 127))


cdef inline int _attack_step(const Stages *s, double faster) noexcept nogil:
    return _near(clamp(s.attack + faster, 0, 1) * 127)


cdef void _trigger_env(Env *e, const Stages *s, double faster) noexcept nogil:
    """Start an envelope from the level it has."""
    e.stage = RISING
    e.step = _rise_of(_attack_step(s, faster))
    e.sustain = _sustain_of(_step_of(s.sustain))
    if clamp(s.attack + faster, 0, 1) < FADED:
        e.stage = FALLING
        e.level = 1
        e.step = _fall_of(_step_of(s.decay))


cdef void _start_env(Env *e, const Stages *s, double faster) noexcept nogil:
    e.level = fmax(0, 1 - _attack_step(s, faster) / 128.0 / SHORT)
    _trigger_env(e, s, faster)


cdef inline void _wait_env(Env *e) noexcept nogil:
    """An envelope that waits for a gate."""
    memset(e, 0, sizeof(Env))
    e.stage = STARTING


cdef void _reread_env(Env *e, const Stages *s, double faster) noexcept nogil:
    e.sustain = _sustain_of(_step_of(s.sustain))
    if e.stage == RISING:
        e.step = _rise_of(_attack_step(s, faster))
    if e.stage == FALLING:
        e.step = _fall_of(_step_of(s.decay))
    if e.stage == HOLDING:
        e.level = e.sustain
    if e.stage == LEAVING:
        e.step = _fall_of(_step_of(s.release))


cdef void _release_env(Env *e, const Stages *s) noexcept nogil:
    e.stage = LEAVING
    e.step = _fall_of(_step_of(s.release))


cdef void _move_env(Env *e, const Stages *s) noexcept nogil:
    """Move an envelope on by a block."""
    cdef double above
    if e.stage == RISING:
        e.level = <double>e.level + e.step
        if e.level >= 1:
            e.stage = FALLING
            e.level = 1
            e.step = _fall_of(_step_of(s.decay))
    elif e.stage == FALLING:
        above = <double>e.level - e.sustain
        if fabs(above) < FADED:
            e.stage = HOLDING
            e.level = e.sustain
        else:
            e.level = above * e.step + e.sustain
    elif e.stage == LEAVING:
        e.level *= e.step
        if e.level < FADED:
            e.stage = OVER
            e.level = 0


# ---------------------------------------------------------------- modulators

ctypedef struct Mod:
    const ModShape *shape
    float phase
    int point                               # the point of the shape that it is at

# The length of a turn in ticks, for the sixteen steps that the rate has with sync.
cdef float SYNCED[16]
SYNCED[:] = [245760, 184320, 122880, 107520, 92160, 76800, 61440, 46080, 30720, 23040, 15360,
             11520, 7680, 5120, 3840, 1920]


cdef inline void _start_mod(Mod *m, const Settings *s, int which) noexcept nogil:
    m.shape = s.shapes + s.mod[which].curve
    m.phase = 0
    m.point = 0


cdef void _find_point(Mod *m, int once) noexcept nogil:
    """Find the point of the shape that the phase is at. Past the end, it loops or stays there."""
    cdef int last = m.shape.count - 1
    cdef const float *points = m.shape.points
    if m.phase >= points[2 * last]:
        if once:
            m.phase = points[2 * last]
        else:
            m.phase = fmod(m.phase, points[2 * last])
            m.point = 0
    while m.point > 0 and m.phase < points[2 * m.point]:
        m.point -= 1
    while m.point < last and m.phase >= points[2 * m.point + 2]:
        m.point += 1


cdef void _move_mod(Mod *m, const ModSettings *s, double ticks,
                    double ticks_per_block) noexcept nogil:
    """Move a modulator on by a block. With sync it follows the song's ticks, otherwise its rate."""
    cdef float length, step
    if s.sync:
        length = SYNCED[s.rate * 15 // 127]
        if s.once:
            m.phase += ticks_per_block / length
        else:
            m.phase = ticks / length
    elif s.rate:
        step = 0.05 * pow(1000, s.rate / 127.0) * BLOCK / tables.rate
        m.phase = <double>m.phase + step
    else:
        return
    _find_point(m, s.once)


cdef double _mod_value(const Mod *m) noexcept nogil:
    """The value of a modulator now, in steps or between its points."""
    cdef const float *p = m.shape.points + 2 * m.point
    cdef double x0, y0
    if not m.shape.smooth or m.point == m.shape.count - 1:
        return p[1]
    x0 = p[0]
    y0 = p[1]
    return (m.phase - x0) / (p[2] - x0) * (p[3] - y0) + y0


# ---------------------------------------------------------------- oscillators

ctypedef struct Grain:
    int step                                # frames between neighbouring grains in the table
    int pos, frac                           # where it plays, and the part of a frame in 1/32768
    int speed                               # how far it moves in a frame, in 1/32768
    int end
    int fade[2]                             # the weights of the two neighbours

ctypedef struct Osc:
    int place                               # in the sound, 32768 for each grain
    float phase, low, level
    Grain grains[2]
    Env env

# What moves an oscillator and its filter in a block.
ctypedef struct Moves:
    float pitch, index, shift, level, filter, motion

ctypedef struct Pace:
    float freq, period, twice_cos, leak


cdef Pace _pace_of(int cents) noexcept nogil:
    """An oscillator turns at half its pitch, because two grains overlap all the time."""
    cdef double hertz = exp2(cents / 1200.0 - 4) * MIDDLE_C, half = hertz / 2 / tables.rate
    cdef double freq = fmax(0.5 / (tables.rate / 2), half)
    cdef Pace pace
    pace.freq = freq
    pace.period = 1 / freq
    pace.twice_cos = 2 * cos(2 * M_PI * freq)
    pace.leak = 1 - exp(-2 * M_PI * half)
    return pace


cdef double _osc_level(const Osc *o, const OscSettings *s, double moved) noexcept nogil:
    if not s.on or s.gain.now <= GAIN_FLOOR or o.env.stage == OVER:
        return 0
    return _loud(s.gain.now + moved) * o.env.level * <float>s.grains.gain


cdef inline double _osc_pitch(const OscSettings *s, double moved) noexcept nogil:
    return clamp(<float>s.grains.tune + s.pitch + moved, -4, 4)


cdef inline int _wrapped(int place, int first, int length) noexcept nogil:
    """A place in the sound that went on past its loop, back in it."""
    return (place - first) % length + first


cdef void _place_grain(Osc *o, const OscSettings *s, Grain *g, double phase, const Pace *pace,
                       double pitch, double index, double motion, double shift) noexcept nogil:
    """Place one of the grains, where the oscillator is phase cycles past its start."""
    cdef const Graintable *t = s.grains
    cdef float up = pitch - <float>t.root
    cdef double x = clamp(as_float(up + 8), 0, 16 - TINY)
    cdef int i = <int>x
    cdef double part = x - i
    cdef const Range *r = t.ranges + i
    cdef const Range *next_range = r + 1 if i < RANGES - 1 else r
    cdef float speed = _blend(r.speed, next_range.speed, part)
    cdef float tone = _blend(r.shift, next_range.shift, part) + up + shift
    cdef double lost = log2(44100 / tables.rate) if tables.rate < 44100 else 0
    r = t.ranges + <int>clamp(as_float(tone + 8) + lost, 0, 16)

    # How far the grain moves in a frame, in 1/32768, for its pitch in octaves.
    cdef int cents = _near((clamp(tone + r.ratio, -4, 4) + 4) * 1200)
    cdef int step = <int>fmin(0x100000,
                              round(exp2(cents / 1200.0 - 4) * 44100 / tables.rate * 32768))
    cdef int offset = <int>as_float(<double>step * phase * pace.period)
    cdef int first = t.loop << 15, frames = t.count << 15
    cdef int length = frames - 32768 - first + 1
    cdef int place = o.place + <int>as_float((frames - 32768) * index)
    if t.bounce:
        if place >= first + 2 * length:
            place = _wrapped(place, first, 2 * length)
        if place >= first + length:
            place = 2 * (first + length) - place - 1
    elif place >= first + length:
        place = _wrapped(place, first, length)
    if place < 0:
        place = 0

    cdef int end = r.start + r.length
    cdef int pos = (place >> 15) * r.step + r.first + (offset >> 15)
    cdef const whole *fade = r.fade + 2 * ((place & 0x7fff) >> 8)
    if pos < r.start:
        pos = r.start
    if pos > end:
        pos = end
    g.step = r.step
    g.pos = pos
    g.frac = offset & 0x7fff
    g.speed = step
    g.end = end
    g.fade[0] = fade[0]
    g.fade[1] = fade[1]

    cdef int move
    if length > 0 and motion > -5.99:
        move = _near((clamp(speed + motion, -8, 8) + 8) * 120)
        if move:
            o.place += <int>round(exp2(move / 120.0 - 8) * 32768)
    if o.place >= first + 2 * length:
        o.place = _wrapped(o.place, first, 2 * length)


cdef inline int _between(const int16_t *x, int frac) noexcept nogil:
    return ((x[1] - x[0]) * frac >> 15) + x[0]


cdef void _play_grain(Grain *g, const int16_t *audio, float *out, int count) noexcept nogil:
    """Every grain is a mix of two neighbouring ones from the table."""
    cdef const int16_t *x
    cdef int i, total
    if g.pos >= g.end:
        memset(out, 0, count * sizeof(float))
        return
    for i in range(count):
        x = audio + g.pos
        total = _between(x, g.frac) * g.fade[0] + _between(x + g.step, g.frac) * g.fade[1]
        out[i] = (total >> 15) / 32768.0
        g.frac += g.speed
        g.pos += g.frac >> 15
        g.frac &= 0x7fff


cdef void _start_osc(Osc *o, const OscSettings *s, const Moves *m, double faster,
                     bint gated) noexcept nogil:
    if gated:
        _wait_env(&o.env)
    else:
        _start_env(&o.env, &s.env, faster)
    o.place = 0
    o.low = 0
    o.phase = -0.5
    o.level = _osc_level(o, s, m.level)
    cdef double pitch = _osc_pitch(s, m.pitch), index = s.index.now + m.index
    cdef double shift = s.shift.now + m.shift
    cdef Pace pace = _pace_of(_near((pitch + 4) * 1200))
    _place_grain(o, s, &o.grains[1], 0, &pace, pitch, index, s.motion, shift)
    _place_grain(o, s, &o.grains[0], -0.5, &pace, pitch, index, s.motion, shift)


cdef inline double _cosine(double phase) noexcept nogil:
    """The cosine of a phase from -0.5 to 0.5, nearly."""
    cdef double x = phase * phase
    return ((((52.90157318 * x - 85.04795837) * x + 64.88814545) * x - 19.72719574) * x
            + 0.9996777177)


cdef inline double _next_phase(float phase, float freq) noexcept nogil:
    """The phase of a cosine one block on, from -0.5 to 0.5."""
    cdef double end = freq * 64.0 + phase
    while end >= 0.5:
        end -= 1
    return end


cdef void _play_osc(Osc *o, const OscSettings *s, const Moves *m, Signal *out) noexcept nogil:
    _hush(out)
    cdef float level = _osc_level(o, s, m.level)
    if o.level < FADED and level < FADED:
        return
    cdef double pitch = _osc_pitch(s, m.pitch), index = s.index.now + m.index
    cdef double shift = s.shift.now + m.shift, motion = s.motion + m.motion
    cdef Pace pace = _pace_of(_near((pitch + 4) * 1200))

    # The two grains play until one of them ends, and a new one is placed there.
    cdef float other[BLOCK + 2]
    cdef float phase = o.phase
    cdef int upcoming = 1, done = 0, count
    cdef bint starts
    if phase >= 0:
        upcoming = 0
        phase -= 0.5
    while done < BLOCK:
        count = BLOCK - done
        starts = count * <double>pace.freq + phase >= 0
        if starts:
            count = <int>as_float(-(phase * <double>pace.period)) + 1
        _play_grain(&o.grains[0], s.grains.audio, out.data + done, count)
        _play_grain(&o.grains[1], s.grains.audio, other + done, count)
        done += count
        if not starts:
            break
        phase = count * <double>pace.freq - 0.5 + phase
        _place_grain(o, s, &o.grains[upcoming], phase, &pace, pitch, index, motion, shift)
        upcoming = 1 - upcoming

    # They are mixed by a cosine, and a little of the lowest part is taken away.
    cdef double second = <double>o.phase + pace.freq, low = o.low, x
    if second >= 0.5:
        second -= 1
    cdef float w0 = _cosine(o.phase) / -2, w1 = _cosine(second) / -2, w2
    cdef int i
    for i in range(BLOCK):
        x = (<double>other[i] - out.data[i]) * (w0 + 0.5) + out.data[i]
        low -= (x + low) * pace.leak
        out.data[i] = x + low
        w2 = <double>pace.twice_cos * w1 - w0
        w0 = w1
        w1 = w2
    o.low = 0 if fabs(low) < TINY else low
    o.phase = _next_phase(o.phase, pace.freq)
    out.start = o.level
    out.end = o.level = level


# ---------------------------------------------------------------- filters

cdef enum:
    LOW_PASS, BAND_PASS, COMB_PLUS, COMB_MINUS, RING

ctypedef struct VoiceFilter:
    int mode
    float y1, y2                            # the two-pole filters
    int step                                # row of the last block
    int write, delay, full                  # the comb filters
    float level
    float phase                             # the ring modulator
    float memory[COMB + 5]


cdef inline double _filter_place(double octave) noexcept nogil:
    """The place in the table of tones, for a frequency in octaves from middle C."""
    return as_float((clamp(octave, -3, 7) + 3) * 24)


cdef void _reset_filter(VoiceFilter *f, int mode, double octave) noexcept nogil:
    cdef double x = _filter_place(octave)
    cdef int i = <int>x
    cdef const Tone *t = tables.tones + i
    memset(f, 0, sizeof(VoiceFilter))
    f.mode = mode
    f.step = i
    f.write = 4
    f.delay = <int>_blend(t.delay, t[1].delay, x - i)


cdef bint _filter_rests(const VoiceFilter *f) noexcept nogil:
    if f.mode == LOW_PASS or f.mode == BAND_PASS:
        return fabs(f.y1) < FADED and fabs(f.y2) < FADED
    if f.mode == COMB_PLUS or f.mode == COMB_MINUS:
        return f.level < 1e-4
    return True


cdef void _two_poles(VoiceFilter *f, Signal *s, double x, double res) noexcept nogil:
    """Low pass and band pass. When the frequency jumps, the state is turned into one that goes on
    with the same sound."""
    cdef bint sound = not _silent(s), band = f.mode == BAND_PASS
    cdef int i = <int>x, k
    cdef double part = as_float(x - i)
    cdef const Row *r = &tables.rows[_near((res if sound else fmin(res, 0.25)) * 31)][i]
    cdef float b1 = _blend(r.b1, r[1].b1, part), b2 = _blend(r.b2, r[1].b2, part)
    cdef float gain = _blend(r.band, r[1].band, part) if band else _blend(r.gain, r[1].gain, part)
    cdef double y1 = f.y1, y2 = f.y2, total, y
    cdef const Tone *was
    cdef const Tone *now
    if i != f.step:
        was = tables.tones + f.step
        now = tables.tones + i
        f.step = i
        if band:
            total = (y1 + y2) / now.tangent * was.tangent
            y1 = (y1 + total - y2) / 2
            y2 = total - y1
        else:
            y2 = (y2 - y1 * was.cosine) / was.sine * now.sine + y1 * now.cosine
    if sound:
        _scale(s, gain, gain)
    _settle(s)                              # silence becomes a block of zeros
    for k in range(BLOCK):
        y = b1 * y1 + b2 * y2 + s.data[k]
        s.data[k] = y - y1 if band else y
        y2 = y1
        y1 = y
    f.y1 = 0 if fabs(y1) < TINY else y1
    f.y2 = 0 if fabs(y2) < TINY else y2


cdef void _comb(VoiceFilter *f, Signal *s, double x, double res) noexcept nogil:
    cdef bint sound = not _silent(s)
    cdef int i = <int>x, knob = _near(res * 255)
    cdef const Tone *t = tables.tones + i
    cdef int delay = <int>_blend(t.delay, t[1].delay, x - i)
    cdef int step = (f.delay - delay) * 4 // BLOCK, pos = (f.write << 15) - f.delay
    cdef float back = 1 - exp(-4 * (knob / 255.0)), gain = _decibels(-3 * (2 * (knob / 255.0) + 1))
    cdef double sign = 1 if f.mode == COMB_PLUS else -1, late
    cdef const float *m
    cdef int k, j
    if sound:
        _scale(s, gain, gain)
    _settle(s)
    for k in range(0, BLOCK, 4):            # the delay moves every four frames
        for j in range(4):
            late = 0
            if pos >= 0 or f.full:
                m = f.memory + ((pos >> 15) & (COMB - 1)) + j
                late = sign * _blend(m[0], m[1], (pos & 0x7fff) / 32768.0)
            f.memory[f.write + k + j] = back * late + s.data[k + j]
            s.data[k + j] += late
        pos += 4 * 32768 + step
    f.level = 1 if sound else f.level * tables.rows[knob // 8][i].keep
    f.delay = delay
    f.write += BLOCK
    if f.write == COMB + 4:
        memcpy(f.memory, f.memory + COMB, 4 * sizeof(float))
        f.write = 4
        f.full = 1


cdef void _ring(VoiceFilter *f, Signal *s, double x, double res) noexcept nogil:
    if _silent(s):
        return
    cdef int i = <int>x, k
    cdef const Tone *t = tables.tones + i
    cdef float freq = _blend(t.freq, t[1].freq, x - i)
    cdef double part = sin(M_PI / 2 * (_near(res * 255) / 255.0))
    cdef double wet = fmax(FADED, part * part), dry = 1 / wet - 1
    cdef double gain = wet * sqrt(2 / (3 * wet * wet - 4 * wet + 2))
    cdef double y = freq - 0.25, y2 = y * y, second = <double>freq + f.phase
    cdef float twice_cos = (((142.551651 * y2 - 162.7369232) * y2 + 82.67579651) * y2
                            - 12.56633759) * y
    cdef float last = _cosine(f.phase), now = _cosine(second - 1 if second >= 0.5 else second), turn
    _scale(s, gain, gain)
    for k in range(BLOCK):
        turn = <double>twice_cos * now - last
        s.data[k] *= turn + dry
        last = now
        now = turn
    f.phase = _next_phase(f.phase, freq)


cdef void _run_filter(VoiceFilter *f, const FilterSettings *s, double moved,
                      Signal *sound) noexcept nogil:
    if f.mode < 0 or (_silent(sound) and _filter_rests(f)):
        return
    cdef double x = _filter_place(s.freq.now + moved)
    if f.mode == RING:
        _ring(f, sound, x, s.res.now)
    elif f.mode == COMB_PLUS or f.mode == COMB_MINUS:
        _comb(f, sound, x, s.res.now)
    else:
        _two_poles(f, sound, x, s.res.now)


# ---------------------------------------------------------------- the shaper

cdef enum:
    SINE, SATURATE, CLIP, QUANTIZE, NOISE


cdef void _shaper_gains(int mode, double x, double *gain_in, double *gain_out) noexcept nogil:
    """Each mode has a gain before and after, so that it stays about as loud."""
    cdef double g, a, b
    if mode == SINE:
        gain_in[0] = pow(64, x) / 16
        a = 4 * M_PI * gain_in[0]
        gain_out[0] = sqrt(2 / (3 - 3 * sin(a) / a))
    elif mode == SATURATE:
        gain_in[0] = g = _decibels(48 * x - 12)
        a = (13.5 * g + 15) / ((g + 2) * (g + 1))
        b = (24 * log(g / 2 + 1) + 3 * log(g + 1)) / g
        gain_out[0] = sqrt(1 / (a - b + 7.5))
    elif mode == CLIP:
        gain_in[0] = g = _decibels(48 * x)
        gain_out[0] = sqrt(g / (3 * g - 2))
    elif mode == QUANTIZE:
        a = exp2(9 * x + 6)
        gain_in[0] = g = 32768 / a
        gain_out[0] = sqrt(2 * g * g / ((2 * g + 1) * (g + 1))) * a / 32768
    else:
        g = fmax(FADED, _decibels(42 * x - 42))
        gain_in[0] = g * sqrt(3 / (4 * g * g - 6 * g + 3))
        gain_out[0] = fmax(TINY, 1 / g - 1)    # how much of the sound is left as it was


cdef inline double _shaped(int mode, double x) noexcept nogil:
    if mode == SINE:                        # nearly sin(2 pi x)
        x = fabs(x - 0.25)
        if x > 100:
            x = 0
        while x > 0.5:
            x -= 1
        x *= x
        return ((61.57175446 - 61.00111008 * x) * x - 19.58936882) * x + 0.998971045
    if mode == SATURATE:
        return 2 * x / (2 + x) if x >= 0 else x / (1 - x)
    if mode == CLIP:
        return clamp(x, -1, 1)
    if mode == QUANTIZE:
        return trunc(as_float(x + (-0.999 if x < 0 else 0.999))) + 1e-6
    return x


cdef void _run_shaper(uint32_t *seed, int mode, double amount, Signal *s) noexcept nogil:
    cdef double gain_in, gain_out
    cdef uint32_t place = 0
    cdef int i
    if _silent(s):
        return
    _shaper_gains(mode, _near(amount * 255) / 255.0, &gain_in, &gain_out)
    _scale(s, as_float(gain_in), as_float(gain_in))
    if mode == NOISE:                       # the sound times noise, and some of it as it was
        for i in range(BLOCK):
            if i % 4 == 0:
                place += seed[0]
            s.data[i] *= <double>as_float(gain_out) + tables.noise[(place >> 22) + i % 4]
        seed[0] = _shuffle(seed[0])
        return
    _settle(s)
    for i in range(BLOCK):
        s.data[i] = _shaped(mode, s.data[i])
    _scale(s, as_float(gain_out), as_float(gain_out))


# ---------------------------------------------------------------- voices

ctypedef struct GrainVoice:
    bint used, sounding, held               # a voice that is cut fades before it is free
    long age
    int key, velocity
    float key_now, velocity_now             # these glide with portamento
    Mod mods[2]                             # A, B
    Osc osc[2]                              # B, A
    VoiceFilter filter[2]                   # B, A
    uint32_t noise                          # the seed of the shaper's noise
    Env sweep                               # the filter envelope
    float fade[2]                           # at the start and the end of the block

ctypedef struct Key:
    int key, velocity


cdef inline double _part(double amount, double x) noexcept nogil:
    """An amount that takes away when it is above zero, and gives below it."""
    return amount * (x - 1) if amount > 0 else amount * x


cdef inline double _from_mod_b(const ModShape *shape, float amount, double x) noexcept nogil:
    return (x + 1) * amount if shape.both_ways and amount < 0 else _part(amount, x)


cdef inline bint _aimed(int target, int osc) noexcept nogil:
    """Whether a target switch, which says B, both or A, includes an oscillator."""
    return target == 1 or target == 2 * osc


cdef void _modulate(const GrainVoice *v, const Settings *s, Moves moves[2]) noexcept nogil:
    """What the keys, the wheels, the cables and the modulators do to each oscillator."""
    cdef const double *knob = &s.knob[0]
    cdef double octave = (v.key_now - 60.0) / 12, velocity = v.velocity_now * <double>PER_STEP
    cdef double pitch = <double>s.bend.now * as_float(knob[BEND_RANGE] / 12) + octave
    cdef float amount[2]                    # of the modulators, for B and for A
    cdef double wheel = clamp(<double>s.wheel.now + s.wheel_added, 0, 1)
    cdef double sweep = clamp(velocity * 8 * _signed_knob(s, VELOCITY_SWEEP) + s.sweep_amount.now,
                              0, 8)
    cdef double level
    cdef const Added *more
    cdef int i
    sweep *= -v.sweep.level if knob[SWEEP_INVERT] else v.sweep.level
    for i in range(2):
        level = 48 * _signed_knob(s, VELOCITY_LEVEL_A if i else VELOCITY_LEVEL_B)
        moves[i].pitch = pitch
        moves[i].index = moves[i].shift = moves[i].filter = moves[i].motion = 0
        moves[i].level = _part(level, velocity)
        amount[i] = 1
        if _aimed(<int>knob[VELOCITY_TARGET], i):
            moves[i].shift += velocity * 3 * _signed_knob(s, VELOCITY_SHIFT)
            amount[i] = _part(_signed_knob(s, VELOCITY_MOD), velocity) + 1
        if s.filter[i].sweep:
            moves[i].filter += sweep
        if s.filter[i].keys:
            moves[i].filter += octave
        more = &s.added[i]
        moves[i].pitch += more.pitch
        moves[i].filter += more.filter
        moves[i].index += more.index
        moves[i].shift += more.shift
        moves[i].level += more.level
        amount[i] *= more.amount
        if _aimed(<int>knob[WHEEL_TARGET], i):
            moves[i].index += wheel * _signed_knob(s, WHEEL_INDEX)
            moves[i].shift += wheel * 3 * _signed_knob(s, WHEEL_SHIFT)
            moves[i].filter += wheel * 8 * _signed_knob(s, WHEEL_FILTER)
            amount[i] *= _part(_signed_knob(s, WHEEL_MOD), wheel) + 1
    if s.mod[1].on:
        _modulate_b(v, s, moves, amount)
    if s.mod[0].on:
        _modulate_a(v, s, moves, amount[1])


cdef void _modulate_b(const GrainVoice *v, const Settings *s, Moves moves[2],
                      float amount[2]) noexcept nogil:
    """What is aimed at oscillator B also moves modulator B."""
    cdef const ModShape *shape = v.mods[1].shape
    cdef float x = _mod_value(&v.mods[1]), by = clamp(amount[0], -1, 1)
    cdef double filter = _signed_knob(s, B_FILTER)
    cdef double most = 30 if shape.both_ways else 60
    cdef double depth = by * most * _squared(_signed_knob(s, B_LEVEL))
    cdef double level = _from_mod_b(shape, depth, x)
    cdef int i
    for i in range(2):
        if _aimed(s.mod[1].target, i):
            moves[i].level += level
            moves[i].filter += as_float(x * 8) * filter * filter * filter * by
            moves[i].motion += 12 * _signed_knob(s, B_MOTION) * x * by
    amount[1] *= _from_mod_b(shape, by * _signed_knob(s, B_MOD_A), x) + 1


cdef void _modulate_a(const GrainVoice *v, const Settings *s, Moves moves[2],
                      float amount) noexcept nogil:
    """What modulator A does to the pitch, index and shift of the oscillators it is aimed at."""
    cdef double x = _mod_value(&v.mods[0]) * clamp(amount, -1, 1)
    cdef double far = _signed_knob(s, A_PITCH)
    cdef int i
    for i in range(2):
        if _aimed(s.mod[0].target, i):
            moves[i].pitch += x * 3 * far * far * far
            moves[i].index += x * _squared(_signed_knob(s, A_INDEX))
            moves[i].shift += x * 3 * _signed_knob(s, A_SHIFT)


cdef double _faster_attack(const GrainVoice *v, const Settings *s, int osc) noexcept nogil:
    if not _aimed(<int>s.knob[VELOCITY_TARGET], osc):
        return 0
    return v.velocity_now * <double>PER_STEP * _signed_knob(s, VELOCITY_ATTACK)


cdef void _start_voice(GrainVoice *v, const Settings *s, double key_now, double velocity_now,
                       int key, int velocity, long age, bint osc_gated,
                       bint sweep_gated) noexcept nogil:
    cdef Moves moves[2]
    cdef int i
    v.used = v.sounding = v.held = True
    v.age = age
    v.key = key
    v.velocity = velocity
    v.key_now = key_now
    v.velocity_now = velocity_now
    for i in range(2):
        _start_mod(&v.mods[i], s, i)
    if sweep_gated:
        _wait_env(&v.sweep)
    else:
        _start_env(&v.sweep, &s.sweep, 0)
    _modulate(v, s, moves)
    for i in range(2):
        _start_osc(&v.osc[i], &s.osc[i], &moves[i], _faster_attack(v, s, i), osc_gated)
        _reset_filter(&v.filter[i], s.filter[i].mode, s.filter[i].freq.now + moves[i].filter)
    v.fade[0] = v.fade[1] = 1


cdef void _reread_voice(GrainVoice *v, const Settings *s, const Moves moves[2]) noexcept nogil:
    """Take new knobs into a voice that plays: curves, envelopes and the modes of the filters."""
    cdef const ModShape *shape
    cdef int i
    for i in range(2):
        shape = s.shapes + s.mod[i].curve   # a new curve: find the point that the phase is at
        if shape != v.mods[i].shape:
            v.mods[i].shape = shape
            v.mods[i].point = 0
            _find_point(&v.mods[i], s.mod[i].once)
        _reread_env(&v.osc[i].env, &s.osc[i].env, _faster_attack(v, s, i))
        if v.filter[i].mode != s.filter[i].mode:
            _reset_filter(&v.filter[i], s.filter[i].mode, s.filter[i].freq.now + moves[i].filter)
    _reread_env(&v.sweep, &s.sweep, 0)


cdef void _run_filters(GrainVoice *v, const Settings *s, const Moves moves[2], Signal *b, Signal *a,
                       Signal out[2]) noexcept nogil:
    """The way through the filters. Filter B and the shaper can be left out, filter A cannot."""
    cdef const double *knob = &s.knob[0]
    cdef double start = v.fade[0], end = v.fade[1]
    _run_filter(&v.filter[0], &s.filter[0], moves[0].filter, b)
    if knob[FILTER_B_TO_SHAPER]:
        _add(b, 1, 1, a)
    else:
        _add(b, start, end, &out[0])
    if knob[SHAPER_ON]:
        _run_shaper(&v.noise, <int>knob[SHAPER_MODE], s.shape.now, a)
    _run_filter(&v.filter[1], &s.filter[1], moves[1].filter, a)
    _add(a, start, end, &out[1])
    v.fade[0] = v.fade[1]


cdef void _play_voice(GrainVoice *v, const Settings *s, const Moves moves[2], Signal out[2],
                      Signal *direct[2]) noexcept nogil:
    """An oscillator whose own output is in use only plays there."""
    cdef Signal b, a
    cdef Signal *own[2]
    cdef const double *knob = &s.knob[0]
    cdef double start = v.fade[0], end = v.fade[1]
    cdef int k
    _play_osc(&v.osc[0], &s.osc[0], &moves[0], &b)
    _play_osc(&v.osc[1], &s.osc[1], &moves[1], &a)
    own[0] = &b
    own[1] = &a
    for k in range(2):
        if direct[k] != NULL:
            _add(own[k], start, end, direct[k])
            _hush(own[k])
    if not knob[B_TO_FILTER_B]:
        _add(&b, start, end, &out[0])
        _hush(&b)
    if knob[A_TO_FILTER_B]:
        _add(&a, 1, 1, &b)
    if not knob[A_TO_SHAPER]:
        if not knob[A_TO_FILTER_B]:
            _add(&a, start, end, &out[1])
        _hush(&a)
    _run_filters(v, s, moves, &b, &a, out)


# ---------------------------------------------------------------- cables and outputs

cdef inline double _cv(Curve curve, long block) noexcept nogil:
    return at(curve, block * BLOCK)


cdef void _gate_sweep(Env *sweep, const Settings *s, bint was_open, bint is_open) noexcept nogil:
    if is_open and not was_open:
        _trigger_env(sweep, &s.sweep, 0)
    if not is_open and was_open:
        _release_env(sweep, &s.sweep)


cdef void _take_in(const float[:, ::1] sound, long frame, Signal *out) noexcept nogil:
    """A block of the left side of an audio input, or silence without one. Past its end, the
    input is silent."""
    cdef int i
    if sound is None:
        _hush(out)
        return
    out.start = out.end = OUTSIDE_GAIN
    for i in range(BLOCK):
        out.data[i] = sound[frame + i, 0] if frame + i < sound.shape[0] else 0


cdef void _write_alone(Signal *alone, float[:, ::1] frames, long t) noexcept nogil:
    """The output of an oscillator goes to both sides of its own output, by the volume knob."""
    cdef long i
    _scale(alone, 0.1, 0.1)
    if _silent(alone):
        return
    _settle(alone)
    for i in range(min(BLOCK, frames.shape[0] - t)):
        frames[t + i, 0] = frames[t + i, 1] = alone.data[i]


cdef void _set_graintable(Graintable *table, graintable) except *:
    """Take a graintable as read_graintable() gives it: its Grains and its sound."""
    grains, sound = graintable
    cdef const Range[::1] ranges = grains.ranges
    cdef const int16_t[::1] audio = sound
    table.root = grains.root
    table.gain = grains.gain
    table.tune = grains.tune
    table.count = grains.count
    table.loop = grains.loop
    table.bounce = grains.bounce
    table.ranges = &ranges[0]
    table.audio = &audio[0]


cdef float[:, ::1] _frames_of(Stereo sound):
    return sound.frames if sound is not None else None


# ---------------------------------------------------------------- the device

@cython.final
cdef class _Malstrom:
    """A Malstrom as it plays one sound: its knobs, its voices and what the cables bring. It is made
    with the graintables, shapes and cables of the sound, and _play() plays it."""

    cdef Settings settings
    cdef GrainVoice voices[MOST]
    cdef int slots, limit, legato, last
    cdef long clock
    cdef Key waiting[WAITING]               # keys that are down, but not heard
    cdef int waits
    cdef double ticks, ticks_per_block
    cdef Cables cables
    cdef bint gates[2]                      # whether those of oscillators and sweep are open
    # This voice always runs. It filters what comes in through the audio jacks, and its
    # modulators and its sweep are what the control outputs give. Every note starts them anew.
    cdef GrainVoice outside
    cdef ModShape shapes[SHAPES]
    cdef Graintable graintables[2]          # B, A
    cdef float master[2]                    # the gains of the last block and of this one
    cdef float spread[2]

    def __init__(self, graintable_a, graintable_b, shapes, modulation, double level_trim,
                 double amount_trim, wheel, osc_gate, sweep_gate):
        cdef Settings *s = &self.settings
        cdef int k
        self._set_shapes(shapes)
        _set_graintable(&self.graintables[0], graintable_b)
        _set_graintable(&self.graintables[1], graintable_a)
        s.osc[0].grains = &self.graintables[0]
        s.osc[1].grains = &self.graintables[1]
        for k in range(CV_KINDS):
            self.cables.kinds[k] = curve_of(modulation[k])
        self.cables.wheel = curve_of(wheel)
        self.cables.osc_gate = curve_of(osc_gate)
        self.cables.sweep_gate = curve_of(sweep_gate)
        self.cables.level_trim = level_trim
        self.cables.amount_trim = amount_trim
        self.last = -1
        s.added[0].amount = s.added[1].amount = 1
        for k in range(MOST):
            self.voices[k].noise = FIRST_SEED

    cdef void _set_shapes(self, shapes) except *:
        cdef const float[::1] points
        cdef int k
        if len(shapes) != SHAPES:
            raise ValueError(f"A modulator has {SHAPES} shapes, not {len(shapes)}")
        for k, (both_ways, smooth, numbers) in enumerate(shapes):
            points = numbers
            self.shapes[k].both_ways = both_ways
            self.shapes[k].smooth = smooth
            self.shapes[k].count = points.shape[0] // 2
            self.shapes[k].points = &points[0]
        self.settings.shapes = self.shapes

    # ------------------------------------------------------------ knobs

    cdef void _read_knobs(self) noexcept nogil:
        cdef Settings *s = &self.settings
        cdef const double *knob = &s.knob[0]
        _read_mod(&s.mod[0], knob + MOD_A)
        _read_mod(&s.mod[1], knob + MOD_B)
        _read_osc(s, &s.osc[0], OSC_B)
        _read_osc(s, &s.osc[1], OSC_A)
        _read_filter(s, &s.filter[0], FILTER_B, FILTER_B_SWEEP, FILTER_B_KEYS)
        _read_filter(s, &s.filter[1], FILTER_A, FILTER_A_SWEEP, FILTER_A_KEYS)
        s.sweep = _read_stages(s, SWEEP_ATTACK)
        aim(&s.sweep_amount, knob[SWEEP_AMOUNT] * PER_STEP * 8, 0.4 / 2)
        aim(&s.shape, knob[SHAPER_AMOUNT] * PER_STEP, 0.4 / 1)
        aim(&s.master, knob[MASTER] * PER_STEP * 84 - 60, 0.4 / 60)
        aim(&s.spread, knob[SPREAD] * PER_STEP * -36, 0.4 / 36)
        aim(&s.bend, clamp(knob[BEND] / 8064, -1, 1), 0.4 / 1)
        aim(&s.wheel, knob[WHEEL] * PER_STEP, 0.4 / 1)

    cdef void _follow_all(self, bint jump) noexcept nogil:
        """Move the smoothed knobs, each with the span of its values."""
        cdef Settings *s = &self.settings
        cdef int i
        for i in range(2):
            _move_knob(&s.osc[i].index, 1, jump)
            _move_knob(&s.osc[i].shift, 6, jump)
            _move_knob(&s.osc[i].gain, 60, jump)
            _move_knob(&s.filter[i].freq, 8, jump)
            _move_knob(&s.filter[i].res, 1, jump)
        _move_knob(&s.sweep_amount, 2, jump)
        _move_knob(&s.shape, 1, jump)
        _move_knob(&s.master, 60, jump)
        _move_knob(&s.spread, 36, jump)
        _move_knob(&s.bend, 1, jump)
        _move_knob(&s.wheel, 1, jump)

    # ------------------------------------------------------------ notes

    cdef int _sounding(self) noexcept nogil:
        cdef int count = 0, i
        for i in range(self.slots):
            count += self.voices[i].sounding
        return count

    cdef inline GrainVoice *_last_voice(self) noexcept nogil:
        """The voice of the last note, or NULL before the first."""
        return NULL if self.last < 0 else &self.voices[self.last]

    cdef void _cut(self, GrainVoice *v) noexcept nogil:
        v.sounding = v.held = False
        v.age = self.clock
        self.clock += 1

    cdef void _make_room(self, int key) noexcept nogil:
        """Cut the voice that will be missed least: the same key, one that was let go, or one from
        the middle. The oldest of those goes first."""
        # The rank adds weights in that order of importance, with the age below them all.
        cdef int low = key, high = key, i
        cdef long most = -1, rank
        cdef GrainVoice *least = NULL
        cdef GrainVoice *v
        for i in range(self.slots):
            v = &self.voices[i]
            if v.sounding:
                low = min(v.key, low)
                high = max(v.key, high)
        for i in range(self.slots):
            v = &self.voices[i]
            if not v.sounding:
                continue
            rank = min(self.clock - v.age, 0xffff)
            if v.key == key:
                rank += 0x1000000
            if not v.held:
                rank += 0x200000
            if v.key != low:
                rank += 0x10000 if v.key == high else 0x20000
            if rank >= most:
                most = rank
                least = v
        if least != NULL:
            self._cut(least)

    cdef void _set_limit(self, int limit) noexcept nogil:
        """Set the polyphony. Voices over it are cut, and SPARE more are kept for fading notes."""
        cdef int i
        limit = min(max(limit, 1), MOST - SPARE)   # a damaged song can hold any number
        if limit == self.limit:
            return
        while self._sounding() > limit:
            self._make_room(60)
        self.limit = limit
        for i in range(limit + SPARE, self.slots):
            self.voices[i].used = self.voices[i].sounding = False
        self.slots = limit + SPARE

    cdef int _free_voice(self) noexcept nogil:
        """A voice that is not used, or else the one that has faded longest."""
        cdef int best = -1, i
        for i in range(self.slots):
            if not self.voices[i].used:
                return i
        for i in range(self.slots):
            if not self.voices[i].sounding and (best < 0
                                                or self.voices[i].age <= self.voices[best].age):
                best = i
        return best

    cdef void _new_voice(self, double key_now, double velocity_now, int key,
                         int velocity) noexcept nogil:
        cdef const Settings *s = &self.settings
        cdef int i
        if self._sounding() >= self.limit:
            self._make_room(key)
        self.last = self._free_voice()
        _start_voice(&self.voices[self.last], s, key_now, velocity_now, key, velocity, self.clock,
                     self.cables.osc_gate.numbers != NULL, self.cables.sweep_gate.numbers != NULL)
        self.clock += 1
        for i in range(2):
            _start_mod(&self.outside.mods[i], s, i)
        _trigger_env(&self.outside.sweep, &s.sweep, 0)

    cdef void _let_go(self, GrainVoice *v) noexcept nogil:
        cdef const Settings *s = &self.settings
        cdef int i
        v.held = False
        v.age = self.clock
        self.clock += 1
        for i in range(2):
            _release_env(&v.osc[i].env, &s.osc[i].env)
        _release_env(&v.sweep, &s.sweep)
        _release_env(&self.outside.sweep, &s.sweep)

    cdef void _note_on(self, int key, int velocity) noexcept nogil:
        """Start a note. In legato mode, a held voice takes the new key and remembers the old one,
        and with portamento a new voice glides from where the last one was."""
        cdef GrainVoice *last = self._last_voice()
        if self.legato and last != NULL and last.sounding and last.held:
            if self.waits == WAITING:       # the first one is forgotten
                self.waits -= 1
                memmove(self.waiting, self.waiting + 1, self.waits * sizeof(Key))
            self.waiting[self.waits].key = last.key
            self.waiting[self.waits].velocity = last.velocity
            self.waits += 1
            last.key = key
            last.velocity = velocity
        elif not self.legato and last != NULL and self.settings.knob[PORTAMENTO]:
            self._new_voice(last.key_now, last.velocity_now, key, velocity)
        else:
            self._new_voice(key, velocity, key, velocity)

    cdef void _note_off(self, int key) noexcept nogil:
        """Let go of a key. In legato mode, the voice goes back to the key that was down before."""
        cdef GrainVoice *last = self._last_voice()
        cdef int i, kept = 0
        if not self.legato:
            for i in range(self.slots):
                if self.voices[i].held and self.voices[i].key == key:
                    self._let_go(&self.voices[i])
            return
        if last != NULL and last.held and last.key == key:
            if self.waits:                  # the key that was down before is heard again
                self.waits -= 1
                last.key = self.waiting[self.waits].key
                last.velocity = self.waiting[self.waits].velocity
            else:
                self._let_go(last)
            return
        for i in range(self.waits):
            if self.waiting[i].key != key:
                self.waiting[kept] = self.waiting[i]
                kept += 1
        self.waits = kept

    cdef void _take_events(self, const Event[::1] events, long *upcoming, long t,
                           bint knobs_only) noexcept nogil:
        """Take the events up to a frame, or only the knobs among the first of them."""
        cdef const Event *e
        while upcoming[0] < events.shape[0] and events[upcoming[0]].frame <= t:
            e = &events[upcoming[0]]
            if knobs_only and e.kind != KNOB:
                break
            if e.kind == NOTE_ON:
                self._note_on(e.id, <int>e.value)
            elif e.kind == NOTE_OFF:
                self._note_off(e.id)
            else:
                self.settings.knob[e.id] = e.value
            upcoming[0] += 1

    # ------------------------------------------------------------ cables

    cdef void _read_cables(self, long block) noexcept nogil:
        """What the CV inputs bring in a block, for each oscillator that their targets include."""
        cdef Settings *s = &self.settings
        cdef const Cables *c = &self.cables
        cdef const double *target = s.knob + CV_TARGETS
        cdef double x[CV_KINDS]
        cdef Added every                    # what an oscillator that is aimed at gets
        cdef int k, i
        for k in range(CV_KINDS):
            x[k] = _cv(c.kinds[k], block)
        every.pitch = x[CV_PITCH] * 127 / 12
        every.filter = x[CV_FILTER] * 8
        every.index = x[CV_INDEX]
        every.shift = x[CV_SHIFT] * 2
        every.level = 0
        every.amount = 1
        if c.kinds[CV_LEVEL].numbers != NULL:
            every.level = _part(60 * _squared(c.level_trim), x[CV_LEVEL])
        if c.kinds[CV_AMOUNT].numbers != NULL:
            every.amount = _part(c.amount_trim, x[CV_AMOUNT]) + 1
        for i in range(2):
            s.added[i].pitch = every.pitch if _aimed(<int>target[CV_PITCH], i) else 0
            s.added[i].filter = every.filter if _aimed(<int>target[CV_FILTER], i) else 0
            s.added[i].index = every.index if _aimed(<int>target[CV_INDEX], i) else 0
            s.added[i].shift = every.shift if _aimed(<int>target[CV_SHIFT], i) else 0
            s.added[i].level = every.level if _aimed(<int>target[CV_LEVEL], i) else 0
            s.added[i].amount = every.amount if _aimed(<int>target[CV_AMOUNT], i) else 1
        s.wheel_added = _cv(c.wheel, block)

    cdef void _read_gates(self, long block) noexcept nogil:
        """The gates start the envelopes of all notes that are held, and let them go."""
        cdef const Settings *s = &self.settings
        cdef bint osc = _cv(self.cables.osc_gate, block) > SILENT
        cdef bint sweep = _cv(self.cables.sweep_gate, block) > SILENT
        cdef GrainVoice *v
        cdef int k, i
        for k in range(self.slots):
            v = &self.voices[k]
            if not v.held:
                continue
            if osc != self.gates[0]:
                for i in range(2):
                    if osc:
                        _trigger_env(&v.osc[i].env, &s.osc[i].env, _faster_attack(v, s, i))
                    else:
                        _release_env(&v.osc[i].env, &s.osc[i].env)
            _gate_sweep(&v.sweep, s, self.gates[1], sweep)
        _gate_sweep(&self.outside.sweep, s, self.gates[1], sweep)
        self.gates[0] = osc
        self.gates[1] = sweep

    # ------------------------------------------------------------ voices

    cdef void _start_outside(self) noexcept nogil:
        cdef const Settings *s = &self.settings
        cdef GrainVoice *v = &self.outside
        cdef int i
        v.fade[0] = v.fade[1] = 1
        v.noise = FIRST_SEED
        v.sweep.stage = OVER
        for i in range(2):
            _start_mod(&v.mods[i], s, i)
            _reset_filter(&v.filter[i], s.filter[i].mode, s.filter[i].freq.now)

    cdef void _play_outside(self, Signal *b, Signal *a, Signal out[2], long block) noexcept nogil:
        """Filter the audio inputs, b and a, and move the modulators and the sweep of the
        outputs."""
        cdef GrainVoice *v = &self.outside
        cdef const Settings *s = &self.settings
        cdef const GrainVoice *last = self._last_voice()
        cdef Moves moves[2]
        cdef int i
        v.key_now = last.key_now if last != NULL else 60
        v.velocity_now = last.velocity_now if last != NULL else 127
        _modulate(v, s, moves)
        if block % TURN == 3:
            _reread_voice(v, s, moves)
        for i in range(2):
            _move_mod(&v.mods[i], &s.mod[i], self.ticks, self.ticks_per_block)
        _move_env(&v.sweep, &s.sweep)
        _run_filters(v, s, moves, b, a, out)

    cdef void _move_voice(self, GrainVoice *v) noexcept nogil:
        """Move a voice on by a block: the glide, the modulators and the envelopes, and the fade of
        a voice that was cut."""
        cdef const Settings *s = &self.settings
        cdef int slow = <int>s.knob[PORTAMENTO], i
        cdef double seconds, share
        if v.held or not self.legato:
            # Portamento from 3 ms to 3 s, as the time to halve the distance to the key
            seconds = 0.003 * pow(10, slow * 3 / 127.0)
            share = 1 - exp2(-BLOCK / (seconds * tables.rate)) if slow else 1
            v.key_now = _blend(v.key_now, v.key, share)
            v.velocity_now = _blend(v.velocity_now, v.velocity, share)
        for i in range(2):
            _move_mod(&v.mods[i], &s.mod[i], self.ticks, self.ticks_per_block)
            _move_env(&v.osc[i].env, &s.osc[i].env)
        _move_env(&v.sweep, &s.sweep)
        if not v.sounding:
            v.fade[1] *= _decibels(-48 * BLOCK / (0.004 * tables.rate))  # 48 dB in 4 ms

    cdef void _play_voices(self, Signal out[2], Signal *direct[2], long block) noexcept nogil:
        cdef const Settings *s = &self.settings
        cdef Moves moves[2]
        cdef GrainVoice *v
        cdef int i
        for i in range(self.slots):
            v = &self.voices[i]
            if not v.used:
                continue
            _modulate(v, s, moves)
            if (block - i) % TURN == 0:     # the voices read the knobs in turn
                _reread_voice(v, s, moves)
            self._move_voice(v)
            _play_voice(v, s, moves, out, direct)
            # A voice that was let go and has nothing more to say.
            if (v.sounding and not v.held
                    and v.osc[0].env.stage == OVER and v.osc[1].env.stage == OVER
                    and _filter_rests(&v.filter[0]) and _filter_rests(&v.filter[1])):
                self._cut(v)
            if v.fade[1] < FADED:
                v.used = False

    # ------------------------------------------------------------ the outputs

    cdef void _write_main(self, Signal sum[2], float[:, ::1] frames, long t,
                          long block) noexcept nogil:
        """Add the outputs of filter A on the left and B on the right, through the master level.

        Spread says how much of each output is left out of the other."""
        cdef const Settings *s = &self.settings
        cdef Signal sides[2]
        cdef long i
        cdef int k
        self.master[1] = _loud(s.master.now) * 0.1 if s.master.now > GAIN_FLOOR else 0
        self.spread[1] = _loud(s.spread.now) if s.spread.now > -35.9 else 0
        if block == 0:
            self.master[0] = self.master[1]
            self.spread[0] = self.spread[1]
        sides[0] = sum[1]
        sides[1] = sum[0]
        _add(&sum[0], self.spread[0], self.spread[1], &sides[0])
        _add(&sum[1], self.spread[0], self.spread[1], &sides[1])
        for k in range(2):
            _scale(&sides[k], self.master[0], self.master[1])
            if _silent(&sides[k]):
                continue
            _settle(&sides[k])
            for i in range(min(BLOCK, frames.shape[0] - t)):
                frames[t + i, k] += sides[k].data[i]
        self.master[0] = self.master[1]
        self.spread[0] = self.spread[1]

    cdef void _write_controls(self, float[::1] mod_a, float[::1] mod_b, float[::1] sweep,
                              long block) noexcept nogil:
        """The control outputs: the modulators and the filter envelope of the outside voice."""
        cdef const Settings *s = &self.settings
        if mod_a is not None:
            mod_a[block] = _mod_value(&self.outside.mods[0]) if s.mod[0].on else 0
        if mod_b is not None:
            mod_b[block] = _mod_value(&self.outside.mods[1]) if s.mod[1].on else 0
        if sweep is not None:
            sweep[block] = self.outside.sweep.level

    # ------------------------------------------------------------ playing

    cdef void _play(self, const Event[::1] events, float[:, ::1] frames,
                    const float[:, ::1] sound_b, const float[:, ::1] sound_a, float[::1] mod_a,
                    float[::1] mod_b, float[::1] sweep, float[:, ::1] alone_b,
                    float[:, ::1] alone_a, double ticks_per_second, double rate) noexcept nogil:
        """Play all events, a block at a time, and add the sound to frames. The rounding has to be
        set towards zero already."""
        cdef long total = frames.shape[0]
        cdef Settings *s = &self.settings
        cdef Signal sum[2]                  # filter B, filter A
        cdef Signal only[2]                 # oscillator B, A
        cdef Signal *direct[2]
        cdef Signal b, a                    # the audio inputs
        cdef long t = 0, block = 0, upcoming = 0
        _make_tables(rate)
        self.ticks_per_block = ticks_per_second * BLOCK / rate
        while t < total:
            self._take_events(events, &upcoming, t, block == 0)
            if block % TURN == 0:
                self._read_knobs()
                self._set_limit(<int>s.knob[POLYPHONY])
                self.legato = <int>s.knob[LEGATO]
            self._follow_all(block == 0)
            if block == 0:                  # notes at the very start come after the knobs
                self._take_events(events, &upcoming, t, False)
                self._start_outside()
            self.ticks = t / rate * ticks_per_second
            self._read_cables(block)
            self._read_gates(block)

            _hush(&sum[0])
            _hush(&sum[1])
            _hush(&only[0])
            _hush(&only[1])
            direct[0] = &only[0] if alone_b is not None else NULL
            direct[1] = &only[1] if alone_a is not None else NULL
            _take_in(sound_b, t, &b)
            _take_in(sound_a, t, &a)
            self._play_outside(&b, &a, sum, block)
            self._write_controls(mod_a, mod_b, sweep, block)
            self._play_voices(sum, direct, block)
            if alone_b is not None:
                _write_alone(&only[0], alone_b, t)
            if alone_a is not None:
                _write_alone(&only[1], alone_a, t)
            self._write_main(sum, frames, t, block)
            t += BLOCK
            block += 1


def play_malstrom(Stereo out, const Event[::1] events, graintable_a, graintable_b, shapes,
                  double ticks_per_second, double rate, modulation=(None,) * CV_KINDS,
                  double level_trim=0, double amount_trim=0, wheel=None, osc_gate=None,
                  sweep_gate=None, sounds=(None, None), controls=(None, None, None),
                  alone=(None, None)):
    """Play all events, which are in the order of their frames, and add the sound to out.

    The first events set every knob. The left side of out gets the output of filter A and the right
    side that of filter B, as those are the outputs that Reason connects to a mixer.

    A graintable is the pair of its Grains and its sound, as read_graintable() gives it. The shapes
    are the 32 curves of a modulator, each whether it goes both ways, whether it is smooth, and
    its points as floats, x and y in turn. What the cables bring is a curve with a number for every
    block, or None: modulation for pitch, filter, index, shift, level and mod amount, the wheel,
    and the gates of the oscillators and the sweep. The sounds are the Stereo inputs of filter B
    and of the shaper, of which the left side counts. The controls are curves that get the outputs
    of modulator A, B and the sweep, and alone is a Stereo for oscillator B and A each, which gets
    the sound of that oscillator instead of the filters. Each may be None.

    Args:
        out: The Stereo that the sound is added to.
        events: The Events: notes that start and end, and knobs that move.
        graintable_a: The graintable of oscillator A.
        graintable_b: The graintable of oscillator B.
        shapes: The 32 curves of a modulator.
        ticks_per_second: The ticks of the song in a second, which synced modulators follow.
        rate: The sample rate in Hz.
        modulation: The curves of the six CV inputs, each or None.
        level_trim: The trim knob of the level input, from 0 to 1.
        amount_trim: The trim knob of the mod amount input, from 0 to 1.
        wheel: The curve of the modulation wheel input, or None.
        osc_gate: The curve of the gate of the oscillators' envelopes, or None.
        sweep_gate: The curve of the gate of the sweep, or None.
        sounds: The Stereo inputs of filter B and of the shaper, each or None.
        controls: The curves for modulator A, B and the sweep to fill in, each or None.
        alone: The Stereos for oscillator B and A on their own, each or None.
    """
    cdef float[:, ::1] frames = out.frames
    cdef const float[:, ::1] sound_b = _frames_of(sounds[0]), sound_a = _frames_of(sounds[1])
    cdef float[::1] mod_a = controls[0]
    cdef float[::1] mod_b = controls[1]
    cdef float[::1] sweep = controls[2]
    cdef float[:, ::1] alone_b = _frames_of(alone[0]), alone_a = _frames_of(alone[1])
    cdef _Malstrom malstrom = _Malstrom(graintable_a, graintable_b, shapes, modulation, level_trim,
                                        amount_trim, wheel, osc_gate, sweep_gate)
    cdef int rounding = fegetround()
    fesetround(FE_TOWARDZERO)
    try:
        malstrom._play(events, frames, sound_b, sound_a, mod_a, mod_b, sweep, alone_b, alone_a,
                       ticks_per_second, rate)
    finally:
        fesetround(rounding)
