# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
"""The half-rack effects COMP-01, DDL-1, PH-90, D-11, PEQ-2, CF-101, UN-16 and ECF-42.

These are the small effects of Reason, which take half the height of a device in the rack: a
compressor, a delay, a phaser, a distortion, an equalizer, a chorus and flanger, a unison and a
filter with an envelope.

Used by render/effects/half_racks.py, and render/effects/rv7000.py for two_bands.

Each one changes a Stereo in place, from its first frame to its last. The two sides do not touch
each other unless said so. The settings come as rows, one for each time that a knob moved: a row
counts from the frame in its start, and the last row is never reached. The structures here have the
same fields in the same order as the ones in effects/half_racks.py, and Cython checks the types of
their fields whenever a function is called.

Integers divide as in C (cdivision). The sound depends on rounding, so where Reason keeps a number
as a float it is a float here too, and as_float() marks where one is rounded on purpose.
"""

from libc.math cimport fabs, floor, fmax, fmin, rint
from libc.stdint cimport int32_t, uint32_t
from libc.stdlib cimport calloc, free
from libc.string cimport memset

from .buffers cimport LEFT, RIGHT, Curve, Stereo, at, curve_of
from .parts cimport (
    BLOCK,
    PHASES,
    REST,
    TAPS,
    EnvState,
    Envelope,
    Filter,
    FilterState,
    Weights,
    as_float,
    env_next,
    env_pace,
    env_start,
    filter_next,
    filter_row,
    glide,
    make_kernel,
    next_seed,
    triangle,
    whole,
)

__all__ = [
    "compressor",
    "delay",
    "phaser",
    "foldback",
    "two_bands",
    "chorus",
    "unison",
    "envelope_filter",
]

cdef Weights kernel[PHASES + 1]  # the weights for reading between two frames
make_kernel(kernel)



ctypedef struct Compressor:
    double start, attack, release, threshold, slope, makeup

ctypedef struct Delay:
    double start, input, length, feedback, pan, dry, wet

ctypedef struct Phaser:
    double start, frequency, split, resonance, feedback, depth, rate, sample_rate

ctypedef struct Fold:
    double start, threshold, fold, gain

ctypedef struct Equalizer:
    double start
    double b1[2]
    double b2[2]
    double input[2]                         # what a band takes in
    double gain[2]                          # what a band adds to the sound

ctypedef struct Chorus:
    double start, delay, depth, feedback, rate, sample_rate, dry
    whole mono

ctypedef struct Unison:
    double start, dry, wet
    whole voices, blocks, mono

ctypedef struct Wah:
    double start, cutoff, resonance, amount, by_velocity
    Envelope env
    double sample_rate
    whole type, mono

ctypedef struct Trigger:
    double start, end, velocity

# For native.settings, which makes the same structures for Python: an empty one of each, and its size.
cdef Compressor _compressor
cdef Delay _delay
cdef Phaser _phaser
cdef Fold _fold
cdef Equalizer _equalizer
cdef Chorus _chorus
cdef Unison _unison
cdef Wah _wah
cdef Trigger _trigger
SETTINGS = {
    "Compressor": (_compressor, sizeof(Compressor)),
    "Delay": (_delay, sizeof(Delay)),
    "Phaser": (_phaser, sizeof(Phaser)),
    "Fold": (_fold, sizeof(Fold)),
    "Equalizer": (_equalizer, sizeof(Equalizer)),
    "Chorus": (_chorus, sizeof(Chorus)),
    "Unison": (_unison, sizeof(Unison)),
    "Wah": (_wah, sizeof(Wah)),
    "Trigger": (_trigger, sizeof(Trigger)),
}

ctypedef fused Settings:
    Compressor
    Delay
    Phaser
    Fold
    Equalizer
    Chorus
    Unison
    Wah


cdef inline const Settings *_settings_at(const Settings *row, long t) noexcept nogil:
    """The row that counts at a frame, looking from a row on."""
    while t >= row[1].start:
        row += 1
    return row




cdef inline double _filter_step(double x) noexcept nogil:
    """A whole step of the filter table, from 0 to 1023."""
    return fmax(0, fmin(1023, rint(x)))


# ---- COMP-01 ----

def compressor(Stereo sound, long first, long last, const Compressor[::1] rows):
    """The COMP-01, which turns the sound down where it is louder than the threshold.

    Args:
        sound: The Stereo, which is changed in place.
        first: The first frame to change.
        last: The frame after the last one to change.
        rows: The settings, a row for each time that a knob moved.
    """
    cdef float[:, ::1] frames = sound.frames
    cdef const Compressor *s = &rows[0]
    cdef double env = 0, gain = 1, loud, want, step
    cdef long i
    cdef int k
    # It listens to the second and the fourth of every four frames, and changes the gain in four
    # steps on the way to where it should be.
    for i in range(first, last - 3, 4):
        s = _settings_at(s, i)
        loud = fabs(0.6 * (frames[i + 1, LEFT] + frames[i + 1, RIGHT]
                           + frames[i + 3, LEFT] + frames[i + 3, RIGHT]))
        env += (loud - env) * (s.attack if loud > env else s.release)
        want = s.makeup
        if env > s.threshold:
            want *= ((env - s.threshold) * s.slope + s.threshold) / env
        step = (want - gain) / 4
        for k in range(4):
            gain += step
            frames[i + k, LEFT] *= gain
            frames[i + k, RIGHT] *= gain


# ---- DDL-1: one echo of both sides together, which is panned on its way out ----

cdef enum:
    LONGEST_DELAY = 88200                   # frames in the line, two seconds


def delay(Stereo sound, long first, long last, const Delay[::1] rows):
    """The DDL-1, whose echo of both sides together is panned on its way out.

    Args:
        sound: The Stereo, which is changed in place.
        first: The first frame to change.
        last: The frame after the last one to change.
        rows: The settings, a row for each time that a knob moved.

    Raises:
        MemoryError: When there is no memory for the line.
    """
    cdef float[:, ::1] frames = sound.frames
    cdef const Delay *s = _settings_at(&rows[0], first)
    cdef float *line = <float *>calloc(LONGEST_DELAY, sizeof(float))
    cdef double length = s.length, pan = s.pan, feedback = s.feedback, sound_in, echo
    cdef long t, i, back, write = 0
    if line == NULL:
        raise MemoryError()
    t = first
    while t < last:  # a block at a time
        s = _settings_at(s, t)
        glide(&pan, s.pan)
        glide(&feedback, s.feedback)
        if fabs(length - s.length) <= 1:
            length = s.length
        for i in range(t, min(t + BLOCK, last)):
            if length != s.length:          # a new length is reached slowly
                length = 0.9999 * length + 0.0001 * s.length
            back = write - <long>rint(length)
            echo = line[back + LONGEST_DELAY if back < 0 else back]
            sound_in = (frames[i, LEFT] + frames[i, RIGHT]) * s.input
            line[write] = sound_in + echo * feedback
            write = (write + 1) % LONGEST_DELAY
            frames[i, LEFT] = frames[i, LEFT] * s.dry + echo * (1 - pan) * s.wet
            frames[i, RIGHT] = frames[i, RIGHT] * s.dry + echo * (1 + pan) * s.wet
        t += BLOCK
    free(line)


# ---- PH-90 ----
#
# Four all-pass filters in a row, mixed with the input to make four notches. At low frequencies
# the sound depends on rounding, so numbers that Reason stores as floats are floats here too.

cdef enum:
    STAGES = 4

ctypedef struct AllPass:
    float b1, b2                            # where the filter is now
    float d1, d2                            # how b1 and b2 move every second frame
    float memory[2][2]                      # for each side, the last two values inside


cdef inline float _all_pass(AllPass *stage, int side, float x, double feedback) noexcept nogil:
    """One stage for one value. The feedback goes into the first stage only."""
    cdef float *w = stage.memory[side]
    cdef float back = stage.b1 * w[0]
    cdef float v = x + feedback + back - <double>stage.b2 * w[1]
    x = <double>w[1] - back + <double>stage.b2 * v
    w[1] = w[0]
    w[0] = v
    return x


def phaser(Stereo sound, long first, long last, const Phaser[::1] rows,
           const float[::1] moves=None):
    """The moves are for the frequency, with a number for every block.

    The PH-90: four all-pass filters whose frequency a triangle moves.

    Args:
        sound: The Stereo, which is changed in place.
        first: The first frame to change.
        last: The frame after the last one to change.
        rows: The settings, a row for each time that a knob moved.
        moves: What the CV input adds to the frequency, or None. Defaults to None.
    """
    cdef float[:, ::1] frames = sound.frames
    cdef const Phaser *s = _settings_at(&rows[0], first)
    cdef Curve moved = curve_of(moves)
    cdef double frequency = s.frequency, split = s.split, feedback = s.feedback
    cdef double sweep = 0, phase = 0, step
    cdef AllPass stages[STAGES]
    cdef Filter row
    cdef float back_in[2]                   # for each side, what goes back into the first stage
    cdef float sound_in, x
    cdef long t, i
    cdef int c, k
    memset(stages, 0, sizeof(stages))
    memset(back_in, 0, sizeof(back_in))
    t = first
    while t < last:  # a block at a time
        s = _settings_at(s, t)
        glide(&frequency, s.frequency)
        glide(&split, s.split)
        glide(&feedback, s.feedback)
        phase += s.rate * BLOCK / s.sample_rate
        phase -= floor(phase)
        sweep = 0.9 * sweep + 0.1 * triangle(phase) * s.depth  # the triangle, smoothed
        step = _filter_step(sweep + frequency + at(moved, t))
        for k in range(STAGES):             # each stage a little higher than the one before
            # It moves from where it is to a row of the filter table within a block.
            row = filter_row(s.resonance, step, s.sample_rate)
            if t == first:
                stages[k].b1 = row.b1
                stages[k].b2 = row.b2
            stages[k].d1 = (<double>as_float(row.b1) - stages[k].b1) / 32
            stages[k].d2 = (<double>as_float(row.b2) - stages[k].b2) / 32
            step = fmin(1023, step + rint(split))
        for i in range(t, min(t + BLOCK, last)):
            for c in range(2):
                sound_in = frames[i, c]
                x = _all_pass(&stages[0], c, sound_in, feedback * back_in[c])
                for k in range(1, STAGES):
                    x = _all_pass(&stages[k], c, x, 0)
                back_in[c] = <double>sound_in + x
                frames[i, c] = 0.5 * back_in[c]
            if (i - t) & 1:
                for k in range(STAGES):
                    stages[k].b1 += stages[k].d1
                    stages[k].b2 += stages[k].d2
        t += BLOCK


# ---- D-11: what goes over the threshold is folded back, up to eight times ----

def foldback(Stereo sound, long first, long last, const Fold[::1] rows):
    """The D-11, which folds back what goes over the threshold.

    Args:
        sound: The Stereo, which is changed in place.
        first: The first frame to change.
        last: The frame after the last one to change.
        rows: The settings, a row for each time that a knob moved.
    """
    cdef float[:, ::1] frames = sound.frames
    cdef const Fold *s = _settings_at(&rows[0], first)
    cdef double threshold = s.threshold, fold = s.fold, gain = s.gain, x, side
    cdef long i
    cdef int c, k
    for i in range(first, last):
        if i % BLOCK == 0:
            s = _settings_at(s, i)
            glide(&threshold, s.threshold)
            glide(&fold, s.fold)
            glide(&gain, s.gain)
        for c in range(2):
            x = frames[i, c]
            for k in range(8):
                if fabs(x) <= threshold:
                    break
                side = threshold if x > 0 else -threshold
                x = (x - side) * fold + side
                if x * side >= 0:
                    break
                x = -x                      # it went through zero, so it is folded again
            frames[i, c] = x * gain


# ---- PEQ-2 ----

def two_bands(Stereo sound, long first, long last, const Equalizer[::1] rows):
    """The PEQ-2, two bells that each add a filtered copy of the sound. The RV7000 uses one.

    Args:
        sound: The Stereo, which is changed in place.
        first: The first frame to change.
        last: The frame after the last one to change.
        rows: The settings, a row for each time that a knob moved.
    """
    cdef float[:, ::1] frames = sound.frames
    cdef const Equalizer *s = _settings_at(&rows[0], first)
    cdef double past[2][2][2]               # for each side and band, its last two outputs
    cdef double gain[2]
    cdef double step[2]
    cdef double goal, y
    cdef double *z
    cdef long i
    cdef int c, k
    memset(past, 0, sizeof(past))
    gain[0], gain[1] = s.gain[0], s.gain[1]
    step[0] = step[1] = 0
    for i in range(first, last):
        if i % BLOCK == 0:
            s = _settings_at(s, i)
            for k in range(2):              # a gain glides in steps of one value, both sides
                goal = gain[k]
                glide(&goal, s.gain[k])
                step[k] = (goal - gain[k]) / (2 * BLOCK)
        for c in range(2):
            for k in range(2):
                gain[k] += step[k]
                z = past[c][k]
                y = frames[i, c] * s.input[k] + s.b1[k] * z[0] - s.b2[k] * z[1]
                frames[i, c] += (y - z[1]) * gain[k]
                z[1] = z[0]
                z[0] = y


# ---- CF-101 ----
#
# An echo of a few milliseconds, whose length follows a triangle. For a mono input the right side
# moves against the left.

cdef enum:
    CHORUS = 1024                           # frames in the line, a power of two
    FINE = 256                              # parts of a frame in which a delay is counted


cdef inline double _tap(const float *line, int write, int delay) noexcept nogil:
    """The line some way back from where it is written, between two frames."""
    cdef const float *weights = kernel[delay % FINE]
    cdef double total = 0
    cdef int k
    for k in range(TAPS):
        total += weights[TAPS - 1 - k] * line[(write - delay // FINE + k) & (CHORUS - 1)]
    return total


def chorus(Stereo sound, long first, long last, const Chorus[::1] rows):
    """The CF-101, an echo of a few milliseconds whose length follows a triangle.

    Args:
        sound: The Stereo, which is changed in place.
        first: The first frame to change.
        last: The frame after the last one to change.
        rows: The settings, a row for each time that a knob moved.
    """
    cdef float[:, ::1] frames = sound.frames
    cdef const Chorus *s = _settings_at(&rows[0], first)
    cdef double delay = s.delay, feedback = s.feedback, phase = 0, sweep = 0
    cdef float line[2][CHORUS]
    cdef int now[2]                         # the length of each side's echo, in parts of a frame
    cdef int step[2]
    cdef double sound_in[2]
    cdef double out[2]
    cdef double moved, held
    cdef int write = 0, length, c
    cdef long t, i
    memset(line, 0, sizeof(line))
    now[0] = now[1] = 0
    t = first
    while t < last:  # a block at a time
        s = _settings_at(s, t)
        glide(&delay, s.delay)
        glide(&feedback, s.feedback)
        phase += s.rate * BLOCK / s.sample_rate
        phase -= floor(phase)
        sweep = 0.9 * sweep + 0.1 * triangle(phase) * s.depth  # the triangle, smoothed
        for c in range(2):
            moved = -sweep if c == RIGHT and s.mono else sweep
            held = rint(as_float(delay + moved))  # in parts of a frame, from a float
            length = <int>min(max(held, 8 * FINE), CHORUS * FINE)
            if t == first:
                now[c] = length
            step[c] = (length - now[c]) // (BLOCK // 2)  # reached in a block, every second frame
        for i in range(t, min(t + BLOCK, last)):
            for c in range(2):              # a mono sound has one line for both sides
                sound_in[c] = frames[i, c]
                out[c] = _tap(line[0 if s.mono else c], write, now[c])
            for c in range(1 if s.mono else 2):
                line[c][write] = sound_in[c] + out[c] * feedback
            write = (write + 1) & (CHORUS - 1)
            for c in range(2):
                frames[i, c] = sound_in[c] * s.dry - out[c]
                if i & 1:
                    now[c] += step[c]
        t += BLOCK


# ---- UN-16 ----
#
# Up to 16 echoes that wander between 0 and 512 frames. Every so often one of them gets a new place
# to go to, and the pace is such that it would take 16 of those times.

cdef enum:
    UNISON = 512                            # frames in the line, a power of two
    CROWD = 16

ctypedef struct Crowd:
    float line[UNISON]
    int32_t place[CROWD]                    # in 1/32768 of a frame
    int32_t step[CROWD]


cdef inline void _send_off(Crowd *crowd, int voice, uint32_t *seed, int blocks) noexcept nogil:
    """Send a voice to a new random place."""
    seed[0] = next_seed(seed[0])
    crowd.step[voice] = (<int32_t>(seed[0] >> 8) - crowd.place[voice]) // (blocks * 32)


cdef inline double _echo(const Crowd *crowd, int voice, int write, int k) noexcept nogil:
    """What a voice hears for the first (k = 0) or the second of two frames."""
    cdef double between = (crowd.place[voice] >> 7 & 255) / 256.0
    cdef int back = write + 2 - (crowd.place[voice] >> 15) + k
    cdef double here = crowd.line[back & (UNISON - 1)]
    cdef double before = crowd.line[(back + 1) & (UNISON - 1)]
    return between * here + (1 - between) * before


def unison(Stereo sound, long first, long last, const Unison[::1] rows):
    """The UN-16, whose voices are echoes that wander back and forth a little.

    Args:
        sound: The Stereo, which is changed in place.
        first: The first frame to change.
        last: The frame after the last one to change.
        rows: The settings, a row for each time that a knob moved.
    """
    cdef float[:, ::1] frames = sound.frames
    cdef const Unison *s = &rows[0]
    cdef Crowd crowds[2]
    cdef Crowd *crowd
    cdef uint32_t seed = 0
    cdef int blocks = 0, left = 0, turn = 0, write = 0, wait
    cdef int c, v, k, side, sign
    cdef double out[2][2]                   # for each of two frames and each side
    cdef long t, i
    memset(crowds, 0, sizeof(crowds))
    t = first
    while t < last:  # a block at a time
        s = _settings_at(s, t)
        wait = s.blocks // CROWD - 1
        if blocks != s.blocks:              # everyone sets off again at another pace
            blocks = s.blocks
            left = wait
            turn = 0
            for c in range(2):
                for v in range(CROWD):
                    _send_off(&crowds[c], v, &seed, blocks)
        if left == 0:
            left = wait
            turn = (turn + 1) % CROWD
        else:
            left -= 1
        if left == 0:
            for c in range(1 if s.mono else 2):
                _send_off(&crowds[c], turn, &seed, blocks)
        for i in range(t, min(t + BLOCK, last - 1), 2):   # two frames at a time
            memset(out, 0, sizeof(out))
            for c in range(1 if s.mono else 2):
                crowd = &crowds[c]
                for k in range(2):
                    crowd.line[write + k] = frames[i + k, c]
                for v in range(CROWD):
                    crowd.place[v] += crowd.step[v]
                for v in range(s.voices):
                    if s.mono:              # half of the echoes on each side, half of them turned
                        side = v & 1
                        sign = -1 if v & 2 else 1
                    else:
                        side = c
                        sign = -1 if v & 1 else 1
                    for k in range(2):
                        out[k][side] += sign * _echo(crowd, v, write, k)
            write = (write + 2) & (UNISON - 1)
            for k in range(2):
                for c in range(2):
                    frames[i + k, c] = frames[i + k, c] * s.dry + out[k][c] * 0.25 * s.wet
        t += BLOCK


# ---- ECF-42 ----
#
# The filter that the instruments have, with an envelope that is started by notes. The original
# moves the envelope and the knob once for each side, so they are twice as fast in stereo.

def envelope_filter(Stereo sound, long first, long last, const Wah[::1] rows,
                    const float[::1] moves, const Trigger[::1] notes):
    """The moves are for the cutoff, with a number for every block, and may be None. The notes
    are in time order.

    The ECF-42: the filter of the instruments, with an envelope that the notes start.

    Args:
        sound: The Stereo, which is changed in place.
        first: The first frame to change.
        last: The frame after the last one to change.
        rows: The settings, a row for each time that a knob moved.
        moves: What the CV input adds to the cutoff, or None.
        notes: The Trigger of each note, with its start, end and velocity.
    """
    cdef float[:, ::1] frames = sound.frames
    cdef const Wah *s = _settings_at(&rows[0], first)
    cdef const Wah *before
    cdef Curve moved = curve_of(moves)
    cdef FilterState state[2]
    cdef EnvState env
    cdef Filter f
    cdef double velocity = 0, cutoff = s.cutoff, amount, level
    cdef long next_note = 0, t, i
    cdef int c
    cdef bint moving
    memset(state, 0, sizeof(state))
    memset(&env, 0, sizeof(env))
    env.stage = REST
    t = first
    while t < last:  # a block at a time
        before = s
        s = _settings_at(s, t)
        if s != before or t == first:
            env_pace(&env, &s.env, s.sample_rate / BLOCK)
        if s.type != before.type:
            memset(state, 0, sizeof(state))
        while next_note < notes.shape[0] and notes[next_note].start <= t:
            level = env.level               # a new note goes on from here
            env_start(&env, &s.env, s.sample_rate / BLOCK)
            env.level = level
            velocity = notes[next_note].velocity
            next_note += 1
        amount = s.amount + s.by_velocity * velocity
        for c in range(2):
            moving = not (c == RIGHT and s.mono)    # a mono sound moves them once
            if next_note and moving:
                env_next(&env, t >= notes[next_note - 1].end)
            if moving:
                glide(&cutoff, s.cutoff)
            f = filter_row(s.resonance, _filter_step(cutoff + at(moved, t) + env.level * amount),
                           s.sample_rate)
            for i in range(t, min(t + BLOCK, last)):
                frames[i, c] = filter_next(&state[c], &f, s.type, 0, frames[i, c])
        t += BLOCK
