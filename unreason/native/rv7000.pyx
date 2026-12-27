# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
"""The RV7000, its gate and its bass, and the mix of the dry and the wet sound after it.

Used by render/effects/rv7000.py.

Its algorithms are networks of delay lines, and most of them share the same parts. The lines keep
floats, and what comes out of them is worked on as doubles. The structures here are the ones that
effects/rv7000.py fills in.

The RV7000 is the advanced reverb of Reason. Its nine algorithms run on the seven plans here, as
Room, Hall and Plate share the plan HALL. A delay line keeps the last frames of a sound, to be read
a number of frames later; a diffuser is an all-pass filter on a short line, which smears a sound
over time without changing its tone. The gate can let the reverb die away sooner while the sound, or
the notes and the cable of its trigger input, are quiet.
"""

cimport cython
from libc.math cimport fabs, fmax, fmin
from libc.stdint cimport int32_t, uint32_t
from libc.stdlib cimport calloc, free

from .buffers cimport Curve, Stereo, at, curve_of
from .parts cimport (
    BLOCK,
    LP12,
    SILENT,
    Filter,
    FilterState,
    filter_next,
    filter_row,
    next_seed,
    whole,
)

__all__ = ["rv7000", "gate_curve", "low_shelf", "balance"]

cdef enum:
    SPACE = 1 << 18                         # frames in a delay line, a power of two
    LINES = 16
    FINE = 512                              # parts of a frame for a delay that moves
    SWAYS = 6
    GROUP = 4                               # the engine works on this many frames at a time
    SECTIONS = 64                           # all-pass filters in the spring
    GRAINS = 128                            # and pieces of sound in the reverse, at most

cdef enum Plan:
    HALL, ARENA, SMALL, ECHO, MULTITAP, SPRING, REVERSE

# What the lines of the halls are for. The others use the first ones for diffusers instead.
cdef enum:
    DIFFUSERS = 6
    LATER = 9
    LEFT = 10                               # the input, a side in each
    RIGHT = 11
    OUT_LEFT = 12                           # the delays of the arena
    OUT_RIGHT = 13
    OUT_MONO = 14

# And what the others use their lines for.
cdef enum:
    ECHO_MAIN = 12                          # an echo for each side
    ECHO_START = 14
    TAPS_MAIN = 6
    TAPS_AGAIN = 10                         # the length for the fifth tap of the multitap
    SPRING_START = 6
    SPREAD = 8                              # two lines of the reverse


# The four early reflections: for each, a delay for each side, how much treble it loses and how
# loud it is. (A memoryview cannot hold an array of structures, so it is a structure of arrays.)
ctypedef struct Taps:
    whole left[4]
    whole right[4]
    double keep[4]
    double gain[4]

ctypedef struct Rv7000:
    double start
    whole plan
    whole lengths[LINES]                    # of the lines, in frames
    double diffusion
    double decay, closed                    # the loss in each round, also for a closed gate
    double keep, cut                        # what it does to treble and bass
    double sway, turn                       # how far the delays move, and how fast
    Taps taps
    double levels[4][2]                     # what each tap or line sends to the two sides
    double direct, dull, dull_keep          # the Hi EQ mixes the sound with a duller one
    whole sides, sections                   # of the spring
    whole stiffness, brightness             # of the spring, as steps of the filter table
    whole count                             # of the grains of the reverse
    double wet
    whole seed
    double sample_rate
    whole grains[GRAINS][4]                 # delays for left to left, left to right and so on

ctypedef struct Gate:
    double start, low, attack, hold, release, threshold
    whole by_sound, on

ctypedef struct Bass:
    double start, keep, gain

ctypedef struct Balance:
    double start, dry, wet

# For native.settings, which makes the same structures for Python: an empty one of each, and its
# size.
cdef Taps _taps
cdef Rv7000 _rv7000
cdef Gate _gate
cdef Bass _bass
cdef Balance _balance
SETTINGS = {
    "Taps": (_taps, sizeof(Taps)),
    "Rv7000": (_rv7000, sizeof(Rv7000)),
    "Gate": (_gate, sizeof(Gate)),
    "Bass": (_bass, sizeof(Bass)),
    "Balance": (_balance, sizeof(Balance)),
}

ctypedef fused Settings:
    Rv7000
    Gate
    Bass
    Balance


cdef inline const Settings *_settings_at(const Settings *row, long t) noexcept nogil:
    """The row that counts at a frame, looking from a row on."""
    while t >= row[1].start:
        row += 1
    return row


cdef inline bint _read_knobs(long block) noexcept nogil:
    """The engine reads the knobs once in 8 blocks."""
    return block % 8 == 3


cdef inline float _both(const float *into) noexcept nogil:
    """The two sides of a frame together, added as floats."""
    return into[0] + into[1]


# ---- the room: the delay lines and all else that the algorithms remember ----

# A delay of a loop, which wanders around on a way of its own.
ctypedef struct Sway:
    uint32_t seed
    float goal, now
    int begin, step                         # in parts of a frame, at the start of a block and on

# The gate can move the decay, which then gets there slowly.
ctypedef struct Decay:
    double goal, speed


@cython.final
cdef class _Room:
    """The delay lines and all else that the algorithms remember, with the algorithms that run on
    them. Each algorithm takes a frame and the settings that count, and adds what it makes to out.
    """

    cdef float *lines[LINES]
    cdef long t                             # the frame that is written now
    cdef double low[LINES]                  # what each line kept of the treble
    cdef double bass[LINES]                 # and of the bass, which is taken away
    cdef double dull[2]
    cdef double taps[4][2]
    cdef double before[GROUP][2]            # what went around in the echo and the spring
    cdef double sections[2][SECTIONS][2]
    cdef double held[2]
    cdef double grains[GRAINS][2]
    cdef Filter stiff, bright
    cdef FilterState tone[2]
    cdef Sway sways[SWAYS]

    def __cinit__(self):
        """An empty room, with its lines."""
        cdef float *memory = <float *>calloc(LINES * SPACE, sizeof(float))
        cdef int k
        if memory == NULL:
            raise MemoryError()
        for k in range(LINES):
            self.lines[k] = memory + k * SPACE
        self.t = SPACE

    def __dealloc__(self):
        free(self.lines[0])

    # ---- its parts ----

    cdef inline double _get(self, int line, long delay) noexcept nogil:
        """What was written into a line some frames ago."""
        return self.lines[line][(self.t - delay) & (SPACE - 1)]

    cdef inline double _oldest(self, int line, const Rv7000 *s) noexcept nogil:
        """The end of a line."""
        return self._get(line, s.lengths[line])

    cdef inline void _put(self, int line, double x) noexcept nogil:
        """Write the frame of now into a line."""
        self.lines[line][self.t & (SPACE - 1)] = x

    cdef inline double _diffuse(self, int line, const Rv7000 *s, double amount,
                                double x) noexcept nogil:
        """A value through the all-pass filter on a line, with the amount as its weight."""
        cdef double late = self._oldest(line, s)
        cdef double v = x - amount * late
        self._put(line, v)
        return late + amount * v

    cdef inline void _new_goal(self, const Rv7000 *s, int k) noexcept nogil:
        """A new random goal for the delay of a loop, part of the way from the last one."""
        cdef Sway *w = &self.sways[k]
        cdef double noise
        w.seed = next_seed(w.seed)
        noise = <int32_t>w.seed * 4.656612873e-10       # from -1 to 1, as 1 / 2 ** 31
        w.goal = w.goal * (1 - s.turn) + noise * s.sway * s.turn * 8

    cdef void _sway(self, const Rv7000 *s, long block) noexcept nogil:
        """The delays of the loops move towards their goals, once in every block."""
        cdef Sway *w
        cdef int k, begin
        if s.plan == SMALL:
            self._new_goal(s, block % SWAYS)
        elif _read_knobs(block):
            for k in range(SWAYS):
                self._new_goal(s, k)
        for k in range(SWAYS):
            w = &self.sways[k]
            begin = <int>w.now * 64
            w.now = w.now * 0.9 + w.goal * 0.1
            w.begin = begin
            w.step = (begin - <int>w.now * 64) // BLOCK

    cdef inline double _filter(self, int line, const Rv7000 *s, double x) noexcept nogil:
        """Take away treble and bass."""
        self.bass[line] = s.cut * self.bass[line] + (1 - s.cut) * x
        self.low[line] = x - self.bass[line] + s.keep * self.low[line]
        return self.low[line]

    cdef inline double _loop(self, int line, const Rv7000 *s, int i) noexcept nogil:
        """The oldest sound in a loop with a moving delay, i frames into the block."""
        cdef const float *data = self.lines[line]
        cdef int delay = (s.lengths[line] * FINE + self.sways[line].begin
                          - i * self.sways[line].step)
        cdef long place = self.t * FINE - delay
        cdef long whole = place // FINE
        # The place between two frames, in FINE / 2 steps, by which the two are mixed.
        cdef double part = (place % FINE) // 2 / (FINE / 2.0)
        cdef double x = (data[whole & (SPACE - 1)] * (1 - part)
                         + data[(whole + 1) & (SPACE - 1)] * part)
        return self._filter(line, s, x) * (1 - s.keep)

    cdef inline double _brighten(self, int side, const Rv7000 *s, double x) noexcept nogil:
        """The Hi EQ."""
        self.dull[side] = s.dull_keep * self.dull[side] + x * s.dull
        return x * s.direct + self.dull[side]

    cdef inline double _enter(self, const Rv7000 *s, const float *into) noexcept nogil:
        """The input after its first delay and three diffusers."""
        cdef double x
        cdef int k
        self._put(LEFT, into[0])
        self._put(RIGHT, into[1])
        x = self._oldest(LEFT, s) + self._oldest(RIGHT, s)
        for k in range(DIFFUSERS, LATER):
            x = self._diffuse(k, s, s.diffusion, x)
        return x

    cdef inline void _set_tone(self, const Rv7000 *s) noexcept nogil:
        """The filters of the spring, for its stiffness and brightness."""
        self.stiff = filter_row(6, s.stiffness, s.sample_rate)
        self.bright = filter_row(8, s.brightness, s.sample_rate)

    # ---- the algorithms, which take a frame and add what they make to out ----

    # They are inline, so that the C compiler can put them into the loop of _play as it did
    # before they were methods, which keeps them as fast.

    cdef inline void _hall(self, const Rv7000 *s, const float *into, double out[2],
                           int i) noexcept nogil:
        """Two groups of three loops that feed each other. The second gets the input a bit
        later."""
        cdef double y[6]
        cdef double feed[2]
        cdef double x = self._enter(s, into), cross, late
        cdef const Taps *taps = &s.taps
        cdef int k, side
        self._put(LATER, x)
        for k in range(6):
            y[k] = self._loop(k, s, i) * s.decay
            out[k // 3] += y[k]
        # Each group gets its input, less a part of what the other gave out, and each loop goes
        # on into the loop of the other group with the same place.
        cross = s.decay * 2 / 3
        feed[0] = x - out[1] * cross
        feed[1] = self._oldest(LATER, s) - out[0] * cross
        for k in range(6):
            self._put(k, feed[k // 3] + y[(k + 3) % 6])
        for k in range(4):                  # the early reflections
            for side in range(2):
                late = self._get(LEFT if k < 2 else RIGHT,
                                 taps.right[k] if side else taps.left[k])
                self.taps[k][side] = late * taps.gain[k] + self.taps[k][side] * taps.keep[k]
                out[side] += self.taps[k][side]
        for side in range(2):
            out[side] = self._brighten(side, s, out[side])

    cdef inline void _arena(self, const Rv7000 *s, const float *into, double out[2],
                            int i) noexcept nogil:
        """The hall behind a delay for each side and one for the middle."""
        cdef int side
        self._hall(s, into, out, i)
        self._put(OUT_LEFT, out[0])
        self._put(OUT_RIGHT, out[1])
        self._put(OUT_MONO, out[0])
        for side in range(2):
            out[side] = (self._oldest(OUT_LEFT + side, s) * s.levels[side][side]
                         + self._oldest(OUT_MONO, s) * s.levels[2][side])

    cdef inline void _small(self, const Rv7000 *s, const float *into, double out[2],
                            int i) noexcept nogil:
        """Six loops that all feed each other."""
        cdef double y[6]
        cdef double x = self._enter(s, into)
        cdef int k
        for k in range(6):
            y[k] = self._loop(k, s, i)
            out[k // 3] += y[k]
        for k in range(6):
            self._put(k, x + s.decay * (y[k] - (out[0] + out[1]) / 3))
        out[0] = self._brighten(0, s, out[0])
        self._put(OUT_RIGHT, self._brighten(1, s, out[1]))
        out[1] = self._oldest(OUT_RIGHT, s)

    cdef inline void _echo(self, const Rv7000 *s, const float *into, double out[2]) noexcept nogil:
        """An echo on each side that passes six diffusers in every round."""
        cdef double amount, x
        cdef double *again
        cdef int side, k
        self._put(ECHO_START, _both(into))
        for side in range(2):
            amount = -0.35 * s.diffusion
            again = &self.before[self.t % GROUP][side]
            x = (self._oldest(ECHO_START, s) + s.decay * again[0]) * (1 - s.keep)
            self._put(ECHO_MAIN + side, self._filter(side, s, x))
            x = self._oldest(ECHO_MAIN + side, s)
            for k in range(6):
                x = self._diffuse(6 * side + k, s, amount, x)
                amount *= s.diffusion
            again[0] = x
            out[side] = self._brighten(side, s, x)

    cdef inline void _multitap(self, const Rv7000 *s, const float *into,
                               double out[2]) noexcept nogil:
        """One line with four taps, and a fifth one that starts it all over again."""
        cdef double again = self._get(TAPS_MAIN, s.lengths[TAPS_AGAIN]) * (1 - s.keep)
        cdef double x = _both(into) + s.decay * self._filter(0, s, again)
        cdef double y = x, amount = 1.2 * s.diffusion, late
        cdef int k, side
        for k in range(6):
            y = self._diffuse(k, s, amount, y)
            amount *= 0.9
        self._put(TAPS_MAIN, y * s.diffusion + x * (1 - s.diffusion))
        for k in range(4):
            late = self._get(TAPS_MAIN, s.lengths[TAPS_MAIN + k])
            for side in range(2):
                out[side] += late * s.levels[k][side]
        for side in range(2):
            out[side] = self._brighten(side, s, out[side])

    cdef inline void _spring(self, const Rv7000 *s, const float *into,
                             double out[2]) noexcept nogil:
        """The spring works at half the sample rate, on this frame and the next.

        Its all-pass filters delay the treble less than the bass, or the other way round, which
        gives each echo its twang.
        """
        cdef bint first = self.t % 2 == 0
        cdef double x, v
        cdef double *again
        cdef double *state
        cdef int side, k
        if first:
            self._put(SPRING_START, (_both(into) + into[2] + into[3]) / 4)
        for side in range(s.sides):
            if first:
                again = &self.before[self.t // 2 % GROUP][side]
                x = s.decay * again[0]
                for k in range(3):
                    x = self._diffuse(3 * side + k, s, s.diffusion, x)
                x = self._filter(side, s, x + self._oldest(SPRING_START, s)) * (1 - s.keep)
                for k in range(s.sections):     # the all-pass filters
                    state = self.sections[side][k]
                    v = x + self.stiff.b1 * state[0] - self.stiff.b2 * state[1]
                    x = self.stiff.b2 * v - self.stiff.b1 * state[0] + state[1]
                    state[1] = state[0]
                    state[0] = v
                again[0] = self.held[side] = x
            out[side] = filter_next(&self.tone[side], &self.bright, LP12, 0, self.held[side])
        if s.sides == 1:
            out[1] = out[0]

    cdef inline double _two_grains(self, const Rv7000 *s, int k, int side) noexcept nogil:
        """Two grains of each input for one side."""
        cdef double total = 0
        cdef int j
        for j in range(k, k - 2, -1):
            total += (self._get(LEFT, s.grains[j][side])
                      + self._get(RIGHT, s.grains[j][side + 2]))
        return -total if side else total

    cdef inline void _reverse(self, const Rv7000 *s, const float *into,
                              double out[2]) noexcept nogil:
        """Pieces of the last seconds, with the oldest the softest and dullest, and the dry sound
        last."""
        cdef double x[2]
        cdef double spread[2]
        cdef double gain = s.decay * (1 - s.keep), amount, y, dry
        cdef double *low
        cdef int k, j, side
        x[0] = x[1] = 0
        self._put(LEFT, into[0])
        self._put(RIGHT, into[1])
        # From the oldest grains on, with every other pair turned.
        for k in range(s.count - 1, 1, -2):
            for side in range(2):
                low = &self.grains[k][side]
                low[0] = (x[side] + self._two_grains(s, k, side)) * gain + low[0] * s.keep
                x[side] = low[0]
            gain = -gain
        for side in range(2):
            spread[side] = self._diffuse(SPREAD + side, s, 0.2, x[side])
        for side in range(2):
            amount = s.diffusion
            y = x[side] + spread[1 - side]
            for j in range(4):
                if j == 3:
                    y += self._two_grains(s, 1, side)
                y = self._diffuse(4 * side + j, s, amount, y)
                amount *= 0.85
            dry = self._get(LEFT + side, s.lengths[LEFT])
            out[side] = dry * (1 - s.wet) + self._brighten(side, s, y) * s.wet

    # ---- the device ----

    cdef void _play(self, float[:, ::1] frames, long first, long last, const Rv7000 *rows,
                    Curve opening) noexcept:
        """Run the rows over the frames, with the gate's curve if there is one."""
        cdef const Rv7000 *row = _settings_at(rows, first)
        cdef Rv7000 now = row[0]            # the row, with the decay as it is now
        cdef Rv7000 *s = &now
        cdef Decay decay
        cdef double out[2]
        cdef double before, opened, goal
        cdef const float *into
        cdef long n
        cdef int i, k
        for k in range(SWAYS):
            self.sways[k].seed = <uint32_t>s.seed + 12345 * k
        self._set_tone(s)
        if opening.numbers != NULL:
            s.decay = row.closed
        decay.goal = s.decay
        decay.speed = 0
        for n in range(first, last):
            i = n % BLOCK
            if i == 0:
                if n >= row[1].start:
                    before = s.decay
                    row = _settings_at(row, n)
                    now = row[0]
                    now.decay = before
                    self._set_tone(s)
                self._sway(s, n // BLOCK)
                if _read_knobs(n // BLOCK):
                    # A new goal for the decay, when the gate has moved.
                    opened = at(opening, n) if opening.numbers != NULL else 1
                    goal = row.closed + (row.decay - row.closed) * opened
                    if not fabs(goal - decay.goal) < 1e-7:
                        decay.goal = goal
                        decay.speed = fmax(0.75, fmin(0.9999,
                                                      1 - fabs(decay.goal - s.decay) * 0.2))
                s.decay = s.decay * decay.speed + decay.goal * (1 - decay.speed)
            out[0] = out[1] = 0
            into = &frames[n, 0]
            if s.plan == HALL:
                self._hall(s, into, out, i)
            elif s.plan == ARENA:
                self._arena(s, into, out, i)
            elif s.plan == SMALL:
                self._small(s, into, out, i)
            elif s.plan == ECHO:
                self._echo(s, into, out)
            elif s.plan == MULTITAP:
                self._multitap(s, into, out)
            elif s.plan == SPRING:
                self._spring(s, into, out)
            elif s.plan == REVERSE:
                self._reverse(s, into, out)
            frames[n, 0] = out[0]
            frames[n, 1] = out[1]
            self.t += 1


def rv7000(Stereo sound, long first, long last, const Rv7000[::1] rows,
           const float[::1] gate=None):
    """Put the reverb of the RV7000 in place of a sound.

    The gate may shorten the decay, and then it is a curve of how far the gate is open, with a
    number for every block. The number of frames must be even, for the spring.

    Args:
        sound: The Stereo, which is changed in place.
        first: The first frame to change.
        last: The end, which is not changed.
        rows: The Rv7000 settings, each with the frame from which it counts, and a last row that
            is never reached.
        gate: The curve of the gate, or None without a gate.
    """
    cdef _Room room = _Room()
    room._play(sound.frames, first, last, &rows[0], curve_of(gate))


# ---- the gate ----

def gate_curve(Stereo sound, long first, long last, const Gate[::1] rows,
               const float[::1] outside, float[::1] curve):
    """Work out how far the gate is open before each block, into the curve.

    It follows the sound, or else what comes from outside, which has a number for every block.
    A gate that is switched off is open.

    Args:
        sound: The Stereo that the gate listens to.
        first: The first frame.
        last: The end.
        rows: The Gate settings, each with the frame from which it counts.
        outside: What opens the gate from outside, with a number for every block.
        curve: Where the numbers are written, one for every block and one more.
    """
    cdef float[:, ::1] frames = sound.frames
    cdef const Gate *g = &rows[0]
    cdef double slow = 0, level = 1e-4, open = 0, x
    cdef bint on = False
    cdef long block, i
    block = first // BLOCK
    while block * BLOCK < last:
        g = _settings_at(g, block * BLOCK)
        for i in range(block * BLOCK, min((block + 1) * BLOCK, last)):
            # The level is the peak of the sound without its bass, which falls a bit in each block.
            x = _both(&frames[i, 0])
            slow = slow * g.low + x * (1 - g.low)
            level = fmax(level, fabs(x - slow))
        if not g.by_sound:
            on = outside[block] > SILENT
        elif on:  # once on, it stays on until the level falls below half the threshold
            on = level >= g.threshold / 2
        else:
            on = level > g.threshold
        curve[block] = open if g.on else 1
        # When the gate is fully open, it closes a bit in every other block.
        open = fmin(1, open + g.attack) if open < on else open * g.release
        if open < 1e-4:
            open = 0
        level = fmax(1e-4, level * g.hold)
        curve[block + 1] = open if g.on else 1
        block += 1


# ---- the bass ----

def low_shelf(Stereo sound, long first, long last, const Bass[::1] rows):
    """Turn the bass up or down. The gain goes from -1 to 1.

    Args:
        sound: The Stereo, which is changed in place.
        first: The first frame to change.
        last: The end, which is not changed.
        rows: The Bass settings, each with the frame from which it counts: the pole of the shelf
            with the knob in the middle, and the gain.
    """
    cdef float[:, ::1] frames = sound.frames
    cdef const Bass *s = &rows[0]
    cdef double x1[2]                       # for each side, the last value in and out
    cdef double y1[2]
    cdef double by, zero, pole, y
    cdef long i
    cdef int c
    x1[0] = x1[1] = y1[0] = y1[1] = 0
    for i in range(first, last):
        s = _settings_at(s, i)
        by = (1 - s.keep) * 0.9 * s.gain
        zero = s.keep - fmin(by, 0)
        pole = s.keep + fmax(by, 0)
        for c in range(2):
            y = frames[i, c] - zero * x1[c] + pole * y1[c]
            x1[c] = frames[i, c]
            y1[c] = y
            frames[i, c] = y


# ---- what comes after the reverb ----

def balance(Stereo sound, long first, long last, const Balance[::1] rows, Stereo dry):
    """Mix the reverb with the sound that went into it.

    Args:
        sound: The reverb, a Stereo, which is changed in place.
        first: The first frame to change.
        last: The end, which is not changed.
        rows: The Balance settings, each with the frame from which it counts.
        dry: The sound that went into the reverb.
    """
    cdef float[:, ::1] frames = sound.frames
    cdef float[:, ::1] dry_frames = dry.frames
    cdef const Balance *s = &rows[0]
    cdef long i
    cdef int c
    for i in range(first, last):
        s = _settings_at(s, i)
        for c in range(2):
            frames[i, c] = frames[i, c] * s.wet + dry_frames[i, c] * s.dry
