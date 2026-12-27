# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
"""The BV512 vocoder.

Used by render/effects/vocoder.py.

It splits the modulator and the carrier into the same bands, and gives each band of the carrier
the level that the band of the modulator has. There are two ways to split: pairs of resonators for
up to 32 bands, and a Fourier transform, which has 512 bands. The structures here are the ones
that effects/vocoder.py fills in.

The carrier is the sound that is heard, and the modulator, often a voice, the one whose bands
give the levels. A bin is one frequency of the transform; a band of the transform takes the bins
between its edges. Notes can open a band on their own, as presses.
"""

cimport cython
from libc.math cimport M_PI, cos, fabs, fmax, fmin, sin, sqrt
from libc.string cimport memset

from .buffers cimport Curve, Stereo, curve_of
from .parts cimport BLOCK, whole

__all__ = ["vocoder"]

cdef enum:
    BANDS = 32
    JACKS = 16                              # for the level of a band, or of two or more
    SIZE = 1024                             # frames in a transform, which come every half of it
    BINS = SIZE // 2
    LOUDEST = 10                            # at the jacks

cdef double BAND_STEP = 0.85285             # from the edge of one of 32 bands to the next


# The resonators of the bands: for each, two in a row and the gain in front of them. (A memoryview
# cannot hold an array of structures, so it is a structure of arrays.)
ctypedef struct Splitters:
    double b1[BANDS]
    double b2[BANDS]
    double c1[BANDS]
    double c2[BANDS]
    double gain[BANDS]

ctypedef struct Vocoder:
    double start
    whole transform, bands, equalizer, hold
    double attack, decay                    # how much of the way a level goes in one update
    double shift, edge                      # the lower edge of the highest band, as a bin
    double dry, wet
    double gains[BANDS]                     # the levels of the bands
    Splitters into, out

# A key that plays a band, or lets it go when the amount is 0.
ctypedef struct Press:
    double frame
    whole band
    double amount

# For native.settings, which makes the same structures for Python: an empty one of each, and its
# size.
cdef Splitters _splitters
cdef Vocoder _vocoder
cdef Press _press
SETTINGS = {
    "Splitters": (_splitters, sizeof(Splitters)),
    "Vocoder": (_vocoder, sizeof(Vocoder)),
    "Press": (_press, sizeof(Press)),
}


cdef inline const Vocoder *_settings_at(const Vocoder *row, long t) noexcept nogil:
    """The row that counts at a frame, looking from a row on."""
    while t >= row[1].start:
        row += 1
    return row


# ---- the transform ----

cdef double window_in[SIZE]
cdef double window_out[SIZE]
cdef double turns[SIZE][2]                  # a cosine and a sine for each part of a turn


cdef void _make_windows() noexcept nogil:
    """The tables for the transform, which are worked out when the module is loaded."""
    cdef double wave
    cdef int i
    for i in range(SIZE):
        wave = cos(2 * M_PI * i / SIZE)
        window_in[i] = 0.54 - 0.46 * wave
        window_out[i] = (0.5 - 0.5 * wave) / window_in[i]
        turns[i][0] = wave
        turns[i][1] = -sin(2 * M_PI * i / SIZE)


_make_windows()


cdef void _transform(double x[SIZE][2], int sign) noexcept nogil:
    """A Fourier transform in place. The sign is -1 for the way back, which is not scaled."""
    cdef const double *turn
    cdef double *a
    cdef double *b
    cdef double re, im, held
    cdef int i, j = 0, bit, c, size, start, k
    for i in range(1, SIZE):                # the order of the bits turned round
        bit = SIZE // 2
        while j & bit:
            j ^= bit
            bit //= 2
        j ^= bit
        if i < j:
            for c in range(2):
                held = x[i][c]
                x[i][c] = x[j][c]
                x[j][c] = held
    size = 2
    while size <= SIZE:                     # pieces of twice the size, each time
        start = 0
        while start < SIZE:
            for k in range(size // 2):
                turn = turns[k * (SIZE // size)]
                a = x[start + k]
                b = x[start + k + size // 2]
                re = b[0] * turn[0] - b[1] * sign * turn[1]
                im = b[0] * sign * turn[1] + b[1] * turn[0]
                b[0] = a[0] - re
                b[1] = a[1] - im
                a[0] += re
                a[1] += im
            start += size
        size *= 2


# The last frames of a sound, and what the transform makes of them.
ctypedef struct Overlap:
    float into[SIZE]
    float out[SIZE]


cdef void _collect(const Overlap *o, long at, double x[SIZE][2]) noexcept nogil:
    """The last frames of a sound, ready for the transform, and transformed."""
    cdef int i
    for i in range(SIZE):
        x[i][0] = o.into[(at + i) % SIZE] * window_in[i]
        x[i][1] = 0
    _transform(x, 1)


# The bins of a band, from low to high. A band can have none.
ctypedef struct Bins:
    int low, high


cdef void _bins_of(Bins *found, double edge, double step, int bands) noexcept nogil:
    """The bins of each band, from the lower edge of the highest band and the step down to the next.
    The lowest band takes all bins that are left."""
    cdef int band, high = BINS - 1, low
    for band in range(bands - 1, -1, -1):
        low = <int>edge + 1 if band else 0
        if low > high + 1:
            low = high + 1
        edge *= step
        found[band].low = low
        found[band].high = high
        high = low - 1


# ---- the state ----

ctypedef struct Ringing:
    double y[2]
    double z[2]

ctypedef struct Emphasis:
    double before[3]


cdef inline double _emphasize(Emphasis *e, double x) noexcept nogil:
    """Take away the bass, so that the bands are more alike."""
    cdef double y = x - e.before[0] - e.before[1] + e.before[2]
    e.before[2] = e.before[1]
    e.before[1] = e.before[0]
    e.before[0] = x
    return y


cdef inline double _split(Ringing *r, const Splitters *s, int b, double x) noexcept nogil:
    """A value through the resonators of a band."""
    cdef double y = x + s.b1[b] * r.y[0] - s.b2[b] * r.y[1]
    cdef double z = y + s.c1[b] * r.z[0] - s.c2[b] * r.z[1]
    r.y[1] = r.y[0]
    r.y[0] = y
    r.z[1] = r.z[0]
    r.z[0] = z
    return z


@cython.final
cdef class _BV512:
    """A vocoder while it plays: what its bands and bins hold from one block to the next. A new one
    starts with everything at 0. The settings that count are given to each stage."""

    cdef Ringing modulator[BANDS]
    cdef Ringing carrier[2][BANDS]
    cdef Emphasis emphasis[3]               # of the two sides and the modulator
    cdef double amounts[2][BANDS]           # the gains as they were after the last block
    cdef double levels[BANDS]
    cdef double pressed[BANDS]
    cdef Overlap ears                       # of the modulator
    cdef Overlap sides[2]
    cdef double spectrum[BINS]
    cdef long at

    cdef inline void _set_levels(self, double level) noexcept nogil:
        """An equalizer has all bands open."""
        cdef int b
        for b in range(BANDS):
            self.levels[b] = level

    # ---- with the transform ----

    cdef void _hear_spectrum(self, const Vocoder *v) noexcept nogil:
        """The level of every bin of the modulator, which follows a new transform of it."""
        cdef double x[SIZE][2]
        cdef double offsets[BINS]
        cdef Bins bins[BANDS]
        cdef double other, goal, pace
        cdef int band, k
        memset(offsets, 0, sizeof(offsets))
        _collect(&self.ears, self.at, x)
        _bins_of(bins, v.edge, BAND_STEP, BANDS)
        for band in range(BANDS):
            # The lowest bands are smaller than a bin, and share the one they are in.
            for k in range(min(bins[band].low, bins[band].high), bins[band].high + 1):
                offsets[k] = fmax(offsets[k], self.pressed[band])
        for k in range(BINS):
            # The first bin has the constant part and the highest frequency together.
            other = x[k][1] if k else x[BINS][0]
            goal = sqrt(x[k][0] * x[k][0] + other * other) * 0.08 + offsets[k]
            pace = fmin(1, 8 * (v.attack if goal > self.spectrum[k] else v.decay))
            self.spectrum[k] += (goal - self.spectrum[k]) * pace

    cdef void _play_spectrum(self, const Vocoder *v, Overlap *side) noexcept nogil:
        """Give the bins of one side of the carrier their levels, and add the result to its out."""
        cdef double x[SIZE][2]
        cdef Bins bins[BANDS]
        cdef double gain, y
        cdef float *out
        cdef int band, k, i, c, start
        _collect(side, self.at, x)
        _bins_of(bins, v.edge / v.shift, BAND_STEP, BANDS)
        for band in range(BANDS):
            for k in range(bins[band].low, bins[band].high + 1):
                start = <int>fmin(BINS - 1, k * v.shift)
                gain = v.gains[band] * (1 if v.equalizer else self.spectrum[start])
                for c in range(2):          # with the mirrored bin, or the highest frequency
                    x[k][c] *= gain
                    x[SIZE - k if k else BINS][c] *= gain
        _transform(x, -1)
        # The first half is added to what the last transform left there, the second is new.
        for i in range(SIZE):
            out = &side.out[(self.at + i) % SIZE]
            y = x[i][0] / SIZE * window_out[i]
            out[0] = out[0] + y if i < SIZE // 2 else y

    # ---- with the resonators ----

    # These two are inline, so that the C compiler still puts them into _run, as it did when they
    # were functions: it does not on its own for a method, whose address the class keeps.

    cdef inline void _hear_bands(self, const Vocoder *v, const double *x) noexcept nogil:
        """The level of every band of the modulator, from a block of it."""
        cdef double goal
        cdef int b, i
        for b in range(v.bands):
            goal = self.pressed[b]
            for i in range(BLOCK):
                goal += fabs(_split(&self.modulator[b], &v.into, b, x[i] * v.into.gain[b]))
            self.levels[b] += ((goal - self.levels[b])
                               * (v.attack if goal > self.levels[b] else v.decay))

    cdef inline void _play_bands(self, const Vocoder *v, int side, const double *x,
                                 double *out) noexcept nogil:
        """A block of one side of the carrier through its bands, each at its level."""
        cdef double *amount
        cdef double goal, step
        cdef int b, i
        memset(out, 0, BLOCK * sizeof(double))
        for b in range(v.bands):
            amount = &self.amounts[side][b]
            goal = self.levels[b] * v.gains[b] * v.out.gain[b]
            step = (goal - amount[0]) / BLOCK
            for i in range(BLOCK):
                amount[0] += step
                out[i] += _split(&self.carrier[side][b], &v.out, b, x[i]) * amount[0]

    # ---- the jacks for the levels ----

    cdef void _levels_out(self, const Vocoder *v, float **jacks, long block) noexcept nogil:
        """Where the jack k finds its level: one band, a pair of them, or the bins of two."""
        cdef double level[JACKS]
        cdef Bins bins[JACKS]
        cdef int b, k
        memset(level, 0, sizeof(level))
        if v.transform and not v.equalizer:
            _bins_of(bins, v.edge / v.shift, BAND_STEP * BAND_STEP, JACKS)
            for b in range(JACKS):
                for k in range(bins[b].low, bins[b].high + 1):
                    level[b] += self.spectrum[k] / (bins[b].high - bins[b].low + 1)
        elif not v.equalizer:
            for b in range(v.bands):
                if v.bands > JACKS:
                    level[b // 2] += self.levels[b] / 2
                else:
                    level[b] = self.levels[b]
        for k in range(JACKS):
            if jacks[k] != NULL:
                jacks[k][block] = fmin(level[k], LOUDEST)

    cdef void _levels_in(self, const Vocoder *v, const Curve *jacks, long block) noexcept nogil:
        """Take the level of a band, or of its bins, from the jack that has a cable."""
        cdef Bins bins[JACKS]
        cdef const float *jack
        cdef int b, k
        if v.transform:
            _bins_of(bins, v.edge / v.shift, BAND_STEP * BAND_STEP, JACKS)
            for b in range(JACKS):
                jack = jacks[b].numbers
                if jack != NULL:
                    for k in range(bins[b].low, bins[b].high + 1):
                        self.spectrum[k] = fmax(0, jack[block])
            return
        for b in range(v.bands):
            jack = jacks[b // 2 if v.bands > JACKS else b].numbers
            if jack != NULL:
                self.levels[b] = fmax(0, jack[block])

    # ---- the device ----

    cdef void _run(self, float[:, ::1] frames, long first, long last, const Vocoder *rows,
                   float[:, ::1] heard, const Curve *into, float **out,
                   const Press[::1] presses) noexcept:
        """The blocks from the first frame to the last, with the settings that count at each."""
        cdef const Vocoder *v = _settings_at(rows, first)
        cdef const Vocoder *before
        cdef double x[BLOCK]
        cdef double y[BLOCK]
        cdef Overlap *side
        cdef long t, place, next_press = 0
        cdef bint now
        cdef int i, c
        t = first
        while t + BLOCK <= last:  # a block at a time
            before = v
            v = _settings_at(v, t)
            if before.bands != v.bands or before.transform != v.transform:
                # Nothing of the other set of bands may go on sounding in the new one.
                memset(self.modulator, 0, sizeof(self.modulator))
                memset(self.carrier, 0, sizeof(self.carrier))
                memset(self.amounts, 0, sizeof(self.amounts))
                memset(self.emphasis, 0, sizeof(self.emphasis))
                memset(self.spectrum, 0, sizeof(self.spectrum))
                memset(&self.ears, 0, sizeof(self.ears))
                memset(self.sides, 0, sizeof(self.sides))
                self._set_levels(v.equalizer)
            elif before.equalizer != v.equalizer or t == first:
                self._set_levels(v.equalizer)
            while next_press < presses.shape[0] and presses[next_press].frame <= t:
                self.pressed[presses[next_press].band] = presses[next_press].amount
                next_press += 1
            self.at = (self.at + BLOCK) % SIZE  # the next frame that is written
            place = (self.at + SIZE - BLOCK) % SIZE
            now = self.at % (SIZE // 2) == 0    # the time for a transform
            if not v.equalizer and not v.hold:
                for i in range(BLOCK):
                    if v.transform:
                        self.ears.into[place + i] = heard[t + i, 0]
                    else:
                        x[i] = _emphasize(&self.emphasis[2], heard[t + i, 0])
                if not v.transform:
                    self._hear_bands(v, x)
                elif now:
                    self._hear_spectrum(v)
            self._levels_out(v, out, t // BLOCK)
            self._levels_in(v, into, t // BLOCK)
            for c in range(2):
                side = &self.sides[c]
                for i in range(BLOCK):
                    if v.transform:
                        side.into[place + i] = frames[t + i, c]
                    else:
                        x[i] = _emphasize(&self.emphasis[c], frames[t + i, c])
                if not v.transform:
                    self._play_bands(v, c, x, y)
                else:
                    if now:
                        self._play_spectrum(v, side)
                    for i in range(BLOCK):
                        y[i] = side.out[self.at + i]
                for i in range(BLOCK):
                    frames[t + i, c] = (y[i] if v.equalizer
                                        else y[i] * v.wet + heard[t + i, 0] * v.dry)
            t += BLOCK


def vocoder(Stereo sound, long first, long last, const Vocoder[::1] rows, Stereo modulator,
            jacks_into, jacks_out_of, const Press[::1] presses):
    """Give the bands of a sound, the carrier, the levels of the modulator, in place.

    The modulator is the left side of a Stereo.

    The jacks are lists of 16 curves, with a number for every block, or None without a cable: the
    levels that come in, and those that go out, which are filled in. The presses are in time order.

    Args:
        sound: The carrier, a Stereo, which is changed in place.
        first: The first frame to change.
        last: The end. Only whole blocks are played.
        rows: The Vocoder settings, each with the frame from which it counts, and a last row
            that is never reached.
        modulator: The Stereo of the modulator.
        jacks_into: The 16 curves of the levels that come in, or None for a jack without a cable.
        jacks_out_of: The 16 curves of the levels that go out, to be filled, or None.
        presses: The Press of every note that opens or lets go of a band.
    """
    cdef Curve into[JACKS]
    cdef float *out[JACKS]
    cdef float[::1] curve
    cdef int k
    for k in range(JACKS):                  # the curves of the jacks that come in
        into[k] = curve_of(jacks_into[k])
    for k in range(JACKS):                  # and where to write those that go out
        out[k] = NULL
        if jacks_out_of[k] is not None:
            curve = jacks_out_of[k]
            out[k] = &curve[0]
    _BV512()._run(sound.frames, first, last, &rows[0], modulator.frames, into, out, presses)
