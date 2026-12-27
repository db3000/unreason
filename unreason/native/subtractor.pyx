# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
"""The SubTractor: two oscillators that read waveforms, noise, two filters, three envelopes and two
LFOs.

Used by render/instruments/subtractor.py.

Its settings come as rows, one for each note of a legato phrase and for each time that a knob
moved: a row counts from the frame in its start, and the last row is never reached. The structure
here has the same fields in the same order as the one in render/instruments/subtractor.py, and
Cython checks the types of its fields whenever a function is called.

Integers divide as in C (cdivision). The sound depends on rounding, so where Reason keeps a number
as a float it is a float here too.

A phrase is what one voice plays from one start of its envelopes to the next, and a slot is one of
the voices of the keyboard, which plays its phrases one after the other.
"""

cimport cython
from libc.math cimport M_PI, fabs, floor, fmax, fmin, rint, sin, trunc
from libc.stdint cimport int32_t, uint32_t

from .buffers cimport LEFT, RIGHT, Curve, Stereo, at, curve_of
from .parts cimport (
    BLOCK,
    CUT,
    CYCLE,
    LP12,
    OCTAVE,
    SILENT,
    EnvState,
    Envelope,
    Filter,
    FilterState,
    Lfo,
    env_next_gated,
    env_pace,
    env_start_gated,
    filter_next,
    filter_row,
    increment,
    lfo_at,
    next_seed,
    own_cents,
    quarter,
    wait_for_gate,
    whole,
)

__all__ = ["make_wave", "play_synth", "Memory"]


cdef enum:
    SINE = 4096                             # values in a table of the sine
    HARMONICS = 512
    BANDS = 8                               # ranges of pitch, each with a table of a waveform
    GROUP = 4                               # frames between new random numbers of the noise

cdef enum:                                  # how an oscillator uses its phase offset
    RING, DIFFERENCE, PLAIN

cdef enum:                                  # where the mod envelope goes
    MOD_PITCH1, MOD_PITCH2, MOD_MIX, MOD_FM, MOD_PHASE, MOD_FILTER2

cdef enum:                                  # where the first LFO goes
    LFO1_PITCH, LFO1_PITCH2, LFO1_FILTER, LFO1_FM, LFO1_PHASE, LFO1_MIX

cdef enum:                                  # where the second LFO goes
    LFO2_PITCH, LFO2_PHASE, LFO2_FILTER2, LFO2_VOLUME


ctypedef struct Synth:
    double start, end, stop
    whole fresh                             # whether a note starts with this row
    whole waves[2]                          # the numbers of the waveforms
    double cents[2]                         # pitch above key 0
    whole mode[2]                           # phase mode
    double offset[2]                        # phase offset from 0 to 1
    whole second, ring                      # whether they are on
    double mix, fm
    double noise, noise_fall, noise_color
    Envelope amp, sweep, mod                # sweep is the envelope of the filter
    double mod_amount
    whole mod_target
    whole filter
    double cutoff, resonance, sweep_amount
    whole filter2, linked
    double cutoff2, resonance2
    Lfo lfo1, lfo2
    double lfo1_depth, lfo1_curved
    whole lfo1_target
    double lfo2_depth, lfo2_climb
    whole lfo2_target
    double gain
    whole low                               # Low Bandwidth, which works out every second frame

# For native.settings, which makes the same structure for Python: an empty one, and its size.
cdef Synth _synth
SETTINGS = {"Synth": (_synth, sizeof(Synth))}


# ---- waveforms ----
#
# A waveform is stored once for each range of pitch, with fewer harmonics for the higher ones.
# These are the sizes, as shifts of a phase of 32 bits, and where the middle of each table is.

cdef int *shift_of = [20, 21, 22, 22, 22, 22, 22, 22]
cdef int *middle_of = [2048, 5120, 6656, 7680, 8704, 9728, 10752, 11776]


def make_wave(const double[::1] strength, const int32_t[::1] phase, float[::1] out):
    """Work out the tables of a waveform from the strength and phase of its harmonics.

    A phase of 4096 is a whole turn. There is a table for each range of pitch, one after the other,
    and the higher ranges leave out the higher harmonics.

    Args:
        strength: The strength of every harmonic, by its number; the first is not used.
        phase: The phase of every harmonic, by its number.
        out: Room for the tables of all ranges, which are filled in.
    """
    cdef double sine[SINE]
    cdef double total
    cdef int band, frames, step, i, h
    cdef long k = 0
    for i in range(SINE):
        sine[i] = sin(2 * M_PI * i / SINE)
    for band in range(BANDS):
        frames = 1 << (32 - shift_of[band])
        step = SINE // frames
        for i in range(frames):
            total = 0
            for h in range(1, HARMONICS >> band):
                if strength[h] > 1e-6:
                    total += strength[h] * sine[(phase[h] + i * step * h) % SINE]
            out[k] = total / 2048
            k += 1


# ---- oscillators ----

ctypedef struct Oscillator:
    const float *wave                       # the middle of the table for its range of pitch
    int shift, mode
    uint32_t phase, step, offset


cdef inline float _oscillate(Oscillator *o, uint32_t push) noexcept nogil:
    """The next value, with the phase pushed on by some more."""
    cdef float x, y
    o.phase += o.step + push
    x = o.wave[<int32_t>o.phase >> o.shift]
    if o.mode == PLAIN:
        return x
    y = o.wave[<int32_t>(o.phase + o.offset) >> o.shift]
    return x * y if o.mode == RING else x - y


cdef inline uint32_t _bits_of(double x) noexcept nogil:
    """A whole number of 32 bits. What does not fit becomes the lowest one, as on a PC."""
    return <uint32_t><int32_t>rint(x) if fabs(x) < 2147483648.0 else 0x80000000u


# ---- what goes on from one note to the next ----

ctypedef struct Kept:
    uint32_t phase[2]                       # of each oscillator
    double offset[2]                        # of each oscillator, as it glides
    double lfo2                             # the phase of the second LFO
    double depth                            # of the second LFO, which climbs
    uint32_t seed                           # of the noise
    double noise


cdef class Memory:
    """What a slot of the SubTractor carries from one phrase to the next. A new one is silent."""

    cdef Kept kept


# ---- the synthesizer ----

# The levels of the noise, which the top four bits of a random number pick.
cdef float *noise_levels = [
    .15, -.15, .1, -.1, .35, -.35, .75, -.75, .05, -.05, .25, -.25, .5, -.5, 1, -1
]

# What changes while a note sounds, with a number for every block of the song. Any of them may be
# missing. The gates start the envelopes.
ctypedef struct SynthCurves:
    Curve cutoff, resonance, fm, phase, cutoff2
    Curve cents[2]
    Curve amp_gate, sweep_gate, mod_gate


cdef const float *_table_of(dict waves, int number) except NULL:
    """Where a waveform is, by its number."""
    cdef const float[::1] table = waves[number]
    return &table[0]


def play_synth(const Synth[::1] rows, dict waves, Memory memory, Stereo out, long total,
               double rate, const float[::1] cutoff=None, const float[::1] resonance=None,
               const float[::1] cents1=None, const float[::1] cents2=None,
               const float[::1] fm=None, const float[::1] phase=None,
               const float[::1] cutoff2=None, const float[::1] amp_gate=None,
               const float[::1] sweep_gate=None, const float[::1] mod_gate=None):
    """Add one phrase to both sides of a Stereo, up to a frame.

    The first row says when it starts and ends, and its pitch is the one that the curves count
    from. The waves are the tables of the waveforms that the rows use, by number. The memory is
    that of the slot, which the next phrase goes on from. The curves may be None.

    Args:
        rows: The settings, a Synth for every row, with one more at the end that is never reached.
        waves: The tables of the waveforms, by number, as make_wave fills them in.
        memory: The Memory of the slot, which is changed.
        out: The Stereo that the phrase is added to.
        total: The frame up to which it is played.
        rate: The sample rate.
        cutoff: Added to the cutoff of the first filter. Defaults to None.
        resonance: Added to the resonance of the first filter. Defaults to None.
        cents1: Added to the pitch of the first oscillator, in cents. Defaults to None.
        cents2: Added to the pitch of the second oscillator, in cents. Defaults to None.
        fm: Added to the amount of frequency modulation. Defaults to None.
        phase: Added to the phase offsets of the oscillators. Defaults to None.
        cutoff2: Added to the cutoff of the second filter. Defaults to None.
        amp_gate: The gate that starts the amp envelope. Defaults to None.
        sweep_gate: The gate that starts the filter envelope. Defaults to None.
        mod_gate: The gate that starts the mod envelope. Defaults to None.
    """
    cdef SynthCurves curves
    cdef _Phrase phrase = _Phrase.__new__(_Phrase)
    curves.cutoff = curve_of(cutoff)
    curves.resonance = curve_of(resonance)
    curves.cents[0] = curve_of(cents1)
    curves.cents[1] = curve_of(cents2)
    curves.fm = curve_of(fm)
    curves.phase = curve_of(phase)
    curves.cutoff2 = curve_of(cutoff2)
    curves.amp_gate = curve_of(amp_gate)
    curves.sweep_gate = curve_of(sweep_gate)
    curves.mod_gate = curve_of(mod_gate)
    phrase._play(&rows[0], waves, &memory.kept, out.frames, total, rate, &curves)


@cython.final
cdef class _Phrase:
    """The synthesizer as it plays one phrase: its oscillators, noise, filters, envelopes and
    LFOs, and where it is in the song."""

    cdef const Synth *note                  # the first row
    cdef const Synth *v                     # the row that counts
    cdef const SynthCurves *curves
    cdef dict waves
    cdef Kept *memory
    cdef long total
    cdef double rate, control
    cdef const float *tables[2]             # the waveforms of the row that counts
    cdef int type
    cdef EnvState amp, sweep, mod
    cdef Lfo lfo2
    cdef double depth
    # The LFOs share a seed, and each holds its random numbers and the cycle that they are for.
    cdef unsigned random
    cdef double held[2][2]
    cdef long cycle[2]
    cdef FilterState state, state2
    cdef Filter f, f2
    cdef Oscillator osc[2]
    cdef uint32_t seed, bits
    cdef double fade, noise, gain
    cdef double filter_knob, filter2_knob
    # What the envelope and the LFOs move in a block.
    cdef double cents[2]
    cdef double mix, fm, wah, volume, shift, wanted2
    cdef long t, first
    cdef bint cut

    cdef void _play(self, const Synth *note, dict waves, Kept *memory, float[:, ::1] frames,
                    long total, double rate, const SynthCurves *curves) except *:
        """Add the phrase to the frames, and leave in the memory what the next one goes on
        from."""
        cdef const float *amp_gate = curves.amp_gate.numbers
        cdef double seconds, level, up, push
        cdef long end
        cdef int k
        cdef bint released, later
        cdef Kept next_kept = memory[0]
        self.note = self.v = note
        self.curves = curves
        self.waves = waves
        self.memory = memory
        self.total = total
        self.rate = rate
        self.control = rate / BLOCK
        self.type = note.filter
        self.lfo2 = note.lfo2
        self.random = <unsigned>note.start + 1
        self.seed = memory.seed
        self.bits = 0
        self.fade = 1
        self.noise = memory.noise
        self.gain = 0
        self.filter_knob = 0
        self.filter2_knob = note.cutoff2
        self.cut = False
        env_start_gated(&self.amp, &note.amp, amp_gate, self.control)
        env_start_gated(&self.sweep, &note.sweep, curves.sweep_gate.numbers, self.control)
        env_start_gated(&self.mod, &note.mod, curves.mod_gate.numbers, self.control)
        self.lfo2.phase = memory.lfo2
        # The depth of LFO 2 climbs to its goal, with a delay from as far below zero.
        self.depth = -note.lfo2_depth if note.lfo2.delay > 0 else memory.depth
        self.lfo2.delay = 0
        self.held[0][0] = self.held[0][1] = self.held[1][0] = self.held[1][1] = 0
        self.cycle[0] = self.cycle[1] = -1
        self.state = self.state2 = FilterState(0, 0, 0, 0, 0, 0)
        for k in range(2):
            self.osc[k] = Oscillator(NULL, 0, note.mode[k], memory.phase[k], 0, 0)
            self.tables[k] = _table_of(waves, note.waves[k])
        end = <long>fmin(fmin(note.end, note.stop), total)
        self.t = wait_for_gate(amp_gate, <long>note.start, end)
        if amp_gate != NULL and self.t >= end:
            return
        self.first = self.t
        while self.t < total:  # a block at a time
            seconds = (self.t - note.start + BLOCK) / rate
            if self.t >= note.stop and not self.cut:  # the next note goes on from here
                next_kept = self._remember((self.t - note.start) / rate * self.lfo2.rate)
                self.amp.drop = quarter(CUT, self.control)
                self.cut = True
            released = self.t >= note.end or self.cut
            if released and self.amp.level < SILENT:
                break
            later = False                   # whether another note takes the voice over
            # the envelopes go on with other settings
            if not self.cut and self.t >= self.v[1].start:
                later = self._next_rows(seconds)
            level = env_next_gated(&self.amp, amp_gate, self.t // BLOCK, released)
            up = env_next_gated(&self.sweep, curves.sweep_gate.numbers, self.t // BLOCK, released)
            push = env_next_gated(&self.mod, curves.mod_gate.numbers, self.t // BLOCK, released)
            push *= self.v.mod_amount
            self._move(seconds, push)
            self._tune()
            self._set_filters(up, later)
            self._add_block(frames, level)
        if not self.cut:
            next_kept = self._remember((self.t - note.start) / rate * self.lfo2.rate)
        memory[0] = next_kept

    cdef inline Kept _remember(self, double turned) noexcept nogil:
        """What the next note goes on from, where the second LFO has turned by some cycles."""
        cdef const Kept *kept = self.memory
        cdef Kept out = kept[0]             # the offsets as they are
        cdef double lfo2 = kept.lfo2 + turned
        out.phase[0] = self.osc[0].phase
        out.phase[1] = self.osc[1].phase
        out.lfo2 = lfo2 - floor(lfo2)
        out.depth = self.depth
        out.seed = self.seed
        out.noise = self.noise
        return out

    cdef bint _next_rows(self, double seconds) except -1:
        """Go on with the settings of the rows that count from here. Whether another note takes
        the voice over."""
        cdef bint later = False
        cdef int k
        while self.t >= self.v[1].start:
            if self.v[1].fresh:
                later = True
            self.v += 1
        for k in range(2):
            self.tables[k] = _table_of(self.waves, self.v.waves[k])
        if self.type != self.v.filter:
            self.state = FilterState(0, 0, 0, 0, 0, 0)
        self.type = self.v.filter
        self.lfo2.phase += (seconds - BLOCK / self.rate) * (self.lfo2.rate - self.v.lfo2.rate)
        self.lfo2.rate = self.v.lfo2.rate
        env_pace(&self.amp, &self.v.amp, self.control)
        env_pace(&self.sweep, &self.v.sweep, self.control)
        env_pace(&self.mod, &self.v.mod, self.control)
        return later

    cdef inline void _move(self, double seconds, double push) noexcept nogil:
        """Work out what the mod envelope, pushing by some amount, and the LFOs move in this
        block."""
        cdef const Synth *note = self.note
        cdef const Synth *v = self.v
        cdef const SynthCurves *curves = self.curves
        cdef double wave
        cdef int k
        self.mix = v.mix
        self.fm = v.fm + at(curves.fm, self.t)
        self.wah = 0
        self.volume = 1
        self.shift = at(curves.phase, self.t) * CYCLE / 4
        self.wanted2 = v.cutoff2 + at(curves.cutoff2, self.t)
        for k in range(2):
            self.cents[k] = note.cents[k] + own_cents(curves.cents[k].numbers, self.t, note.stop)
        if v.mod_target == MOD_PITCH1:
            self.cents[0] += 9600 * push
        elif v.mod_target == MOD_PITCH2:
            self.cents[1] += 9600 * push
        elif v.mod_target == MOD_MIX:
            self.mix += push
        elif v.mod_target == MOD_FM:
            self.fm += push
        elif v.mod_target == MOD_PHASE:
            self.shift += push * CYCLE / 2
        elif v.mod_target == MOD_FILTER2:
            self.wanted2 += 1023 * push
        wave = lfo_at(&v.lfo1, seconds - BLOCK / self.rate, &self.random, self.held[0],
                      &self.cycle[0])
        if v.lfo1_target == LFO1_PITCH:     # both oscillators
            self.cents[0] += 2400 * v.lfo1_curved * wave
            self.cents[1] += 2400 * v.lfo1_curved * wave
        elif v.lfo1_target == LFO1_PITCH2:
            self.cents[1] += 2400 * v.lfo1_curved * wave
        elif v.lfo1_target == LFO1_FILTER:
            self.wah = 511.5 * v.lfo1_depth * wave
        elif v.lfo1_target == LFO1_FM:
            self.fm += (wave + 1) / 2 * v.lfo1_curved
        elif v.lfo1_target == LFO1_PHASE:
            self.shift += v.lfo1_depth * wave * CYCLE / 4
        elif v.lfo1_target == LFO1_MIX:
            self.mix += v.lfo1_depth * wave
        self.depth = fmin(self.depth + v.lfo2_climb, v.lfo2_depth)
        wave = (lfo_at(&self.lfo2, seconds, &self.random, self.held[1], &self.cycle[1])
                * fmax(self.depth, 0))
        if v.lfo2_target == LFO2_PITCH:
            self.cents[0] += 2400 * wave
            self.cents[1] += 2400 * wave
        elif v.lfo2_target == LFO2_PHASE:
            self.shift += wave * CYCLE / 4
        elif v.lfo2_target == LFO2_FILTER2:
            self.wanted2 += 511.5 * wave
        elif v.lfo2_target == LFO2_VOLUME:
            self.volume = 1 + wave
        self.mix = fmax(0, fmin(1, self.mix))

    cdef inline void _tune(self) noexcept nogil:
        """Set the oscillators for this block. With half of the frames, everything has to be an
        octave higher."""
        cdef const Synth *v = self.v
        cdef Kept *memory = self.memory
        cdef int hold = 2 if v.low else 1
        cdef double step
        cdef int band, limit, k
        self.fm *= CYCLE / 4 * 44100 / self.rate * hold
        for k in range(2):
            step = increment(self.cents[k], self.rate / hold)
            band = BANDS - 1                # the range of pitch for the step
            limit = 300
            while band > 0 and <int>(step / (1 << 20)) <= limit:
                band -= 1
                limit //= 2
            # The phase offset glides a fifth of the way to its knob in every block.
            memory.offset[k] += (v.offset[k] * CYCLE / 2 - memory.offset[k]) * 0.2
            self.osc[k].wave = self.tables[k] + middle_of[band]
            self.osc[k].mode = v.mode[k]
            self.osc[k].shift = shift_of[band]
            self.osc[k].step = <uint32_t>step
            self.osc[k].offset = _bits_of(memory.offset[k]) + _bits_of(self.shift)

    cdef inline void _set_filters(self, double up, bint later) noexcept nogil:
        """Set both filters for this block, from the knobs, the sweep envelope where it is up to,
        and the LFOs. A note that takes the voice over starts from its own knobs."""
        cdef const Synth *v = self.v
        cdef const SynthCurves *curves = self.curves
        cdef int up_octave = OCTAVE if v.low else 0
        cdef double knob, res, place, place2
        knob = v.cutoff + at(curves.cutoff, self.t)
        res = v.resonance + at(curves.resonance, self.t)
        if self.t == self.first or later:
            self.filter_knob = knob
        # Both cutoffs glide a fifth of the way in every block, as the offsets do.
        self.filter_knob += (knob + self.wah - self.filter_knob) * 0.2
        if later:
            self.filter2_knob = v.cutoff2 + at(curves.cutoff2, self.t)
        self.filter2_knob += (self.wanted2 - self.filter2_knob) * 0.2
        place = fmax(0, fmin(1023, rint(self.filter_knob + up_octave + up * v.sweep_amount)))
        self.f = filter_row(res, place, self.rate)
        place2 = trunc(self.filter2_knob + up_octave + (place if v.linked else 0))
        self.f2 = filter_row(v.resonance2, place2, self.rate)

    cdef void _add_block(self, float[:, ::1] frames, double level) noexcept:
        """Add a block to the frames at the level of the amp envelope."""
        cdef const Synth *v = self.v
        cdef int hold = 2 if v.low else 1
        cdef int type = self.type
        cdef double mix = self.mix, fm = self.fm
        cdef long t = self.t, total = self.total
        # Copies of what the frames are worked out from, which the output cannot overlap.
        cdef Oscillator osc[2]
        cdef FilterState state = self.state, state2 = self.state2
        cdef Filter f = self.f, f2 = self.f2
        cdef uint32_t seed = self.seed, bits = self.bits
        cdef double fade = self.fade, noise = self.noise, gain = self.gain
        cdef double climb, x, a, b
        cdef bint mixed
        cdef int i
        osc = self.osc
        # Without the second oscillator and noise, the mix is part of the level.
        mixed = v.second != 0 or v.noise != 0
        level *= v.gain * self.volume * (1 if mixed else 1 - mix)
        # It moves with every second frame that is worked out, so with half of them it only gets
        # halfway in a block.
        climb = (level - gain) / (BLOCK // 2)
        x = 0
        for i in range(BLOCK):
            if t >= total:
                break
            if i % hold == 0:               # with Low Bandwidth, every second frame is held
                b = _oscillate(&osc[1], 0) if v.second else 0
                if v.noise:
                    if i // hold % GROUP == 0:
                        seed = next_seed(seed)
                        bits = seed
                        fade *= v.noise_fall
                    noise = noise * v.noise_color + fade * v.noise * noise_levels[bits >> 28]
                    bits <<= 1
                    b += noise
                a = _oscillate(&osc[0], _bits_of(b * fm) if fm > 2147.4836 else 0)
                if v.ring and v.second:
                    b *= a
                x = a * (1 - mix) + b * mix if mixed else a
                x = filter_next(&state, &f, type, 0, x)
                if v.filter2:
                    x = filter_next(&state2, &f2, LP12, 0, x)
                if i // hold % 2 == 0:
                    gain += climb
            frames[t, LEFT] += x * gain
            frames[t, RIGHT] += x * gain
            t += 1
        self.osc = osc
        self.state = state
        self.state2 = state2
        self.seed = seed
        self.bits = bits
        self.fade = fade
        self.noise = noise
        self.gain = gain
        self.t = t
