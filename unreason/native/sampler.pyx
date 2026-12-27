# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
"""The voice shared by the NN-XT, NN-19, Dr. REX and Redrum, and the control signals of a panel.

Used by render/instruments/voice.py, panel.py and keys.py.

The NN-XT and the NN-19 are Reason's samplers, the Dr. REX plays REX loops slice by slice, and
each drum of the Redrum drum machine plays a sample, so all four play samples in the same way. A
phrase is what one slot of an instrument's keyboard plays from one start of its envelopes to the
next (see keys.py). In a legato phrase, later notes only move the pitch and the velocity.

The voice is a sample player with a resonant filter, a tone control, two envelopes and two LFOs.
Levels, envelopes, LFOs and the filter cutoff are worked out once for every block of 64 frames.

Its settings come as rows, one for each note of a legato phrase and for each time that a knob
moved: a row counts from the frame in its start, and the last row is never reached. The structures
here have the same fields in the same order as the ones in render/instruments, and Cython checks
the types of their fields whenever a function is called.

Integers divide as in C (cdivision). The sound depends on rounding, so where Reason keeps a number
as a float it is a float here too, and as_float() marks where one is rounded on purpose.
"""

cimport cython
from libc.math cimport floor, fmax, fmin
from libc.stdint cimport int32_t
from libc.string cimport memmove, memset

from .buffers cimport LEFT, RIGHT, Curve, Stereo, at, at_or, curve_of
from .parts cimport (
    BLOCK,
    LOWEST,
    OCTAVE,
    PHASES,
    SILENT,
    TAPS,
    EnvState,
    Envelope,
    Filter,
    FilterState,
    Lfo,
    Weights,
    as_float,
    clamp,
    env_next,
    env_next_gated,
    env_pace,
    env_start,
    env_start_gated,
    filter_next,
    filter_row,
    increment,
    lfo_at,
    make_kernel,
    one_pole,
    own_cents,
    quarter,
    wait_for_gate,
    whole,
)

__all__ = ["play_note", "lfo_signal", "glide_signal", "envelope_signal"]

cdef Weights kernel[PHASES + 1]  # the weights for reading between two frames
make_kernel(kernel)


cdef enum:                                  # the play modes of a sample
    FW, FW_LOOP, FW_BW, FW_SUS, BW


ctypedef struct Voice:
    double start, end, stop                 # output frames; stop is a forced cut
    double cut                              # seconds to a quarter after that
    whole channels, mode, first, last, loop_start, loop_end
    double cents, rate                      # pitch, and the sample rate of the sample
    whole smooth                            # high quality interpolation
    whole sudden                            # whether to start at full level
    whole runs                              # whether the sample goes on while its gate is shut
    whole low                               # Low Bandwidth, which works out every second frame
    double gain, pan
    Envelope amp, mod
    double mod_to_pitch, mod_to_filter
    whole filter                            # the type of filter, or -1
    double cutoff, resonance                # table steps 0-1023 and 0-31
    double tone_zero, tone_pole, tone_gain  # first-order filter, off if the gain is 0
    Lfo lfo1, lfo2
    double lfo1_to_pitch, lfo1_to_filter, lfo1_to_volume, lfo2_to_pitch, lfo2_to_pan

# What the pitch of a slot goes to from a block on. It can start a phrase, and the pitch can jump
# there at once.
ctypedef struct Goal:
    whole block
    double cents
    whole starts, jumps

# The settings for an envelope of a slot and for that of its level. Some rows start a phrase, which
# has an end, and the others go on with new settings.
ctypedef struct Stretch:
    double start
    whole starts
    double end
    Envelope shown, amp

# For native.settings, which makes the same structures for Python: an empty one of each, and its size.
cdef Voice _voice
cdef Goal _goal
cdef Stretch _stretch
SETTINGS = {
    "Voice": (_voice, sizeof(Voice)),
    "Goal": (_goal, sizeof(Goal)),
    "Stretch": (_stretch, sizeof(Stretch)),
}


# ---- reading a sample ----
#
# A sample is read in play order. The next frames are kept for interpolation, so that a loop is
# joined without a gap. The better interpolation looks at all of them, and is two frames ahead of
# the other one.

ctypedef struct Reader:
    const int32_t *audio                    # 24-bit whole numbers, with left and right in turn
    int channels, mode
    long first, last, loop_start, loop_end
    float ahead[2][TAPS]                    # for each side, the frames that come next
    double part                             # how far it is on the way to the second of them
    long frame                              # the one to read next, or -1 after the end
    bint forward                            # the direction
    long after                              # frames since the end


cdef inline void _advance(Reader *r, bint looping) noexcept nogil:
    """Go on to the next frame in play order."""
    cdef bint turns
    if r.mode == BW:
        r.frame = r.frame - 1 if r.frame > r.first else -1
    elif r.mode == FW or not looping or r.loop_end - r.loop_start < 1:
        r.frame = r.frame + 1 if r.frame + 1 < r.last else -1
    elif r.mode == FW_BW:                   # the frame at either end is played twice
        if r.forward:
            turns = r.frame + 1 >= r.loop_end
        else:
            turns = r.frame <= r.loop_start
        if turns:
            r.forward = not r.forward
        else:
            r.frame += 1 if r.forward else -1
    else:
        r.frame = r.loop_start if r.frame + 1 >= r.loop_end else r.frame + 1


cdef inline void _read_frames(Reader *r, long count, bint looping) noexcept nogil:
    """Read a number of frames into those that come next."""
    cdef float *ahead
    cdef int c
    while count > 0:
        count -= 1
        for c in range(2):
            ahead = r.ahead[c]
            memmove(ahead, ahead + 1, (TAPS - 1) * sizeof(float))
            if r.frame < 0:                 # after the end, the last frame is held
                ahead[TAPS - 1] = ahead[TAPS - 2]
            else:
                # a whole number of 24 bits as a float from -1 to 1
                ahead[TAPS - 1] = (r.audio[r.frame * r.channels + (c if r.channels == 2 else 0)]
                                   * as_float(1.0 / 8388608))
        if r.frame < 0:
            r.after += 1
        else:
            _advance(r, looping)


cdef inline void _start_reading(Reader *r, const int32_t *audio, const Voice *note) noexcept nogil:
    """Start to read a sample as a voice says."""
    r.audio = audio
    r.channels = note.channels
    r.mode = note.mode
    r.first = note.first
    r.last = note.last
    r.loop_start = note.loop_start
    r.loop_end = note.loop_end
    memset(r.ahead, 0, sizeof(r.ahead))
    r.part = 0
    r.frame = r.last - 1 if r.mode == BW else r.first
    r.forward = True
    r.after = 0
    _read_frames(r, TAPS, True)


cdef inline double _between(const Reader *r, int side, bint smooth) noexcept nogil:
    """The sound between two frames, in steps of 1/256."""
    cdef int step = <int>(r.part * PHASES)
    cdef const float *ahead = r.ahead[side]
    cdef const float *weights
    cdef double x = 0
    cdef int i
    if not smooth:
        return ahead[0] + <double>(ahead[1] - ahead[0]) * step / PHASES
    weights = kernel[step]
    for i in range(TAPS):
        x += weights[i] * ahead[i]
    return x


# What changes while a note sounds, with a number for every block of the song. Any of them may be
# missing. The first three are added to the voice, the level is a factor, and the gates start the
# envelopes.
ctypedef struct Curves:
    Curve cutoff, resonance, cents, level, amp_gate, mod_gate


def play_note(const Voice[::1] rows, const int32_t[::1] audio, double[::1] gains, Stereo out,
              long total, double rate, const float[::1] cutoff=None,
              const float[::1] resonance=None, const float[::1] cents=None,
              const float[::1] level=None, const float[::1] amp_gate=None,
              const float[::1] mod_gate=None):
    """Add one phrase to a Stereo, up to a frame.

    The first row says when it starts and ends, and what it reads from the sample at which pitch.
    The gains are those of both sides at the start, and are left there for the next phrase, which
    goes on from them if it cuts this one. The curves are as in Curves, and may be None.

    Args:
        rows: The Voice settings of the phrase, whose last row starts at infinity.
        audio: The frames of the sample as 24-bit whole numbers, left and right in turn.
        gains: The gains of the left and the right side, which are changed.
        out: The Stereo to add the phrase to.
        total: The frame up to which it is played.
        rate: The sample rate of the output.
        cutoff: Moves of the filter cutoff, in steps of the table. Defaults to None.
        resonance: Moves of the resonance. Defaults to None.
        cents: Moves of the pitch, in cents. Defaults to None.
        level: A factor for the level. Defaults to None.
        amp_gate: The gate that starts the amplitude envelope. Defaults to None.
        mod_gate: The gate that starts the modulation envelope. Defaults to None.
    """
    cdef Curves curves
    cdef _Phrase phrase = _Phrase.__new__(_Phrase)
    curves.cutoff = curve_of(cutoff)
    curves.resonance = curve_of(resonance)
    curves.cents = curve_of(cents)
    curves.level = curve_of(level)
    curves.amp_gate = curve_of(amp_gate)
    curves.mod_gate = curve_of(mod_gate)
    phrase._play(&rows[0], &audio[0], &gains[0], out.frames, total, rate, &curves)


# ---- the voice ----

@cython.final
cdef class _Phrase:
    """The voice as it plays one phrase: its reader of the sample, envelopes, filter, tone control
    and LFOs, and where it is in the song.
    """

    cdef const Voice *note                  # the first row
    cdef const Voice *v                     # the row that counts
    cdef const Curves *curves
    cdef double *gains
    cdef long total
    cdef double rate, control
    cdef int hold                           # frames for each one that is worked out
    cdef int type
    cdef EnvState amp, mod
    # The LFOs share a seed, and each holds its random numbers and the cycle that they are for.
    cdef unsigned seed
    cdef double held[2][2]
    cdef long cycle[2]
    cdef FilterState state[2]
    cdef double tone[2][2]                  # for each side, the last value in and out
    cdef Reader reader
    cdef double left, right, filter_knob
    cdef long stop, end, t, first
    cdef bint cut

    cdef void _play(self, const Voice *note, const int32_t *audio, double *gains,
                    float[:, ::1] frames, long total, double rate,
                    const Curves *curves) noexcept:
        """Add the phrase to the frames."""
        cdef double seconds, level, bend
        cdef bint released, looping
        self.note = self.v = note
        self.curves = curves
        self.gains = gains
        self.total = total
        self.rate = rate
        self.control = rate / BLOCK
        self.hold = 2 if note.low else 1
        self.type = note.filter
        self.seed = <unsigned>note.start + 1
        self.cut = False
        self.filter_knob = 0
        if not self._start(audio):
            return
        while self.t < total:  # a block at a time
            seconds = (self.t - note.start) / rate
            released = self.t >= note.end or self.t >= self.stop
            looping = (note.mode == FW_LOOP or note.mode == FW_BW
                       or (note.mode == FW_SUS and not released))
            if self.t > self.first and not looping and self._spent():
                break
            if self.t >= self.stop and not self.cut:  # a forced cut fades out quickly
                self.amp.drop = quarter(note.cut, self.control)
                self.cut = True
                gains[0] = self.left
                gains[1] = self.right
            # the envelopes go on with other settings
            if not self.cut and self.t >= self.v[1].start:
                self._next_rows()
            level = env_next_gated(&self.amp, curves.amp_gate.numbers, self.t // BLOCK, released)
            bend = env_next_gated(&self.mod, curves.mod_gate.numbers, self.t // BLOCK, released)
            if released and level < SILENT:
                break
            self._add_block(frames, seconds, level, bend, looping)

    cdef bint _start(self, const int32_t *audio) noexcept:
        """Start the envelopes and the reader, and wait for the gate unless the sample runs on
        without it. Whether there is anything to play.
        """
        cdef const Voice *note = self.note
        cdef const Curves *curves = self.curves
        env_start_gated(&self.amp, &note.amp, curves.amp_gate.numbers, self.control)
        env_start_gated(&self.mod, &note.mod, curves.mod_gate.numbers, self.control)
        memset(self.held, 0, sizeof(self.held))
        self.cycle[0] = self.cycle[1] = -1
        memset(self.state, 0, sizeof(self.state))
        memset(self.tone, 0, sizeof(self.tone))
        self.left = self.gains[0]
        self.right = self.gains[1]
        self.gains[0] = self.gains[1] = 0
        self.stop = <long>fmin(note.stop, self.total)
        self.end = <long>fmin(note.end, self.stop)
        self.t = <long>note.start
        if not note.runs:
            self.t = wait_for_gate(curves.amp_gate.numbers, self.t, self.end)
            if curves.amp_gate.numbers != NULL and self.t >= self.end:
                return False
        self.first = self.t
        if note.runs:                       # a gate that is open already counts at once
            if at(curves.amp_gate, self.t) > SILENT:
                env_start(&self.amp, &note.amp, self.control)
            if at(curves.mod_gate, self.t) > SILENT:
                env_start(&self.mod, &note.mod, self.control)
        _start_reading(&self.reader, audio, note)
        if note.sudden:
            self.left = env_next(&self.amp, 0) * note.gain * (1 - note.pan)
            self.right = self.amp.level * note.gain * (1 + note.pan)
        return True

    cdef inline bint _spent(self) noexcept nogil:
        """Whether so little is left of a sample without a loop that no other block begins."""
        cdef const Reader *r = &self.reader
        cdef long unread = -r.after
        if r.frame >= 0:
            unread = r.frame - r.first + 1 if r.mode == BW else r.last - r.frame
        return unread < r.part

    cdef inline void _next_rows(self) noexcept nogil:
        """Go on with the settings of the rows that count from here."""
        while self.t >= self.v[1].start:
            self.v += 1
        if self.type != self.v.filter:
            memset(self.state, 0, sizeof(self.state))
        self.type = self.v.filter
        env_pace(&self.amp, &self.v.amp, self.control)
        env_pace(&self.mod, &self.v.mod, self.control)

    cdef void _add_block(self, float[:, ::1] frames, double seconds, double level, double bend,
                         bint looping) noexcept:
        """Add a block to the frames, with the pitch, level and filter that the envelopes and LFOs
        give it.
        """
        cdef const Voice *note = self.note
        cdef const Voice *v = self.v
        cdef const Curves *curves = self.curves
        # Copies of what the frames are worked out from, which the output cannot overlap.
        cdef Reader r = self.reader
        cdef FilterState state[2]
        cdef double tone[2][2]
        cdef double rate = self.rate
        cdef int hold = self.hold, type = self.type
        cdef long t = self.t, total = self.total
        cdef double left = self.left, right = self.right
        cdef double l1, l2, pitch, step, pan, gain, dl, dr, leak, knob, res, place, toned
        cdef float ratio
        cdef Filter f
        cdef double x[2]
        cdef long skip
        cdef int i, c
        l1 = lfo_at(&v.lfo1, seconds, &self.seed, self.held[0], &self.cycle[0])
        l2 = lfo_at(&v.lfo2, seconds, &self.seed, self.held[1], &self.cycle[1])
        pitch = l1 * v.lfo1_to_pitch + l2 * v.lfo2_to_pitch + bend * v.mod_to_pitch
        # With Low Bandwidth the sample moves on only every second frame, so an octave higher.
        pitch += (note.cents + (1200 if note.low else 0)
                  + own_cents(curves.cents.numbers, t, note.stop))
        # Frames of the sample for one of the output. Reason rounds the pitch to whole cents and
        # the step down to 1/65536 of a frame. Without that, notes drift away from the phase they
        # have in Reason, and layers of a sound beat against each other in another way.
        ratio = as_float(note.rate / (LOWEST * 65536))
        step = fmin(16, floor(increment(pitch, rate) * ratio) / 65536)  # 16 frames at most
        pan = clamp(v.pan + l2 * v.lfo2_to_pan, -1, 1)
        gain = v.gain * at_or(curves.level, t, 1) * level * (1 + l1 * v.lfo1_to_volume)
        # The gains of both sides ramp to their new values over the block.
        dl = (gain * (1 - pan) - left) / BLOCK
        dr = (gain * (1 + pan) - right) / BLOCK

        memset(&f, 0, sizeof(f))
        leak = 0
        if type >= 0:
            # The knob and the LFO are smoothed, and the envelope is added after that.
            knob = v.cutoff + at(curves.cutoff, t)
            res = v.resonance + at(curves.resonance, t)
            if t == self.first:
                self.filter_knob = knob
            self.filter_knob += (knob + l1 * v.lfo1_to_filter - self.filter_knob) * 0.2
            # With Low Bandwidth the filter, too, runs at half the rate, so an octave up.
            place = self.filter_knob + bend * v.mod_to_filter + (OCTAVE if note.low else 0)
            place = fmax(0, fmin(1023, place))
            f = filter_row(res, place, rate)
            leak = one_pole(place, rate)

        state = self.state
        tone = self.tone
        x[0] = x[1] = 0
        for i in range(BLOCK):
            if t >= total:
                break
            if i % hold == 0:               # with Low Bandwidth, every second frame is held
                for c in range(2):
                    x[c] = _between(&r, c, v.smooth != 0)
                    if type >= 0:
                        x[c] = filter_next(&state[c], &f, type, leak, x[c])
                    if v.tone_gain:         # the tone control, a filter of the first order
                        toned = x[c] - v.tone_zero * tone[c][0] + v.tone_pole * tone[c][1]
                        tone[c][0] = x[c]
                        tone[c][1] = toned
                        x[c] = toned * v.tone_gain
                if i // hold % 2 == 0:      # the ramps move with every second frame
                    left += 2 * dl
                    right += 2 * dr
                # Move a step of the sample on, which is frames and a part of one.
                r.part += step
                skip = <long>r.part
                r.part -= skip
                _read_frames(&r, skip, looping)
            frames[t, LEFT] += x[LEFT] * left
            frames[t, RIGHT] += x[RIGHT] * right
            t += 1
        if note.low:                        # with half of the frames, they only get halfway
            left += dl * BLOCK / 2
            right += dr * BLOCK / 2
        self.reader = r
        self.state = state
        self.tone = tone
        self.t = t
        self.left = left
        self.right = right


# ---- signals for the control outputs, with a number for every block ----

def lfo_signal(float[::1] out, long first, long last, int shape, double hertz, double phase,
               double rate):
    """An LFO in the blocks from the first to the last, with its phase at the start of the song.

    Args:
        out: The signal, with a number for every block, which is filled in.
        first: The first block.
        last: The block at which it stops, which is not filled in.
        shape: The number of the waveform.
        hertz: The speed of the LFO.
        phase: Its phase at the start of the song, from 0 to 1.
        rate: The sample rate of the output.
    """
    cdef Lfo lfo
    cdef unsigned seed = 1
    cdef double held[2]
    cdef long cycle = -1, b
    lfo.shape = shape
    lfo.rate = hertz
    lfo.delay = 0
    lfo.phase = phase
    held[0] = held[1] = 0
    for b in range(first, last):
        out[b] = lfo_at(&lfo, b * BLOCK / rate, &seed, held, &cycle)


def glide_signal(const Goal[::1] goals, double keep, float[::1] out):
    """The pitch above that of the note that started the phrase, for the goals in time order.

    What the pitch keeps of its distance to a goal after a block is the keep.

    Args:
        goals: The Goals, in time order.
        keep: What the pitch keeps of its distance to a goal after a block, from 0 to 1.
        out: The pitch in cents for every block, which is filled in.
    """
    cdef double pitch = 0, target = 0, base = 0
    cdef long b, next_goal = 0
    for b in range(out.shape[0]):
        while next_goal < goals.shape[0] and goals[next_goal].block <= b:
            target = goals[next_goal].cents
            if goals[next_goal].starts:
                base = target
            if goals[next_goal].jumps:
                pitch = target
            next_goal += 1
        pitch = keep * pitch + (1 - keep) * target
        out[b] = pitch - base


def envelope_signal(const Stretch[::1] rows, const float[::1] gate, const float[::1] amp_gate,
                    float[::1] out, long total, double rate):
    """An envelope of a slot, from the rows of its phrases. There may be a gate for either
    envelope, or None.

    When a phrase has died away, the signal stays where it is.

    Args:
        rows: The Stretches of the phrases, in time order, whose last row starts at infinity.
        gate: The gate of the envelope that is shown, or None.
        amp_gate: The gate of the amplitude envelope, which says when the phrase has died away,
            or None.
        out: The signal, with a number for every block, which is filled in.
        total: The frame up to which it is worked out.
        rate: The sample rate of the output.
    """
    cdef const Stretch *row = &rows[0]
    cdef const float *shown_gate = curve_of(gate).numbers
    cdef const float *level_gate = curve_of(amp_gate).numbers
    cdef double control = rate / BLOCK
    cdef EnvState shown, amp
    cdef double level = 0, end = 0
    cdef long t
    cdef bint released
    memset(&shown, 0, sizeof(shown))
    memset(&amp, 0, sizeof(amp))
    t = <long>row.start
    while t < total:  # a block at a time
        while t >= row.start:               # every row that counts from here on
            if row.starts:
                env_start_gated(&shown, &row.shown, shown_gate, control)
                env_start_gated(&amp, &row.amp, level_gate, control)
                end = row.end
                level = 0
            else:
                env_pace(&shown, &row.shown, control)
                env_pace(&amp, &row.amp, control)
            row += 1
        released = t >= end
        if not released or amp.level >= SILENT:
            env_next_gated(&amp, level_gate, t // BLOCK, released)
            level = env_next_gated(&shown, shown_gate, t // BLOCK, released)
        out[t // BLOCK] = level
        t += BLOCK
