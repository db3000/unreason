"""REX2 loops, which are samples cut into slices.

The slices are rendered as Reason does it, with the gain, pitch, envelope and equaliser that
were set in ReCycle. The audio is only unpacked when a slice is
played, so the length of a loop and the places of its slices are read quickly.

ReCycle is the program of Propellerhead that cuts a loop, such as a drum beat, into slices, one
for each hit, and saves it as a REX file. The Dr. REX plays the slices one after the other, so the
loop follows the tempo of the song. A REX2 file is made of chunks, like a song, and the first
version of the format keeps the times of its envelopes as knobs instead of steps of a table.
"""

import ctypes
import functools
import math
import struct

from . import native
from .chunks import CONTAINERS, split_chunks
from .native import settings
from .render.formulas import BLOCK, bell, quarter_time
from .samples import Sample, unpack

BITS = {1: 8, 3: 16, 5: 24}  # by the number in the file
LEVEL = 0.8333333  # Reason leaves some room at the top
EQ_TOP = 0.4535147  # highest frequency of the equaliser, as a part of the sample rate
FULL_SCALE = 1 << 23
MUTED = 4  # the flag of a slice that is muted
LAST_STEP = 1023  # of the table of times

Slice, LoopEq = (settings("rexloop", name) for name in ("Slice", "LoopEq"))


def collect(data, found):
    """Gather the contents of all chunks by tag.

    Args:
        data: Chunks, which may be containers of more chunks (bytes).
        found: A dict to add to.

    Returns:
        The dict found, with a list of bodies for each tag, in the order of the file.
    """
    for tag, body in split_chunks(data):
        if tag in CONTAINERS:
            collect(body[4:], found)
        else:
            found.setdefault(tag, []).append(body)
    return found


def table_step(knob):
    """The step in the table of times for a knob in the first version of the format.

    Args:
        knob: The knob, from 0 to 127.

    Returns:
        The step, from 0 to LAST_STEP, whose time is about the same as that of the knob.
    """
    if knob == 127:
        return LAST_STEP
    return round(math.log((quarter_time(knob) + 0.0039) / 0.004, 1.1) * 10.24)


def envelope_times(attack, decay):
    """Return the attack and the time to fall to a quarter, in seconds, for steps in the table.

    Args:
        attack: The step of the attack. 0 rises at once.
        decay: The step of the decay. LAST_STEP never falls.

    Returns:
        The attack and the decay in seconds, where the decay may be math.inf.
    """
    times = [0.004 * 1.1 ** (step / 10.24) - 0.0039 for step in (attack, decay)]
    return times[0] if attack else 0, times[1] if decay < LAST_STEP else math.inf


def find_slices(entries, start, end, skip_muted):
    """Return (start, length) for every slice that can be played.

    Entries of length 1 are markers that are switched off. What comes before the
    first marker is a slice as well, and the last slice stops where the loop ends.

    Args:
        entries: The slices of the file, each as (first frame, length, a number, flags).
        start: The first frame of the loop.
        end: The end of the loop.
        skip_muted: Whether the slices that are muted in ReCycle are left out.

    Returns:
        A list of (first frame, length) in the order of the file.
    """
    slices = [entry for entry in entries if entry[1] > 1 and start <= entry[0] < end]
    if slices and slices[0][0] > start:
        slices.insert(0, (start, slices[0][0] - start, 0, 0))
    return [
        (first, min(length, end - first))
        for first, length, _, flags in slices
        if not (skip_muted and flags & MUTED)
    ]


def equalizer(chunk, rate):
    """Coefficients for the EQ chunk, or None if it is switched off.

    Args:
        chunk: The body of the EQ chunk (bytes).
        rate: The sample rate of the loop.

    Returns:
        A LoopEq with the two bands, the low cut and the high cut, or None.
    """
    # The switch, the low cut in Hz, two bands of frequency, gain and width, and the high cut.
    on, low_cut, *bands, high_cut = struct.unpack(">BHHhHHhHH", chunk)
    if not on:
        return None
    eq = LoopEq()
    for k in range(2):  # the two bells; their gains are in thousandths of a dB
        hertz, gain, width = bands[3 * k], bands[3 * k + 1] / 1000, bands[3 * k + 2] / 1000
        turn = 2 * math.pi * min(hertz / rate, EQ_TOP)
        if gain < -1:
            width *= -2 / gain
        eq.b1[k], eq.b2[k], eq.a[k], eq.band_gain[k] = bell(turn, width, 10 ** (gain / 20))
    # The low cut and the high cut, each a filter of the second order.
    turn = math.pi * min(low_cut / rate, EQ_TOP)
    eq.low_in = math.cos(turn)
    eq.low_b1 = 2 * math.exp(-1.414427 * turn) * math.cos(2 * turn)
    eq.low_b2 = math.exp(-2.828854 * turn)
    part = min(high_cut / rate, EQ_TOP)
    pole = math.exp(-math.pi * part / (0.6 - part))
    eq.high_b1 = 2 * pole * math.cos(2 * math.pi * part)
    eq.high_b2 = pole**2
    eq.high_in = 1 - eq.high_b1 + eq.high_b2
    return eq


class Loop:
    """A REX2 loop, from the bytes of its file.

    Args:
        data: The whole file (bytes).

    Attributes:
        channels: 1 for mono, 2 for stereo.
        packed: The packed audio, with the frames, channels and bits that unpack takes.
        gain: The level of the slices, from the gain of ReCycle, with room at the top.
        rate: The sample rate, changed by the tuning of the loop.
        shaped: Whether the transient shaper is on.
        attack: The attack of the envelope of a slice, in seconds.
        decay: The time in which a slice falls to a quarter, in seconds, or math.inf.
        stretch: How much longer a slice gets for its tail, as a part of its length.
        eq: The LoopEq of the equaliser, or None if it is off.
        shaper: The threshold, the ratio, the attack and the decay of the transient shaper.
        places: The (first frame, length) of every slice that can be played.
        beats: The length of the loop in quarter notes.
        starts: Where each slice starts in the loop, in quarter notes.
    """

    def __init__(self, data):
        # The chunks inside the outer container, whose size is in bytes 4 to 8.
        chunks = collect(data[12 : 8 + struct.unpack(">I", data[4:8])[0]], {})
        self.channels, bits, _, rate, frames, start, end = struct.unpack(
            ">BBHHIII", chunks[b"SINF"][0][:18]
        )
        self.packed = chunks[b"SDAT"][0], frames, self.channels, BITS[bits]
        gain, cents = struct.unpack(">Hh", chunks[b"GLOB"][0][12:16])
        self.gain = gain / 1000 * LEVEL
        self.rate = rate * 2 ** (cents / 1200)  # a loop that is tuned up plays faster
        # The envelope of the slices, and the transient shaper.
        on, attack, decay, stretch = struct.unpack(">B3H", chunks[b"TRSH"][0])
        version = chunks[b"HEAD"][0][5]
        self.shaped, threshold, ratio, *shaper = struct.unpack(">B4H", chunks[b"COMP"][0])
        if version == 1:  # with knobs up to 127, and not steps
            attack, decay = attack and table_step(attack // 2), table_step(decay)
            shaper = shaper[0] and table_step(shaper[0] // 3), table_step(shaper[1] // 2 + 16)
        self.attack, self.decay = envelope_times(attack, decay) if on else (0, math.inf)
        self.stretch = stretch / 100 if on else 0
        self.eq = equalizer(chunks[b"EQ  "][0], self.rate)
        self.shaper = threshold / 256 + 0.01, ratio / 127, *envelope_times(*shaper)
        entries = [struct.unpack(">IIHB", entry) for entry in chunks[b"SLCE"]]
        self.places = find_slices(entries, start, end, skip_muted=chunks[b"GLOB"][0][-1])
        # The length in bars and beats, and the time signature.
        bars, beats, count, unit = struct.unpack(">HBBB", chunks[b"GLOB"][0][4:9])
        self.beats = (bars * count + beats) * 4 / unit
        self.starts = [(first - start) / (end - start) * self.beats for first, _ in self.places]

    @functools.cached_property
    def audio(self):
        """The unpacked audio, as 24-bit whole numbers with left and right in turn."""
        return unpack(*self.packed)

    @functools.cached_property
    def slices(self):
        """Every slice as a Sample."""
        return [self.render(first, length) for first, length in self.places]

    def rise(self, seconds):
        """How much an envelope rises in a block.

        Args:
            seconds: The time to rise all the way, or 0 to rise at once.

        Returns:
            The rise in a block, where 1 is the whole way, or 0 when it starts at the top.
        """
        return BLOCK / self.rate / seconds if seconds else 0

    def fall(self, seconds):
        """What is left of an envelope after a block.

        Args:
            seconds: The time to fall to a quarter, which may be math.inf.

        Returns:
            The part that is kept, where 1 never falls.
        """
        return 0.25 ** (BLOCK / self.rate / seconds)

    def render(self, start, length):
        """Return one slice as a sample, with the tail for slower tempos.

        Args:
            start: The first frame of the slice.
            length: How many frames it has.

        Returns:
            A Sample with the slice and its tail, after the envelope, the shaper and the
            equaliser.
        """
        frames = length + int(length * self.stretch)
        threshold, ratio, attack, decay = self.shaper
        shape = Slice(
            gain=self.gain,
            attack=self.rise(self.attack),
            decay=self.fall(self.decay),
            tail=frames - length,
            shaped=self.shaped,
            threshold=threshold,
            ratio=ratio,
            shaper_attack=self.rise(attack),
            shaper_decay=self.fall(decay),
        )
        source = memoryview(self.audio)[start * self.channels : (start + length) * self.channels]
        sound = (ctypes.c_float * (frames * self.channels))()
        native.rexloop.render_slice(source, self.channels, shape, sound)
        if self.eq:
            native.rexloop.loop_eq(sound, self.channels, self.eq)
        # Reason clips a slice where it is too loud.
        audio = (ctypes.c_int32 * len(sound))(
            *(int(min(max(value, -FULL_SCALE), FULL_SCALE)) for value in sound)
        )
        return Sample(audio, frames, self.channels, self.rate)
