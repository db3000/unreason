"""The SubTractor synthesizer.

The SubTractor makes its sound itself, from waveforms rather than samples: two oscillators with
32 waveforms each, noise, two filters, three envelopes and two LFOs. The sound is made in
native/subtractor.pyx, and this module works out the settings of each voice.
"""

import ctypes
import functools
import math
from functools import partial
from typing import NamedTuple

from ... import native
from ...native import settings
from ..buffers import add, audio_buffer
from ..formulas import (
    BLOCK,
    FILTER_TOP,
    PITCH_CENTS,
    RATE,
    RESONANCE_TOP,
    clamp,
    filter_leak,
    level,
    lfo_rate,
    quarter_time,
)
from ..parts import FILTERS, Lfo
from .base import instrument
from .panel import MIDDLE_KEY, MOD_STEPS, MODES, STEPS, Panel
from .voice import rows

Synth = settings("subtractor", "Synth")

CURVED = (0, 1, 3)  # destinations of the mod envelope that go through the level curve
GROUP = 4  # frames between new random numbers of the noise
HARMONICS, TABLE = 512, 12288  # harmonics of a waveform, and floats in all of its tables
FULL_SCALE = 4000  # the strength of the first harmonic of the four plain waveforms
# Reason makes waveforms 5 to 32 from these numbers: two for a row of random strengths,
# how much of that there is, how fast higher harmonics get weaker, the level, how the
# phases differ, and how many harmonics are left out.
RECIPES = (
    (16, 110, 21, 4, 78, 4, 7),
    (51, 70, 127, 2, 12, 79, 0),
    (5, 108, 64, 4, 65, 3, 115),
    (5, 2, 127, 2, 12, 79, 0),
    (107, 39, 63, 6, 90, 79, 87),
    (107, 99, 56, 2, 48, 79, 114),
    (37, 19, 60, 2, 100, 2, 103),
    (53, 17, 22, 0, 20, 3, 104),
    (10, 47, 127, 4, 80, 79, 106),
    (71, 75, 124, 4, 45, 5, 105),
    (101, 119, 127, 8, 30, 71, 0),
    (75, 36, 127, 16, 45, 15, 0),
    (18, 25, 8, 2, 30, 27, 41),
    (37, 70, 70, 2, 20, 71, 51),
    (11, 32, 78, 4, 36, 16, 35),
    (91, 75, 88, 3, 26, 32, 26),
    (51, 19, 57, 8, 70, 10, 43),
    (97, 126, 22, 1, 10, 32, 10),
    (21, 66, 127, 16, 82, 75, 66),
    (121, 81, 127, 12, 78, 3, 88),
    (23, 18, 51, 16, 55, 79, 91),
    (69, 126, 80, 12, 40, 73, 30),
    (87, 90, 127, 18, 60, 75, 121),
    (87, 46, 127, 8, 70, 75, 104),
    (89, 44, 127, 8, 50, 69, 107),
    (83, 23, 127, 0, 14, 3, 119),
    (87, 23, 127, 0, 12, 3, 119),
    (71, 56, 127, 1, 100, 3, 107),
)


def harmonics(number):
    """The strength and phase of each harmonic, where 4096 is a whole turn.

    Args:
        number: The number of the waveform, from 0 to 31.

    Returns:
        A list of pairs of the strength and the phase, one for each of the HARMONICS harmonics,
        starting with an empty one for harmonic 0.
    """
    if number < 4:
        rows = {
            0: lambda h: (FULL_SCALE / h, 0),  # sawtooth
            1: lambda h: (FULL_SCALE / h * (h % 2), 0),  # square
            2: lambda h: (FULL_SCALE / h**2 * (h % 2), 2048 if h & 2 else 0),  # triangle
            3: lambda h: (FULL_SCALE * (h == 1), 0),  # sine
        }
        return [(0, 0)] + [rows[number](h) for h in range(1, HARMONICS)]
    factor, plus, part, weaken, loud, spread, left_out = RECIPES[number - 4]
    # The other waveforms come from a row of random numbers with a fixed seed, as Reason makes them.
    rows = [(0, 0)]
    random, phase = 0x18B1, 0
    for h in range(1, HARMONICS):
        random = (random * factor + plus) * 257 & 0xFFFFFFFF
        strength = 0
        if h == 1 or random & 0xFFFF > left_out << 9:
            strength = ((random ^ 0xAA63) * 24567 - 0x1ECA) * random & 0xFFFF
        if h > 1:
            strength *= part / 127
        phase = (phase * 3 + 1) * spread + 0xB2DB & 0xFFFFFFFF
        rows.append((strength * loud / 512 / ((h - 1) * weaken / 16 + 1), phase * 2 & 4095))
    return rows


@functools.cache
def waveform(number):
    """The tables of a waveform, one for each range of pitch.

    Args:
        number: The number of the waveform, from 0 to 31.

    Returns:
        All of its tables in one ctypes array of TABLE floats.
    """
    strengths, phases = zip(*harmonics(number))
    out = (ctypes.c_float * TABLE)()
    native.subtractor.make_wave(
        (ctypes.c_double * HARMONICS)(*strengths), (ctypes.c_int32 * HARMONICS)(*phases), out
    )
    return out


class SynthCurves(NamedTuple):
    """What moves while a note sounds, with a number for every block of the song, or None.

    Attributes:
        cutoff: Added to the cutoff of the first filter.
        resonance: Added to the resonance of the first filter.
        cents1: Added to the pitch of the first oscillator, in cents.
        cents2: Added to the pitch of the second oscillator, in cents.
        fm: Added to the amount of frequency modulation.
        phase: Added to the phase difference of the oscillators.
        cutoff2: Added to the cutoff of the second filter.
        amp_gate: The gate that starts the amp envelope.
        sweep_gate: The gate that starts the filter envelope.
        mod_gate: The gate that starts the mod envelope.
    """

    cutoff: object = None  # added to the knobs of the first filter
    resonance: object = None
    cents1: object = None  # added to the pitch of each oscillator
    cents2: object = None
    fm: object = None  # added to the knobs
    phase: object = None
    cutoff2: object = None
    amp_gate: object = None  # gates that start the envelopes
    sweep_gate: object = None
    mod_gate: object = None


@instrument("SubTractor")
class SubTractor(Panel):
    """The SubTractor, whose settings are named a little differently from the other panels.

    Args:
        As for Instrument.
    """

    lfo = "LFO1"
    filter_mode = "Filter Type"
    pitch_wheel = "Pitch Bend Wheel"
    curved = "Filter Freq", "Filter Res", "Filter2 Freq"

    def play(self):
        """Return the sound of all notes.

        Returns:
            The sound of the main outputs.
        """
        cutoff, resonance = self.filter_curves()
        signal = self.modulation("OSC Pitch", PITCH_CENTS)
        second = self.knob_curve(self.second_cutoff, "Filter2 Freq")
        same = {  # for all voices
            "cutoff": cutoff,
            "resonance": resonance,
            "cutoff2": add(second, self.modulation("Filter2 Cutoff", FILTER_TOP)),
            "fm": self.modulation("FM Amount", 1),
            "phase": self.modulation("OSC Phase", 1),
            "amp_gate": self.gate("Amp Env"),
            "sweep_gate": self.gate("Filter Env"),
            "mod_gate": self.gate("Mod Env"),
        }
        out = audio_buffer(self.frames)
        for slot in self.keyboard.slots:
            if not slot.phrases:
                continue
            pitches = [add(signal, self.pitch(slot, partial(self.cents, n))) for n in (1, 2)]
            moves = SynthCurves(cents1=pitches[0], cents2=pitches[1], **same)._asdict()
            memory = native.subtractor.Memory()  # what each phrase of the slot goes on from
            for phrase in slot.phrases:
                voices = self.voices(phrase, self.voice)
                waves = {number: waveform(number) for voice in voices for number in voice.waves}
                native.subtractor.play_synth(
                    rows(voices), waves, memory, out, self.frames, RATE, **moves
                )
        return self.follow_level(out)

    @staticmethod
    def second_cutoff(knob):
        """The cutoff of the second filter in steps of the filter table.

        Args:
            knob: The function that reads the knobs and inputs, as Panel.at() gives it.
        """
        return STEPS * knob("Filter2 Freq")

    def voice(self, phrase, reading):
        """The settings of a voice for a phrase, as they are worked out from a Reading.

        Args:
            phrase: The Phrase.
            reading: The Reading.

        Returns:
            The Synth with the settings.
        """
        note, frame, fresh, knob = reading
        velocity, key = note.velocity / 127, note.key / 127

        def moved(name, by, wheel=0):
            """A knob from 0 to 1 that velocity, and maybe the mod wheel, moves."""
            return knob(name) / 127 + knob(by + " Vel Amount") / 63.5 * velocity + wheel

        mode = MODES[knob(self.filter_mode)]
        fm = moved("FM Amount", "FM", self.moved(knob, "FM"))
        shift = moved("Osc1 Phase Diff", "Phase", self.moved(knob, "Phase Diff"))
        by_velocity = knob("Filter2 Freq Vel Amount") / 63.5 * velocity
        voice = Synth(
            start=frame,
            end=self.frame(phrase.start + phrase.length),
            stop=math.inf,
            fresh=fresh,
            waves=tuple(knob(f"Osc{n} Wave") for n in (1, 2)),
            cents=tuple(self.cents(n, knob, phrase.key) + self.bent(frame) for n in (1, 2)),
            mode=tuple(knob(f"Osc{n} Phase Mode") for n in (1, 2)),
            offset=(
                clamp(shift, 0, 1),
                clamp(shift + (knob("Osc2 Phase Diff") - knob("Osc1 Phase Diff")) / 127, 0, 1),
            ),
            second=knob("Osc2 On/Off"),
            ring=knob("Ring Mod"),
            mix=moved("Osc Mix", "Mix"),
            fm=level(clamp(round(128 * fm), 0, 255)),
            filter=FILTERS.index(mode),
            cutoff=self.cutoff(self.at(0)) + STEPS * (key - 0.5) * knob("Filter Kbd Track"),
            resonance=self.resonance(self.at(0)),
            sweep_amount=self.filter_env_amount(knob, velocity)
            * (-1 if knob("Filter Env Invert") else 1),
            filter2=knob("Filter2 On/Off"),
            linked=knob("Filter Link Freq On/Off"),
            cutoff2=self.second_cutoff(self.at(0)) + STEPS * MOD_STEPS * by_velocity,
            low=knob("Low Bandwidth On/Off"),
            resonance2=int(knob("Filter2 Res") / 127 * RESONANCE_TOP),
            gain=level(clamp(round(128 * self.loudness(knob, velocity)), 0, 255))
            / (8 if mode == "HP 12" else 4),
        )
        voice.amp = self.amp_envelope(note, knob)
        voice.sweep = self.control_envelope(note, knob, "Filter Env")
        voice.mod = self.control_envelope(note, knob, "Mod Env")
        amount = moved("Mod Env Gain", "Mod Env")
        voice.mod_target = knob("Mod Env Dest")
        if voice.mod_target in CURVED:
            amount = level(round(128 * clamp(amount, 0, 1)))
        voice.mod_amount = -amount if knob("Mod Env Invert") else amount
        self.set_noise(voice, knob)
        voice.lfo1 = self.make_lfo(knob, frame, self.frame(phrase.start))
        depth = clamp(self.lfo_depth(knob) + self.moved(knob, "LFO1"), 0, 1)
        voice.lfo1_depth, voice.lfo1_curved = depth, level(round(128 * depth))
        voice.lfo1_target = knob("LFO1 Dest")
        self.set_second_lfo(voice, knob, key)
        return voice

    def control_envelope(self, note, knob, name):
        """The filter or mod envelope of a note. The velocity only moves the filter's decay.

        Args:
            note: The Note.
            knob: The function that reads the knobs and inputs, as Panel.at() gives it.
            name: The name of the envelope, "Filter Env" or "Mod Env".
        """
        decay = 0
        if name == "Filter Env":
            decay = 2 * knob("Filter Decay Vel Amount") * note.velocity / 127
        return self.envelope(knob, name, decay=decay)

    @staticmethod
    def cents(number, knob, key):
        """The pitch of an oscillator above key 0.

        Args:
            number: The oscillator, 1 or 2.
            knob: The function that reads the knobs and inputs, as Panel.at() gives it.
            key: The key of the note.

        Returns:
            The pitch in cents. Without keyboard tracking, it is that of MIDDLE_KEY.
        """
        osc = f"Osc{number} "
        return (
            (knob(osc + "Octave") - 4) * 1200
            + knob(osc + "Semitone") * 100
            + knob(osc + "Fine Tune")
            + 100 * (key if knob(osc + "Kbd Track") else MIDDLE_KEY)
        )

    @staticmethod
    def set_noise(voice, knob):
        """Set the noise of a voice, if the noise is on.

        Args:
            voice: The Synth, which is changed.
            knob: The function that reads the knobs and inputs, as Panel.at() gives it.
        """
        if knob("Noise On/Off"):
            voice.noise_color = filter_leak(round(knob("Noise Color") / 127 * FILTER_TOP))
            voice.noise = 4 * level(knob("Noise Level")) * (1 - 0.9 * voice.noise_color)
            # The level falls with every group as an envelope does with every block.
            voice.noise_fall = 0.25 ** (BLOCK / RATE / quarter_time(knob("Noise Decay")))

    @staticmethod
    def set_second_lfo(voice, knob, key):
        """Set the second LFO of a voice, whose depth climbs to its goal after a delay.

        Args:
            voice: The Synth, which is changed.
            knob: The function that reads the knobs and inputs, as Panel.at() gives it.
            key: The key of the note, from 0 to 1.
        """
        rate = knob("LFO2 Rate") + (key - 0.5) * knob("LFO2 Kbd Track")
        slow = knob("LFO2 Delay")
        voice.lfo2 = Lfo(0, lfo_rate(clamp(round(rate), 0, 127)), slow)
        amount = knob("LFO2 Amount")
        voice.lfo2_target = knob("LFO2 Dest")
        voice.lfo2_depth = amount / 127 if voice.lfo2_target else level(amount)
        voice.lfo2_climb = voice.lfo2_depth / 10 / (slow + 1)
