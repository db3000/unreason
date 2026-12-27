"""What the instruments with knobs on the front have in common.

The NN-19, the Dr. REX and the SubTractor follow nearly the same rules.

These instruments share the same parts: a filter, an LFO (a slow oscillator that moves the pitch,
the filter or the pan), envelopes (the attack, decay, sustain and release that each note starts),
the mod wheel and the pitch wheel. Reason reads their knobs once in eight blocks.
"""

import ctypes
import functools
import math
from itertools import pairwise

from ... import native
from ...music import LFO_STEPS
from ...native import settings
from ...song import EXTERNAL
from ..buffers import add, audio_buffer, curve
from ..formulas import (
    BLOCK,
    FILTER_TOP,
    PITCH_CENTS,
    RATE,
    RESONANCE_SHARE,
    RESONANCE_TOP,
    WHEEL_TOP,
    attack_time,
    clamp,
    level,
    lfo_rate,
    note_value,
    quarter_time,
)
from ..knobs import TURNS, Knobs
from ..parts import FILTERS, PAIR, WAVEFORMS, Envelope, Lfo
from .base import Instrument
from .keys import Keyboard, glide_keep
from .voice import (
    CUT_TIME,
    Curves,
    Reading,
    Voice,
    fade_time,
    play,
    readings,
    rows,
    run_out,
)

MODES = ("notch", "HP 12", "BP 12", "LP 12", "LP 24")
OSC, FILTER, PAN = range(3)  # destinations of the LFO in a sampler
STEPS = 8  # filter table steps for one step of the frequency slider
MOD_STEPS = 127.875  # steps of that slider for the whole mod wheel
ENVELOPE_CENTS, LFO_CENTS = 4800, 2400
WHEEL_INPUT = "Mod Wheel Modulation Input"
WHEELS = "Mod Wheel", EXTERNAL
MIDDLE_KEY = 63.5  # the key that counts when the keyboard does not change the pitch
TURN = 7  # the block among each eight in which the knobs are read


Stretch = settings("sampler", "Stretch")


class Panel(Instrument):
    """An instrument with a filter and an LFO, whose voices can glide from note to note.

    The settings of a voice are worked out from a Reading, at its start and again when a knob has
    moved. The knobs that move all the time have curves instead.

    Args:
        As for Instrument.

    Attributes:
        knobs: The Knobs of the device, which read its knobs and CV inputs.
        lfo: The name of the LFO in the names of its settings.
        filter_mode: The name of the setting for the mode of the filter.
        pitch_wheel: The name of the setting for the pitch wheel.
        release: The name of the setting for the release of the amp envelope.
        curved: The names of the settings that have curves.
    """

    # The names of settings that are not the same everywhere.
    lfo = "LFO"
    filter_mode = "Filter Mode"
    pitch_wheel = "Pitch Wheel"
    release = "Amp Env Release"
    # The settings that have curves.
    curved: tuple[str, ...] = "Filter Freq", "Filter Res"

    def __init__(self, *arguments, **more):
        super().__init__(*arguments, **more)
        self.knobs = Knobs(self.device, self.song, self.frames, self.cv)

    def at(self, time):
        """The function that reads the knobs and inputs at a moment in ticks.

        Args:
            time: The moment in ticks.

        Returns:
            A function that takes the name of a knob or an input and gives its value then.
        """
        return self.knobs.reader(self.frame(time) // BLOCK, time)

    @staticmethod
    def wheel(knob):
        """The mod wheel from 0 to 1, which its input turns further.

        Args:
            knob: The function that reads the knobs and inputs, as at() gives it.
        """
        return knob("Mod Wheel") / 127 + knob(WHEEL_INPUT)

    def moved(self, knob, name):
        """How far the mod wheel and the external source move a setting, as a part of its range.

        Args:
            knob: The function that reads the knobs and inputs, as at() gives it.
            name: The name of the setting, such as "Filter Freq".

        Returns:
            The part of its range, which is negative where the amounts are.
        """
        by_wheel = knob(name + " Mod Wheel Amount") / 63.5 * self.wheel(knob)
        if name + " Ext Mod" not in self.device.settings:
            return by_wheel
        return by_wheel + knob(name + " Ext Mod") / 63.5 * knob(EXTERNAL) / 127

    def cutoff(self, knob):
        """The cutoff of the filter in steps of the filter table.

        The mod wheel and the external source move it too.

        Args:
            knob: The function that reads the knobs and inputs, as at() gives it.
        """
        return STEPS * (knob("Filter Freq") + MOD_STEPS * self.moved(knob, "Filter Freq"))

    def resonance(self, knob):
        """The resonance of the filter, of which each mode has its own share of the top.

        Args:
            knob: The function that reads the knobs and inputs, as at() gives it.
        """
        share = RESONANCE_SHARE.get(MODES[knob(self.filter_mode)], 1)
        amount = knob("Filter Res") / 127 + self.moved(knob, "Filter Res")
        return min(amount, 1) * RESONANCE_TOP * share

    @functools.cached_property
    def bend(self):
        """How far the pitch wheel moves the pitch, in cents for every block, or None if it rests.

        The pitch takes a while to follow the wheel, and gets slower the nearer it is.
        """

        def place(knob):
            return clamp(knob(self.pitch_wheel) / WHEEL_TOP, -1, 1)

        moves = dict(self.knobs.follow(place, TURN, [self.pitch_wheel]))
        if not any(moves.values()):
            return None
        out = curve([], self.frames)
        now = goal = moves[0]
        keep, cents = 0, 100 * self.device["Pitch Bend Range"]
        for block in range(len(out)):
            goal = moves.get(block, goal)
            # Once in each eight blocks, how much of the way is left after a block is worked out
            # again from how far the pitch still has to go.
            if block % TURNS == TURN:
                keep = clamp(1 - 0.35 * abs(now - goal), 0.75, 0.9999)
            now = goal + (now - goal) * keep
            out[block] = cents * now
        return out

    def bent(self, frame):
        """The cents that the pitch wheel adds at a frame, or 0 while it rests.

        Args:
            frame: The frame in the song.
        """
        return self.bend[frame // BLOCK] if self.bend else 0

    def gate(self, name):
        """The signal that starts an envelope instead of the notes, or None.

        Args:
            name: The name of the envelope, such as "Amp Env".
        """
        return self.cv and self.cv.into(self.device, name + " Gate Input")

    def modulation(self, name, scale):
        """The signal that moves a setting, or None.

        Args:
            name: The name of the CV input without " Modulation Input", such as "Filter1 Cutoff".
            scale: What the signal at its top is worth.
        """
        return self.cv and self.cv.trimmed(self.device, name + " Modulation Input", scale)

    def filter_curves(self):
        """The curves of the cutoff and the resonance, compared with the start of the song.

        Returns:
            A tuple of the curve of the cutoff and that of the resonance. Either may be None.
        """
        cutoff = self.knob_curve(self.cutoff, "Filter Freq", *WHEELS, WHEEL_INPUT)
        names = "Filter Res", self.filter_mode, *WHEELS, WHEEL_INPUT
        resonance = self.knob_curve(self.resonance, *names)
        top = RESONANCE_TOP * RESONANCE_SHARE.get(MODES[self.device[self.filter_mode]], 1)
        signal = self.modulation("Filter1 Resonance", top)
        if signal is not None:
            # The input cannot take the resonance past the top of the mode.
            room = top - self.resonance(self.at(0))
            resonance = add(resonance, signal)
            resonance = type(resonance)(*(min(value, room) for value in resonance))
        return add(cutoff, self.modulation("Filter1 Cutoff", FILTER_TOP)), resonance

    def knob_curve(self, value, *names):
        """How a value moves with some knobs, compared with the start of the song.

        Args:
            value: A function that works the value out from a function that reads the knobs.
            *names: The knobs and inputs that the value depends on.

        Returns:
            A curve by frame, or None if the value never moves.
        """
        first = value(self.at(0))
        values = [(block, value(knob) - first) for block, knob in self.looks(names)]
        if not any(number for _, number in values):
            return None
        return curve([(0, 0), *((block * BLOCK, number) for block, number in values)], self.frames)

    def looks(self, names):
        """The blocks in which some knobs count in another position, with functions to read them.

        Args:
            names: The knobs and inputs that matter.

        Returns:
            A list of pairs of the block and a function that reads the knobs as they stand there.
        """
        return [(block, self.knobs.after(block)) for block in self.knobs.changes(TURN, names)]

    def follow_level(self, out):
        """Let the input for the level change the volume. At full trim it is all that counts.

        Args:
            out: The sound of the device, which is changed in place.

        Returns:
            The same sound.
        """
        signal = self.modulation("Amp Level", 1)
        if signal is not None:
            rest = 1 - self.device.trim("Amp Level Modulation Input")
            gains = [max(rest + value, 0) for value in signal]
            gains = (ctypes.c_float * (len(gains) + 1))(gains[0], *gains)
            native.mixing.follow_gain(out, 0, self.frames, gains)
        return out

    def loudness(self, knob, velocity):
        """The level knob from 0 to 1, after the velocity has moved it.

        Args:
            knob: The function that reads the knobs and inputs, as at() gives it.
            velocity: The velocity of the note, from 0 to 1.
        """
        share = knob("Amp Vel Amount") / 63.5
        outside = knob("Amp Ext Mod") / 63.5 if "Amp Ext Mod" in self.device.settings else 0
        loud = knob("Master Level") / 127 * (1 - share + share * velocity)
        return loud * (1 - outside + outside * knob(EXTERNAL) / 127)

    def filter_env_amount(self, knob, velocity):
        """How far the filter envelope moves the filter, in steps of the filter table.

        Args:
            knob: The function that reads the knobs and inputs, as at() gives it.
            velocity: The velocity of the note, from 0 to 1.
        """
        amount = knob("Filter Env Amount") / 127 + knob("Filter Env Vel Amount") / 63.5 * velocity
        return FILTER_TOP * amount

    @staticmethod
    def envelope(knob, name, attack=0, decay=0):
        """The envelope of four knobs. The last two numbers move the attack and the decay.

        Args:
            knob: The function that reads the knobs and inputs, as at() gives it.
            name: The name of the envelope, such as "Amp Env".
            attack: Steps to add to the attack knob. Defaults to 0.
            decay: Steps to add to the decay knob. Defaults to 0.

        Returns:
            The Envelope, with its times in seconds.
        """
        attack, decay = (
            clamp(int(knob(f"{name} {stage}") + move), 0, 127)
            for stage, move in (("Attack", attack), ("Decay", decay))
        )
        return Envelope(
            0,
            attack_time(attack),
            0,
            quarter_time(decay),
            level(knob(name + " Sustain")),
            quarter_time(knob(name + " Release")),
        )

    def lfo_depth(self, knob):
        """The amount of the LFO from 0 to 1.

        Args:
            knob: The function that reads the knobs and inputs, as at() gives it.
        """
        return knob(self.lfo + " Amount") / 127

    def lfo_hertz(self, knob):
        """The speed of the LFO in Hz, which follows the tempo when it is synced.

        Args:
            knob: The function that reads the knobs and inputs, as at() gives it.
        """
        rate = knob(self.lfo + " Rate")
        if knob("LFO Sync Enable"):
            return self.song.tempo / 60 / note_value(LFO_STEPS[rate >> 3])
        return lfo_rate(rate)

    @functools.cached_property
    def lfo_turns(self):
        """The first frame of each speed of the LFO, the speed, and the phase in that block.

        With tempo sync, the LFO follows the position in the song. Otherwise it goes on by its
        speed in each block, also in the first one.
        """
        names = [self.lfo + " Rate", "LFO Sync Enable"]
        found = self.knobs.follow(lambda now: (self.lfo_hertz(now), now(names[1])), TURN, names)
        out, cycles, last = [], 0, 0
        for block, (hertz, synced) in found:
            if out:
                cycles = out[-1][2] + (block - 1 - last) * BLOCK / RATE * out[-1][1]
            cycles += BLOCK / RATE * hertz
            last = block
            first = block * BLOCK
            out.append((first, hertz, first / RATE * hertz if synced else cycles))
        return out

    def make_lfo(self, knob, frame, start):
        """The LFO from a frame on, for a voice that has been playing since its start.

        The LFO of the device runs all the time, so it is caught at the phase that it has.

        Args:
            knob: The function that reads the knobs and inputs, as at() gives it.
            frame: The frame from which the settings of the voice count.
            start: The frame at which the voice started.

        Returns:
            The Lfo, with its shape, its speed and its phase.
        """
        first, hertz, cycles = next(turn for turn in reversed(self.lfo_turns) if turn[0] <= frame)
        phase = cycles + (start - first) / RATE * hertz
        return Lfo(knob(self.lfo + " Wave") % len(WAVEFORMS), hertz, 0, phase % 1)

    @functools.cached_property
    def keyboard(self):
        """The voices of the device, with what each of them plays."""
        device, song = self.device, self.song

        # The Dr. REX has no such settings. It does not go back to a held key either.
        keyed = "Key Mode" in device.settings
        legato, slow = keyed and not device["Key Mode"], keyed and device["Portamento"] > 0
        keyboard = Keyboard(device["Polyphony"], self.silent, legato, slow, returns=keyed)
        heard = [note for note in device.notes if self.frame(note.start) < self.frames]
        keyboard.play(heard, lambda note: song.released(device, note))
        return keyboard

    def pitch(self, slot, cents):
        """The pitch of a slot above that of its phrases, as a curve or None.

        The function cents works out the pitch from the knobs and a key. The pitch wheel is added
        to that, so that portamento slows it down as well.

        Args:
            slot: The Slot of the keyboard.
            cents: A function of a function that reads the knobs and a key, which gives cents.

        Returns:
            A curve of cents for every block, or None if the pitch stands still.
        """
        settings, bend = self.device.settings, self.bend or [0] * (self.frames // BLOCK + 1)
        names = [n for n in settings if n.startswith("Osc") or n == "Transpose"]
        changes = set(self.knobs.changes(TURN, names))
        changes.update(block for block in range(1, len(bend)) if bend[block] != bend[block - 1])
        keep = glide_keep(self.device["Portamento"]) if "Portamento" in settings else 0
        return slot.pitch(
            keep,
            self.frames,
            self.frame,
            lambda key, block: cents(self.knobs.after(block), key) + bend[block],
            changes,
        ).cents

    def faded(self, phrase, end):
        """About the time at which a phrase that is let go at some time has faded out.

        The release is the longest that the knob gives it from then on, as the knob can be
        turned while the voice fades.

        Args:
            phrase: The Phrase.
            end: The time in ticks at which it is let go, or math.inf.

        Returns:
            The time in ticks, or math.inf if it is never let go.
        """
        if end == math.inf:
            return end
        envelope = self.amp_envelope(phrase, self.at(phrase.start))
        later = [time for time, _ in self.device.automated(self.release) if time > end]
        tails = (self.amp_envelope(phrase, self.at(time)) for time in (end, *later))
        envelope.release = max(tail.release for tail in tails)
        return end + self.song.ticks(fade_time(envelope, self.song.seconds(phrase.length)))

    def silent(self, phrase, end):
        """The time from which a voice is free again.

        Args:
            phrase: The Phrase that the voice plays.
            end: The time in ticks at which it is let go.

        Returns:
            The time in ticks.
        """
        return self.faded(phrase, end)

    @functools.cached_property
    def changes(self):
        """The blocks in which something moves the settings of voices that sound."""
        settings = self.device.settings
        names = [n for n in (*settings, EXTERNAL) if n not in (*self.curved, self.pitch_wheel)]
        by_wheel = [n for n in settings if n.endswith(" Mod Wheel Amount") and self.device[n]]
        if any(name.removesuffix(" Mod Wheel Amount") not in self.curved for name in by_wheel):
            names.append(WHEEL_INPUT)
        return self.knobs.changes(TURN, names)

    def readings(self, phrase):
        """The moments when the settings of a phrase are worked out.

        Args:
            phrase: The Phrase.

        Returns:
            The Reading for each moment, in order.
        """
        last = min(phrase.stop, self.faded(phrase, phrase.start + phrase.length))
        return readings(phrase, self.knobs, self.changes, self.frame(last))

    def voices(self, phrase, make):
        """The settings of a phrase in order, from a function that takes it and a Reading.

        Args:
            phrase: The Phrase.
            make: The function that makes a Voice from the phrase and a Reading.

        Returns:
            A list of Voice. The first one stops where the phrase stops.
        """
        voices = [make(phrase, reading) for reading in self.readings(phrase)]
        voices[0].stop = self.frame(phrase.stop)
        return voices

    def control_envelope(self, note, knob, name):
        """The envelope that a note starts for the filter, or another one with an output.

        Args:
            note: The Note.
            knob: The function that reads the knobs and inputs, as at() gives it.
            name: The name of the envelope, such as "Filter Env" or "Mod Env".

        Raises:
            NotImplementedError: Always, as each instrument has its own.
        """
        raise NotImplementedError

    def amp_envelope(self, note, knob):
        """The envelope for the level of a note, whose velocity can make the attack longer.

        Args:
            note: The Note.
            knob: The function that reads the knobs and inputs, as at() gives it.
        """
        by_velocity = 2 * knob("Amp Attack Vel Amount") * note.velocity / 127
        return self.envelope(knob, "Amp Env", by_velocity)

    def control(self, jack):
        """The LFO runs all the time. The envelopes are those of a single voice.

        Args:
            jack: The name of the CV output.

        Returns:
            A curve with a number for every block, or None for an output that is not done.
        """
        out = curve([], self.frames)
        if "LFO" in jack:
            shape = self.device[self.lfo + " Wave"] % len(WAVEFORMS)
            ends = [first // BLOCK for first, *_ in self.lfo_turns[1:]] + [len(out)]
            for (first, hertz, cycles), end in zip(self.lfo_turns, ends):
                phase = (cycles - first / RATE * hertz) % 1
                native.sampler.lfo_signal(out, first // BLOCK, end, shape, hertz, phase, RATE)
            return out
        name = jack.split(" Modulation")[0]
        if name not in ("Filter Env", "Mod Env"):
            return None
        # Each envelope comes from the slot of the last note that started with no other key down.
        leads = [(self.frame(time) // BLOCK, slot) for time, slot in self.keyboard.leads]
        signals = {slot: self.envelope_signal(slot, name) for _, slot in leads}
        for (start, slot), (end, _) in pairwise([*leads, (len(out), None)]):
            out[start:end] = signals[slot][start:end]
        return out

    def envelope_signal(self, slot, name):
        """An envelope of a slot, with a number for every block.

        Args:
            slot: The Slot of the keyboard.
            name: The name of the envelope, such as "Filter Env".

        Returns:
            The curve of the envelope.
        """
        stretches = [
            Stretch(
                reading.frame,
                reading.fresh and reading.note is phrase,
                self.frame(phrase.start + phrase.length),
                self.control_envelope(reading.note, reading.knob, name),
                self.amp_envelope(reading.note, reading.knob),
            )
            for phrase in slot.phrases
            for reading in self.readings(phrase)
        ]
        out = curve([], self.frames)
        gates = self.gate(name), self.gate("Amp Env")
        native.sampler.envelope_signal(rows(stretches), *gates, out, self.frames, RATE)
        return out


class PanelSampler(Panel):
    """The NN-19 and Dr. REX."""

    def cents(self, knob, key):
        """The part of the pitch that depends on the knobs, and on the key if it does.

        Args:
            knob: The function that reads the knobs and inputs, as at() gives it.
            key: The key of the note.

        Raises:
            NotImplementedError: Always, as each sampler has its own.
        """
        raise NotImplementedError

    def control_envelope(self, note, knob, name):
        """The filter envelope of a note, whose decay the mod wheel and the velocity move.

        Args:
            note: The Note.
            knob: The function that reads the knobs and inputs, as at() gives it.
            name: The name of the envelope, such as "Filter Env".
        """
        by_velocity = 2 * knob("Filter Decay Vel Amount") * note.velocity / 127
        return self.envelope(knob, name, decay=127 * self.moved(knob, "Filter Decay") + by_velocity)

    def make(self, phrase):
        """The function that makes the voice of a phrase for a Reading, and the sample.

        The result is None if there is nothing to play for its key, and the sample is None if
        it is missing.

        Args:
            phrase: The Phrase.

        Returns:
            A tuple of the function, which takes the phrase and a Reading, and the sample.

        Raises:
            NotImplementedError: Always, as each sampler has its own.
        """
        raise NotImplementedError

    def silent(self, phrase, end):
        """The time from which a voice is free again, at the latest when its sample is over.

        Args:
            phrase: The Phrase that the voice plays.
            end: The time in ticks at which it is let go.
        """
        return min(self.faded(phrase, end), phrase.start + self.over(phrase))

    def over(self, phrase):
        """About how many ticks the sample of a phrase lasts.

        Args:
            phrase: The Phrase.

        Returns:
            The ticks, or math.inf for a sample that loops or is missing.
        """
        make, sample = self.make(phrase) or (None, None)
        if not sample:
            return math.inf
        knob = self.at(phrase.start)
        voice = make(phrase, Reading(phrase, self.frame(phrase.start), True, knob))
        rest = voice.cents - self.cents(knob, phrase.key)
        moves = [
            (self.song.seconds(note.start - phrase.start), rest + self.cents(knob, note.key))
            for note in phrase.moves
        ]
        seconds = run_out(voice, moves)
        return self.song.ticks(seconds) if seconds < math.inf else seconds

    def play(self):
        """Return the sound of all notes, or None if a sample is missing."""
        layers = []
        for slot in self.keyboard.slots:
            found = [(phrase, self.make(phrase)) for phrase in slot.phrases]
            layers.append((slot, [(phrase, *made) for phrase, made in found if made]))
        if any(sample is None for _, layer in layers for *_, sample in layer):
            return None
        return self.mix(layers)

    def mix(self, layers):
        """Play slots into a new buffer, each with its phrases, their voices and samples.

        Args:
            layers: Pairs of a Slot and a list of what each phrase plays: the phrase, the
                function that makes its voices and the sample.

        Returns:
            The sound, after the input for the level.
        """
        same = {"amp_gate": self.gate("Amp Env"), "mod_gate": self.gate("Filter Env")}
        same["cutoff"], same["resonance"] = self.filter_curves()
        signal = self.modulation("OSC Pitch", PITCH_CENTS)
        out = audio_buffer(self.frames)
        for slot, layer in layers:
            if not layer:
                continue
            moves = Curves(cents=add(signal, self.pitch(slot, self.cents)), **same)
            gains = PAIR()
            for phrase, make, sample in layer:
                play(self.voices(phrase, make), sample, out, self.frames, moves, gains)
        return self.follow_level(out)

    def voice(self, phrase, reading, sample, cents, part, **more):
        """The settings of a voice, where part is the level of this sample or slice.

        Args:
            phrase: The Phrase.
            reading: The Reading that the settings are worked out from.
            sample: The sample that the voice plays.
            cents: The pitch from the knobs and the key, in cents.
            part: The level of this sample or slice.
            **more: Further fields of the Voice.

        Returns:
            The Voice.
        """
        note, frame, _, knob = reading
        velocity = note.velocity / 127
        gain = part * level(clamp(round(128 * self.loudness(knob, velocity)), 0, 255))
        mode = MODES[knob(self.filter_mode)]
        if knob("Filter On/Off") and mode == "HP 12":
            gain /= 2  # the high-pass filter plays at half the level
        voice = Voice(
            start=frame,
            end=self.frame(phrase.start + phrase.length),
            stop=math.inf,
            cut=CUT_TIME,
            channels=sample.channels,
            last=sample.frames,
            cents=cents + self.bent(frame),
            rate=sample.rate,
            smooth=knob("High Quality Interpolation"),
            low=knob("Low Bandwidth On/Off"),
            gain=gain,
            filter=FILTERS.index(mode) if knob("Filter On/Off") else -1,
            cutoff=self.cutoff(self.at(0)),
            resonance=self.resonance(self.at(0)),
            mod_to_filter=self.filter_env_amount(knob, velocity),
            mod_to_pitch=knob("Osc Env Amount") / 63.5 * ENVELOPE_CENTS,
            **more,
        )
        voice.amp = self.amp_envelope(note, knob)
        voice.mod = self.control_envelope(note, knob, "Filter Env")
        depth, target = self.lfo_depth(knob), knob(self.lfo + " Dest")
        voice.lfo1 = voice.lfo2 = self.make_lfo(knob, frame, self.frame(phrase.start))
        voice.lfo1_to_pitch = level(round(128 * depth)) * LFO_CENTS if target == OSC else 0
        voice.lfo1_to_filter = depth * FILTER_TOP / 2 if target == FILTER else 0
        voice.lfo2_to_pan = depth if target == PAN else 0
        return voice
