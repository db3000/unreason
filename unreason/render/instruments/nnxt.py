"""The NN-XT sampler.

A voice plays one zone of a note. It works out its settings when it starts and again when
something has changed.

The NN-XT is Reason's larger sampler. Its patch is a set of zones: each zone is a sample with the
keys and velocities that play it, and settings of its own for pitch, filter, envelopes and LFOs.
The zones are sorted into groups, which share how keys are handed to voices (polyphony, legato,
portamento) and the rate of LFO 1 in group rate mode. Zones marked to alternate take turns
playing the same note. The front panel's knobs and the CV inputs move the zones' settings.
"""

import functools
import math
from itertools import pairwise
from typing import NamedTuple

from ...music import LFO_STEPS, note_number
from ...song import EXTERNAL
from ..buffers import add, audio_buffer, curve, scaled
from ..formulas import (
    BLOCK,
    FILTER_TOP,
    PITCH_CENTS,
    RATE,
    RESONANCE_SHARE,
    RESONANCE_TOP,
    WHEEL_TOP,
    clamp,
    filter_leak,
    note_value,
    spread,
)
from ..knobs import TURNS, Knobs
from ..parts import FILTERS, WAVEFORMS, Envelope, Lfo
from .base import Instrument, instrument
from .keys import Keyboard, glide_keep
from .voice import CUT_TIME, PLAY_MODES, Curves, Voice, fade_time, play, run_out

# Lowest and highest values of zone settings. Amounts of 100% cover the whole range. Times and
# rates are in cents, 1200 to an octave of the length or of the speed.
TIME_LOW, TIME_HIGH = -14400, 6774
CUTOFF_HIGH = 14100
GAIN_LOW, GAIN_HIGH = -1440, 846
RATE_LOW, RATE_HIGH = -9700, 4500
NO_DELAY = -10500
FULL_SCALE = 8 * 0.0566031  # output of a full-scale sample at the normal level
TURN = 7  # the block among each eight in which the panel is read
ORDER = 64  # notes at most after which the order of alternating zones repeats
BEND_LEAK = filter_leak(889)  # what is left of a move of the pitch wheel after a block
# The inputs that a voice reads together with the knobs. The others count in every block.
INPUTS = (
    "Mod Wheel Modulation Input",
    "Filter Resonance Mod Input",
    "Pan Modulation Input",
    "LFO 1 Group Rate Input",
)


def seconds(cents):
    """The seconds of a time in cents, where 0 is one second, and the lowest time is none."""
    return 0 if cents <= TIME_LOW else 2 ** (cents / 1200)


def hertz(cents):
    """The frequency of a pitch or rate in cents, where 6900 is 440 Hz, as for MIDI key 69."""
    return 440 * 2 ** ((cents - 6900) / 1200)


def gain(value):
    """The gain of a level setting of a zone, from 0 at the lowest, on a curve of the cube.

    Args:
        value: The setting, which is clamped to GAIN_LOW and GAIN_HIGH.

    Returns:
        The gain, which is 1 at a setting of 0.
    """
    return ((clamp(value, GAIN_LOW, GAIN_HIGH) - GAIN_LOW) / -GAIN_LOW) ** 3


class Look(NamedTuple):
    """What a voice finds when it works out its settings.

    Attributes:
        zone: The zone of the patch.
        block: The block in which the voice looks.
        pitch: The key, or a place between two of them while the pitch glides.
        velocity: The velocity of the note.
        knob: The function that reads the knobs and the inputs, as Knobs.reader makes.
    """

    zone: dict
    block: int
    pitch: float  # the key, or a place between two of them while the pitch glides
    velocity: int
    knob: object  # the function that reads the knobs and the inputs

    @property
    def key(self):
        """The key, without the part of a glide."""
        return int(self.pitch)

    def by_velocity(self, name):
        """How far the velocity moves a setting, as a part of its range.

        Args:
            name: The name of the setting in the zone's velocity amounts.

        Returns:
            The amount, in thousandths, times the velocity over 127.
        """
        return self.zone["Velocity amount"][name] / 1000 * self.velocity / 127

    def by_hand(self, name):
        """How far the mod wheel and the external controller move a setting.

        Returns the share of its range if it is on for one of them, or None.

        Args:
            name: The name of the setting in the zone's switches for the wheel and controller.
        """
        on = self.zone["Mod wheel on"][name], self.zone["External controller on"][name]
        if not any(on):
            return None
        wheel = self.knob("Mod Wheel") / 127 + self.knob("Mod Wheel Modulation Input")
        return on[0] * wheel + on[1] * self.knob(EXTERNAL) / 127

    def added(self, name):
        """What a setting gets on top by hand, as a part of its range.

        Args:
            name: The name of the setting in the zone's modulation amounts.

        Returns:
            The modulation amount times where the wheel and the controller stand, or 0.
        """
        return self.zone["Modulation amount"][name] / 1000 * (self.by_hand(name) or 0)

    def held_back(self, name):
        """The same for a setting that a positive amount keeps down until the wheel is all up.

        Args:
            name: The name of the setting in the zone's modulation amounts.

        Returns:
            The part of its range, which is 0 or less for a positive amount.
        """
        amount, position = self.zone["Modulation amount"][name] / 1000, self.by_hand(name)
        if position is None:
            return 0
        return amount * min(position, 1) - max(amount, 0)

    def tracked(self, name):
        """How far the key moves the decay of an envelope, as a part of the whole range.

        Args:
            name: "Amp envelope" or "Mod envelope".

        Returns:
            The part, which is 0 at key 60 (C3).
        """
        return self.zone[name + " key to decay"] * (self.key - 60) / (TIME_HIGH - TIME_LOW)

    def time(self, name, *moves):
        """The seconds of a stage, after moves that are parts of the whole range of times.

        Args:
            name: The name of the zone's setting for the stage, such as "Amp envelope attack".
            *moves: The moves to add to it.

        Returns:
            The seconds.
        """
        moved = self.zone[name] + sum(moves) * (TIME_HIGH - TIME_LOW)
        return seconds(clamp(moved, TIME_LOW, TIME_HIGH))

    def turned(self, name):
        """How far a knob on the panel is from the middle, from -1 to 1.

        Args:
            name: The name of the knob, whose middle is 0.

        Returns:
            The share, where -64 gives -1 and 63 gives 1.
        """
        value = self.knob(name)
        return value / 63 if value > 0 else value / 64

    def delay(self, name):
        """The seconds of the delay of an envelope or an LFO.

        Args:
            name: The name of the part, such as "Amp envelope" or "LFO 1".

        Returns:
            The seconds, 0 if it has no delay.
        """
        value = self.zone[name + " delay"]
        return 0 if value <= NO_DELAY else seconds(value)


@functools.cache
def shuffled(count):
    """The order in which zones that alternate are played, for many rounds.

    Args:
        count: How many zones alternate.

    Returns:
        A tuple of the numbers of the zones, each round of them in another order.
    """
    if count == 2:
        return 0, 1
    seed, out = 0, []
    for _ in range(ORDER // count):
        left = list(range(count))
        while left:
            # A 16-bit random number picks one of the zones that are left in the round.
            seed = (seed * 0x358D + 0x3619) & 0xFFFF
            out.append(left.pop(seed * len(left) >> 16))
    return tuple(out)


def covers(zone, note):
    """Whether a note plays a zone.

    Args:
        zone: The zone.
        note: The Note.

    Returns:
        True if the note is in the zone's ranges of keys and velocities, and the zone has a
        sample. Otherwise a false value.
    """
    return (
        note_number(zone["Low key"]) <= note.key <= note_number(zone["High key"])
        and zone["Low velocity"] <= note.velocity <= zone["High velocity"]
        and zone["Sample"]
    )


def crossfade(zone, velocity):
    """How loud a zone is at a velocity, for its velocity fades.

    Below the fade in point, the zone gets louder with the velocity, and above the fade out
    point, softer. A point outside the zone's range of velocities does nothing.

    Args:
        zone: The zone.
        velocity: The velocity of the note.

    Returns:
        A factor from 0 to 1.
    """
    low, high = zone["Low velocity"], zone["High velocity"]
    fade_in, fade_out = zone["Fade in"], zone["Fade out"]
    amount = 1
    if fade_in and low <= fade_in <= high and velocity <= fade_in:
        amount = (velocity - low + 1) / (fade_in - low + 1)
    if fade_out < 128 and low <= fade_out <= high and velocity >= fade_out:
        amount *= (high - velocity) / (high - fade_out + 1)
    return amount


class Part(NamedTuple):
    """A phrase of a group.

    Attributes:
        phrase: The Phrase.
        slot: The Slot that plays it.
        glide: The Glide of the slot.
        group: The group of the patch.
        zones: The zones of the group.
    """

    phrase: object
    slot: object
    glide: object  # how the pitch of the slot moves, counted in keys
    group: dict
    zones: list


@instrument("NN-XT Sampler")
class NNXT(Instrument):
    """The NN-XT, which plays the zones of its patch for its notes.

    The arguments are those of Instrument.

    Attributes:
        knobs: The Knobs of the device.
        zones: The zones of the patch.
        groups: The groups of the patch.
    """

    def __init__(self, *arguments, **more):
        super().__init__(*arguments, **more)
        self.knobs = Knobs(self.device, self.song, self.frames, self.cv)
        self.zones = self.device.patch["zones"]
        self.groups = self.device.patch["groups"]
        self.turns = {}  # which of several alternating zones comes next, by group and key
        self.made = {}  # the curves that were worked out

    def play(self):
        """Return the sound of each pair of outputs, or None if a sample is missing.

        Returns:
            A dict of the Stereo of each pair, by the name of its first jack, for the pairs
            that the zones use.
        """
        outputs = {}
        for part in self.parts():
            for zone in self.zones_for(part.phrase, part.zones):
                sample = self.library.sample(zone["Sample"])
                if sample is None:
                    return None
                jack = f"Output {2 * zone['Output'] + 1}"
                if jack not in outputs:
                    outputs[jack] = audio_buffer(self.frames)
                self.play_zone(zone, part, sample, outputs[jack])
        return outputs

    def play_zone(self, zone, part, sample, out):
        """Add what a zone plays of a part to a sound.

        Args:
            zone: The zone.
            part: The Part.
            sample: The Sample of the zone.
            out: The Stereo to add to.
        """
        voices = self.voices(zone, part, sample)
        play(voices, sample, out, self.frames, self.curves(zone, part))

    def parts(self):
        """What the keys play in time order. All zones of a note are counted as one voice.

        Returns:
            The Parts of all groups. Phrases that start together keep the order of the notes,
            then of the groups.
        """
        found = []
        places = {(note.start, note.key): place for place, note in enumerate(self.device.notes)}
        for number, group in enumerate(self.groups):
            zones = [zone for zone in self.zones if zone["Group"] == number]
            keep = glide_keep(group["portamento"])
            for slot in self.keyboard(group, zones):
                glide = slot.pitch(keep, self.frames, self.frame, lambda key, _: float(key))
                for phrase in slot.phrases:
                    place = places.get((phrase.start, phrase.key), -1)
                    order = phrase.start, place, number, phrase.number
                    found.append((order, Part(phrase, slot, glide, group, zones)))
        return [part for _, part in sorted(found, key=lambda entry: entry[0])]

    def keyboard(self, group, zones):
        """The slots of a group after all notes.

        Args:
            group: The group.
            zones: The zones of the group.

        Returns:
            The Slots, with the phrases that they play.
        """

        def silent(phrase, end):
            covering = (zone for zone in zones if covers(zone, phrase))
            return max((self.silent(zone, phrase, end) for zone in covering), default=0)

        notes = [note for note in self.device.notes if any(covers(zone, note) for zone in zones)]
        legato, slow = group["key mode"] == "legato", group["portamento"] > 0
        keyboard = Keyboard(group["voices"], silent, legato, slow)
        return keyboard.play(notes, lambda note: self.song.released(self.device, note))

    def silent(self, zone, phrase, end):
        """About the time from which a zone of a phrase that ends at some time is silent.

        Args:
            zone: The zone.
            phrase: The Phrase.
            end: When the phrase is let go, in ticks.

        Returns:
            The time in ticks, when it has faded or its sample has run out.
        """
        return min(self.faded(zone, phrase, end), phrase.start + self.over(zone, phrase))

    def look(self, zone, phrase, time=None):
        """What a voice finds at the start of a phrase, or at another time, without a glide.

        Args:
            zone: The zone.
            phrase: The Phrase.
            time: The time in ticks, or None for the start of the phrase. Defaults to None.

        Returns:
            The Look.
        """
        time = phrase.start if time is None else time
        block = self.block(time)
        return Look(zone, block, phrase.key, phrase.velocity, self.knobs.reader(block, time))

    def faded(self, zone, phrase, end):
        """The time at which a zone of a phrase that is let go at some time has faded out.

        The release is the longest that the knob gives it from then on, as the knob can be
        turned while the voice fades.

        Args:
            zone: The zone.
            phrase: The Phrase.
            end: When the phrase is let go, in ticks, or math.inf.

        Returns:
            The time in ticks, or math.inf.
        """
        if end == math.inf:
            return end
        envelope = self.amp_envelope(self.look(zone, phrase))
        later = [time for time, _ in self.device.automated("Amp Env Release") if time > end]
        tails = (self.amp_envelope(self.look(zone, phrase, time)) for time in (end, *later))
        envelope.release = max(tail.release for tail in tails)
        length = self.song.seconds(end - phrase.start)
        return end + self.song.ticks(fade_time(envelope, length))

    def over(self, zone, phrase):
        """About how many ticks the sample of a zone lasts.

        Args:
            zone: The zone.
            phrase: The Phrase, whose moves change the speed of the sample.

        Returns:
            The ticks, or math.inf in a mode with a loop or if its sample is missing.
        """
        sample = self.library.sample(zone["Sample"])
        if not sample:
            return math.inf
        voice = Voice(cents=self.cents(zone, phrase.key), rate=sample.rate)
        self.set_sample(voice, self.look(zone, phrase), sample)
        moves = [
            (self.song.seconds(note.start - phrase.start), self.cents(zone, note.key))
            for note in phrase.moves
        ]
        seconds = run_out(voice, moves)
        return self.song.ticks(seconds) if seconds < math.inf else seconds

    def block(self, time):
        """The block of a moment in ticks."""
        return self.frame(time) // BLOCK

    def curves(self, zone, part):
        """What moves in every block: the inputs, and the pitch of a slot if it glides.

        Args:
            zone: The zone.
            part: The Part.

        Returns:
            The Curves, which are kept for zones and slots that share them.
        """
        tracking, bend = zone["Pitch keyboard tracking"], zone["Pitch bend range"]
        # Without a glide, the curves depend only on the bend range of the zone.
        key = (part.slot, tracking, bend) if part.glide.cents else bend
        if key not in self.made:
            level = None
            if signal := self.knobs.signal("Volume Modulation Input"):
                rest = 1 - self.device.trim("Volume Modulation Input")
                level = type(signal)(*(max(rest + value, 1e-6) for value in signal))
            self.made[key] = Curves(
                cutoff=self.knobs.scaled("Filter Cutoff Modulation Input", FILTER_TOP),
                cents=self.pitch_curve(part.glide, tracking, bend),
                level=level,
                amp_gate=self.knobs.untrimmed("Amp Env Gate Input"),
                mod_gate=self.knobs.untrimmed("Mod Env Gate Input"),
            )
        return self.made[key]

    def pitch_curve(self, glide, tracking, bend):
        """The cents that the pitch moves in every block, by wheel, input and glide.

        Args:
            glide: The Glide of the slot.
            tracking: How far the zone's pitch follows the keys, 100 for a semitone a key.
            bend: The pitch bend range of the zone, in semitones.

        Returns:
            A curve, or None if nothing moves the pitch.
        """
        signal = self.knobs.scaled("OSC Pitch Modulation Input", PITCH_CENTS)
        moves = add(self.wheel and scaled(self.wheel, 100 * bend), signal)
        return add(moves, scaled(glide.cents, tracking) if glide.cents else None)

    @functools.cached_property
    def wheel(self):
        """The place of the pitch wheel from -1 to 1 in every block, or None if it rests."""
        moves = dict(self.knobs.follow(lambda knob: knob("Pitch Wheel"), TURN, ["Pitch Wheel"]))
        if not any(moves.values()):
            return None
        out = curve([], self.frames)
        now = goal = clamp(moves[0] / WHEEL_TOP, -1, 1)
        for block in range(len(out)):
            if block in moves:
                goal = clamp(moves[block] / WHEEL_TOP, -1, 1)
            now = goal + (now - goal) * BEND_LEAK  # the wheel is smoothed toward its place
            out[block] = now
        return out

    def zones_for(self, note, zones):
        """The zones of a group that a note plays.

        Alternating zones take turns. Two of them do so strictly, and more play in rounds that
        each have another order.

        Args:
            note: The Note or Phrase.
            zones: The zones of the group.

        Returns:
            The zones that it plays.
        """
        hits = [zone for zone in zones if covers(zone, note)]
        others = [zone for zone in hits if zone["Alternate"]]
        if len(others) > 1:
            key = others[0]["Group"], note.key  # each key of each group takes its own turns
            turn = self.turns[key] = self.turns.get(key, -1) + 1
            order = shuffled(len(others))
            chosen = others[order[turn % len(order)]]
            hits = [zone for zone in hits if not zone["Alternate"] or zone is chosen]
        return hits

    def voices(self, zone, part, sample):
        """The settings for a zone of a phrase, at its start and whenever something moves them.

        Args:
            zone: The zone.
            part: The Part.
            sample: The Sample of the zone.

        Returns:
            The Voices, in the order of their starts.
        """
        looks = self.looks(zone, part)
        voices = [self.voice(look, part.phrase, sample) for look in looks]
        first = voices[0]
        first.stop = self.frame(part.phrase.stop)
        # Both LFOs move before the first block. A triangle with key sync goes up from zero.
        if not zone["LFO 1 key sync"]:
            first.lfo1.phase = first.start / RATE * first.lfo1.rate % 1
        elif zone["LFO 1 waveform"] == "triangle":
            first.lfo1.phase = 0.75
        first.lfo1.phase += BLOCK / RATE * first.lfo1.rate
        for voice in voices:
            voice.lfo2.phase = BLOCK / RATE * voice.lfo2.rate
        place = spread(zone["Spread mode"], looks[0].key, part.phrase.number)
        for voice in voices:
            voice.pan += zone["Spread"] / 1000 * place
        for before, after in pairwise(voices):  # the phase goes on when the speed changes
            gone = (after.start - first.start) / RATE
            after.lfo1.phase = before.lfo1.phase + gone * (before.lfo1.rate - after.lfo1.rate)
        return voices

    def looks(self, zone, part):
        """What the voice finds at its start, and later when something may have changed.

        Args:
            zone: The zone.
            part: The Part.

        Returns:
            The Looks in time order, the first one at the start of the phrase.
        """
        phrase, glide = part.phrase, part.glide
        found = [self.look(zone, phrase)._replace(pitch=glide.at(self.block(phrase.start)))]
        start = found[0].block + 1
        last = min(phrase.stop, self.faded(zone, phrase, phrase.start + phrase.length))
        last = min(self.frame(last), self.frames) // BLOCK
        # A new look where a legato note moves the phrase, where a knob moves, and at every turn
        # while the pitch glides or an input that counts with the knobs has a cable.
        blocks = {self.block(note.start) for note in phrase.moves}
        blocks.update(self.knobs.between(self.changes, start - 1, last))
        if glide.cents or any(self.knobs.signal(name) for name in INPUTS):
            blocks.update(range(start, last, TURNS))
        for block in sorted(block for block in blocks if start <= block < last):
            note = next(n for n in reversed(phrase.notes) if self.block(n.start) <= block)
            knob = self.knobs.after(block)
            found.append(Look(zone, block, glide.at(block), note.velocity, knob))
        return found

    @functools.cached_property
    def changes(self):
        """The blocks in which the device finds that a knob has moved."""
        return self.knobs.changes(TURN, (*self.device.settings, EXTERNAL))

    def voice(self, look, phrase, sample):
        """The settings of a voice, for what it finds at a moment.

        Args:
            look: The Look.
            phrase: The Phrase.
            sample: The Sample of the zone.

        Returns:
            The Voice.
        """
        zone = look.zone
        voice = Voice(
            start=look.block * BLOCK,
            end=self.frame(phrase.start + phrase.length),
            stop=math.inf,
            cut=CUT_TIME,
            runs=True,
            cents=self.cents(zone, phrase.key),
            rate=sample.rate,
            smooth=look.knob("High Quality Interpolation"),
            pan=zone["Pan"] / 1000 + look.knob("Pan Modulation Input"),
            gain=self.loudness(look),
            amp=self.amp_envelope(look),
            mod=self.mod_envelope(look),
            mod_to_pitch=zone["Mod envelope to pitch"],
            mod_to_filter=zone["Mod envelope to filter"] * 1.024,
        )
        voice.sudden = not voice.amp.attack
        self.set_sample(voice, look, sample)
        self.set_filter(voice, look)
        self.set_lfos(voice, look)
        return voice

    @staticmethod
    def set_sample(voice, look, sample):
        """Say which part of the sample to play.

        Args:
            voice: The Voice to set.
            look: The Look, for the zone and the velocity.
            sample: The Sample.
        """
        zone, by_velocity = look.zone, look.by_velocity("sample start")
        first = zone["Sample start"]
        # Velocity moves the start on the square-root scale of the first 65,536 frames. Frames
        # beyond those stay as they are.
        if by_velocity:
            root = math.sqrt(min(first, 65536) / 65536) + by_velocity
            first = max(first - 65536, 0) + clamp(root, 0, 1) ** 2 * 65536
        voice.channels = sample.channels
        voice.mode = PLAY_MODES.index(zone["Play mode"])
        # The zone's frames are kept inside the sample, which a damaged song may not do.
        voice.last = min(zone["Sample end"], sample.frames)
        voice.first = clamp(round(first), 0, voice.last - 1)
        voice.loop_end = min(zone["Loop end"], sample.frames)
        voice.loop_start = clamp(zone["Loop start"], 0, voice.loop_end)

    @staticmethod
    def cents(zone, key):
        """The pitch of a zone for a key, in cents above that at which its sample plays as is.

        Args:
            zone: The zone.
            key: The key.

        Returns:
            The cents, from the tuning of the zone, its root key and its keyboard tracking.
        """
        return (
            zone["Octave"] * 1200
            + zone["Semitone"] * 100
            + zone["Fine tune"]
            + zone["Sample tune"]
            + (60 - note_number(zone["Root key"])) * 100
            + zone["Pitch keyboard tracking"] * (key - 60)
        )

    @staticmethod
    def loudness(look):
        """The gain of a note.

        A positive velocity amount lowers soft notes, so full velocity gives the level of the zone,
        and the same goes for the mod wheel.

        Args:
            look: The Look.

        Returns:
            The gain.
        """
        zone = look.zone
        change = look.by_velocity("volume") - max(zone["Velocity amount"]["volume"], 0) / 1000
        change += look.held_back("volume")
        level = zone["Amp envelope gain"]
        value = gain(level + (level - GAIN_LOW) * change) * crossfade(zone, look.velocity)
        return value * FULL_SCALE * look.knob("Master Volume") / 127

    @staticmethod
    def amp_envelope(look):
        """The amplitude envelope of a zone, after the velocity and the knobs of the panel.

        Args:
            look: The Look.

        Returns:
            The Envelope.
        """
        moves = look.by_velocity("volume attack"), look.turned("Amp Env Attack")
        decay = look.tracked("Amp envelope"), look.knob("Amp Env Decay") / 63.5
        return Envelope(
            look.delay("Amp envelope"),
            look.time("Amp envelope attack", *moves),
            look.time("Amp envelope hold"),
            look.time("Amp envelope decay", *decay),
            gain(look.zone["Amp envelope sustain"]),
            look.time("Amp envelope release", look.knob("Amp Env Release") / 63.5),
        )

    @staticmethod
    def mod_envelope(look):
        """The modulation envelope of a zone, after the key, velocity, wheel and knobs.

        Args:
            look: The Look.

        Returns:
            The Envelope.
        """
        decay = (
            look.tracked("Mod envelope"),
            look.by_velocity("mod envelope decay"),
            look.added("mod envelope decay"),
            look.knob("Mod Env Decay") / 63.5,
        )
        return Envelope(
            look.delay("Mod envelope"),
            look.time("Mod envelope attack"),
            look.time("Mod envelope hold"),
            look.time("Mod envelope decay", *decay),
            look.zone["Mod envelope sustain"] / 1000,
            look.time("Mod envelope release"),
        )

    @staticmethod
    def set_filter(voice, look):
        """Set the filter of a voice, which is off with the number -1.

        Args:
            voice: The Voice to set.
            look: The Look.
        """
        zone, mode = look.zone, look.zone["Filter mode"]
        voice.filter = FILTERS.index(mode) if zone["Filter on"] else -1
        moves = (
            look.turned("Filter Freq")
            + look.added("filter frequency")
            + look.by_velocity("filter frequency")
        )
        cents = zone["Filter frequency"] + zone["Filter keyboard tracking"] * (look.pitch - 60)
        # On the scale of the filters, where 512 stands for 6900 cents (440 Hz), 8 to a semitone.
        voice.cutoff = (cents + moves * CUTOFF_HIGH - 6900) * 0.08 + 512
        amount = (
            zone["Filter resonance"] / 1000
            + look.turned("Filter Res")
            + look.added("filter resonance")
            + look.knob("Filter Resonance Mod Input")
        )
        share = RESONANCE_SHARE.get(mode, 1)
        voice.resonance = min(amount, 1) * RESONANCE_TOP * share

    def set_lfos(self, voice, look):
        """Set both LFOs of a voice, and how much they move.

        Args:
            voice: The Voice to set.
            look: The Look.
        """
        zone, depth = look.zone, 1 + look.held_back("LFO 1")
        shape = WAVEFORMS.index(zone["LFO 1 waveform"])
        voice.lfo1 = Lfo(shape=shape, rate=self.lfo_rate(look), delay=look.delay("LFO 1"))
        voice.lfo2 = Lfo(rate=hertz(zone["LFO 2 rate"]), delay=look.delay("LFO 2"))
        voice.lfo1_to_pitch = zone["LFO 1 to pitch"] * depth
        voice.lfo1_to_filter = zone["LFO 1 to filter"] * 1.024 * depth
        voice.lfo1_to_volume = zone["LFO 1 to volume"] / 1000 * depth
        voice.lfo2_to_pitch = zone["LFO 2 to pitch"]
        voice.lfo2_to_pan = zone["LFO 2 to pan"] / 1000

    def lfo_rate(self, look):
        """The speed of LFO 1 in Hz. The wheel and the input move it in all three modes.

        Args:
            look: The Look.

        Returns:
            The frequency in Hz.
        """
        zone, more = look.zone, look.added("LFO 1 rate") + look.knob("LFO 1 Group Rate Input")
        if zone["LFO 1 mode"] == "tempo sync":
            # In tempo sync, the wheel and input move it along the list of note values.
            top = len(LFO_STEPS) - 1
            step = int(LFO_STEPS.index(zone["LFO 1 synced rate"]) + more * top)
            return self.song.tempo / 60 / note_value(LFO_STEPS[clamp(step, 0, top)])
        grouped = zone["LFO 1 mode"] == "group rate"
        rate = self.groups[zone["Group"]]["LFO 1 rate"] if grouped else zone["LFO 1 rate"]
        return hertz(clamp(rate + more * (RATE_HIGH - RATE_LOW), RATE_LOW, RATE_HIGH))
