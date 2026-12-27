"""The Redrum drum machine.

The Redrum has ten drums, each of which plays one sample of its patch. It plays them from notes,
from gates that come through CV cables, and from its own patterns of steps, where a step can be
struck at one of three velocities and can have a flam, a second hit just after the first. Besides
the main outputs and one pair for each drum, it has two mono sends, for effects.
"""

import functools
import math
from typing import NamedTuple

from ..buffers import add, audio_buffer, curve
from ..formulas import BLOCK, RATE, clamp, first_frame, level, quarter_time
from ..knobs import Knobs
from ..parts import Envelope
from ..steps import steps
from .base import Instrument, instrument
from .voice import PLAY_MODES, Curves, Voice, play, run_out

DRUMS = range(1, 11)
SENDS = (1, 2)
FIRST_KEY = 36  # the key that plays drum 1
MAIN = "Left"
FULL_SCALE = 4  # output of a full-scale sample with both levels at the top
VOICES, VOICES_PER_DRUM = 20, 5
CUT_TIME = quarter_time(0)
BEND = 2400  # cents
TURN = 7  # the block among each eight in which the knobs count for drums that sound
TONE_CORNER = math.exp(-2 * math.pi * 4000 / RATE)  # a one-pole filter at 4 kHz

STEP_VELOCITY = {"1": 30, "2": 80, "3": 127}
FLAM = 80  # milliseconds between the two hits at the highest setting


class Hit(NamedTuple):
    """A drum that is struck.

    Attributes:
        start: The frame where it starts.
        drum: The number of the drum, from 1 to 10.
        velocity: How hard it is struck, from 0 to 127.
        end: The frame where its note or gate ends, or infinity for the step of a pattern.
        time: The start in ticks, to look up automation.
    """

    start: int  # frames
    drum: int
    velocity: int
    end: float  # frames, or infinite for the step of a pattern
    time: int  # ticks, to look up automation


class Playing:
    """A hit that got a voice, with its settings: those at the start and after each change.

    The knobs are functions to read them at the same moments.

    Args:
        hit: The Hit.
        sample: The Sample that it plays.

    Attributes:
        hit: The Hit.
        sample: The Sample.
        knobs: The functions that read the knobs, one for every Voice.
        voices: The Voices, in the order of their starts.
        silent: The frame from which it cannot be heard, or infinity.
    """

    def __init__(self, hit, sample):
        self.hit = hit
        self.sample = sample
        self.knobs = []
        self.voices = []
        self.silent = math.inf  # the frame from which it cannot be heard

    def add(self, knob, voice):
        """Add the settings from a moment on, which go on with the same sample.

        The first Voice also decides when the hit falls silent.

        Args:
            knob: The function that reads the knobs at that moment.
            voice: The Voice with the settings.
        """
        self.knobs.append(knob)
        self.voices.append(voice)
        voice.first = self.voices[0].first  # as the sample goes on
        if len(self.voices) == 1:
            # A sample can be over before it has faded to a thousandth.
            fading = 5 * voice.amp.decay if voice.amp.sustain == 0 else math.inf
            self.silent = voice.start + min(run_out(voice), fading) * RATE

    def cut(self, frame):
        """Stop at a frame, if it still sounds then.

        Args:
            frame: The frame where it stops.
        """
        if frame < self.silent:
            self.voices[0].stop = self.silent = frame


def limit(playing, most):
    """Cut the oldest hit whenever there are more than so many. They are in order of time.

    Args:
        playing: The Playing hits, in order of time.
        most: How many may sound at once.
    """
    sounding = []
    for new in playing:
        sounding = [old for old in sounding if old.silent > new.hit.start]
        if len(sounding) == most:
            sounding.pop(0).cut(new.hit.start)
        sounding.append(new)


@instrument("Redrum")
class Redrum(Instrument):
    """The Redrum, which plays its drums to the outputs that have cables.

    The arguments are those of Instrument.

    Attributes:
        knobs: The Knobs of the device.
        connected: The names of the audio outputs that have a cable.
        outputs: The sounds made so far, by the name of the left jack of their output.
    """

    def __init__(self, *arguments, **more):
        super().__init__(*arguments, **more)
        self.knobs = Knobs(self.device, self.song, self.frames, self.cv)
        self.connected = {cable.output for cable in self.song.audio_from(self.device)}
        self.outputs = {}

    @staticmethod
    def is_played(device):
        """A Redrum may have patterns or gates instead of notes.

        Args:
            device: The device in the song.

        Returns:
            True, always.
        """
        return True

    def play(self):
        """Return the sound of each output by the name of its left jack.

        The result is None if a sample is missing.

        Returns:
            A dict of Stereo sounds by the name of the left jack, such as "Left" or "Send 1", or
            None.
        """
        playing, last = [], {}
        for hit in sorted(self.hits()):
            place = self.device.patch["samples"][hit.drum - 1]
            if not place:
                continue
            sample = self.library.sample(place)
            if sample is None:
                return None
            # With the switch on, drums 8 and 9 cut each other off, as for an open and a closed
            # hi-hat.
            other = last.get(17 - hit.drum)
            if other and hit.drum in (8, 9) and self.device["Channel 8 and 9 Exclusive"]:
                other.cut(hit.start)
            last[hit.drum] = self.playing(hit, sample)
            playing.append(last[hit.drum])
        for drum in DRUMS:
            limit([one for one in playing if one.hit.drum == drum], VOICES_PER_DRUM)
        limit(playing, VOICES)
        moves = {drum: self.moves(drum) for drum in {one.hit.drum for one in playing}}
        for one in playing:
            self.mix(one, moves[one.hit.drum])
        # The sends are mono: both sides get the sum of the two.
        for send in SENDS:
            sound = self.outputs.get(f"Send {send}")
            if sound is not None:
                self.outputs[f"Send {send}"] = both = audio_buffer(self.frames)
                both.add_sum(sound)
        return self.outputs

    def moves(self, drum):
        """What moves the pitch of a drum: its knob and its input.

        The knob is a curve only when it is automated; otherwise each Voice has it.

        Args:
            drum: The number of the drum.

        Returns:
            Curves whose cents add the knob and the signal at its pitch input.
        """
        name = f"Drum {drum} Pitch"
        knob = None
        if self.device.automated(name):
            turns = self.knobs.follow(lambda now: now(name) / 63.5 * 1200, TURN, [name])
            knob = curve([(block * BLOCK, cents) for block, cents in turns], self.frames)
        return Curves(cents=add(knob, self.knobs.scaled(f"Pitch {drum} CV", BEND)))

    def mix(self, one, moves):
        """Add one hit to its output and to the sends.

        A drum whose own output has no cable plays to the main outputs.

        Args:
            one: The Playing hit.
            moves: The Curves of its drum.
        """
        jack = f"Ch {one.hit.drum} Left"
        self.play_to(jack if jack in self.connected else MAIN, one, moves)
        # The sends are mono, and get the sum of both sides of a stereo sample.
        half = 0.5 if one.sample.channels == 1 else 1
        gains = [voice.gain * half for voice in one.voices]
        for voice in one.voices:
            voice.pan = 0
        for send in SENDS:
            amounts = [level(knob(f"Drum {one.hit.drum} Send {send} Amount")) for knob in one.knobs]
            if any(amounts) and f"Send {send}" in self.connected:
                for voice, gain, amount in zip(one.voices, gains, amounts):
                    voice.gain = gain * amount
                self.play_to(f"Send {send}", one, moves)

    def play_to(self, jack, one, moves):
        """Add a hit to the sound of an output.

        Args:
            jack: The name of the left jack of the output.
            one: The Playing hit.
            moves: The Curves of its drum.
        """
        if jack not in self.outputs:
            self.outputs[jack] = audio_buffer(self.frames)
        play(one.voices, one.sample, self.outputs[jack], self.frames, moves)

    def playing(self, hit, sample):
        """Work out the settings of a hit, at its start and when a knob moves while it sounds.

        Args:
            hit: The Hit.
            sample: The Sample of its drum.

        Returns:
            The Playing hit, with a Voice for every change.
        """
        one, first = Playing(hit, sample), hit.start // BLOCK
        knob = self.knobs.reader(first, hit.time)
        one.add(knob, self.voice(hit, first, knob, sample))
        for block in self.knobs.between(self.changes[hit.drum], first, one.silent // BLOCK):
            knob = self.knobs.after(block)
            one.add(knob, self.voice(hit, block, knob, sample))
        return one

    @functools.cached_property
    def changes(self):
        """The blocks in which a knob has moved, for each drum, by its number."""
        found = {}
        for drum in DRUMS:
            names = [n for n in self.device.settings if n.startswith(f"Drum {drum} ")]
            found[drum] = self.knobs.changes(TURN, [*names, "Master Level"])
        return found

    def voice(self, hit, block, now, sample):
        """The Voice of a hit, from the knobs of its drum as they stand at a block.

        Args:
            hit: The Hit.
            block: The block from which the settings count.
            now: The function that reads the knobs then.
            sample: The Sample of the drum.

        Returns:
            The Voice, with its envelopes and tone.
        """

        def knob(name):
            return now(f"Drum {hit.drum} {name}")

        def amount(name):
            return knob(name) / 63.5

        velocity = hit.velocity / 127
        share = amount("Vel to Level")
        loudness = 128 * knob("Level") / 127 * (1 - share + share * velocity)
        loop = sample.loop or (0, sample.frames)
        first = first_frame(
            knob("Sample Start") / 127 + amount("Vel to Sample Start") * velocity, loop[1] - 1
        )
        moving = self.device.automated(f"Drum {hit.drum} Pitch")
        voice = Voice(
            start=block * BLOCK,
            stop=math.inf,
            cut=CUT_TIME / 4,
            channels=sample.channels,
            mode=PLAY_MODES.index("FW-LOOP" if sample.loop else "FW"),
            first=first,
            last=sample.frames,
            loop_start=loop[0],
            loop_end=loop[1],
            cents=0 if moving else 1200 * amount("Pitch"),
            rate=sample.rate,
            smooth=self.device["High Quality Interpolation"],
            sudden=first == 0,
            gain=FULL_SCALE * level(clamp(round(loudness), 0, 255)) * level(now("Master Level")),
            pan=amount("Pan"),
            filter=-1,
        )
        decay = quarter_time(knob("Decay"))
        # In gate mode a drum sounds until its note ends, for no longer than the decay; otherwise
        # it fades with the decay.
        if knob("Decay/Gate Mode"):
            voice.amp = Envelope(0, 0, 0, math.inf, 1, CUT_TIME)
            voice.end = min(hit.end, hit.start + decay * RATE)
        else:
            voice.amp = Envelope(0, 0, 0, decay, 0, decay)
            voice.end = hit.end
        bend_time = quarter_time(knob("Pitch Bend Rate"))
        voice.mod = Envelope(0, 0, 0, bend_time, 0, bend_time)
        voice.mod_to_pitch = BEND * (
            amount("Pitch Bend Amount") + amount("Vel to Pitch Bend") * velocity
        )
        self.set_tone(voice, clamp(amount("Tone") + 2 * amount("Vel to Tone") * velocity, -1, 1))
        return voice

    @staticmethod
    def set_tone(voice, tone):
        """Raise or lower the treble, for a tone between -1 and 1.

        Args:
            voice: The Voice, whose tone filter is set.
            tone: Below 0 for less treble, above 0 for more; 0 leaves the voice as it is.
        """
        if tone:
            shift = 0.9 * abs(tone) * (1 - TONE_CORNER)
            voice.tone_zero = TONE_CORNER + (shift if tone > 0 else 0)
            voice.tone_pole = TONE_CORNER + (shift if tone < 0 else 0)
            voice.tone_gain = (1 - voice.tone_pole) / (1 - voice.tone_zero)

    def audible(self, hit):
        """Whether a hit counts, as a drum that is switched off does not open its gate either.

        When any drum is solo, only the solo drums count; otherwise those that are not muted.

        Args:
            hit: The Hit.

        Returns:
            True if it is heard.
        """
        if any(self.device.at(f"Drum {drum} Solo", hit.time) for drum in DRUMS):
            return self.device.at(f"Drum {hit.drum} Solo", hit.time)
        return not self.device.at(f"Drum {hit.drum} Mute", hit.time)

    def hits(self):
        """The hits of the notes, the gates and the pattern that can be heard.

        Returns:
            A list of Hits.
        """
        return [hit for hit in (*self.note_hits(), *self.pattern_hits()) if self.audible(hit)]

    def note_hits(self):
        """The hits of the notes in the sequencer and of the gates that come through CV.

        Yields:
            A Hit for every note that plays one of the drums.
        """
        notes = [(note.key - FIRST_KEY + 1, note) for note in self.device.notes]
        for drum in DRUMS if self.cv else ():
            notes += [(drum, note) for note in self.cv.hits(self.device, drum)]
        for drum, note in notes:
            if drum in DRUMS:
                end = self.frame(note.start + note.length)
                yield Hit(self.frame(note.start), drum, note.velocity, end, note.start)

    def pattern_hits(self):
        """The hits of the patterns, if the pattern section is switched on.

        Yields:
            The Hits of every step that is played.
        """
        if not self.device["Enable Pattern Section Playback"]:
            return
        for step in steps(self.device, self.song, "Selected Pattern", "Pattern Enable"):
            yield from self.step_hits(step.pattern.get("drums", {}), step.number, step.start)

    def step_hits(self, drums, step, time):
        """The hits of one step of a pattern.

        Args:
            drums: The lanes of the pattern, by drum, with the marks of its hits and flams.
            step: The number of the step in the pattern.
            time: When the step starts, in ticks.

        Yields:
            A Hit for every drum that is struck, and another one for a flam.
        """

        def marks(row):
            return {drum: lane.get(row, "")[step : step + 1] for drum, lane in drums.items()}

        hits, flams = marks("hits"), marks("flam")
        struck = {drum: STEP_VELOCITY[mark] for drum, mark in hits.items() if mark in STEP_VELOCITY}
        if 9 in struck and self.device["Channel 8 and 9 Exclusive"]:
            struck.pop(8, None)
        # The flam in frames, rounded down to whole blocks.
        gap = int(FLAM * self.device.at("Flam Amount", time) / 127) * RATE // (1000 * BLOCK) * BLOCK
        for drum, velocity in struck.items():
            start = self.frame(time)
            yield Hit(start, drum, velocity, math.inf, time)
            if gap and flams[drum] == "1":
                yield Hit(start + gap, drum, velocity, math.inf, time)

    def control(self, jack):
        """The velocity of each hit, for a time that is short unless the drum is in gate mode.

        Args:
            jack: The name of a gate output, which ends with the number of the drum.

        Returns:
            A curve with the velocity from 0 to 1 for every block.
        """
        drum, blocks = int(jack.split()[-1]), self.frames // BLOCK + 1
        out = curve([], self.frames)
        for hit in sorted(hit for hit in self.hits() if hit.drum == drum):
            gated = self.device.at(f"Drum {drum} Decay/Gate Mode", hit.time)
            length = quarter_time(self.device.at(f"Drum {drum} Decay", hit.time) if gated else 0)
            start = hit.start // BLOCK
            if start >= blocks:
                break
            end = start + math.ceil(min(length * RATE / BLOCK, blocks)) + 1
            end = min(end, math.ceil(min(hit.end / BLOCK, blocks)), blocks)
            if out[start]:
                # A drum that is hit again shuts the gate for a block, so that it opens anew.
                out[start:blocks] = [0.0] * (blocks - start)
                start += 1
            out[start:end] = [hit.velocity / 127] * max(end - start, 0)
        return out
