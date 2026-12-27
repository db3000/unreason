"""The NN-19 sampler.

A sampler plays recorded sounds, its samples, at the pitch of each key. The patch of an NN-19 has a
list of samples and key zones, ranges of keys that each play one sample, which it transposes from
its root key. One filter, two envelopes and an LFO act on all of them, as in panel.py.
"""

from functools import partial

from ...music import note_number
from ..formulas import clamp, first_frame, spread
from .base import instrument
from .panel import MIDDLE_KEY, STEPS, PanelSampler
from .voice import PLAY_MODES

LOOPS = ("FW", "FW-LOOP", "FW-BW")
SPREAD_MODES = ("key", "key 2", "jump")


@instrument("NN19 Sampler")
class NN19(PanelSampler):
    """The NN-19, which plays the sample of the key zone that a key is in."""

    def make(self, phrase):
        """The function that makes the voice of a phrase for a Reading, and the sample.

        Args:
            phrase: The phrase to play.

        Returns:
            A pair of that function and the Sample, which is None if it is missing, or None if
            no zone with a sample has the key of the phrase.
        """
        entry = self.entry(phrase.key)
        if entry is None:
            return None
        sample = self.library.sample(entry["sample"])

        return partial(self.sample_voice, entry=entry, sample=sample), sample

    def entry(self, key):
        """The row in the list of samples that a key plays, or None.

        Args:
            key: A key from 0 to 127.

        Returns:
            The row of the patch, or None if no zone has the key or its sample is empty.
        """
        patch = self.device.patch
        for zone in patch["key_zones"]:
            if note_number(zone["low_key"]) <= key <= note_number(zone["high_key"]):
                entry = patch["samples"][zone["sample"]] if zone["sample"] >= 0 else None
                return entry if entry and entry["sample"] else None
        return None

    def sample_voice(self, phrase, reading, entry, sample):
        """The settings of the voice of a phrase, for one Reading.

        Args:
            phrase: The phrase that plays.
            reading: The Reading that the settings are worked out from.
            entry: The row of the list of samples that the key plays.
            sample: The Sample of that row.

        Returns:
            A Voice, as voice() in panel.py makes it, with the filter's tracking of the key.
        """
        note, knob = reading.note, reading.knob
        # The tune of the sample counts from its root key, at which it plays as it was recorded.
        cents = self.cents(knob, phrase.key) + entry["tune"] - 100 * note_number(entry["root_key"])
        mode = LOOPS[entry["loop"]] if sample.loop else "FW"
        start, end = sample.loop if mode != "FW" else (0, sample.frames)
        by_velocity = knob("Sample Start Vel Amount") / 63.5 * phrase.velocity / 127
        first = first_frame(knob("Sample Start") / 127 + by_velocity, end - 1)
        place = spread(SPREAD_MODES[knob("Spread Mode")], phrase.key, phrase.number)
        voice = self.voice(
            phrase,
            reading,
            sample,
            cents,
            entry["level"] / 127,
            mode=PLAY_MODES.index(mode),
            first=first,
            loop_start=start,
            loop_end=end,
            sudden=first == 0,
            pan=place * knob("Stereo Spread") / 127,
        )
        voice.cutoff += STEPS * (note.key / 127 - 0.5) * knob("Filter Kbd Track")
        if knob("Filter Env Invert"):
            voice.mod_to_filter *= -1
        return voice

    def cents(self, knob, key):
        """The part of the pitch that depends on the knobs, and on the key if it does.

        Args:
            knob: Reads the knobs.
            key: The key that plays. Without keyboard tracking every key plays as the middle one.

        Returns:
            The pitch in cents above key 0.
        """
        return (
            (knob("Osc Octave") - 4) * 1200
            + knob("Osc Semitone") * 100
            + knob("Osc Fine Tune")
            + 100 * (key if knob("Osc Kbd Track") else MIDDLE_KEY)
        )

    def loudness(self, knob, velocity):
        """The level knob from 0 to 1, after the velocity and the mod wheel have moved it.

        Args:
            knob: Reads the knobs.
            velocity: The velocity of the note, from 0 to 1.

        Returns:
            The level, where 1 is the knob at the top.
        """
        share = knob("Amp Mod Wheel Amount") / 63.5
        return super().loudness(knob, velocity) * (1 - share + share * self.wheel(knob))

    def lfo_depth(self, knob):
        """How far the LFO moves what it is set to, after the mod wheel and the outside source.

        Args:
            knob: Reads the knobs.

        Returns:
            The depth from 0 to 1.
        """
        return clamp(super().lfo_depth(knob) + self.moved(knob, "LFO"), 0, 1)
