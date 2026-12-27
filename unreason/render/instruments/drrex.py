"""The Dr. REX loop player. Notes from C1 upward each play one slice.

A REX2 loop, made with Propellerhead's ReCycle, is a recording cut into slices, so that it can be
played at any tempo (see rex.py). The patch of a Dr. REX gives each slice a pitch, level, pan and
decay of its own.
"""

import functools

from ..buffers import curve
from ..formulas import BLOCK, clamp
from .base import instrument
from .panel import PanelSampler

FIRST_KEY = 36  # C1, which plays the first slice


@instrument("Dr.REX")
class DrRex(PanelSampler):
    """A Dr. REX, which plays the slices of its loop with the knobs on its front.

    Attributes:
        lfo: How the names of the knobs of its LFO start.
    """

    lfo = "LFO1"

    @functools.cached_property
    def loop(self):
        """The Loop of the patch, or None if the patch has none or it is missing."""
        place = self.device.patch["loop"]
        return self.library.loop(place) if place else None

    def play(self):
        """Return the sound of all notes, or None if the loop is missing."""
        return super().play() if self.loop else None

    def make(self, phrase):
        """The function that makes the voice of the slice of a phrase, and that slice.

        Args:
            phrase: The Phrase, whose key picks the slice.

        Returns:
            (function, sample), where the function takes the phrase and a Reading, or None if
            the loop has no slice for the key.
        """
        number = phrase.key - FIRST_KEY
        if not 0 <= number < len(self.loop.slices):
            return None
        sample = self.loop.slices[number]
        return functools.partial(self.slice_voice, sample=sample), sample

    def slice_voice(self, phrase, reading, sample):
        """The settings of the voice of a slice, with the pitch, level and pan of the slice.

        Args:
            phrase: The Phrase that plays the slice.
            reading: The Reading that the settings are worked out from.
            sample: The slice, as a Sample.

        Returns:
            The settings of the voice, as voice() gives them.
        """
        piece = self.device.patch["slices"][phrase.key - FIRST_KEY]
        cents = self.cents(reading.knob, phrase.key)
        pan = clamp(piece["pan"] / 63.5, -1, 1)
        return self.voice(phrase, reading, sample, cents, piece["level"] / 127, pan=pan)

    def cents(self, knob, key):
        """The part of the pitch that depends on the knobs, and on the pitch of the slice of a key.

        Args:
            knob: The function that reads the knobs.
            key: The key that is played.

        Returns:
            The change of pitch in cents.
        """
        slices, number = self.device.patch["slices"], key - FIRST_KEY
        pitch = slices[number]["pitch"] if 0 <= number < len(slices) else 0
        turned = 100 * (knob("Transpose") + pitch) + knob("Osc Fine Tune")
        return 1200 * (knob("Osc Octave") - 4) + turned

    def amp_envelope(self, note, knob):
        """The envelope for the level of a note, whose decay is shortened by that of its slice.

        Args:
            note: The note, whose key picks the slice.
            knob: The function that reads the knobs.

        Returns:
            The Envelope.
        """
        slices = self.device.patch["slices"]
        number, decay = note.key - FIRST_KEY, knob("Amp Env Decay")
        share = slices[number]["decay"] if 0 <= number < len(slices) else 127
        # The original rounds down, and even a whole share loses a step.
        return self.envelope(knob, "Amp Env", decay=(share * decay - 1) // 127 - decay)

    def control(self, jack):
        """The signal at a CV output, where the slice gate opens for a block at every note.

        Args:
            jack: The name of the output.

        Returns:
            A signal with a number for every block, or None if the output is not done.
        """
        if jack != "Slice Gate Output":
            return super().control(jack)
        out = curve([], self.frames)
        for note in self.device.notes:  # one block for every slice
            out[self.frame(note.start) // BLOCK] = note.velocity / 127
        return out
