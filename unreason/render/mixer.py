"""The Mixer 14:2, and the Line Mixer 6:2 of Reason 3.

Each channel has a level fader, a pan knob, mute and solo switches, and on the Mixer 14:2 a bass
and treble equalizer. Its aux sends take a part of its sound to a bus, whose Send jack usually
goes to an effect. What the effect makes comes back through the Return jacks of the bus and is
added to the main output. The Chain inputs take the sound of another mixer.
"""

import math
from collections.abc import Sequence
from functools import partial

from .. import native
from ..native import settings
from .buffers import audio_buffer, curve
from .formulas import BLOCK, RATE, clamp, fader

CHANNELS = range(1, 15)
SILENCE = 1e-6  # the gain of a channel that is not heard, the lowest that a fader gives
TURN = 5  # the block among each eight in which the knobs are read

MixerEq = settings("mixing", "MixerEq")
CORNERS = 150, 12000  # Hz, of the bass and the treble


class Mixer:
    """The sound of a mixer. The sends in mono_sends have a cable on the left only.

    The names of the jacks and knobs of the buses are static methods, which LineMixer changes.

    Args:
        knobs: The Knobs of the device.
        channels: The numbers of the channels that have a cable.
        mono_sends: The buses whose Send has a cable on the left only.

    Attributes:
        out: The main output, a Stereo, to which the channels are added.
        sends: The sound of each bus that is not finished yet, by its number.
        finished: The buses whose sound has been taken.
    """

    buses: Sequence[int] = range(1, 5)

    @staticmethod
    def send_jack(bus):
        """The name of the output of a bus."""
        return f"Send {bus}"

    @staticmethod
    def return_jack(bus):
        """The name of the input where the sound of a bus comes back."""
        return f"Return {bus}"

    @staticmethod
    def send_knob(channel, bus):
        """The name of the knob for how much of a channel goes to a bus."""
        return f"Channel {channel} Aux {bus} Send"

    @staticmethod
    def return_knob(bus):
        """The name of the knob for the level of a return."""
        return f"Aux {bus} Return Level"

    @staticmethod
    def pre_fader(channel, bus):
        """The switch that takes a send from before the fader, or None if there is none."""
        return f"Channel {channel} Aux 4 Pre Fader On/Off" if bus == 4 else None

    def __init__(self, knobs, channels, mono_sends=()):
        self.knobs = knobs
        self.device = knobs.device
        self.frames = knobs.frames
        self.channels = channels
        self.mono_sends = mono_sends
        self.out = audio_buffer(self.frames)
        self.sends = {}
        self.finished = set()  # the sends that are on their way

    def gain(self, work_out, *names):
        """A gain that depends on some knobs and inputs, or a goal for each block if one moves.

        Args:
            work_out: A function that takes the reader of the knobs and gives the gain.
            *names: The knobs and inputs that it depends on.

        Returns:
            A float if nothing moves, or else a curve with a number for every block.
        """
        goals = self.knobs.follow(work_out, TURN, names)
        if len(goals) == 1:
            return goals[0][1]
        return curve([(block * BLOCK, goal) for block, goal in goals], self.frames)

    def mix(self, to, sound, left, right):
        """Add a sound to another one, with a gain for each side.

        Args:
            to: The Stereo to add to.
            sound: The Stereo to add.
            left: The gain of the left side, a float or a curve.
            right: The gain of the right side, a float or a curve.
        """
        if isinstance(left, float) and isinstance(right, float):
            to.mix(sound, left, right)
            return
        curves = [
            curve([(0, side)], self.frames) if isinstance(side, float) else side
            for side in (left, right)
        ]
        to.mix_moving(sound, *curves)

    def switches(self, channel):
        """The names of the switches that say whether a channel is heard: its mute and all solos."""
        return [f"Channel {channel} Mute", *(f"Channel {c} Solo" for c in self.channels)]

    def is_on(self, knob, channel):
        """Whether a channel is heard, for the switches as they stand.

        When any channel is soloed, only the soloed ones are heard, whether muted or not.

        Args:
            knob: Reads the knobs.
            channel: The number of the channel.

        Returns:
            True if it is heard.
        """
        if any(knob(f"Channel {c} Solo") for c in self.channels):
            return knob(f"Channel {channel} Solo")
        return not knob(f"Channel {channel} Mute")

    def audible(self, channel):
        """Whether a channel is heard at any time."""
        names = self.switches(channel)
        found = self.knobs.follow(lambda knob: self.is_on(knob, channel), TURN, names)
        return any(on for _, on in found)

    def uses(self, channel, bus):
        """Whether the send knob of a channel is up at any time.

        Args:
            channel: The number of the channel.
            bus: The number of the bus.

        Returns:
            True if the knob is up at the start or is automated.
        """
        knob = self.send_knob(channel, bus)
        return bool(self.device[knob] or self.device.automated(knob))

    def spread(self, to, sound, strength, names, pan):
        """Add a sound with a gain that depends on some settings, and with a pan knob.

        Args:
            to: The Stereo to add to.
            sound: The Stereo to add.
            strength: A function that takes the reader of the knobs and gives the gain.
            names: The knobs and inputs that strength depends on.
            pan: The name of the pan knob. Its CV input has the same name and " CV".
        """

        # Each side gets 1 in the middle, and from 0 to 2 when the pan turns it down or up.
        def share(knob, side):
            return clamp(1 + side * (knob(pan) / 63.5 + knob(pan + " CV")), 0.0, 2.0)

        sides = [
            self.gain(
                lambda knob, side=side: strength(knob) * share(knob, side),
                *names,
                pan,
                pan + " CV",
            )
            for side in (-1, 1)
        ]
        self.mix(to, sound, *sides)

    def add(self, channel, sound, mono):
        """Mix the sound of one channel into the output and the sends.

        Args:
            channel: The number of the channel.
            sound: Its sound, a Stereo, which the equalizer changes in place.
            mono: Whether it came from a cable on the left only.
        """
        name = f"Channel {channel} "

        def level(knob):
            if not self.is_on(knob, channel):
                return SILENCE
            return fader(knob(name + "Level"), knob(name + "Level CV"))

        # A send before the fader is not moved by the level, but mute and solo still count.
        def send(knob, amount, switch):
            to_bus = fader(knob(amount))
            before_fader = switch and knob(switch) and self.is_on(knob, channel)
            return to_bus if before_fader else to_bus * level(knob)

        self.equalize(name, sound)
        names = [name + "Level", name + "Level CV", *self.switches(channel)]
        self.spread(self.out, sound, level, names, name + "Pan")
        for bus in self.buses:
            if bus in self.finished or not self.uses(channel, bus):
                continue
            amount = self.send_knob(channel, bus)
            to = self.sends.setdefault(bus, audio_buffer(self.frames))
            switch = self.pre_fader(channel, bus)
            strength = partial(send, amount=amount, switch=switch)
            knobs = [amount, *names, *([switch] if switch else [])]
            if bus in self.mono_sends:  # both sides go to the left, without the pan
                both = audio_buffer(self.frames)
                both.add_sum(sound)
                both.scale(0.5 if mono else 1)
                gain = self.gain(strength, *knobs)
                self.mix(to, both, gain, gain)
            else:
                self.spread(to, sound, strength, knobs, name + "Pan")

    def equalize(self, name, sound):
        """Change the bass and the treble of a channel.

        Mode 1 is the switch position Compatible EQ, for songs from before Reason 2.5.
        """
        switch, bass, treble = (name + k for k in ("EQ On/Off", "Bass Amount", "Treble Amount"))
        if not self.device[switch] and not self.device.automated(switch):
            return
        mode = self.device["EQ Mode"]
        # Compatible EQ has both poles at 0, and the newer one at the corners of the shelves.
        low, high = (0 if mode else math.exp(-2 * math.pi * hertz / RATE) for hertz in CORNERS)

        def settings(knob):
            return MixerEq(
                on=bool(knob(switch)),
                bass=0.9 * knob(bass) / 63.5,
                treble=0.9 * knob(treble) / 63.5,
                low_pole=low,
                high_pole=high,
            )

        table = self.knobs.table(settings, TURN, [switch, bass, treble])
        native.mixing.mixer_eq(sound, 0, self.frames, table)

    def add_to_send(self, bus, sound):
        """Mix in the sound of a chain input, which skips the channels.

        Args:
            bus: The number of the bus.
            sound: The Stereo that came in.
        """
        self.mix(self.sends.setdefault(bus, audio_buffer(self.frames)), sound, 1.0, 1.0)

    def finish_send(self, bus):
        """The sound of a send, or None. What is added from now on does not reach it.

        Args:
            bus: The number of the bus.

        Returns:
            The Stereo of the bus, or None if nothing was sent to it.
        """
        self.finished.add(bus)
        return self.sends.pop(bus, None)

    def add_return(self, bus, sound):
        """Mix what comes back from a bus into the output, at the level of its return.

        Args:
            bus: The number of the bus.
            sound: The Stereo that came back.
        """
        name = self.return_knob(bus)
        gain = self.gain(lambda knob: fader(knob(name)), name)
        self.mix(self.out, sound, gain, gain)

    def finish(self):
        """The main output, at the master level.

        Returns:
            A new Stereo.
        """
        names = "Master Level", "Master Level CV"
        gain = self.gain(lambda knob: fader(*map(knob, names)), *names)
        out = audio_buffer(self.frames)
        self.mix(out, self.out, gain, gain)
        return out


class LineMixer(Mixer):
    """The Line Mixer 6:2 of Reason 3, which has one send and no equalizer."""

    buses = (1,)

    @staticmethod
    def send_jack(bus):
        """The name of the output of the bus."""
        return "Send"

    @staticmethod
    def return_jack(bus):
        """The name of the input where the sound of the bus comes back."""
        return "Return"

    @staticmethod
    def send_knob(channel, bus):
        """The name of the knob for how much of a channel goes to the bus."""
        return f"Channel {channel} Aux Send"

    @staticmethod
    def return_knob(bus):
        """The name of the knob for the level of the return."""
        return "Aux Return Level"

    @staticmethod
    def pre_fader(channel, bus):
        """The switch that takes the send of a channel from before the fader."""
        return "Aux Pre/Post"

    def equalize(self, name, sound):
        """Do nothing, as the Line Mixer has no equalizer."""
        pass
