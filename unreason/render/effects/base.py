"""What all effects have in common: the list of them, the main switch and moving knobs.

Each effect device of Reason has a main switch with three positions: on, off, which makes it
silent, and bypass, which lets the sound through as it came. A device reads its knobs once in
every eight blocks of frames, in the block that is its turn.
"""

import functools
from collections.abc import Callable
from typing import NamedTuple

from ...native import stereo
from ..formulas import BLOCK

OFF, ON, BYPASS = range(3)  # the main switch

EFFECTS: dict[str, "Effect"] = {}  # by the names that the devices have in devices.json


class Effect(NamedTuple):
    """An effect in the list, with when it reads its knobs.

    Attributes:
        process: A function that takes a Sound and changes it, and may return a remark.
        turn: The block among each eight in which the device reads its knobs.
        late: Whether it reads them at the end of that block.
    """

    process: Callable  # a function that takes a Sound and changes it
    turn: int
    late: bool


def dry_wet(value):
    """The levels of the dry and the wet sound, for a knob from 0 to 127.

    Args:
        value: Where the Dry/Wet knob stands.

    Returns:
        A dict with the levels "dry" and "wet", each from 0 to 1.
    """
    return {"dry": 1 - value / 127, "wet": value / 127}


def effect(name, turn, late=False):
    """Put a function into the list of effects.

    The turn is the block among each eight in which the device reads its knobs, and late says
    that it does so at the end of that block.

    Args:
        name: The name of the device in devices.json.
        turn: The block among each eight in which it reads its knobs.
        late: Whether it reads them at the end of that block. Defaults to False.

    Returns:
        A decorator that adds the function to EFFECTS and returns it unchanged.
    """

    def add(function):
        EFFECTS[name] = Effect(function, turn, late)
        return function

    return add


class Sound:
    """A sound on its way through an effect.

    The buffer is a Stereo. A mono sound comes from a cable on the left only, and is the same on
    both sides. The outside has the Stereos of other pairs of jacks, by name. They may be None.
    The controls are Outlets, which the effect fills in.

    Args:
        buffer: The sound, a Stereo.
        knobs: The Knobs of the device.
        effect: Its Effect from the list.
        mono: Whether the sound comes from a cable on the left only. Defaults to False.
        outside: The Stereos of other pairs of jacks, by name, or None.
        controls: The Outlets for the CV that the effect sends, or None.
    """

    def __init__(self, buffer, knobs, effect, mono=False, outside=None, controls=None):
        self.buffer = buffer
        self.knobs = knobs
        self.effect = effect
        self.mono = mono
        self.outside = outside or {}
        self.controls = controls or {}
        self.device = knobs.device
        self.song = knobs.song
        self.frames = knobs.frames

    def follow(self, work_out, names=None):
        """Work something out whenever a knob moves, as Knobs.follow does.

        Args:
            work_out: A function that takes the reader of the knobs.
            names: The knobs and inputs that count, or None for all.

        Returns:
            Pairs of the first block and the result, from Knobs.follow.
        """
        return self.knobs.follow(work_out, self.effect.turn, names, self.effect.late)

    @functools.cached_property
    def stretches(self):
        """The first frame and the end of every part in which the effect is switched on."""
        return [(first, last) for state, first, last in self.states() if state == ON]

    def states(self):
        """The positions of the main switch, each with its first frame and its end.

        Returns:
            A list of (position, first frame, end). A device without the switch is on throughout.
        """
        if "Enabled" not in self.device.settings:
            return [(ON, 0, self.frames)]
        found = self.follow(lambda now: now("Enabled"), ["Enabled"])
        starts = [block * BLOCK for block, _ in found]
        ends = [*starts[1:], self.frames]
        return [(state, *part) for (_, state), *part in zip(found, starts, ends)]

    def process(self, function, work_out, *more):
        """Change the sound with a function of the compiled code, where it is switched on.

        The function, such as native.half_racks.compressor, takes the sound, the first and the
        last frame, the table of settings that work_out makes, and the rest.

        Args:
            function: The function of the compiled code.
            work_out: A function that takes the reader of the knobs and makes a row of settings.
            *more: Further arguments for the function.
        """
        table = self.knobs.table(work_out, self.effect.turn, late=self.effect.late)
        for first, last in self.stretches:
            function(self.buffer, first, last, table, *more)

    def copy(self):
        """A copy of the sound as it is now, such as the dry sound before an effect changes it."""
        return self.buffer.copy()


def apply(knobs, buffer, mono=False, outside=None, controls=None):
    """Run a buffer through the effect with these Knobs. Returns a remark if it is not complete.

    The buffers are ctypes arrays, which the effect changes in place. The other arguments are as
    in a Sound.

    Args:
        knobs: The Knobs of the device.
        buffer: The sound, which is changed in place.
        mono: Whether the sound comes from a cable on the left only. Defaults to False.
        outside: The buffers of other pairs of jacks, by name, or None.
        controls: The Outlets for the CV that the effect sends, or None.

    Returns:
        A remark for the user, or None.
    """
    found = EFFECTS.get(knobs.device.info.name)
    if found is None:
        return "not done yet, so the sound was passed through"
    outside = {name: other and stereo(other) for name, other in (outside or {}).items()}
    sound = Sound(stereo(buffer), knobs, found, mono, outside, controls)
    remark = found.process(sound)
    # Where the switch is off the device is silent. Where it is bypassed nothing was changed.
    for state, first, last in sound.states():
        if state == OFF:
            sound.buffer.silence(first, last)
    return remark
