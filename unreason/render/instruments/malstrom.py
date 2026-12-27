"""The Malstrom, which plays grains of recorded sounds.

All of its sound is made in native/malstrom.pyx. This module turns the notes and the
automation into the list of events that it follows, and gathers what the cables bring and take.

The Malstrom is Reason's graintable synthesizer: two oscillators that each play a graintable (see
graintables.py), two modulators, a shaper and two filters.
"""

import ctypes
import functools
import json
import os

from ... import native
from ...music import TICKS_PER_BEAT
from ...native import settings
from ..buffers import audio_buffer, curve
from ..formulas import RATE
from .base import instrument
from .panel import WHEEL_INPUT, Panel

SHAPES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "modulators.json")
NOTE_ON, NOTE_OFF, KNOB = range(3)
BEND = 95  # the number that the pitch wheel has among the knobs of malstrom.pyx

Event = settings("malstrom", "Event")
# What comes in through the CV inputs, in the order that malstrom.pyx takes them. The trims of
# the last two work in a way of their own there.
KINDS = ("Pitch", "Filter", "Index", "Shift", "Level", "Mod Amount")
OSCILLATORS = ("Oscillator B Audio Output", "Oscillator A Audio Output")
SOUND_INPUTS = ("Filter B Audio Input", "Shaper / Filter A Audio Input")
CONTROLS = ("Modulator A Control Output", "Modulator B Control Output", "Filter Env Control Output")


@functools.cache
def modulator_shapes():
    """The 32 shapes that a modulator can have: whether each goes both ways, whether it is
    smooth, and its points as floats, x and y in turn.

    Returns:
        A tuple of triples, one for each shape: both ways, smooth, and a ctypes array of floats.
    """
    with open(SHAPES, encoding="utf-8") as f:
        shapes = json.load(f)
    made = []
    for shape in shapes:
        x, y = shape["x"], shape["y"]
        places = x if isinstance(x, list) else [x * i for i in range(len(y))]  # or even steps
        points = [number for point in zip(places, y) for number in point]
        made.append((shape["both ways"], shape["smooth"], (ctypes.c_float * len(points))(*points)))
    return tuple(made)


@instrument("Malstrom")
class Malstrom(Panel):
    """The Malstrom, whose voices are all played in native/malstrom.pyx.

    Args:
        As for Instrument.

    Attributes:
        controls: The signals of the control outputs by name, once they are worked out.
    """

    pitch_wheel = "Pitch Bend Wheel"
    controls = None  # the signals of the control outputs, once they are worked out

    def play(self):
        """Return the sound of the filters, A on the left and B on the right, and of oscillators.

        An oscillator whose own output has a cable only plays there. The result is None without
        graintables.

        Returns:
            A dictionary of sounds by output: "Main" for the filters, and the oscillators that
            play alone by the name of their output. None if a graintable is missing.
        """
        used = {cable.output for cable in self.song.audio_from(self.device)}
        alone = {name: audio_buffer(self.frames) for name in OSCILLATORS if name in used}
        out = self.run(alone=alone)
        return out and {"Main": out, **alone}

    def control(self, jack):
        """The signal at a control output, for which all events are played once.

        Args:
            jack: The name of the CV output.

        Returns:
            The curve, or None for another output or without graintables.
        """
        if self.controls is None:
            self.controls = {name: curve([], self.frames) for name in CONTROLS}
            if self.run(self.controls) is None:
                self.controls = {}
        return self.controls.get(jack)

    def run(self, controls=None, alone=None):
        """Play all events.

        The signals for the control outputs and the sounds of single oscillators are filled in, if
        there are any.

        Args:
            controls: The curves to fill in, by the name of their output. Defaults to None.
            alone: The sounds of single oscillators to fill in, by the name of their output.
                Defaults to None.

        Returns:
            The sound of the filters, or None if a graintable is missing.
        """
        tables = [self.library.graintable(self.device.patch[f"oscillator_{o}"]) for o in "ab"]
        if None in tables:
            return None
        events = self.events()
        out = audio_buffer(self.frames)
        native.malstrom.play_malstrom(
            out,
            (Event * len(events))(*events),
            *tables,
            modulator_shapes(),
            self.song.tempo / 60 * TICKS_PER_BEAT,
            RATE,
            **self.cables(controls or {}, alone or {}),
        )
        return out

    def cables(self, controls, alone):
        """What comes in through the cables and goes out through them, as play_malstrom takes it.

        The controls and alone are the curves and sounds to fill in, by the name of their output.

        Args:
            controls: The curves to fill in, by the name of their output.
            alone: The sounds to fill in, by the name of their output.

        Returns:
            The keyword arguments for play_malstrom, by name.
        """

        def trim(kind):
            return self.device.trim(f"{kind} Modulation Input")

        modulation = [self.modulation(kind, 1) for kind in KINDS[:4]]
        modulation += [self.knobs.untrimmed(f"{kind} Modulation Input") for kind in KINDS[4:]]
        return {
            "modulation": modulation,
            "level_trim": trim("Level"),
            "amount_trim": trim("Mod Amount"),
            "wheel": self.knobs.signal(WHEEL_INPUT),
            "osc_gate": self.gate("Amp Env"),
            "sweep_gate": self.gate("Filter Env"),
            "sounds": [self.inputs.get(name) for name in SOUND_INPUTS],
            "controls": [controls.get(name) for name in CONTROLS],
            "alone": [alone.get(name) for name in OSCILLATORS],
        }

    def events(self):
        """All knobs at the start, then every change of a knob and every note in time order.

        At the same frame, knobs come first, then the ends of notes, then their starts.

        Returns:
            A list of tuples of the frame, the kind (NOTE_ON, NOTE_OFF or KNOB), the number of the
            key or knob, and the velocity or value.
        """
        device = self.device
        numbers = {name: setting.id for name, setting in device.settings.items()}
        numbers[self.pitch_wheel] = BEND
        knobs = [(0, KNOB, number, device.at(name, 0)) for name, number in numbers.items()]
        rest = [
            (self.frame(time), KNOB, number, value)
            for name, number in numbers.items()
            for time, value in device.automated(name)
        ]
        for note in device.notes:
            rest.append((self.frame(note.start), NOTE_ON, note.key, note.velocity))
            rest.append((self.frame(self.song.released(device, note)), NOTE_OFF, note.key, 0))
        order = {KNOB: 0, NOTE_OFF: 1, NOTE_ON: 2}
        return knobs + sorted(rest, key=lambda event: (event[0], order[event[1]]))
