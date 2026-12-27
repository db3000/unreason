"""The devices that only make control signals or pass them on: the Matrix and Spider CV.

To add one, write a function with the decorator source on top. It takes the Signals of the song,
the device and the name of an output jack, and returns a number for every block, or None if
there is no signal.

The Matrix is a pattern sequencer that plays no sound: every step of its patterns sends a key, a
gate and a curve as CV (control voltage), the signals that cables carry from one device to another.
The Spider CV adds signals together and makes copies of them.
"""

from collections.abc import Callable

from ..music import note_number
from .formulas import UNIT
from .steps import steps

SOURCES: dict[str, Callable] = {}  # by the names that the devices have in devices.json


def source(name):
    """Put a function into the list of sources.

    Args:
        name: The name of the device in devices.json.

    Returns:
        A decorator that adds the function to SOURCES and returns it unchanged.
    """

    def add(function):
        SOURCES[name] = function
        return function

    return add


@source("Matrix")
def matrix(signals, device, jack):
    """The curve, the key or the gate of a Matrix, as its patterns play them.

    A gate stays open for half of a step, or for all of it when the step is tied to the next.

    Args:
        signals: The Signals of the song.
        device: The Matrix.
        jack: "Curve CV", "Note CV", or else the gate.

    Returns:
        A signal with a number for every block.
    """
    out = [0.0] * signals.blocks

    def fill(start, end, value):
        start, end = signals.block(start), signals.block(end)
        out[start:end] = [value] * (end - start)

    for step in steps(device, signals.song, "Pattern Select", "Pattern Enable"):
        if jack == "Curve CV":
            value = step.pattern["curve"][step.number]
            bipolar = device["Unipolar/Bipolar Curve"]
            fill(step.start, step.end, value * 2 * UNIT - 1 if bipolar else value * UNIT)
        elif jack == "Note CV":
            fill(step.start, step.end, note_number(step.pattern["notes"][step.number]) * UNIT)
        else:
            tied = step.pattern["tie"][step.number : step.number + 1] == "1"
            end = step.end if tied else step.half
            fill(step.start, end, step.pattern["gate"][step.number] * UNIT)
    return signals.signal(out)


@source("Spider CV")
def spider(signals, device, jack):
    """One half of a Spider adds up to four signals, and the other makes copies of one.

    Args:
        signals: The Signals of the song.
        device: The Spider CV.
        jack: The name of an output, such as "Merge Output" or "Split A Output 4/Inv".

    Returns:
        The signal, which an output marked Inv turns upside down, or None if nothing comes in.
    """
    if jack == "Merge Output":
        inputs = [signals.trimmed(device, f"Merge Input {k}") for k in range(1, 5)]
        inputs = [signal for signal in inputs if signal is not None]
        return signals.signal(map(sum, zip(*inputs))) if inputs else None
    signal = signals.into(device, jack[: len("Split A")] + " Input")
    if signal is not None and jack.endswith("Inv"):
        return signals.signal(-value for value in signal)
    return signal
