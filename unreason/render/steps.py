"""The timing of patterns, for the Redrum and the Matrix.

The Redrum (a drum machine) and the Matrix (a pattern sequencer) each keep 32 patterns, chosen
by number. A pattern is a row of steps of the same length, its resolution, and shuffle (swing)
makes the steps that fall between eighth notes a little late.
"""

import math
from bisect import bisect_right
from itertools import count, pairwise
from typing import NamedTuple

from ..devices import PATTERN_ENABLE, PATTERN_SELECT
from ..music import TICKS_PER_BEAT
from ..patterns import Patterns
from .formulas import clamp, note_value

EIGHTH = TICKS_PER_BEAT // 2
SHUFFLE = 0.45 * EIGHTH / 2  # how late the highest setting makes a step


class Step(NamedTuple):
    """One step of a pattern, as it is played.

    Attributes:
        pattern: The pattern that the step belongs to, as the device's state has it.
        number: Which step of the pattern it is, counting from 0.
        start: When the step starts, in ticks.
        half: When half of the step is over, in ticks.
        end: When the step ends, in ticks, which is where the next one starts.
    """

    pattern: dict
    number: int
    start: int  # ticks
    half: int  # when half of the step is over
    end: int


def steps(device, song, select, enable):
    """All steps that a device plays. A pattern starts over whenever one is selected.

    Select and enable are the names of the settings for the pattern and for its switch.

    Args:
        device: The Redrum or Matrix.
        song: The song, for its end and its shuffle.
        select: The name of the setting that selects the pattern.
        enable: The name of the setting that switches the pattern on and off.

    Yields:
        Each Step that is played while the pattern is switched on, in time order.
    """
    patterns = (device.state or {}).get("patterns", {})
    selected = [(0, device[select]), *device.events(PATTERN_SELECT), (song.end, None)]
    switch = device.events(PATTERN_ENABLE)
    # Each selected pattern plays from its own start until the next selection or the song's end.
    for (begin, number), (end, _) in pairwise(selected):
        pattern = patterns.get(Patterns.name(clamp(number, 0, 31))) if number is not None else None
        for step in one_pattern(pattern, song, begin, min(end, song.end)) if pattern else ():
            # The switch as it stands at the start of the step: the last event at or before it.
            index = bisect_right(switch, (step.start, math.inf))
            switched_on = switch[index - 1][1] if index else device[enable]
            if switched_on:
                yield step


def one_pattern(pattern, song, begin, end):
    """The steps of one pattern, played over and over from begin until end.

    Args:
        pattern: The pattern, with its resolution, number of steps and shuffle switch.
        song: The song, for the amount of shuffle.
        begin: When the pattern starts, in ticks.
        end: When it stops, in ticks.

    Yields:
        Each Step, the last one cut short at end.
    """
    length = round(note_value(pattern["resolution"]) * TICKS_PER_BEAT)
    late = int(song.info["pattern_shuffle"] / 127 * SHUFFLE) if pattern["shuffle"] else 0

    def shuffled(number, part=0):
        """Shuffle moves all that is not on an eighth note, up to the next eighth."""
        past = (number % pattern["steps"] * length + part) % EIGHTH
        return begin + number * length + part + (min(late, EIGHTH - past) if past else 0)

    for number in count():
        start = shuffled(number)
        if start >= end:
            return
        after = min(shuffled(number + 1), end)
        half = min(shuffled(number, length // 2), after)
        yield Step(pattern, number % pattern["steps"], start, half, after)
