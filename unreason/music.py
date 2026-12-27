"""Notes, note values and other musical names that Reason stores as numbers."""

import re

TICKS_PER_BEAT = 15360  # the sequencer's ticks in a beat
NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
# The choices of menus that a song stores by their place in these lists: the sequencer's snap and
# quantize values, the resolution of a pattern's steps, and the rates of a synced LFO
SNAP = ("Bar", "1/2", "1/4", "1/8", "1/8T", "1/16", "1/16T", "1/32", "1/32T", "1/64")
QUANTIZE = SNAP + ("Shuffle", "Groove 1", "Groove 2", "Groove 3", "User")
STEP_SIZES = ("1/2", "1/4", "1/8", "1/8T", "1/16", "1/16T", "1/32", "1/64", "1/128")
LFO_STEPS = (
    "16/4",
    "12/4",
    "8/4",
    "7/4",
    "6/4",
    "5/4",
    "4/4",
    "3/4",
    "2/4",
    "3/8",
    "1/4",
    "3/16",
    "1/8",
    "1/8T",
    "1/16",
    "1/32",
)


def note_name(key):
    """Name a MIDI key the way Reason does, where 60 is C3.

    Args:
        key: The MIDI key number.

    Returns:
        The name, such as "C#3".
    """
    return f"{NOTE_NAMES[key % 12]}{key // 12 - 2}"


def note_number(name):
    """The MIDI key of a note name such as "C#3", where C3 is 60, or a number as it is.

    Args:
        name: A note name, or an int, which is returned unchanged.

    Returns:
        The MIDI key number.

    Raises:
        ValueError: When the name is not a note name.
    """
    if isinstance(name, int):
        return name
    match = re.fullmatch(r"([A-G]#?)(-?\d+)", name)
    if not match or match[1] not in NOTE_NAMES:
        raise ValueError(f"The name {name!r} is not a note name")
    return NOTE_NAMES.index(match[1]) + 12 * (int(match[2]) + 2)
