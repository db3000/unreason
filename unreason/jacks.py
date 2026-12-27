"""Audio jacks come in pairs for left and right, and the player treats them so.

A jack is a socket on the back of a device in Reason's rack, where a cable carries sound or a
control signal from one device to another. Here a jack is known only by its name, such as
"Ch 1 Left" or "Output 3", and the pair is the name without its side.
"""

import re

# The names of these two do not say that they are the main outputs.
MALSTROM_JACKS = ("Shaper / Filter A Audio Output", "Filter B Audio Output")


def pair(jack):
    """The name of the pair that an audio jack belongs to, and its side, where 0 is left.

    Args:
        jack: The name of the jack.

    Returns:
        A tuple of the name of the pair and the side, 0 for left and 1 for right. A jack whose
        name says no side is the left one of a pair of its own name.
    """
    if jack in MALSTROM_JACKS:
        return "Main", MALSTROM_JACKS.index(jack)
    numbered = re.match(r"(?:Output|Input) (\d+)", jack)
    if numbered:
        # Numbered jacks pair up as 1 and 2, 3 and 4 and so on, named by the odd one.
        index = int(numbered[1]) - 1
        return jack[: numbered.start(1)] + str(index // 2 * 2 + 1), index % 2
    side = re.search(r"\b(Left|L|Right|R)\b", jack)
    if side is None:
        return jack, 0
    name = jack[: side.start()] + jack[side.end() :]
    return " ".join(name.split()), int(side[0] in ("Right", "R"))


def pairs(jacks):
    """The names of all pairs in a table of jacks.

    Args:
        jacks: A table of jacks whose values are their names, as in Info.audio_in.

    Returns:
        A set of the names of the pairs.
    """
    return {pair(jack)[0] for jack in jacks.values()}


def main_pair(jacks):
    """The first pair of a table of jacks.

    Args:
        jacks: A table of jacks whose values are their names, as in Info.audio_out.

    Returns:
        The name of the pair of the first jack, or an empty name when there are no jacks.
    """
    return pair(next(iter(jacks.values()), ""))[0]
