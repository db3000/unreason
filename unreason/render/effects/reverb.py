"""The RV-7 reverb, whose ten algorithms are six ways to connect delay lines.

The RV-7 is the small reverb of Reason, a half-rack effect with knobs for the size, the decay and
the damping of treble. The sound is made in native/reverb.pyx.
"""

from ... import native
from ...native import settings
from ..formulas import FILTER_TOP, RATE, clamp, filter_leak
from .base import dry_wet, effect

Reverb = settings("reverb", "Reverb")

# The algorithms of the RV-7, in the order in which they are stored: how the lines are
# connected, the size, the decay, the lengths of the lines compared with the longest one
# possible, and how much each line diffuses.
HALL, HALL_2, ECHOES, LARGE_HALL, LARGE_ROOM, GATED = range(6)
ROOM_ECHOES = (0.9999, 0.9558, 0.9136, 0.8380, 0.9818, 0.9699, 0.8956, 0.8493)
ALGORITHMS = (
    (HALL, 0.6, 0.65, (0.1819, 0.2159, 0.2992, 0.3389, *ROOM_ECHOES), (-0.7,) * 4),
    (
        LARGE_HALL,
        0.8,
        0.7,
        (0.0993, 0.0591, 0.3336, 0.4027, 0.5383, 0.368, 0.3014, 0.6897, 0.3829),
        (-0.6, 0.6, -0.6, -0.4, -0.4, -0.3, -0.4, -0.35),
    ),
    (
        HALL_2,
        0.55,
        0.7,
        (0.9818, 0.9699, 0.8956, 0.8493, 0.2489, 0.1468, 0.3999, 0.1973, 0.2219, 0.1919, 0.3159),
        (-0.7,) * 11,
    ),
    (
        LARGE_ROOM,
        0.75,
        0.45,
        (0.0282, 0.0401, 0.1082, 0.2852, 0.1685, 0.3039, 0.2759, 0.2238, 0.4869),
        (0.7, -0.7, -0.4, -0.3, -0.4, 0.3, -0.3, -0.3),
    ),
    (HALL, 0.29, 0.5, (0.1619, 0.2159, 0.2992, 0.3789, *ROOM_ECHOES), (0.65,) * 4),
    (HALL, 0.19, 0.4, (0.1919, 0.2159, 0.2992, 0.3289, *ROOM_ECHOES), (0.55,) * 4),
    (
        GATED,
        0.5,
        0,
        (
            0.935,
            0.5439,
            0.285,
            0.1799,
            0.1711,
            0.1213,
            0.094,
            0.0422,
            0.0843,
            0.0444,
            0.1132,
            0.0344,
        ),
        (-0.2, 0.3, 0.35, 0.4, 0.5, 0.55, 0.6, 0, 0.65, -0.65, 0.65, 0.65),
    ),
    (ECHOES, 0.99, 0.65, (0.6863, 0.9999, 0.4323, 0.7149), (0.5, 0.45, 0.5)),
    (ECHOES, 0.8, 0.55, (0.9999, 0.01, 0.9999, 0.2967), (0, 0, 0.1)),
    (
        LARGE_ROOM,
        0.75,
        0.6,
        (0.0385, 0.0221, 0.0238, 0.0724, 0.0891, 0.1574, 0.1025, 0.9999, 0.9999),
        (0.4, -0.4, 0.4, -0.3, -0.2, 0.2, -0.2, -0.2),
    ),
)
LONGEST = int(0.14 * RATE)  # frames of the longest line


def around(value, middle):
    """Move from 0 through a middle value to 1 as a knob goes from -64 to 63.

    Args:
        value: Where the knob stands, from -64 to 63.
        middle: The value with the knob in the middle.

    Returns:
        The value from 0 to 1.
    """
    turn = value / 63.5
    return middle + (1 - middle) * turn if turn > 0 else middle * (1 + turn)


@effect("RV-7 Reverb", turn=4)
def reverb(sound):
    """The RV-7 reverb.

    Args:
        sound: The Sound, which is changed in place.
    """

    def settings(now):
        plan, size, decay, parts, diffusion = ALGORITHMS[now("Algorithm")]
        size = around(now("Size") * 0.99, size)
        lengths = tuple(min(int(LONGEST * part * size + 0.5), LONGEST - 1) for part in parts)
        damp = now("Damping") / 127
        # In the halls, the damping moves this filter less.
        leak = 0.28 if plan in (HALL, HALL_2) else 0.5
        return Reverb(
            plan=plan,
            input=0.5 if sound.mono else 1,
            length=lengths,
            diffusion=diffusion,
            keep=filter_leak(round((1 - leak * damp) * FILTER_TOP)),
            feedback=clamp(around(now("Decay"), decay) + now("Decay CV"), 0, 1),
            damping=filter_leak(round((0.88 - 0.2 * damp) * FILTER_TOP)),
            **dry_wet(now("Dry/Wet")),
        )

    sound.process(native.reverb.reverb, settings)
