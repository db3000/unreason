"""The Scream 4: ten kinds of damage, an equalizer and a body.

The Scream 4 is Reason's distortion effect. Damage is the distortion itself, cut the equalizer with
three bands, and body a small ringing space of two diffusers and an echo, whose size can follow how
loud the sound is (Body Auto). The sound goes through native/scream.pyx.
"""

import math

from ... import native
from ...native import settings
from ..formulas import RATE, clamp, single
from .base import effect

Shape, Scream = settings("scream", "Shape"), settings("scream", "Scream")

# The parts of the Scream 4 bodies A to E: what goes around, how much the two diffusers
# diffuse, how loud they are, and the lengths of the diffusers and the echo.
BODIES = (
    (-0.50688, -0.665, -0.1862, 0.56, 1, 0.001, 0.000502, 0.003631),
    (-0.93024, 0.6517, -0.665, 1, 0.024, 0.000268, 0.000502, 0.002393),
    (0.62784, -0.0665, -0.0665, -0.622, -0.826, 0.000854, 0.000502, 0.002393),
    (-0.7488, 0.6517, 0.4123, -0.574, -0.574, 0.000502, 0.000737, 0.00007),
    (0.56736, 0.7714, 0.7562, 0.686, 0.686, 0.000781, 0.000854, 0.000412),
)
BIT = 1e-6  # what the engine adds to each knob, which decides if a goal counts as new
CUTS = ("Cut Lo", "Cut Mid", "Cut Hi")


def cut_gain(value):
    """How much a band of the equalizer adds, compared with the sound itself.

    Args:
        value: The knob of the band, from -64 to 63.

    Returns:
        The gain that is added, 0 in the middle and negative for a cut.
    """
    return math.exp((value + BIT) / 63.5 * 2.08) - 1


def damage(kind, p1, p2):
    """The two parameters of a damage type and the pitch of its low pass, from knobs from 0 to 1.

    Args:
        kind: The damage type, from 0 for overdrive to 9 for scream, in the order of
            native/scream.pyx.
        p1: The knob Parameter 1, from 0 to 1.
        p2: The knob Parameter 2, from 0 to 1.

    Returns:
        A tuple of the two parameters as the damage in native/scream.pyx uses them, and the turn
        of the low pass in a frame, 0 for the types without one.
    """
    per = 44100 / RATE
    fast = 0.008 * per * math.exp(3.8 * p2)
    steps = 327.68 * per * math.exp(4.6 * p2)
    return (
        (min(1, 0.1 * per * math.exp(2.3 * p1)), 8 * p2**2, 0),  # overdrive
        (min(1, 0.06 * per * math.exp(2.3 * p1)), 8 * p2**2, 0),  # distortion
        (0, 8 * p2**2, 0.2 * per * math.exp(2.3 * p1)),  # fuzz
        (min(1, 0.01 * per * math.exp(2.5 * (1 - p1))), p2, 0),  # tube
        (0, p2, 0.395 * per * math.exp(1.386 * p1)),  # tape
        ((0.01 * p1 + 0.0001) * 16384 / per, 0.005 * per * math.exp(4 * p2), 0),  # feedback
        (0.2 - 0.19 * p1, fast, 0),  # modulate
        ((0.3 * p1 + 0.01) * per, -p2, 0),  # warp
        (math.exp(11 * p1), steps if steps <= 30000 else 65536, 0),  # digital
        (0, fast, 0.2 * per * math.exp(2.3 * p1)),  # scream
    )[kind]


def body_shape(kind):
    """The Shape of a body type.

    Args:
        kind: The body type, from 0 for A to 4 for E.

    Returns:
        A Shape from BODIES, with the three lengths together.
    """
    *amounts, delay1, delay2, delay3 = BODIES[kind]
    return Shape(*amounts, (delay1, delay2, delay3))


@effect("Scream 4", turn=6)
def scream(sound):
    """Run a Sound through the Scream 4, which sends how loud it is out of Body Auto CV Output.

    Args:
        sound: The Sound to change.
    """

    def settings(now):
        def knob(name, cv=None):
            return clamp((now(name) + BIT) / 127 + (now(cv) if cv else 0), 0, 1)

        kind = now("Damage Type")
        p1 = knob("Parameter 1", "Parameter 1 CV Input")
        p2 = knob("Parameter 2", "Parameter 2 CV Input")
        p1, p2, pitch = damage(kind, p1, p2)
        # A low pass with two poles at that pitch, scaled to a gain of 1 for a steady sound.
        pitch = min(pitch, 2)
        b1 = 2 * math.exp(-pitch / 1.2) * math.cos(pitch)
        b2 = math.exp(-pitch / 0.6)
        body_scale = knob("Body Scale", "Body Scale CV Input")
        return Scream(
            damage=now("Damage On/Off"),
            type=kind,
            drive=math.exp(6.93147 * knob("Damage Control", "Damage Control CV Input")),
            p1=p1,
            p2=p2,
            tone_b1=b1,
            tone_b2=b2,
            tone_gain=1 - b1 + b2,
            cut=now("Cut On/Off"),
            cuts=tuple(cut_gain(now(name)) for name in CUTS),
            body=now("Body On/Off"),
            resonance=knob("Body Resonance"),
            scale=(single(1.05) - single(body_scale)) * 2.5 * RATE / 44100,
            automatic=knob("Body Auto") * RATE / 44100,
            shape=body_shape(now("Body Type")),
            master=2 * knob("Master Level") ** 3,
            sample_rate=RATE,
            mono=sound.mono,
        )

    sound.process(native.scream.scream, settings, sound.controls.get("Body Auto CV Output"))
