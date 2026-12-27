"""The MClass devices of Reason 3: equalizer, compressor, maximizer and stereo imager.

MClass is the set of mastering effects that came with Reason 3, made for the sound of a whole mix.
The maximizer is a limiter that keeps the sound below a ceiling, and the stereo imager makes a low
and a high band of the sound narrower or wider. The loops over the audio are in native/mclass.pyx.
"""

import math
from functools import partial

from ... import native
from ...native import settings
from ..formulas import RATE, bell, single
from .base import effect

LowCut, Shelf, Bell, Squeeze, Maximizer, Imager = (
    settings("mclass", name)
    for name in ("LowCut", "Shelf", "Bell", "Squeeze", "Maximizer", "Imager")
)

LOW_CUT = 25  # Hz
AHEAD = int(0.004 * RATE)  # frames that the maximizer looks ahead


def gain(decibels):
    """The devices use a rounded number here, and the equalizer another one.

    Args:
        decibels: The level in dB.

    Returns:
        The gain as a factor, about 10 ** (decibels / 20).
    """
    return math.exp(0.1156 * decibels)


def knob_gain(value):
    """The gain of the knobs for input and output, from -12 to 12 dB.

    Args:
        value: The knob, from 0 to 127, where 64 is no change.

    Returns:
        The gain as a factor.
    """
    return gain(value * 12 / 64 - 12)


def boost(now, band):
    """The gain of a band of the equalizer, as a factor, from its Gain knob.

    Args:
        now: The function that reads the knobs.
        band: The name of the band, such as "Low Shelf".

    Returns:
        The gain as a factor.
    """
    return 10 ** (0.0503 * now(band + " Gain") * 2 / 7)


def shelf_q(now, band):
    """The Q of a shelf of the equalizer, from its Q knob.

    Args:
        now: The function that reads the knobs.
        band: "Low Shelf" or "Hi Shelf".

    Returns:
        The Q.
    """
    return math.exp(0.0109157 * now(band + " Q")) / 2


@effect("MClass Equalizer", turn=5)
def equalizer(sound):
    """Play the MClass Equalizer on a Sound.

    The sound goes through a low cut, a low shelf, two parametric bands and a high shelf, in
    that order.

    Args:
        sound: The Sound, which is changed in place.
    """

    def low_cut(now):
        on = now("Low Cut Enable")
        return LowCut(on=on, speed=2 * math.pi * LOW_CUT / RATE, damping=1.21)

    def low_shelf(now):
        by = boost(now, "Low Shelf")
        hertz = 30 * math.exp(0.0029957 * now("Low Shelf Frequency"))
        return Shelf(
            speed=2 * math.pi * hertz / RATE * 4 / (1 + 0.18 * by),
            damping=(1 + 0.3 * by) / shelf_q(now, "Low Shelf"),
            low=(by - 1) * now("Low Shelf Enable"),
        )

    def parametric(now, band):
        by = boost(now, band)
        hertz = 39.0625 * math.exp(0.00623832 * now(band + " Frequency"))
        width = math.exp(0.0272893 * now(band + " Q")) * min(by, 1)
        b1, b2, taken, gain = bell(min(2 * math.pi * hertz / RATE, 3), width, by)
        return Bell(b1=b1, b2=b2, gain=taken * gain * now(band + " Enable"))

    def high_shelf(now):
        by = boost(now, "Hi Shelf")
        q = shelf_q(now, "Hi Shelf")
        hertz = 3000 * math.exp(0.0013863 * now("Hi Shelf Frequency"))
        turn = min(2 * math.pi * hertz / RATE, 1.7)
        return Shelf(
            speed=turn * (1 + 0.04 * by) / (1 + 2 / q),
            damping=(1 + 0.12 * by) / q,
            high=(1 - 0.25 * turn) * (by - 1) * 1.14 * now("Hi Shelf Enable"),
        )

    sound.process(native.mclass.low_cut, low_cut)
    sound.process(native.mclass.shelf, low_shelf)
    for band in ("Parametric 1", "Parametric 2"):
        sound.process(native.mclass.bell, partial(parametric, band=band))
    sound.process(native.mclass.shelf, high_shelf)


@effect("MClass Compressor", turn=5)
def compressor(sound):
    """Play the MClass Compressor on a Sound.

    It listens to the Sidechain input if that has a cable, and to the sound itself otherwise, and
    fills in the Gain Reduction CV output.

    Args:
        sound: The Sound, which is changed in place.
    """

    def settings(now):
        ratio = 1 - now("Ratio") / 127
        soft = now("Soft Knee")
        threshold = gain(now("Threshold") * 36 / 127 - 36)
        return Squeeze(
            input=knob_gain(now("Input Gain")),
            output=knob_gain(now("Output Gain")),
            threshold=threshold,
            slope=0.6 * (1 - ratio**2) / threshold if soft else ratio**2,
            soft=soft,
            listen=now("Sidechain Solo"),
            attack=(now("Attack") * 99 // 127 + 1) / 1000,
            release=(now("Release") * 550 // 127 + 50) / 1000,
            adapt=now("Adapt"),
            rate=RATE,
        )

    sidechain = sound.outside.get("Sidechain") or sound.copy()
    reduction = sound.controls.get("Gain Reduction CV")
    sound.process(native.mclass.squeeze, settings, sidechain, reduction)


@effect("MClass Maximizer", turn=5)
def maximizer(sound):
    """Play the MClass Maximizer on a Sound.

    Args:
        sound: The Sound, which is changed in place.
    """

    def settings(now):
        ahead = now("Look Ahead Enable")
        return Maximizer(
            input=single(knob_gain(now("Input Gain"))),
            output=0.99 * knob_gain(now("Output Gain")),
            limiter=now("Limiter Enable"),
            ceiling=0.93 if ahead else 0.8,
            ahead=AHEAD if ahead else 0,
            # The switches have three positions; the last one of Release Speed is automatic
            attack=(4, 16, 64)[now("Attack Speed")] / 1000,
            release=(150, 400, 150)[now("Release Speed")] / 1000,
            automatic=now("Release Speed") == 2,
            clip=now("Soft Clip Enable"),
            amount=0.65 * now("Soft Clip Amount") / 127 + 0.01,
            rate=RATE,
        )

    sound.process(native.mclass.maximize, settings)


@effect("MClass Stereo Imager", turn=5)
def imager(sound):
    """Widen the sound. The band for the separate output goes into a buffer from outside.

    Args:
        sound: The Sound, which is changed in place. Its Separate Out may be None.
    """

    def settings(now):
        turn = 2 * math.pi * 100 * math.exp(0.032239 * now("X-Over Frequency")) / RATE
        return Imager(
            b1=2 * math.cos(turn) * math.exp(-0.679714 * turn),
            b2=math.exp(-1.35943 * turn),
            low_width=now("Low Width") / 64,
            high_width=now("High Width") / 64,
            solo=now("Solo Mode"),
            apart=now("Separate Out Mode"),
        )

    sound.process(native.mclass.widen_bands, settings, sound.outside.get("Separate Out"))
