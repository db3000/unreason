"""How Reason's audio engine turns the numbers of knobs into real values."""

import ctypes
import math

RATE = 44100
BLOCK = 64  # frames between updates of envelopes and filters
FILTER_TOP = 1023  # last step of the filter table, 96 steps to an octave
RESONANCE_TOP = 31
# Some filter types use only part of the resonance table.
RESONANCE_SHARE = {"notch": 0.5, "BP 12": 0.8, "LP 24": 0.65}

UNIT = 1 / 127  # a step of a knob
WHEEL_TOP = 8064  # where the pitch wheel reaches its full range
PITCH_CENTS = 12700  # how far a full signal at a pitch input goes


def single(number):
    """A number as the engine keeps it, which has 32 bits.

    The smoothed knobs in native/parts.pxd depend on whether a goal fits into such a number.

    Args:
        number: Any number.

    Returns:
        The float nearest to it with 32 bits, as a Python float.
    """
    return ctypes.c_float(number).value


def level(value):
    """Gain of a level knob from 0 to 127, before it is scaled for its use.

    Args:
        value: Where the knob stands, from 0 to 127.

    Returns:
        The gain, 0 at the bottom and 1 at the top.
    """
    return 16 ** ((value - 127) / 128) * value / 127


def fader(value, cv=0):
    """Gain of a level on the mixer, where 100 is no change. The signal of a cable is added.

    Args:
        value: Where the fader stands, from 0 to 127.
        cv: The signal of a cable into the level, added to the gain. Defaults to 0.

    Returns:
        The gain, 1 at 100 and never below 1e-6.
    """
    return max((level(value) + cv) / level(100), 1e-6)


def quarter_time(value):
    """Seconds in which an envelope falls to a quarter. The top value never falls.

    Args:
        value: Where the knob for the decay or release stands, from 0 to 127.

    Returns:
        The seconds, or math.inf for 127 and above.
    """
    return math.inf if value >= 127 else 0.004 * 1.1 ** (value * 100 / 128)


def attack_time(value):
    """Seconds that an envelope takes to rise, on the same curve as quarter_time.

    Args:
        value: Where the attack knob stands, from 0 to 127.

    Returns:
        The seconds, 0 when the knob is at the bottom.
    """
    return 0 if value == 0 else 0.004 * 1.1 ** (value * 100 / 128)


def frame_at(seconds):
    """The frame for a moment in the song. Notes start and end on whole blocks.

    Args:
        seconds: The moment from the start of the song.

    Returns:
        The first frame of the block that holds that moment.
    """
    return int(seconds * RATE) // BLOCK * BLOCK


def filter_leak(step):
    """How much a one-pole filter keeps of its last value, for a filter table step.

    Args:
        step: A step of the filter table, up to FILTER_TOP.

    Returns:
        The share of the last value that is kept every frame, between 0 and 1.
    """
    return math.exp(-2 * math.pi * 17640 / RATE * 2 ** ((step - FILTER_TOP) / 96))


def lfo_rate(value):
    """Speed of an LFO in Hz.

    Args:
        value: Where the rate knob stands, from 0 to 127; 64 is 3 Hz.

    Returns:
        The speed in Hz.
    """
    return 3 * 2 ** ((value - 64) / 12)


def note_value(name):
    """Length in beats of a name such as 3/8 or 1/8T.

    Args:
        name: A note value, with a T at the end for a triplet.

    Returns:
        The length in quarter notes.
    """
    top, bottom = name.rstrip("T").split("/")
    return 4 * int(top) / int(bottom) * (2 / 3 if name.endswith("T") else 1)


def first_frame(place, last):
    """Where in a sample a note starts, for a knob from 0 to 1 that reaches 65,536 frames in.

    Args:
        place: The sample start, from 0 to 1.
        last: The last frame of the sample, which the start never passes.

    Returns:
        The first frame to play.
    """
    return min(clamp(int(256 * place), 0, last) ** 2, last)


def spread(mode, key, count, jump=0.6):
    """Where a note sits between left (-1) and right (1).

    Notes that jump are a fixed distance from the middle. Reason adds a random part of up to 0.4.

    Args:
        mode: The spread mode: "key", "key 2" or "jump".
        key: The key of the note, from 0 to 127.
        count: How many phrases the keyboard played before, which makes jump go left and right.
        jump: How far from the middle a note that jumps sits. Defaults to 0.6.

    Returns:
        The place, from -1 to 1.
    """
    if mode == "key 2":
        place = key % 8
        return (8 - place if place > 4 else place) / 2 - 1
    if mode == "jump":
        return -jump if count % 2 else jump
    return clamp(key / 127 * 4 - 2, -1, 1)


def clamp(value, low, high):
    """A value moved into a range, if it is outside of it.

    Args:
        value: Any number.
        low: The lowest it may be.
        high: The highest it may be.

    Returns:
        The value, or low or high, whichever is nearest.
    """
    return max(low, min(high, value))


def bell(turn, width, gain):
    """A bell of an equalizer at a frequency, given as the turn of its phase in a frame.

    Args:
        turn: The frequency, in radians a frame.
        width: How sharp the bell is, which grows with its Q.
        gain: The gain at the middle of the bell, where 1 is no change.

    Returns:
        The two feedback weights b1 and b2 of the filter, its input weight and gain - 1, as the
        Equalizer of native/half_racks.pyx takes them.
    """
    beta = (width - turn / 2) / (2 * width + turn)
    return 2 * (beta + 0.5) * math.cos(turn), 2 * beta, 0.5 - beta, gain - 1


def peq2_bell(frequency, q, gain):
    """The bell for three knobs of the PEQ-2 or the RV7000.

    Args:
        frequency: The frequency knob, from 0 to 127; 127 is 16 kHz.
        q: The Q knob, from 0 to 127.
        gain: The gain knob, from -64 to 63, which reaches about 18 dB at either end.

    Returns:
        The four numbers of bell().
    """
    turn = 2 * math.pi * 16000 * 1.0507567 ** (frequency - 127) / RATE
    width = 16 * level(q) + 0.25
    decibels = 18 * gain / 63.5
    if decibels < -0.5:
        width *= -2.4 / decibels
    return bell(turn, width, 10 ** (decibels / 20))
