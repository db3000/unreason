"""The RV7000, whose nine algorithms have knobs of their own.

The RV7000 is the large reverb of Reason. Its algorithms are Small, Room, Hall, Arena, Plate,
Spring, Echo, Multitap and Reverse, and after the reverb come a gate, which the sound, the notes or
a cable can open, an EQ of one bell and a low shelf, and the mix of the dry and the wet sound.
This module works out their settings; the sound is made in native/rv7000.pyx.

Lengths in the tables of the RV7000 count 16,384 steps to a second.
"""

import ctypes
import math

from ... import native
from ..formulas import BLOCK, RATE, clamp, frame_at, peq2_bell
from ..parts import bells
from .base import dry_wet, effect

HALL, ARENA, SMALL, ECHO, MULTITAP, SPRING, REVERSE = range(7)
GROUP = 4  # frames the engine works on at a time, which makes some delays shorter
TICKS = 16384 * RATE / 44100  # frames for a second of the tables
PER = 44100 / RATE  # frames at 44.1 kHz in a frame here

Taps, Gate, Bass, Balance, Rv7000 = (
    native.settings("rv7000", name) for name in ("Taps", "Gate", "Bass", "Balance", "Rv7000")
)

# For each room shape of Room and Hall: the lengths of the six loops, a delay between them,
# the lengths of three diffusers, and four early reflections as time, place and level.
# The times of the second and the fourth reflection are added to the one before.
SHAPES = (
    (
        (0.051511, 0.079672, 0.097254, 0.042124, 0.067901, 0.079672),
        0.016,
        (0.01615, 0.01261, 0.0334),
        ((0.018957, 0.764, 1), (0.026851, 1, 0.468953)),
        ((0.026052, 0.402, 0.889124), (0.044139, 0, 0.322567)),
    ),
    (
        (0.073712, 0.051511, 0.085483, 0.020966, 0.050319, 0.124223),
        0.016,
        (0.01615, 0.02794, 0.03718),
        ((0.015759, 0.402, 0.337156), (0.02835, 0, 1)),
        ((0.01426, 0.362, 0.958069), (0.050435, 0.85, 0.610074)),
    ),
    (
        (0.03974, 0.067901, 0.114836, 0.010387, 0.11126, 0.091294),
        0.012861,
        (0.04, 0.03031, 0.02206),
        ((0.041741, 0.764, 1), (0.020556, 0.457, 0.537292)),
        ((0.01506, 0.15, 0.857483), (0.05673, 0.087, 0.411718)),
    ),
    (
        (0.030353, 0.070285, 0.098446, 0.013963, 0.049127, 0.113644),
        0.002432,
        (0.01873, 0.02347, 0.01684),
        ((0.021355, 0.417, 0.468953), (0.040242, 1, 0.687589)),
        ((0.01506, 0.654, 0.404787), (0.07092, 0, 0.493404)),
    ),
)


# The lengths of the diffusers in Arena, Plate and one shape of Small.
OTHER_DIFFUSERS = (0.01993, 0.01261, 0.03622)
ECHO_DIFFUSERS = (
    (0.21295, 0.29809, 0.36046, 0.49312, 0.64954, 0.77428),
    (0.19711, 0.27532, 0.39214, 0.53965, 0.71191, 0.82081),
)
TAP_DIFFUSERS = (0.11295, 0.19809, 0.36046, 0.69312, 1.24954, 2.17428)
REVERSE_DIFFUSERS = (
    *(0.01585, 0.025948, 0.034266, 0.013509),
    *(0.01785, 0.022087, 0.036243, 0.020607),
    *(0.077509, 0.082607),
)
SPRING_DIFFUSERS = ((0.055924, 0.118609, 0.143683), (0.03085, 0.080998, 0.168757))


def ticks(seconds):
    """The frames for a length in the tables, which count 16,384 steps to a second.

    Args:
        seconds: The length in the seconds of the tables.

    Returns:
        The frames, as a whole number.
    """
    return int(seconds * TICKS)


def low_pass(damp, most):
    """How much a one-pole filter keeps of its last value.

    Args:
        damp: The HF Damp, from 0 to 1.
        most: How much slower the filter gets with full damping.

    Returns:
        The share, at most 1.
    """
    return min(1, math.exp(-PER / (most * damp + 0.2)))


def high_pass(value):
    """The same for the filter of the LF Damp knobs, which starts at 20 Hz.

    Args:
        value: The LF Damp knob, from 0 to 1.
    """
    return math.exp(-2 * math.pi * 20 * math.exp(3.912 * value) / RATE)


def tone(loud, less):
    """The Hi EQ, where less is how much treble is taken away, and may be below zero.

    Args:
        loud: The level of the wet sound.
        less: How much treble is taken away.

    Returns:
        The fields direct, dull and dull_keep of the Rv7000, by name.
    """
    keep = min(1, math.exp(-0.14 * PER))
    return {"direct": loud * (1 - less), "dull": loud * (1 - keep) * less, "dull_keep": keep}


def steps(count, tempo):
    """Seconds of a note value: up to 16 sixteenths, then eighth note triplets.

    Args:
        count: Where the knob for the steps stands, from 0.
        tempo: The tempo in beats per minute.
    """
    count += 1
    return (count * 15 if count <= 16 else (count - 16) * 20) / tempo


def network(shape, diffusers, size, before, after, most, decay, damp, sway):
    """What Room, Hall, Arena and Plate have in common.

    Args:
        shape: The number of the room shape in SHAPES.
        diffusers: The lengths of the three diffusers, in the seconds of the tables.
        size: The factor for the lengths of the loops in SHAPES.
        before: The delay before the loops, in frames.
        after: The delay between the loops, in frames.
        most: The diffusion.
        decay: The decay, from 0 to 1.
        damp: The HF Damp, from 0 to 1.
        sway: How far the delays move.

    Returns:
        The fields of the Rv7000 that the four share, by name.
    """
    lengths = [ticks(size * length) for length in SHAPES[shape][0]]
    lengths += [ticks(length) + 1 for length in diffusers]
    return {
        "lengths": [*lengths, after, before, before],
        "diffusion": -most,
        "decay": 0.6 + 0.4 * decay,
        "keep": low_pass(damp, 2),
        "cut": 1,
        "sway": sway,
        "turn": 0.1,
    }


def hall(knob, decay, damp, tempo, name):
    """The algorithms Room and Hall.

    Args:
        knob: A function that reads a knob of the algorithm by the rest of its name, such as
            "Size", divided by a unit that defaults to 127.
        decay: The decay, from 0 to 1, after its CV input.
        damp: The HF Damp, from 0 to 1, after its CV input.
        tempo: The tempo in beats per minute, for the algorithms that follow it.
        name: The name of the algorithm, "Room" or "Hall".

    Returns:
        The fields of the Rv7000 for this algorithm, by name.
    """
    small, large, most = (0.8, 0.8, 0.5) if name == "Room" else (1.5, 3, 0.65)
    size = small + large * knob("Size")
    before = knob("Predelay") / 4
    shape = knob("Room Shape", 1)
    _, after, diffusers, *sides = SHAPES[shape]
    reflections = []
    # Each early reflection reaches the two sides a little apart, by its place between them.
    for first, second in sides:
        for (time, place, level), start in ((first, 0), (second, first[0])):
            time = int(before * RATE + ticks(size * (start + time)))
            strength = min(place + 0.5, 1)
            reflections.append(
                (
                    time + ticks(0.002 - 0.0019 * place),
                    time + ticks(0.002 - 0.0019 * (1 - place)),
                    1 - strength,
                    strength**2 * level * 2 * knob("ER Level"),
                )
            )
    taps = Taps(*zip(*reflections))  # the delays, the losses and the levels
    late = int(((0.014 * knob("ER->Late Delay") + 0.001) * size + before) * RATE)
    # The table has a delay for both, but the hall leaves it out.
    after = ticks(after) + 1 if name == "Room" else 0
    sway = 60 * knob("Mod Amount") + 15
    made = network(shape, diffusers, size, late, after, most * knob("Diffusion"), decay, damp, sway)
    return made | {"plan": HALL, "taps": taps} | tone(0.2, 0.5 * knob("Hi EQ"))


def arena(knob, decay, damp, tempo, name):
    """The algorithm Arena, with delays of its own for the left, the right and the mono sound.

    Args:
        knob, decay, damp, tempo, name: As for hall().

    Returns:
        The fields of the Rv7000 for this algorithm, by name.
    """
    size = 2.5 + 5 * knob("Size")
    made = network(0, OTHER_DIFFUSERS, size, 0, 0, 0.65 * knob("Diffusion"), decay, damp, 40)
    made["lengths"] += [int(knob(f"{x} Delay", 1000) * RATE) + 1 for x in ("Left", "Right", "Mono")]
    made["decay"] = 0.5 + 0.5 * decay
    stereo, mono = knob("Stereo Level"), knob("Mono Level")
    levels = [(stereo, 0), (0, stereo), (mono, mono)]
    return made | {"plan": ARENA, "levels": levels} | tone(0.2, 0.5 * knob("Hi EQ"))


def plate(knob, decay, damp, tempo, name):
    """The algorithm Plate.

    Args:
        knob, decay, damp, tempo, name: As for hall().

    Returns:
        The fields of the Rv7000 for this algorithm, by name.
    """
    before = int((knob("Predelay") / 4 + 0.001) * RATE)
    made = network(0, OTHER_DIFFUSERS, 2.5, before, ticks(0.016) + 1, 0.65, decay, damp, 20)
    made["cut"] = high_pass(knob("LF Damp"))
    return made | {"plan": HALL} | tone(0.2, 0.5 * knob("Hi EQ"))


def small(knob, decay, damp, tempo, name):
    """The algorithm Small, whose walls can be uneven.

    Args:
        knob, decay, damp, tempo, name: As for hall().

    Returns:
        The fields of the Rv7000 for this algorithm, by name.
    """
    shape = knob("Room Shape", 1)
    loops, across, diffusers, *_ = SHAPES[shape]
    if shape == 0:
        diffusers = OTHER_DIFFUSERS
    before = int((knob("Predelay") / 4 + 0.001) * RATE) - GROUP
    # The more uneven the walls, the more the loops keep the lengths of their shape.
    uneven = knob("Wall Irreg")
    mean = sum(loops) / 6
    lengths = [uneven * length * 0.1 / mean + 0.1 * (1 - uneven) for length in loops]
    lengths = [ticks((knob("Size") + 0.1) * length) for length in lengths]
    lengths += [ticks(length) + 1 for length in diffusers]
    return {
        "plan": SMALL,
        "lengths": [*lengths, 0, before, before, 0, ticks(across) + 1],
        "diffusion": -0.5,
        "decay": -(0.4 + 0.6 * decay),
        "keep": low_pass(damp, 4),
        "cut": high_pass(knob("LF Damp")),
        "sway": 200 * knob("Mod Amount"),
        "turn": math.exp(-1 / (knob("Mod Rate") + 0.2)),
    } | tone(0.2, 0.3 * knob("Hi EQ"))


def echo(knob, decay, damp, tempo, name):
    """The algorithm Echo, with a time of at most two seconds.

    Args:
        knob, decay, damp, tempo, name: As for hall().

    Returns:
        The fields of the Rv7000 for this algorithm, by name.
    """
    time = steps(knob("Time (steps)", 1), tempo) if knob("Tempo Sync", 1) else knob("Time", 1000)
    time = min(time, 2)
    spread = 0.75 * knob("Spread") + 0.2
    lengths = [
        int(RATE * length * time * spread / sum(side)) for side in ECHO_DIFFUSERS for length in side
    ]
    main = int((1 - spread) * RATE * time) - GROUP
    return {
        "plan": ECHO,
        "lengths": [*lengths, main, main, int(RATE * knob("Predelay") / 4) + 1],
        "diffusion": knob("Diffusion"),
        "decay": decay,
        "keep": low_pass(damp, 4),
        "cut": high_pass(knob("LF Damp")),
    } | tone(0.5, 0.5 * knob("Hi EQ"))


def multitap(knob, decay, damp, tempo, name):
    """The algorithm Multitap: four taps, each with a level and a pan, and a repeat.

    Args:
        knob, decay, damp, tempo, name: As for hall().

    Returns:
        The fields of the Rv7000 for this algorithm, by name.
    """

    def delay(what):
        if knob("Tempo Sync", 1):
            time = steps(knob(f"{what} (steps)", 1), tempo)
        else:
            time = knob(what, 1000)
        return min(int(time * RATE), 2 * RATE - 1)

    lengths = [int(RATE * 0.1 * length / sum(TAP_DIFFUSERS)) + 1 for length in TAP_DIFFUSERS]
    lengths += [delay(f"Tap {k} Delay") - GROUP for k in range(1, 5)] + [delay("Repeat Time")]
    pans = [(knob(f"Tap {k} Level"), knob(f"Tap {k} Pan") + 0.5) for k in range(1, 5)]
    return {
        "plan": MULTITAP,
        "lengths": lengths,
        "diffusion": 0.6 * knob("Diffusion"),
        "decay": decay,
        "keep": low_pass(damp, 16),
        "cut": math.exp(-0.2 * knob("LF Damp") * PER),
        "levels": [(level * (1 - pan), level * pan) for level, pan in pans],
    } | tone(0.5, 0.5 * knob("Hi EQ"))


def spring(knob, decay, damp, tempo, name):
    """The algorithm Spring.

    Args:
        knob, decay, damp, tempo, name: As for hall().

    Returns:
        The fields of the Rv7000 for this algorithm, by name.
    """
    time = 0.02 + 0.12 * knob("Length")
    # The delays count frames at half the sample rate.
    lengths = [
        2 * int(RATE / 2 * length * time / sum(side)) + 2
        for side in SPRING_DIFFUSERS
        for length in side
    ]
    return {
        "plan": SPRING,
        "lengths": [*lengths, 2 * int(RATE / 2 * knob("Predelay") / 4) + 2],
        "diffusion": 0.25 * knob("Diffusion"),
        "decay": 0.4 + 0.6 * decay,
        "keep": low_pass(damp, 4),
        "cut": high_pass(knob("LF Damp")),
        "sides": 1 + knob("Stereo On/Off", 1),
        "sections": 4 * knob("Disp Amount", 1),
        "stiffness": int(8 * (85 + 40 * knob("Disp Freq"))),
        "brightness": int(8 * (105 - 18 * knob("Hi EQ"))),
    }


def scatter(time, count):
    """Delays that go from a time down to zero, each at random within its part of it.

    Args:
        time: The longest delay, in seconds.
        count: The number of grains, each of which has four delays.

    Yields:
        The delays in frames, 4 * count of them.
    """
    seed = 0x29A
    part = time / (4 * count)
    for k in range(4 * count):
        # The random numbers of the engine, from -1 to 1.
        seed = (seed * 0xBB38435 + 0x3619636B) % 2**32
        noise = (seed - 2**32 if seed >= 2**31 else seed) / 2**31
        yield max(0, int((time - (k + 0.5) * part + 0.49 * part * noise) * RATE) - GROUP)


def reverse(knob, decay, damp, tempo, name):
    """The algorithm Reverse, whose grains are echoes with delays that fall towards zero.

    Args:
        knob, decay, damp, tempo, name: As for hall().

    Returns:
        The fields of the Rv7000 for this algorithm, by name.
    """
    if knob("Tempo Sync", 1):
        time = steps(knob("Length (steps)", 1), tempo)
    else:
        time = knob("Length", 1000)
    time = min(time, 4)
    gain = 0.8 * decay + 0.2
    count = max(4, int(29 * knob("Density") * time) // 2 * 2)
    delays = list(scatter(time, count))
    # Two grains are softer than the two after them, and those below 1% are left out.
    if gain < 1:
        count = min(count, 2 * math.ceil(math.log(0.01) / math.log(gain)))
    lengths = [ticks(length) + 1 for length in REVERSE_DIFFUSERS]
    return {
        "plan": REVERSE,
        "lengths": [*lengths, int(time * RATE - 1) - GROUP],
        "diffusion": -0.7,
        "decay": gain,
        "keep": low_pass(damp, 8),
        "wet": knob("Dry/Wet"),
        "count": count,
        "grains": [tuple(delays[k : k + 4]) for k in range(0, 4 * count, 4)],
    } | tone(0.2, 0.5 * knob("Hi EQ"))


# In the order of the Algorithm knob.
ALGORITHMS = {
    "Small": small,
    "Room": hall,
    "Hall": hall,
    "Arena": arena,
    "Plate": plate,
    "Spring": spring,
    "Echo": echo,
    "Multitap": multitap,
    "Reverse": reverse,
}


def settings(now, tempo, seed=1):
    """Work out the numbers of the algorithm that is chosen.

    With Decay Modulation, a closed gate takes away a share of the decay.

    Args:
        now: The function that reads the knobs and inputs.
        tempo: The tempo in beats per minute.
        seed: The seed of the random numbers in the reverb. Defaults to 1.

    Returns:
        The Rv7000 with the settings.
    """
    name, plan = list(ALGORITHMS.items())[now("Algorithm")]
    decay = clamp(now("Decay") / 127 + now("Decay CV In"), 0, 1)
    damp = clamp(now("HF Damp") / 127 + now("HF Damp CV In"), 0, 1)
    gated = now("Gate Decay Modulation") / 127

    # The knobs of an algorithm have its name in front, except the Hi EQ, which they share.
    def knob(setting, unit=127):
        if setting == "Hi EQ":
            return -now("Hi EQ") / 63.5
        value = now(f"{name} {setting}")
        return value if unit == 1 else value / unit

    made = plan(knob, decay, damp, tempo, name)
    made["closed"] = plan(knob, decay * (1 - gated), damp, tempo, name)["decay"]
    kinds = dict(Rv7000._fields_)
    for field in ("lengths", "levels", "grains"):
        made[field] = kinds[field](*made.get(field, ()))
    return Rv7000(sample_rate=RATE, seed=seed, **made)


def gate(now):
    """The settings of the gate.

    Args:
        now: The function that reads the knobs and inputs.

    Returns:
        The Gate.
    """

    def knob(name):
        return now("Gate " + name) / 127

    return Gate(
        low=math.exp(-2 * math.pi * 20 * math.exp(5 * knob("High Pass")) / RATE),
        attack=0.005 / ((knob("Attack") + 0.01) / PER),
        hold=math.exp(-1 / (400 * knob("Hold") + 10) / PER),
        release=math.exp(-1 / (400 * knob("Release") + 10) / PER),
        threshold=knob("Threshold"),
        by_sound=not now("Gate Trig Source"),
        on=now("Gate On/Off"),
    )


def held(sound):
    """What opens the gate from outside: a number for every block, from a cable or the notes.

    Args:
        sound: The Sound of the RV7000.

    Returns:
        A ctypes array of floats. A note holds it at 1 while it plays.
    """
    signal = sound.knobs.untrimmed("Gate Trig Input")
    out = [0.0] * (sound.frames // BLOCK + 1) if signal is None else list(signal)
    for note in sound.device.notes:
        ends = (note.start, note.start + note.length)
        first, last = (frame_at(sound.song.seconds(end)) // BLOCK for end in ends)
        out[first:last] = [1.0] * len(out[first:last])
    return (ctypes.c_float * len(out))(*out)


def equalizer(now):
    """The bell of the EQ, or none while the EQ is off.

    Args:
        now: The function that reads the knobs and inputs.
    """
    if not now("EQ On/Off"):
        return bells([])
    return bells([peq2_bell(*(now("EQ Param " + name) for name in ("Freq", "Q", "Gain")))])


def bass(now):
    """The low shelf of the EQ, which adds nothing while the EQ is off.

    Args:
        now: The function that reads the knobs and inputs.

    Returns:
        The Bass.
    """
    keep = math.exp(-2 * math.pi * 50 * math.exp(3 * now("EQ Low Freq") / 127) / RATE)
    return Bass(keep=keep, gain=now("EQ Low Gain") / 63.5 if now("EQ On/Off") else 0)


@effect("RV7000", turn=3)
def advanced_reverb(sound, seed=1):
    """The RV7000: the reverb, the EQ, the gate, and the mix of the dry and the wet sound.

    Args:
        sound: The Sound, which is changed in place.
        seed: The seed of the random numbers in the reverb. Defaults to 1.
    """
    dry = sound.copy()
    curve = None
    # The gate listens to the sound before the reverb, and opens and closes it after the EQ.
    if any(on for _, on in sound.follow(lambda now: now("Gate On/Off"))):
        curve = (ctypes.c_float * (sound.frames // BLOCK + 2))()
        sound.process(native.rv7000.gate_curve, gate, held(sound), curve)
    sound.process(native.rv7000.rv7000, lambda now: settings(now, sound.song.tempo, seed), curve)
    sound.process(native.half_racks.two_bands, equalizer)
    sound.process(native.rv7000.low_shelf, bass)
    if curve:
        for first, last in sound.stretches:
            native.mixing.follow_gain(sound.buffer, first, last, curve)
    sound.process(native.rv7000.balance, lambda now: Balance(**dry_wet(now("Dry/Wet"))), dry)
