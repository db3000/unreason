"""The BV512, a vocoder that can also be used as an equalizer.

A vocoder puts the changing tone of one sound, the modulator (often a voice), on another, the
carrier: both are split into the same bands of frequency, and each band of the carrier gets the
level of that band of the modulator. As an equalizer, the BV512 only sets the level of each band of
the carrier with its Band Level knobs. The work on the sound is in native/vocoder.pyx.
"""

import math

from ... import native
from ...native import settings, stereo
from ..formulas import BLOCK, RATE, attack_time, frame_at, level
from .base import dry_wet, effect

BANDS = 32
JACKS = 16
FIRST_KEY = 36  # plays the lowest band
SIZE = 1024  # frames in a transform

Vocoder, Press = settings("vocoder", "Vocoder"), settings("vocoder", "Press")
SPLITTER = ("b1", "b2", "c1", "c2", "gain")  # the numbers of the two resonators of a band

# In the order of the Band Count knob: the bands, and how much each one leaves of the way to
# the next one.
COUNTS = ((4, 0.4), (8, 0.66), (16, 0.825), (32, 0.91), (32, 0.91))
TRANSFORM = 4  # the position of the knob for 512 bands
TOP = 11000  # Hz, of the highest band
TOP_EDGE = 9760  # Hz, where the highest band begins in a transform


def resonators(turn, share, width):
    """Two resonators next to each other, for a frequency given as a part of the sample rate.

    Args:
        turn: The frequency of the first resonator, as a part of the sample rate.
        share: The frequency of the second one, as a part of the first one's.
        width: The width of each resonator, as a part of its frequency.

    Returns:
        A list of the two feedback numbers of the first resonator and then of the second, as
        b1, b2, c1 and c2 of a Splitters.
    """
    out = []
    for place in (turn, share * turn):
        out += [
            2 * math.exp(-math.pi * place * width) * math.cos(2 * math.pi * place),
            math.exp(-2 * math.pi * place * width),
        ]
    return out


def set_band(splitters, band, numbers):
    """Put the numbers of the resonators of a band into Splitters.

    Args:
        splitters: The Splitters, the one that the sound goes into or that it comes out of.
        band: The number of the band, from 0.
        numbers: The numbers in the order of SPLITTER: b1, b2, c1, c2 and the gain.
    """
    for name, number in zip(SPLITTER, numbers):
        getattr(splitters, name)[band] = number


def pace(value):
    """How much of the way a level goes to its goal in a block.

    Args:
        value: The Attack or Decay knob, divided down as the caller does.

    Returns:
        A part of the way, from 0 to 1.
    """
    return min(BLOCK / RATE / attack_time(value + 2) / 2, 1)


@effect("BV512 Vocoder", turn=4)
def vocoder(sound):
    """Play the BV512 on a Sound, the carrier, with the sound of its Modulator Input.

    Args:
        sound: The Sound of the carrier, which is changed in place.
    """

    def settings(now):
        kind, equalizer = now("Band Count"), now("Vocoder/Equalizer")
        bands, share = COUNTS[kind]
        apart = 1 - share
        step = (share + 0.15 * apart) ** 2
        shift = 2 ** (now("Shift") / 63.5 + now("Shift CV"))  # about an octave at either end
        emphasis = 0 if equalizer else 0.03 * level(now("HF Emphasis"))
        out = Vocoder(
            transform=kind == TRANSFORM,
            bands=bands,
            equalizer=equalizer,
            hold=now("Hold") or now("Hold Input") > 1 / 127,
            attack=pace(now("Attack") // 4),
            decay=pace(now("Decay") // 2),
            shift=1 / shift,
            edge=SIZE * TOP_EDGE / RATE,
            **dry_wet(now("Dry/Wet")),
        )
        for below in range(bands):  # from the highest band down
            band = bands - 1 - below
            hertz = TOP * step**below
            bright = max(hertz - 100, 0) * emphasis + 2.5
            out.gains[band] = bright * level(now(f"Band Level {band + 1}"))
            out.gains[band] *= 1.2 if kind == TRANSFORM else 1
            high = resonators(hertz / RATE, share, apart / 1.6)
            moved = resonators(hertz / RATE * shift, share, apart / 1.6)
            gain = 0.016 / bands * step ** (-below / 2)
            set_band(out.into, band, [*high, (1 - high[0] + high[1]) * gain])
            set_band(out.out, band, [*moved, (1 - moved[0] + moved[1]) * apart**2])
        return out

    # Without a modulator the vocoder hears silence. The jacks are the CV of the band levels.
    modulator = sound.outside.get("Modulator Input") or stereo(frames=sound.frames)
    jacks = [sound.knobs.untrimmed(f"Band {k} CV In") for k in range(1, JACKS + 1)]
    levels = [sound.controls.get(f"Band {k} CV Out") for k in range(1, JACKS + 1)]
    sound.process(native.vocoder.vocoder, settings, modulator, jacks, levels, presses(sound))


def presses(sound):
    """The keys that play the bands, as a table.

    A note from FIRST_KEY up plays a band, from the lowest one; other notes are left out.

    Args:
        sound: The Sound of the vocoder, whose device has the notes.

    Returns:
        A ctypes array of Press, with a press at the start of each note and a let-go (an amount
        of 0) at its end, in time order, a let-go before a press in the same frame.
    """
    seconds, found = sound.song.seconds, []
    for note in sound.device.notes:
        band = note.key - FIRST_KEY
        if 0 <= band < BANDS:
            found.append((frame_at(seconds(note.start)), band, 0.016 * note.velocity))
            found.append((frame_at(seconds(note.start + note.length)), band, 0))
    found.sort(key=lambda press: (press[0], press[2]))
    return (Press * len(found))(*found)
