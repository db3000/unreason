"""The voice that plays one note, in the form that native/sampler.pyx takes.

A voice is a sample player with a filter, two envelopes and two LFOs, shared by the NN-XT, NN-19,
Dr. REX and Redrum. Its settings come as rows, one for each moment at which they are worked out.
"""

import math
from collections.abc import Callable
from typing import NamedTuple

from ... import native
from ...native import settings
from ...song import Note
from ..formulas import BLOCK, RATE, frame_at
from ..parts import PAIR  # with the Envelope and Lfo that Voice holds

SILENT = 0.001
CUT_TIME = 0.004  # seconds to a quarter, for a note whose voice is taken away
PLAY_MODES = ("FW", "FW-LOOP", "FW-BW", "FW-SUS", "BW")

Voice = settings("sampler", "Voice")


class Curves(NamedTuple):
    """What moves while a note sounds, with a number for every block of the song, or None.

    Attributes:
        cutoff: Added to the cutoff of the voice.
        resonance: Added to its resonance.
        cents: Added to its pitch.
        level: Times its level.
        amp_gate: A gate that starts the level envelope.
        mod_gate: A gate that starts the mod envelope.
    """

    cutoff: object = None  # added to the cutoff of the voice
    resonance: object = None  # added to its resonance
    cents: object = None  # added to its pitch
    level: object = None  # times its level
    amp_gate: object = None  # a gate that starts the level envelope
    mod_gate: object = None  # a gate that starts the mod envelope


class Reading(NamedTuple):
    """What the settings of a voice are worked out from, at one moment while it sounds.

    Attributes:
        note: The note whose key and velocity count.
        frame: The frame from which on the settings count.
        fresh: Whether the note starts here.
        knob: The function that reads the knobs and the inputs.
    """

    note: Note  # its key and velocity count
    frame: int  # from where on the settings count
    fresh: bool  # whether the note starts here
    knob: Callable  # reads the knobs and the inputs


def readings(phrase, knobs, changes, last):
    """The moments when the settings of a voice are worked out.

    The settings are worked out at each of its notes, and in those of the changes that come before
    the last frame. The changes are the blocks in which a knob or an input has moved.

    Args:
        phrase: The Phrase that the voice plays.
        knobs: The Knobs of the device.
        changes: The blocks in which a knob or an input has moved, in order.
        last: The frame after which nothing more is worked out.

    Returns:
        A list of Readings in time order.
    """
    song = knobs.song
    starts = [(frame_at(song.seconds(note.start)) // BLOCK, note) for note in phrase.notes]
    # What a knob does counts before a note that starts in the same block.
    moments = [(block, 1, note, knobs.reader(block, note.start)) for block, note in starts]
    for block in knobs.between(changes, starts[0][0], last / BLOCK):
        note = next(note for start, note in reversed(starts) if start <= block)
        moments.append((block, 0, note, knobs.after(block)))
    moments.sort(key=lambda moment: moment[:2])
    return [Reading(note, block * BLOCK, bool(new), knob) for block, new, note, knob in moments]


def fade_time(envelope, length):
    """Seconds until a note is silent after its end, for its level envelope and its length.

    Args:
        envelope: The level Envelope of the voice, in seconds.
        length: The seconds from the start of the note to its end.

    Returns:
        The seconds of the release until the level is below SILENT, or 0 if it is already.
    """
    # The level where the note ends: on its way up, or on its way down to the sustain, where the
    # rest falls to a quarter in each decay time. The release falls to a quarter in its time too.
    length -= envelope.delay
    if length < envelope.attack:
        level = max(length, 0) / envelope.attack
    else:
        falling = length - envelope.attack - envelope.hold
        left = 0.25 ** (max(falling, 0) / envelope.decay) if envelope.decay else 0
        level = envelope.sustain + (1 - envelope.sustain) * left
    return envelope.release * math.log(level / SILENT, 4) if level > SILENT else 0


def run_out(voice, moves=()):
    """Seconds until a sample is over that is played without a loop, or infinity.

    The moves are pairs of the seconds after the start and the cents from then on.

    Args:
        voice: The Voice, which counts only in the modes FW and BW.
        moves: Pairs of the seconds after the start and the cents from then on.

    Returns:
        The seconds, at the end of the block in which the sample runs out, or infinity in a
        mode with a loop.
    """
    if PLAY_MODES[int(voice.mode)] not in ("FW", "BW"):
        return math.inf
    left = max(voice.last - voice.first - 6, 0)  # as a block only begins if six frames are left
    time, cents = 0, voice.cents
    # Follow the pitch through the moves until the frames that are left are used up.
    for later, goal in (*moves, (math.inf, 0)):
        speed = 2 ** (cents / 1200) * voice.rate
        if (later - time) * speed > left:
            break
        left -= (later - time) * speed
        time, cents = later, goal
    return ((time + left / speed) * RATE // BLOCK + 1) * BLOCK / RATE


def rows(voices):
    """The settings of a voice as the Cython code takes them, one after the other.

    A row that changes nothing is left out.

    Args:
        voices: The Voices, in the order of their starts.

    Returns:
        A ctypes array of the rows that are kept, and one more at the end whose start is
        infinity, which is never reached.
    """
    start = type(voices[0]).start.size  # the first field, which always differs
    kept = voices[:1]
    for voice in voices[1:]:
        if bytes(voice)[start:] != bytes(kept[-1])[start:]:
            kept.append(voice)
    voices = kept
    table = (type(voices[0]) * (len(voices) + 1))(*voices)
    table[len(voices)].start = math.inf
    return table


def play(voices, sample, out, frames, moves=None, gains=None):
    """Add a phrase to a Stereo, with the settings of its voice in order.

    The moves are Curves. The gains are a PAIR that phrases of the same slot share.

    Args:
        voices: The Voices of the phrase, in the order of their starts.
        sample: The Sample that it plays.
        out: The Stereo that the sound is added to.
        frames: The frame up to which it is played.
        moves: The Curves of the phrase, or None.
        gains: The gains of both sides, which a later phrase goes on from, or None.
    """
    moves = moves or Curves()
    gains = gains or PAIR()
    native.sampler.play_note(
        rows(voices), sample.audio, gains, out, frames, RATE, **moves._asdict()
    )
