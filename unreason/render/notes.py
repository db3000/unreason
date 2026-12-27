"""The notes that patterns and gates play, which are not in the sequencer.

The player works them out while it makes the sound. This is for those who want the notes, such as
midi.py. A pattern is the row of steps that a Redrum or a Matrix plays by itself, and a gate is a
CV cable that starts and ends notes, as from a Matrix.
"""

from ..devices import REDRUM
from ..music import TICKS_PER_BEAT
from ..song import Note, Track
from .cv import Signals
from .formulas import BLOCK, RATE
from .instruments import INSTRUMENTS
from .instruments.redrum import DRUMS, FIRST_KEY, Hit, Redrum

HIT_LENGTH = TICKS_PER_BEAT // 8  # as the step of a pattern does not say when a drum ends


def played_tracks(song):
    """A track for each device that patterns or gates play, with those notes only.

    The steps of a Redrum are where they belong. Notes from gates start and end on the blocks of
    the player, which are 1.5 milliseconds apart.

    Args:
        song: The Song.

    Returns:
        A list of Track, named after the device with "(patterns)" or "(gates)", and only for the
        parts that have notes.
    """
    frames = int(song.seconds(song.end) * RATE) // BLOCK * BLOCK  # whole blocks only
    signals = Signals(song, frames)
    tracks = []
    for device in list(song.devices.values()):
        if device.type == REDRUM:
            parts = drum_notes(Redrum(device, song, None, frames, signals))
        elif device.info.name in INSTRUMENTS or device.info.name == "Combinator":
            parts = {"gates": signals.gate_notes(device)}
        else:
            continue
        for part, notes in parts.items():
            if notes:
                tracks.append(Track(f"{device.name} ({part})", device, notes, []))
    return tracks


def drum_notes(redrum):
    """The notes of the patterns and of the gates of a Redrum, without drums that are silent.

    Args:
        redrum: The Redrum instrument for the device.

    Returns:
        A dictionary with the list of Note for "patterns" and for "gates". The key of a note is
        FIRST_KEY for drum 1, and one more for each drum after it.
    """
    samples = (redrum.device.patch or {}).get("samples") or [None] * len(DRUMS)

    # A drum counts if it has a sample, is not muted, and is soloed when any drum is.
    def heard(hit):
        return samples[hit.drum - 1] and redrum.audible(hit)

    patterns = []
    for hit in filter(heard, redrum.pattern_hits()):
        # The second hit of a flam comes a little after the step.
        late = redrum.song.ticks((hit.start - redrum.frame(hit.time)) / RATE)
        key = FIRST_KEY + hit.drum - 1
        patterns.append(Note(hit.time + late, key, hit.velocity, HIT_LENGTH))
    gates = [
        Note(note.start, FIRST_KEY + drum - 1, note.velocity, note.length)
        for drum in DRUMS
        for note in redrum.cv.hits(redrum.device, drum)
        if heard(Hit(0, drum, note.velocity, 0, note.start))
    ]
    return {"patterns": patterns, "gates": gates}
