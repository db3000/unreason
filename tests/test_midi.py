"""The MIDI file must hold every note of the song, at its place."""

import io
import unittest

import mido

from unreason.devices import DR_REX, REDRUM
from unreason.files import read_song
from unreason.midi import to_midi
from unreason.song import Song

from .songs import keys, songs


def read_notes(data):
    """The notes of each track of a MIDI file, as (start, key, velocity) and total length."""
    tracks = []
    for track in mido.MidiFile(file=io.BytesIO(data)).tracks:
        now, playing, notes, total = 0, {}, [], 0
        for message in track:
            now += message.time
            if message.type == "note_on":
                playing.setdefault(message.note, []).append(now)
                notes.append((now, message.note, message.velocity))
            elif message.type == "note_off":
                total += now - playing[message.note].pop(0)
        tracks.append((sorted(notes), total))
    return tracks


@unittest.skipUnless(keys(), "needs UNREASON_CD")
class Midi(unittest.TestCase):
    def test_every_note(self):
        """For drums only the times are compared, as their keys are guessed."""
        for path in songs(".rns", ".rps"):
            song = Song(read_song(path, keys()))
            data, _ = to_midi(song, "test")
            for track, (found, _) in zip(song.tracks, read_notes(data)[1:]):
                notes = [(round(n.start / 16), n.key, max(n.velocity, 1)) for n in track.notes]
                if track.device and track.device.type in (DR_REX, REDRUM):
                    notes, found = [n[0] for n in notes], [n[0] for n in found]
                with self.subTest(path, track=track.name):
                    self.assertEqual(sorted(found), sorted(notes))


if __name__ == "__main__":
    unittest.main()
