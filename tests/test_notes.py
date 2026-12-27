"""Checks of the notes that patterns and gates play."""

import unittest

from unreason.midi import Converter, to_midi
from unreason.music import TICKS_PER_BEAT
from unreason.render.notes import played_tracks

from .rack import Rack, device

STEP = TICKS_PER_BEAT // 4
BLOCK_TICKS = 45  # a little more than a block at 120 beats per minute


def notes(track):
    return [(note.start, note.key, note.velocity) for note in track.notes]


def redrum(drums, empty=(), **settings):
    """A Redrum that plays a pattern of 16 steps, which is a whole song of the Rack."""
    pattern = {"steps": 16, "resolution": "1/16", "shuffle": False, "drums": drums}
    samples = [None if drum in empty else {"in_refill": False} for drum in range(1, 11)]
    patch, state = {"samples": samples}, {"patterns": {"A1": pattern}}
    out = device("Redrum", patch=patch, state=state, **settings)
    out.name = "Drums"
    return out


def matrix(notes, gates, tie=""):
    """A Matrix with a pattern of eight steps."""
    pattern = {"steps": 8, "resolution": "1/16", "shuffle": False, "tie": tie}
    pattern |= {"notes": notes, "gate": gates, "curve": [0] * 8}
    return device("Matrix", state={"patterns": {"A1": pattern}})


class Notes(unittest.TestCase):
    def test_drum_pattern(self):
        """The steps are exact, and muted and empty drums are left out."""
        drums = {
            1: {"hits": "3...1..."},
            2: {"hits": "2222"},
            3: {"hits": "2222"},
            4: {"hits": "..2.", "flam": "..1."},
        }
        (track,) = played_tracks(Rack(redrum(drums, empty=(3,), Drum_2_Mute=1, Flam_Amount=64)))
        self.assertEqual(track.name, "Drums (patterns)")
        found = sorted(notes(track))
        self.assertEqual(found[0], (0, 36, 127))
        self.assertEqual(found[1], (2 * STEP, 39, 80))
        start, key, velocity = found[2]  # the second hit of the flam, 40 milliseconds later
        self.assertEqual((key, velocity), (39, 80))
        self.assertAlmostEqual(start, 2 * STEP + 0.04 * 2 * TICKS_PER_BEAT, delta=BLOCK_TICKS)
        self.assertEqual(found[3:], [(4 * STEP, 36, 30)])

    def test_matrix(self):
        """A Matrix plays a synthesizer through its cables, and a tie holds a note."""
        source = matrix(["C3", "D3", "E3", *["C3"] * 5], [100, 0, 80, 0, 0, 0, 0, 0], tie="..1")
        synth = device("SubTractor")
        cables = [
            (source, "Gate", synth, "Mono Gate Input"),
            (source, "Note CV", synth, "Mono CV Input"),
        ]
        (track,) = played_tracks(Rack(source, synth, cv=cables))
        self.assertIs(track.device, synth)
        expected = [(0, 60, 100, STEP / 2), (2 * STEP, 64, 80, STEP)]
        self.assertEqual(len(track.notes), len(expected))
        for note, (start, key, velocity, length) in zip(track.notes, expected):
            self.assertEqual((note.key, note.velocity), (key, velocity))
            self.assertAlmostEqual(note.start, start, delta=BLOCK_TICKS)
            self.assertAlmostEqual(note.length, length, delta=BLOCK_TICKS)

    def test_drum_plays_synth(self):
        """The gate output of a drum plays another device."""
        drums, synth = redrum({1: {"hits": "3...3..."}}), device("SubTractor")
        rack = Rack(drums, synth, cv=[(drums, "Gate Out 1", synth, "Mono Gate Input")])
        tracks = {track.device.info.name: track for track in played_tracks(rack)}
        self.assertEqual([n.velocity for n in tracks["SubTractor"].notes], [127, 127])
        self.assertEqual(len(tracks["Redrum"].notes), 2)

    def test_channels(self):
        """All tracks of a device share a channel, which gets its instrument once."""
        source = matrix(["C3"] * 8, [100, 0] * 4)
        synth, other = (device("SubTractor", [(0, 60, 100, 0.5)]) for _ in range(2))
        rack = Rack(source, synth, other, cv=[(source, "Gate", synth, "Mono Gate Input")])
        rack.tracks = [*synth.tracks, *other.tracks]
        converter = Converter(rack)
        used, programs = [], 0
        for track in converter.tracks:
            messages = [message for _, _, message in converter.track(track)]
            used.append({m.channel for m in messages if not m.is_meta})
            programs += sum(m.type == "program_change" for m in messages)
        self.assertEqual(used, [{0}, {1}, {0}])
        self.assertEqual(programs, 2)

    def test_midi(self):
        """The MIDI file has the tracks, and says what is missing."""
        source, synth = matrix(["C3"] * 8, [100, 0] * 4), device("SubTractor")
        rack = Rack(source, synth, cv=[(source, "Gate", synth, "Mono Gate Input")])
        rack.about = {}
        rack.info |= {"beat_unit": 4, "beats_per_bar": 4}
        data, left_out = to_midi(rack, "Song")
        self.assertEqual(int.from_bytes(data[10:12], "big"), 2)
        self.assertEqual(left_out, [])
        rack.cables[0].input = "Filter1 Cutoff Modulation Input"
        self.assertEqual(to_midi(rack, "Song")[1], ["what CV cables control besides notes"])


if __name__ == "__main__":
    unittest.main()
