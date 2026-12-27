"""Checks of the way that instruments hand notes to their voices."""

import unittest
from types import SimpleNamespace

from unreason.render.formulas import BLOCK, RATE
from unreason.render.instruments.keys import Keyboard, glide_keep
from unreason.render.instruments.nnxt import NNXT
from unreason.song import Note

from .rack import FRAMES, Rack, device, loudness
from .test_instruments import tone


def key_only(key, block):
    return key


class Slots(unittest.TestCase):
    # Three notes of which the second one starts and ends while the first is held.
    LINE = ((0, 60, 100, 100), (50, 64, 90, 30), (200, 62, 80, 10))

    def play(self, notes, slots, fading=0, pedal=0, **more):
        """The phrases of each slot as (start, key, length), in hundredths of a second.

        The pedal is the time at which a sustain pedal goes up that was down from the start.
        """
        notes = [Note(*note) for note in notes]
        self.slots = Keyboard(slots, lambda phrase, end: end + fading, **more).play(
            notes, lambda note: max(note.start + note.length, pedal)
        )
        return [[(p.start, p.key, p.length) for p in slot.phrases] for slot in self.slots]

    def test_legato(self):
        phrases = self.play(self.LINE, 1, legato=True)
        self.assertEqual(phrases, [[(0, 60, 100), (200, 62, 10)]])
        goals = [(turn.time, turn.key) for turn in self.slots[0].turns]
        self.assertEqual(goals, [(0, 60), (50, 64), (80, 60), (200, 62)])
        self.assertEqual([note.key for note in self.slots[0].phrases[0].moves], [64, 60])

    def test_retrigger(self):
        phrases = self.play(self.LINE, 1)
        self.assertEqual(phrases, [[(0, 60, 50), (50, 64, 30), (80, 60, 20), (200, 62, 10)]])
        self.assertEqual([phrase.stop for phrase in self.slots[0].phrases[:3]], [50, 80, 200])

    def test_sample_that_ends(self):
        """A slot whose sample is over is free again, although its key is still down."""
        notes = [Note(0, 60, 100, 100), Note(50, 64, 100, 50)]
        slots = Keyboard(2, lambda phrase, end: min(end, phrase.start + 20)).play(
            notes, lambda note: note.start + note.length
        )
        self.assertEqual([[p.key for p in slot.phrases] for slot in slots], [[60, 64], []])

    def test_first_silent_slot(self):
        notes = [(0, 60, 100, 10), (20, 61, 100, 10), (22, 62, 100, 10)]
        self.assertEqual(self.play(notes, 3), [[(0, 60, 10), (20, 61, 10)], [(22, 62, 10)], []])
        fading = [[(0, 60, 10)], [(20, 61, 10)], [(22, 62, 10)]]
        self.assertEqual(self.play(notes, 3, fading=50), fading)

    def test_stealing(self):
        """A note that was let go loses its voice first, and then the oldest one."""
        held, loose, late = (0, 60, 100, 100), (5, 61, 100, 5), (20, 62, 100, 10)
        self.assertEqual(self.play([held, loose, late], 2, fading=50)[1][1:], [(20, 62, 10)])
        both_held = [held, (5, 61, 100, 90), late]
        self.assertEqual(self.play(both_held, 2)[0], [(0, 60, 20), (20, 62, 10)])

    def test_legato_with_many_voices(self):
        """Only a note that takes the place of a held one goes on without a start."""
        notes = [(0, 60, 100, 100), (5, 61, 100, 90), (20, 62, 100, 10)]
        phrases = self.play(notes, 2, legato=True)
        self.assertEqual(phrases, [[(0, 60, 30)], [(5, 61, 90)]])
        self.assertEqual(self.slots[0].phrases[0].moves[0].key, 62)

    def test_pedal(self):
        self.assertEqual(self.play([(0, 60, 100, 10)], 1, pedal=40), [[(0, 60, 40)]])

    def test_glide(self):
        self.play(((0, 60, 100, 100), (50, 64, 90, 50)), 1, legato=True, slow=True)
        curve = (
            self.slots[0]
            .pitch(glide_keep(90), RATE, lambda time: time * RATE // 100, key_only)
            .cents
        )
        middle = RATE // 2 // BLOCK
        self.assertEqual(curve[middle - 1], 0)
        self.assertTrue(0 < curve[middle] < 0.1)
        self.assertAlmostEqual(curve[-1], 4, delta=0.6)

    def test_glide_of_each_voice(self):
        """With several voices, each one glides from the last note that it played itself."""
        notes = [(0, 60, 100, 10), (1, 72, 100, 10), (20, 62, 100, 10), (21, 74, 100, 10)]
        self.play(notes, 2, slow=True)
        starts = [
            slot.pitch(glide_keep(90), 64 * BLOCK, lambda time: time * BLOCK, key_only).cents
            for slot in self.slots
        ]
        self.assertAlmostEqual(starts[0][20], -2, delta=0.1)
        self.assertAlmostEqual(starts[1][21], -2, delta=0.1)


def zone(**changes):
    """A plain zone of an NN-XT for all keys, which plays a sample at its own pitch."""
    numbers = """
        Octave|Semitone|Fine tune|Sample tune|Pan|Spread|LFO 1 to pitch
        |LFO 1 to filter|LFO 1 to volume|LFO 2 to pitch|LFO 2 to pan|LFO 1 rate|LFO 2 rate
        |Mod envelope sustain|Mod envelope key to decay|Mod envelope to filter
        |Mod envelope to pitch|Amp envelope key to decay|Amp envelope gain|Amp envelope sustain
        |Filter on|Filter frequency|Filter resonance|Filter keyboard tracking|LFO 1 key sync
        |Sample start|Loop start|Fade in|Group|Output|Alternate|Low velocity"""
    out = {name.strip(): 0 for name in numbers.split("|")}
    for name in ("LFO 1 delay", "LFO 2 delay", "Mod envelope delay", "Amp envelope delay"):
        out[name] = -12000
    for stage in ("attack", "hold", "decay", "release"):
        out[f"Mod envelope {stage}"] = out[f"Amp envelope {stage}"] = -14400
    amounts = "filter frequency|mod envelope decay|LFO 1|filter resonance|volume|LFO 1 rate"
    six = dict.fromkeys(amounts.split("|"), 0)
    out["Modulation amount"] = out["Mod wheel on"] = out["External controller on"] = six
    five = "filter frequency", "mod envelope decay", "volume", "volume attack", "sample start"
    out["Velocity amount"] = dict.fromkeys(five, 0)
    out |= {
        "Low key": "C-2",
        "High key": "G8",
        "High velocity": 127,
        "Root key": "C3",
        "Sample end": FRAMES,
        "Loop end": FRAMES,
        "Play mode": "FW",
        "Fade out": 128,
        "LFO 1 waveform": "triangle",
        "LFO 1 mode": "free run",
        "Pitch bend range": 2,
        "Pitch keyboard tracking": 100,
        "Filter mode": "LP 12",
        "Spread mode": "key",
        "Sample": "tone",
    }
    return out | changes


class Groups(unittest.TestCase):
    def play(self, notes, *zones, **group):
        group = {"voices": 1, "key mode": "retrigger", "portamento": 0, "LFO 1 rate": 0} | group
        patch = {"zones": list(zones), "groups": [group]}
        sampler = device("NN-XT Sampler", notes, patch=patch)
        library = SimpleNamespace(sample=lambda _: tone(440))
        return NNXT(sampler, Rack(), library, FRAMES).play()["Output 1"][::2]

    def test_voices_are_keys(self):
        """A key that plays two zones takes one of the voices of its group, and not two."""
        note = [(0, 60, 100, 1)]
        once = loudness(self.play(note, zone()))
        self.assertGreater(once, 0.001)
        self.assertAlmostEqual(loudness(self.play(note, zone(), zone())) / once, 2, places=5)

    def test_legato(self):
        """The pitch goes to the next key while the sample plays on."""
        notes = [(0, 60, 100, 0.6), (0.5, 72, 100, 0.5)]
        sound = self.play(notes, zone(), **{"key mode": "legato"})

        def hertz(part):
            return sum(a < 0 <= b for a, b in zip(part, part[1:])) * RATE / len(part)

        self.assertAlmostEqual(hertz(sound[4000:20000]), 440, delta=5)
        self.assertAlmostEqual(hertz(sound[24000:30000]), 880, delta=10)


if __name__ == "__main__":
    unittest.main()
