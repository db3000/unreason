"""Checks of the cables that carry control signals."""

import ctypes
import math
import unittest
from itertools import groupby, pairwise

from unreason.render.buffers import audio_buffer, curve
from unreason.render.cv import Signals
from unreason.render.formulas import BLOCK, RATE
from unreason.render.instruments.voice import Curves, Voice, play
from unreason.render.knobs import Knobs
from unreason.render.mixer import Mixer
from unreason.render.parts import Envelope
from unreason.samples import Sample

from .rack import FRAMES, SECOND, Rack, device

SIXTEENTH = 0.125  # seconds, at 120 beats per minute


def matrix(**settings):
    pattern = {
        "steps": 4,
        "resolution": "1/16",
        "shuffle": False,
        "curve": [0, 127, 64, 32] + [0] * 28,
        "notes": ["C3", "C3", "E3", "G3"] + ["C3"] * 28,
        "gate": [100, 100, 0, 50] + [0] * 28,
        "tie": "1000" + "0" * 28,
    }
    return device("Matrix", state={"patterns": {"A1": pattern}}, **settings)


def signals(*cables):
    """The signals of a rack with these cables, each with a source, a jack, a target and a jack."""
    devices = {id(end): end for cable in cables for end in (cable[0], cable[2])}
    cv = Signals(Rack(*devices.values(), cv=cables), FRAMES)
    cv.connect()
    return cv


def runs(signal):
    """The values of a signal and how many sixteenths each lasts, without the last part."""
    lengths = [(value, len(list(group)) * BLOCK / RATE) for value, group in groupby(signal)]
    return [(round(value * 127), round(length / SIXTEENTH, 1)) for value, length in lengths][:-1]


class Cables(unittest.TestCase):
    def test_matrix(self):
        source = matrix()
        cv = signals((source, "Gate", device("Spider CV"), "Split A Input"))
        # A tie holds the gate until the next step, and the others last for half of one.
        gate = [(100, 1.5), (0, 1.5), (50, 0.5), (0, 0.5)]
        self.assertEqual(runs(cv.out_of(source, "Gate"))[:4], gate)
        self.assertEqual(runs(cv.out_of(source, "Curve CV"))[:3], [(0, 1), (127, 1), (64, 1)])
        self.assertEqual(max(cv.out_of(matrix(Pattern_Enable=0), "Gate")), 0)

    def test_bipolar_curve(self):
        source = matrix(**{"Unipolar/Bipolar Curve": 1})
        cv = signals((source, "Curve CV", device("Spider CV"), "Split A Input"))
        self.assertEqual(runs(cv.out_of(source, "Curve CV"))[:2], [(-127, 1), (127, 1)])

    def test_notes(self):
        source, target = matrix(), device("NN19 Sampler")
        signals(
            (source, "Gate", target, "Mono Gate Input"),
            (source, "Note CV", target, "Mono CV Input"),
        )
        notes = [(note.key, note.velocity) for note in target.notes[:3]]
        self.assertEqual([key for key, _ in notes], [60, 67, 60])
        self.assertTrue(all(abs(v - gate) <= 1 for (_, v), gate in zip(notes, (100, 50, 100))))

    def test_drum_gate(self):
        drums = device("Redrum", [(0, 36, 100, 0.1), (0.5, 36, 50, 0.1)])
        target = device("NN19 Sampler")
        signals((drums, "Gate Out 1", target, "Mono Gate Input"))
        notes = [(note.key, round(note.start / SECOND, 2)) for note in target.notes]
        self.assertEqual(notes, [(64, 0), (64, 0.5)])

    def test_spider(self):
        source = matrix()
        hub = device("Spider CV", trims={"Merge Input 1": 127, "Merge Input 2": 0})
        cv = signals(
            (source, "Curve CV", hub, "Split A Input"),
            (source, "Curve CV", hub, "Merge Input 1"),
            (source, "Gate", hub, "Merge Input 2"),
        )
        curve = runs(cv.out_of(source, "Curve CV"))
        self.assertEqual(runs(cv.out_of(hub, "Merge Output")), curve)
        self.assertEqual(runs(cv.out_of(hub, "Split A Output 2")), curve)
        upside_down = [(-value, length) for value, length in curve]
        self.assertEqual(runs(cv.out_of(hub, "Split A Output 4/Inv")), upside_down)

    def test_lfo(self):
        """The LFO of a device goes on all the time, here twice in a second."""
        synth = device("SubTractor", **{"LFO1 Rate": 57})
        cv = signals((synth, "LFO1 Modulation Output", device("Spider CV"), "Split A Input"))
        wave = cv.out_of(synth, "LFO1 Modulation Output")
        self.assertAlmostEqual(max(wave), 1, places=1)
        self.assertAlmostEqual(min(wave), -1, places=1)
        self.assertEqual(sum(a < 0 <= b for a, b in pairwise(wave)), 2)

    def test_envelope_output(self):
        """The envelope of the filter is that of the last note, and falls after its end."""
        knobs = {"Filter Env Sustain": 127, "Filter Env Attack": 0, "Filter Env Release": 40}
        knobs["Amp Env Release"] = 100  # as the envelope stops with the sound of the note
        synth = device("SubTractor", [(0.5, 60, 100, 0.25)], **knobs)
        jack = "Filter Env Modulation Output (Mono)"
        out = signals((synth, jack, device("Spider CV"), "Split A Input")).out_of(synth, jack)
        values = [round(out[int(time * RATE) // BLOCK], 2) for time in (0.4, 0.6, 0.7, 0.95)]
        self.assertEqual(values[:3], [0, 1, 1])
        self.assertLess(values[3], 0.1)

    def test_order_of_notes(self):
        """An envelope at an output starts with the notes that its own device gets from a cable."""
        source, last = matrix(), device("NN19 Sampler")
        knobs = {"Filter Env Attack": 0, "Filter Env Decay": 0, "Filter Env Sustain": 0}
        synth = device("SubTractor", **knobs)
        jack = "Filter Env Modulation Output (Mono)"
        rack = Rack(
            last,
            synth,
            source,
            cv=[(source, "Gate", synth, "Mono Gate Input"), (synth, jack, last, "Mono Gate Input")],
        )
        Signals(rack, FRAMES).connect()
        starts = [round(note.start / SECOND / SIXTEENTH) for note in last.notes]
        self.assertEqual(starts, [0, 3, 4, 7])

    def test_rotary(self):
        """A signal is added to a rotary, also after automation has turned it."""
        source = device("Matrix", state=matrix().state)
        source.state["patterns"]["A1"]["curve"] = [127] * 32
        moves = {"Rotary 1": [(0.5, 120)]}
        route = {"target": 1000, "minimum": 0, "maximum": 127}
        mixer = device("Line Mixer 6:2")
        item = {
            "device": 2,
            "receives_notes": False,
            "rotaries": [route],
            "buttons": [],
            "others": [],
        }
        combinator = device(
            "Combinator",
            moves=moves,
            patch={"devices": [item]},
            trims={"Rotary 1 CV In": 64},
            Rotary_1=100,
        )
        cables = [(source, "Curve CV", combinator, "Rotary 1 CV In")]
        Signals(Rack(combinator, mixer, source, cv=cables), FRAMES).connect()
        values = [mixer.at("Master Level", time * SECOND) for time in (0, 0.4, 0.6, 0.9)]
        self.assertEqual(values, [127] * 4)

    def test_loop(self):
        """A Spider that is connected to itself has no signal."""
        hub = device("Spider CV")
        cv = signals((hub, "Split A Output 1", hub, "Split A Input"))
        self.assertIsNone(cv.out_of(hub, "Split A Output 1"))


class Gates(unittest.TestCase):
    def play(self, gate):
        """How loud a note of a second is in each tenth of it, with a gate for its level."""
        steady = (ctypes.c_int32 * FRAMES)(*[1 << 22] * FRAMES)
        voice = Voice(
            end=FRAMES,
            stop=math.inf,
            channels=1,
            last=FRAMES,
            rate=RATE,
            gain=1,
            filter=-1,
            amp=Envelope(0, 0, 0, math.inf, 1, 0.001),
        )
        out = audio_buffer(FRAMES)
        play([voice], Sample(steady, FRAMES, 1, RATE), out, FRAMES, Curves(amp_gate=gate))
        return "".join(
            "x" if abs(out[2 * (k * RATE // 10 + 2205)]) > 0.1 else "." for k in range(10)
        )

    def gate(self, *points):
        return curve([(int(time * RATE), value) for time, value in points], FRAMES)

    def test_envelope(self):
        self.assertEqual(self.play(None), "xxxxxxxxxx")
        gate = self.gate((0, 0), (0.2, 1), (0.4, 0), (0.7, 0.5), (0.8, 0))
        self.assertEqual(self.play(gate), "..xx...x..")

    def test_closed_gate(self):
        self.assertEqual(self.play(self.gate((0, 0))), "..........")


class MixerInputs(unittest.TestCase):
    def test_pan(self):
        """A full signal moves the sound to one side with the trim at its highest."""
        curve = device("Matrix", state=matrix().state, **{"Unipolar/Bipolar Curve": 0})
        curve.state["patterns"]["A1"]["curve"] = [127] * 32
        mixer = device("Mixer 14:2", trims={"Channel 1 Pan CV": 127})
        cv = signals((curve, "Curve CV", mixer, "Channel 1 Pan CV"))
        out = Mixer(Knobs(mixer, cv.song, FRAMES, cv), [1])
        buffer = audio_buffer(FRAMES)
        buffer[:] = [0.5] * len(buffer)
        out.add(1, buffer, False)
        sound = out.finish()
        self.assertLess(abs(sound[2 * FRAMES - 2]), 0.001)
        self.assertAlmostEqual(sound[2 * FRAMES - 1], 1, places=2)


if __name__ == "__main__":
    unittest.main()
