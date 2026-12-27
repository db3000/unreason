"""Checks of the instruments that play without ReFills."""

import ctypes
import math
import struct
import unittest
from collections import defaultdict
from itertools import pairwise
from types import SimpleNamespace

from unreason import native
from unreason.graintables import RANGES, Grains, Range
from unreason.render.buffers import audio_buffer
from unreason.render.formulas import BLOCK, RATE, frame_at
from unreason.render.instruments.malstrom import Malstrom
from unreason.render.instruments.nnxt import NNXT
from unreason.render.instruments.redrum import Redrum
from unreason.render.instruments.subtractor import SubTractor, harmonics, waveform
from unreason.render.instruments.voice import PLAY_MODES, Voice, play
from unreason.render.parts import FILTERS, Envelope
from unreason.rex import Slice, find_slices
from unreason.rex import equalizer as loop_equalizer
from unreason.samples import Sample

from .rack import Rack, device, loudness

FRAMES = RATE


def tone(hertz):
    audio = (ctypes.c_int32 * FRAMES)(
        *(int(math.sin(2 * math.pi * hertz * i / RATE) * 4000000) for i in range(FRAMES))
    )
    return Sample(audio, FRAMES, 1, RATE)


def play_tone(hertz, cents=0, **settings):
    voice = Voice(
        start=0,
        end=FRAMES,
        stop=math.inf,
        channels=1,
        first=0,
        last=FRAMES,
        cents=cents,
        rate=RATE,
        smooth=1,
        gain=1,
        amp=Envelope(0, 0, 0, math.inf, 1, 0),
        **{"filter": -1, **settings},
    )
    out = audio_buffer(FRAMES)
    play([voice], tone(hertz), out, FRAMES)
    return out[4000:24000:2]


def crossings(sound):
    return sum(a < 0 <= b for a, b in pairwise(sound)) * RATE / len(sound)


class Sampler(unittest.TestCase):
    def test_pitch(self):
        for cents, hertz in ((-1200, 500), (0, 1000), (700, 1498)):
            self.assertAlmostEqual(crossings(play_tone(1000, cents)), hertz, delta=5)

    def test_filters(self):
        plain = loudness(play_tone(440))
        middle = 1023 - 96 * math.log2(17640 / 440)  # the table step for 440 Hz
        for name, low, high in (("LP 24", 0.9, 0.01), ("LP 12", 0.9, 0.1), ("HP 12", 0.01, 0.9)):
            with self.subTest(name):
                kind = FILTERS.index(name)
                under = loudness(play_tone(440, filter=kind, cutoff=middle + 384)) / plain
                over = loudness(play_tone(440, filter=kind, cutoff=middle - 384)) / plain
                self.assertTrue((under > low) if low > 0.5 else (under < low), under)
                self.assertTrue((over > high) if high > 0.5 else (over < high), over)

    def test_loops(self):
        source = (ctypes.c_int32 * 10)(*[i << 20 for i in range(10)])
        order = {"FW-LOOP": [5, 6, 7, 5, 6, 7], "FW-BW": [5, 6, 7, 7, 6, 5]}
        for mode, expected in order.items():
            with self.subTest(mode):
                voice = Voice(
                    end=FRAMES,
                    stop=math.inf,
                    channels=1,
                    mode=PLAY_MODES.index(mode),
                    last=10,
                    loop_start=5,
                    loop_end=8,
                    rate=RATE,
                    sudden=1,
                    gain=8,
                    amp=Envelope(0, 0, 0, math.inf, 1, 0),
                    filter=-1,
                )
                out = audio_buffer(20)
                play([voice], Sample(source, 10, 1, RATE), out, 20)
                self.assertEqual([round(v) for v in out[10:22:2]], expected)


class Loops(unittest.TestCase):
    def render(self, attack=0, decay=1, tail=0, **shaper):
        frames = 4000
        source = (ctypes.c_int32 * frames)(*[1000] * frames)
        out = (ctypes.c_float * (frames + tail))()
        shape = Slice(gain=1, attack=attack, decay=decay, tail=tail, **shaper)
        native.rexloop.render_slice(source, 1, shape, out)
        return out

    def test_envelope(self):
        self.assertEqual(self.render()[2000], 1000)
        self.assertAlmostEqual(self.render(attack=0.1)[320], 500, delta=15)
        self.assertAlmostEqual(self.render(decay=0.5)[128], 250, delta=30)

    def test_shaper(self):
        """The transient shaper makes the start louder, and lets go with its own attack."""
        shaper = {"shaped": 1, "threshold": 0.2, "ratio": 1, "shaper_attack": 0.1}
        out = self.render(shaper_decay=1, **shaper)
        self.assertAlmostEqual(out[0], 1000 / 0.401, delta=20)
        self.assertAlmostEqual(out[2000], 1000 / 2.001, delta=5)

    def test_tail_fades_out(self):
        out = self.render(tail=2000)
        self.assertEqual(out[3000], 1000)
        self.assertGreater(out[4000], out[5000])
        self.assertLess(out[5990], 20)

    def test_slices(self):
        entries = [(10, 40, 0, 0), (30, 1, 0, 0), (50, 30, 0, 4), (80, 20, 0, 0), (100, 9, 0, 0)]
        self.assertEqual(
            find_slices(entries, 0, 100, False), [(0, 10), (10, 40), (50, 30), (80, 20)]
        )
        self.assertEqual(find_slices(entries, 10, 100, True), [(10, 40), (80, 20)])

    def test_equalizer(self):
        flat = loop_equalizer(
            struct.pack(">BHHhHHhHH", 1, 15, 100, 0, 1000, 2500, 0, 1000, 20000), RATE
        )
        self.assertEqual(list(flat.band_gain), [0, 0])
        self.assertIsNone(loop_equalizer(bytes(17), RATE))


class Moving(unittest.TestCase):
    """Knobs that turn while a note sounds."""

    def play(self, moves=None, **settings):
        synth = device("SubTractor", [(0, 60, 100, 1)], moves, **settings)
        sound = SubTractor(synth, Rack(synth), None, FRAMES).play()[::2]
        return sound[: FRAMES // 3], sound[FRAMES * 2 // 3 :]

    def test_level(self):
        before, after = self.play({"Master Level": [(0.5, 0)]})
        self.assertGreater(loudness(before), 0.001)
        self.assertLess(loudness(after), loudness(before) / 100)

    def test_pitch(self):
        before, after = self.play({"Osc1 Octave": [(0.5, 5)]})
        self.assertAlmostEqual(crossings(after) / crossings(before), 2, delta=0.05)

    def test_wheel(self):
        """The wheel bends notes that sound and those that start while it is turned."""
        plain, _ = self.play()
        bent, _ = self.play(**{"Pitch Bend Wheel": 8191, "Pitch Bend Range": 12})
        self.assertAlmostEqual(crossings(bent) / crossings(plain), 2, delta=0.05)
        before, after = self.play({"Pitch Bend Wheel": [(0.4, 8191)]}, Pitch_Bend_Range=12)
        self.assertAlmostEqual(crossings(after) / crossings(before), 2, delta=0.05)


class Zones(unittest.TestCase):
    """The NN-XT with a sample of its own."""

    ZONE = {
        "Alternate": False,
        "Group": 0,
        "Output": 0,
        "Sample": 1,
        "Play mode": "FW",
        "Spread mode": "key",
        "Filter mode": "LP 12",
        "Filter on": False,
        "Low key": "C-2",
        "High key": "G8",
        "Root key": "A3",
        "Low velocity": 1,
        "High velocity": 127,
        "Fade in": 0,
        "Fade out": 128,
        "LFO 1 key sync": True,
        "LFO 1 waveform": "triangle",
        "LFO 1 mode": "free run",
        "Pitch keyboard tracking": 100,
        "Pitch bend range": 2,
        "Sample end": FRAMES,
        "Loop end": FRAMES,
        "Filter frequency": 14100,
        "Amp envelope release": -7271,
    }
    SIX = "filter frequency", "mod envelope decay", "LFO 1", "filter resonance", "volume"

    def zone(self, **changes):
        stages = ("delay", "attack", "hold", "decay")
        silent = {f"{e} envelope {s}": -14400 for e in ("Amp", "Mod") for s in stages}
        silent |= {"LFO 1 delay": -14400, "LFO 2 delay": -14400}
        zeros = defaultdict(int, silent | self.ZONE)
        for name in ("Modulation amount", "Mod wheel on", "External controller on"):
            zeros[name] = defaultdict(int, dict.fromkeys((*self.SIX, "LFO 1 rate"), 0))
        zeros["Velocity amount"] = defaultdict(int, dict.fromkeys((*self.SIX, "sample start"), 0))
        return defaultdict(int, zeros | {k.replace("_", " "): v for k, v in changes.items()})

    def play(self, *zones, notes=((0, 69, 100, 1),), signals=None, moves=None, **settings):
        group = {"voices": 4, "key mode": "retrigger", "portamento": 0, "LFO 1 rate": 0}
        sampler = device(
            "NN-XT Sampler", notes, moves, {"zones": zones, "groups": [group]}, **settings
        )
        library_ = SimpleNamespace(sample=lambda _: tone(440))
        cables = signals and SimpleNamespace(
            into=lambda _, name: signals.get(name), trimmed=lambda *_: None
        )
        return NNXT(sampler, Rack(sampler), library_, FRAMES, cables).play()["Output 1"][::2]

    def test_alternate(self):
        """Two zones that alternate play one after the other."""
        zones = [self.zone(Alternate=True, Octave=octave) for octave in (0, 1)]
        sound = self.play(*zones, notes=((0, 69, 100, 0.4), (0.5, 69, 100, 0.4)))
        first, second = sound[2000:16000], sound[FRAMES // 2 + 2000 : FRAMES // 2 + 16000]
        self.assertAlmostEqual(crossings(second) / crossings(first), 2, delta=0.05)

    def test_gate(self):
        """While the gate is shut, the note is silent and the sample goes on."""
        blocks = FRAMES // BLOCK + 1
        gate = (ctypes.c_float * blocks)(*(float(b > blocks // 2) for b in range(blocks)))
        sound = self.play(self.zone(), signals={"Amp Env Gate Input": gate})
        plain, half = self.play(self.zone()), FRAMES // 2
        self.assertLess(max(map(abs, sound[: half - BLOCK])), 1e-6)
        wrong = max(abs(a - b) for a, b in zip(sound[half + 200 :], plain[half + 200 :]))
        self.assertLess(wrong, 0.01 * max(plain))


class Releases(unittest.TestCase):
    """The release knob of the panel, turned while a note sounds or fades."""

    FIRST, SECOND = (0, 69, 100, 0.2), (0.5, 81, 100, 0.2)

    def nnxt(self, notes, moves):
        zones = Zones()
        return zones.play(zones.zone(), notes=notes, moves=moves)

    def subtractor(self, notes, moves):
        synth = device("SubTractor", notes, moves, Amp_Env_Release=0, Polyphony=4)
        return SubTractor(synth, Rack(synth), None, FRAMES).play()[::2]

    def test_in_the_release(self):
        """Turning the release down while a note fades ends the note."""
        sound = self.nnxt([self.FIRST], {"Amp Env Release": [(0.1, 63), (0.4, -64)]})
        self.assertGreater(loudness(sound[int(0.3 * FRAMES) : int(0.35 * FRAMES)]), 0.01)
        self.assertLess(loudness(sound[int(0.45 * FRAMES) : int(0.5 * FRAMES)]), 1e-4)

    def test_longer_release(self):
        """A release that is turned up is not cut short by the next note on the same voice."""
        later = slice(int(0.52 * FRAMES), int(0.6 * FRAMES))
        for render, top in ((self.nnxt, 63), (self.subtractor, 100)):
            with self.subTest(render.__name__):
                moves = {"Amp Env Release": [(0.1, top)]}
                first, second = render([self.FIRST], moves), render([self.SECOND], moves)
                both = render([self.FIRST, self.SECOND], moves)
                rest = [a - b - c for a, b, c in zip(both[later], first[later], second[later])]
                self.assertGreater(loudness(first[later]), 0.01)
                self.assertLess(loudness(rest), loudness(first[later]) / 100)


class DrumMachine(unittest.TestCase):
    def redrum(self, pattern=None, notes=(), outputs=("Left",), **settings):
        """A Redrum with the same tone in every drum, at 120 beats per minute."""
        patch = {"samples": [{"in_refill": True, "reference": 0}] * 10}
        state = {"patterns": {"A1": pattern} if pattern else {}}
        drums, mixer = device("Redrum", notes, None, patch, state, **settings), device("Mixer 14:2")
        song = Rack(drums, audio=[(drums, name, mixer, "") for name in outputs], shuffle=127)
        samples = SimpleNamespace(sample=lambda _: tone(1000))
        return Redrum(drums, song, samples, FRAMES)

    def hits(self, drums, shuffle=False, **settings):
        pattern = {"steps": 4, "resolution": "1/16", "shuffle": shuffle, "drums": drums}
        hits = self.redrum(pattern, **settings).hits()
        return sorted((hit.start, hit.drum, hit.velocity) for hit in hits)

    def test_steps(self):
        sixteenth = [frame_at(i / 8) for i in range(8)]
        hits = self.hits({1: {"hits": "1.32"}})
        velocities = [30, 127, 80] * 2
        starts = [sixteenth[i] for i in (0, 2, 3, 4, 6, 7)]
        self.assertEqual(hits, [(s, 1, v) for s, v in zip(starts, velocities)])

    def test_shuffle_and_flam(self):
        late = 0.45 / 8
        starts = [start for start, _, _ in self.hits({1: {"hits": "22"}}, shuffle=True)]
        self.assertEqual(starts, [frame_at(t) for t in (0, 1 / 8 + late, 1 / 2, 5 / 8 + late)])
        flam = self.hits({1: {"hits": "2", "flam": "1"}}, Flam_Amount=127)
        self.assertEqual(flam[1][0] - flam[0][0], frame_at(0.08))

    def test_exclusive_drums(self):
        drums = {8: {"hits": "2"}, 9: {"hits": "2"}}
        self.assertEqual(len(self.hits(drums)), 4)
        self.assertEqual({d for _, d, _ in self.hits(drums, Channel_8_and_9_Exclusive=1)}, {9})

    def test_outputs(self):
        notes = [(0, 36, 100, 100), (0, 37, 100, 100)]
        outputs = ("Left", "Send 1", "Ch 2 Left")
        settings = {"Drum 1 Send 1 Amount": 127, "Drum 2 Pan": -64}
        sounds = self.redrum(notes=notes, outputs=outputs, **settings).play()
        self.assertEqual(set(sounds), set(outputs))
        self.assertAlmostEqual(loudness(sounds["Send 1"]), loudness(sounds["Left"]), places=4)
        self.assertLess(loudness(sounds["Ch 2 Left"][1::2]), 0.01)

    def test_mute(self):
        notes = [(0, 36, 100, 100)]
        self.assertEqual(self.redrum(notes=notes, Drum_1_Mute=1).play(), {})
        self.assertEqual(self.redrum(notes=notes, Drum_2_Solo=1).play(), {})


class Synthesizer(unittest.TestCase):
    def play(self, **settings):
        """One second of the A above middle C, as a sine wave with an open filter."""
        plain = {"Osc1_Wave": 3, "Filter_Freq": 127, "Amp_Env_Sustain": 127, "Osc_Mix": 0}
        synth = device("SubTractor", [(0, 69, 100, 1)], **{**plain, **settings})
        return SubTractor(synth, Rack(), None, FRAMES).play()[4000:40000:2]

    def test_pitch(self):
        self.assertAlmostEqual(crossings(self.play()), 440, delta=3)
        self.assertAlmostEqual(crossings(self.play(Osc1_Octave=5)), 880, delta=3)

    def test_second_oscillator(self):
        both = {"Osc2_On/Off": 1, "Osc2_Wave": 3, "Osc_Mix": 127, "Osc2_Octave": 3}
        self.assertAlmostEqual(crossings(self.play(**both)), 220, delta=3)

    def test_phase_difference(self):
        # A sine wave minus itself half a turn later is twice as loud.
        alone = loudness(self.play())
        self.assertAlmostEqual(
            loudness(self.play(Osc1_Phase_Mode=1, Osc1_Phase_Diff=127)) / alone, 2, places=2
        )

    def test_waveforms(self):
        saw = harmonics(0)
        self.assertEqual(saw[2][0], saw[1][0] / 2)
        self.assertAlmostEqual(waveform(3)[1024], 4000 / 2048, places=4)
        for number in range(32):
            self.assertGreater(max(waveform(number)), 0.5)


class Grain(unittest.TestCase):
    """The Malstrom with a graintable that is a plain tone at middle C."""

    def table(self):
        step, frames = 1024, 30
        sound = [round(20000 * math.sin(2 * math.pi * i * 256 / RATE)) for i in range(40960)]
        grains = Grains(0, 1, frames, 0, 0, 0)
        for number in range(RANGES):
            grains.ranges[number] = Range(0, 32768, 0, 512, step, 0, -8)
            grains.ranges[number].fade[:] = [
                w for i in range(128) for w in (32767 - i * 256, i * 256)
            ]
        return grains, (ctypes.c_int16 * len(sound))(*sound)

    def play(self, **settings):
        plain = {"Filter_A_On/Off": 0, "Filter_B_On/Off": 0, "Oscillator_A_Attack": 0}
        patch = {"oscillator_a": "tone", "oscillator_b": "tone"}
        settings = {**plain, "Spread_Amount": 127, **settings}
        synth = device("Malstrom", [(0.1, 69, 100, 0.8)], patch=patch, **settings)
        table = self.table()
        library = SimpleNamespace(graintable=lambda name: table)
        return Malstrom(synth, Rack(), library, FRAMES).play()["Main"]

    def test_pitch(self):
        """The grains repeat at the pitch of the note, whatever sound is in them."""

        def period(sound):
            sound = sound[20000:26000:2]
            differences = {
                lag: sum(abs(a - b) for a, b in zip(sound, sound[lag : -150 + lag]))
                for lag in range(40, 150)
            }
            return min(differences, key=differences.get)

        self.assertEqual(period(self.play()), round(RATE / 440))
        self.assertEqual(period(self.play(Oscillator_A_Semi=12)), round(RATE / 880))

    def test_routes(self):
        """Without a route, oscillator A goes to the left output and B to the right one."""
        for switches, sides in (
            ({}, (True, False)),
            ({"Oscillator_A_On/Off": 0, "Oscillator_B_On/Off": 1}, (False, True)),
            ({"Route_Oscillator_A_To_Filter_B": 1}, (False, True)),
        ):
            sound = self.play(**switches)
            heard = tuple(loudness(sound[20000 + side : 60000 : 2]) > 0.001 for side in (0, 1))
            self.assertEqual(heard, sides, switches)

    def test_end(self):
        self.assertEqual(loudness(self.play()[2 * 42000 :]), 0)


if __name__ == "__main__":
    unittest.main()
