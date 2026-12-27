"""Checks of the effects and the mixer."""

import math
import unittest
from itertools import pairwise

from unreason.jacks import pair
from unreason.render.buffers import audio_buffer
from unreason.render.effects import EFFECTS, apply
from unreason.render.formulas import RATE, fader, level
from unreason.render.knobs import Knobs
from unreason.render.mixer import Mixer
from unreason.render.routers import ROUTERS

from .rack import DEVICES, FRAMES, Rack, device, loudness

SONG = Rack()


class Effects(unittest.TestCase):
    def run_effect(self, name, sound, moves=None, outside=None, **settings):
        """Send a sound to both sides of a device and return what comes out of each.

        The moves are the automation: for each knob, pairs of a time in seconds and a value.
        """
        effect = device(name, moves=moves, Enabled=1, **settings)
        buffer = audio_buffer(FRAMES)
        buffer[0 : 2 * len(sound) : 2] = buffer[1 : 2 * len(sound) : 2] = sound
        self.assertIsNone(apply(Knobs(effect, SONG, FRAMES), buffer, outside=outside))
        return buffer[0 : 2 * FRAMES : 2], buffer[1 : 2 * FRAMES : 2]

    def test_all_are_known(self):
        """Every device with sound going in and out is an effect, unless the player routes it."""
        infos = DEVICES.by_name.values()
        names = {info.name for info in infos if info.audio_in and info.audio_out}
        self.assertEqual(names - set(ROUTERS) - set(EFFECTS), {"Malstrom"})
        self.assertEqual(set(EFFECTS) - names, set())

    def test_delay(self):
        settings = {"Unit": 0, "DelayTime (ms)": 10, "Feedback": 127, "Pan": 63}
        left, right = self.run_effect("DDL-1 Delay", [0.5], **settings, **{"Dry/Wet Balance": 127})
        heard = [i for i in range(2000) if abs(right[i]) > 0.01]
        self.assertEqual(heard, [441, 882, 1323, 1764])
        self.assertAlmostEqual(right[441], 1 + 63 / 63.5, places=5)
        self.assertLess(left[441], 0.01)

    def test_moving_knob(self):
        steady = [0.5] * FRAMES
        knobs = {"Damage On/Off": 0, "Cut On/Off": 0, "Body On/Off": 0, "Master Level": 127}
        left, _ = self.run_effect("Scream 4", steady, {"Master Level": [(0.5, 0)]}, **knobs)
        self.assertEqual(left[FRAMES // 2 - 1], 1)
        self.assertLess(left[FRAMES // 2 + 3000], 0.01)
        self.assertTrue(all(before >= after - 1e-6 for before, after in pairwise(left)))

    def test_vocoder(self):
        """The carrier is heard while there is a sound at the modulator."""
        wave = [math.sin(i / 5) / 2 for i in range(FRAMES)]
        modulator = audio_buffer(FRAMES)
        modulator[0:FRAMES:2] = wave[: len(range(0, FRAMES, 2))]  # the first half
        for bands in range(5):
            with self.subTest(bands=bands):
                outside = {"Modulator Input": modulator}
                left, _ = self.run_effect("BV512 Vocoder", wave, outside=outside, Band_Count=bands)
                self.assertGreater(loudness(left[5000 : FRAMES // 2]), 0.01)
                self.assertLess(loudness(left[-5000:]), 0.001)

    def test_vocoder_switch(self):
        """A new set of bands starts in silence, whatever the bands before it heard."""
        wave = [math.sin(i / 5) / 2 for i in range(FRAMES)]
        modulator = audio_buffer(FRAMES)
        modulator[0:FRAMES:2] = wave[: len(range(0, FRAMES, 2))]  # the first half
        moves = {"Band Count": [(0, 2), (0.45, 4), (0.75, 3)]}  # 16, then 512, then 32 bands
        outside = {"Modulator Input": modulator}
        left, _ = self.run_effect("BV512 Vocoder", wave, moves=moves, outside=outside)
        self.assertLess(loudness(left[int(0.75 * RATE) :]), 0.001)

    def test_main_switch(self):
        """The effect is on, then passes the sound on, and then is off."""
        steady = [0.5] * FRAMES
        knobs = {"Damage On/Off": 0, "Cut On/Off": 0, "Body On/Off": 0, "Master Level": 127}
        moves = {"Enabled": [(0.3, 2), (0.6, 0)]}
        left, _ = self.run_effect("Scream 4", steady, moves, **knobs)
        self.assertEqual([left[int(t * RATE)] for t in (0.2, 0.5, 0.8)], [1, 0.5, 0])

    def test_taps(self):
        times = {f"Multitap Tap {k} Delay": 50 * k for k in range(1, 5)}
        levels = {f"Multitap Tap {k} Level": 127 * (k < 3) for k in range(1, 5)}
        knobs = {"Algorithm": 7, "Decay": 0, "HF Damp": 0, "Multitap Diffusion": 0}
        left, right = self.run_effect("RV7000", [0.5], **times, **levels, **knobs)
        self.assertEqual([i for i in range(FRAMES) if abs(left[i]) > 0.1], [2205 - 4])
        self.assertEqual([i for i in range(FRAMES) if abs(right[i]) > 0.1], [4410 - 4])

    def test_reverbs_end(self):
        click = [0.5]
        for algorithm in range(9):
            with self.subTest(algorithm=algorithm):
                left, right = self.run_effect("RV7000", click, Algorithm=algorithm, Decay=0)
                for side in (left, right):
                    self.assertGreater(loudness(side[: FRAMES // 2]), 1e-5)
                    self.assertLess(loudness(side[-2000:]), loudness(side[: FRAMES // 2]) / 10)

    def test_gate(self):
        knobs = {"Algorithm": 2, "Decay": 127, "Gate Threshold": 40, "Gate Hold": 0}
        noise = [math.sin(i * i) / 2 for i in range(4000)]
        open_left, _ = self.run_effect("RV7000", noise, **knobs)
        left, _ = self.run_effect("RV7000", noise, **knobs, **{"Gate On/Off": 1})
        self.assertGreater(loudness(open_left[-2000:]), 1e-3)
        self.assertEqual(loudness(left[-2000:]), 0)

    def test_bell(self):
        hertz = 16000 * 2 ** ((70 - 127) / 14)
        sound = [math.sin(2 * math.pi * hertz * i / RATE) / 4 for i in range(FRAMES)]
        knobs = {"Filter A Freq": 70, "Filter A Gain": 63.5 / 18 * 12}
        left, _ = self.run_effect("PEQ-2 EQ", sound, **knobs)
        gain = loudness(left[FRAMES // 2 :]) / loudness(sound[FRAMES // 2 :])
        self.assertAlmostEqual(20 * math.log10(gain), 12, delta=0.1)

    def test_maximizer(self):
        sound = [math.sin(i / 20) for i in range(FRAMES)]
        left, _ = self.run_effect("MClass Maximizer", sound, **{"Soft Clip Enable": 1})
        self.assertLess(max(map(abs, left)), 0.981)
        self.assertGreater(loudness(left), 0.4)

    def test_jacks(self):
        self.assertEqual(pair("Send 1 Right"), ("Send 1", 1))
        self.assertEqual(pair("From Devices Input L"), ("From Devices Input", 0))
        self.assertEqual(pair("Output 2/Right Main"), ("Output 1", 1))

    def test_damage(self):
        sound = [math.sin(i / 20) / 2 for i in range(FRAMES)]
        for kind in range(10):
            with self.subTest(kind=kind):
                left, right = self.run_effect("Scream 4", sound, **{"Damage Type": kind})
                self.assertEqual(left, right)
                self.assertTrue(0.01 < loudness(left) < 4)


class Mixing(unittest.TestCase):
    def test_moving_fader(self):
        rack = device("Mixer 14:2", moves={"Channel 1 Level": [(0.5, 0)]})
        mixer = Mixer(Knobs(rack, SONG, FRAMES), [1])
        buffer = audio_buffer(FRAMES)
        buffer[:] = [0.5] * len(buffer)
        mixer.add(1, buffer, False)
        left = mixer.finish()[::2]
        self.assertAlmostEqual(left[FRAMES // 2 - 1], 0.5, places=5)
        self.assertLess(left[FRAMES // 2 + 16 * 64], 0.01)
        self.assertTrue(all(before >= after for before, after in pairwise(left)))

    def test_mute(self):
        """A mute also silences a send from before the fader."""
        knobs = {"Channel 1 Aux 4 Send": 100, "Channel 1 Aux 4 Pre Fader On/Off": 1}
        rack = device("Mixer 14:2", moves={"Channel 1 Mute": [(0.5, 1)]}, **knobs)
        mixer = Mixer(Knobs(rack, SONG, FRAMES), [1])
        buffer = audio_buffer(FRAMES)
        buffer[:] = [0.5] * len(buffer)
        mixer.add(1, buffer, False)
        send = mixer.finish_send(4)[::2]
        self.assertAlmostEqual(send[FRAMES // 2 - 1], 0.5, places=5)
        self.assertLess(send[-1], 0.001)

    def test_levels(self):
        self.assertEqual(fader(100), 1)
        self.assertEqual(level(127), 1)

    def gain(self, hertz, moves=None, **settings):
        """The gain of the equalizer for a tone, in dB, in the last tenth of a second."""
        knobs = {f"Channel 1 {name}": value for name, value in settings.items()}
        rack = device("Mixer 14:2", moves=moves, **{"Channel 1 EQ On/Off": 1}, **knobs)
        buffer = audio_buffer(FRAMES)
        wave = [math.sin(2 * math.pi * hertz * i / RATE) / 4 for i in range(FRAMES)]
        buffer[::2] = buffer[1::2] = wave
        Mixer(Knobs(rack, SONG, FRAMES), [1]).equalize("Channel 1 ", buffer)
        return 20 * math.log10(loudness(buffer[::2][-4410:]) / loudness(wave[-4410:]))

    def test_equalizer(self):
        self.assertAlmostEqual(self.gain(50), 0, places=3)
        self.assertGreater(self.gain(50, Bass_Amount=63), 9)
        self.assertLess(self.gain(50, Bass_Amount=-64), -9)
        self.assertAlmostEqual(self.gain(5000, Bass_Amount=63), 0, delta=0.1)
        self.assertGreater(self.gain(15000, Treble_Amount=63), 5)
        self.assertLess(self.gain(15000, Treble_Amount=-64), -5)
        self.assertAlmostEqual(self.gain(50, Treble_Amount=63), 0, delta=0.1)

    def test_moving_equalizer(self):
        moved = self.gain(50, {"Channel 1 Bass Amount": [(0.2, 63)]})
        self.assertAlmostEqual(moved, self.gain(50, Bass_Amount=63), delta=0.1)


if __name__ == "__main__":
    unittest.main()
