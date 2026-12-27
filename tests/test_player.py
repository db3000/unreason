"""Checks of the way that sounds take through a rack."""

import unittest

from unreason.render.formulas import BLOCK, RATE, fader
from unreason.render.player import Player
from unreason.render.routers import outputs_behind

from .rack import Rack, device, hardware, loudness


def both(source, output, target, into):
    """The two cables for a pair of jacks, whose names have a gap for Left and Right."""
    return [(source, output % side, target, into % side) for side in ("Left", "Right")]


def synth(**settings):
    return device("SubTractor", [(0, 60, 100, 0.5)], **settings)


class Routes(unittest.TestCase):
    def play(self, *devices, audio, cv=()):
        """Play a rack. Returns the sound of the left side and the remarks."""
        player = Player(Rack(*devices, audio=audio, cv=cv), None)
        sound = player.play()
        return sound and sound[::2], player.report.remarks

    def rack(self, returned, **settings):
        """A mixer whose send 1 goes to a delay, which comes back into the given jacks."""
        out, source, echo = hardware(), synth(), device("DDL-1 Delay", Enabled=1)
        mixer = device("Mixer 14:2", **{"Channel 1 Aux 1 Send": 100, **settings})
        audio = [
            (source, "Out", mixer, "Channel 1 Left"),
            *both(mixer, "Send 1 %s", echo, "%s"),
            *both(echo, "%s", mixer, returned),
            *both(mixer, "%s", out, "Input %s"),
        ]
        audio[-2:] = [(mixer, "Left", out, "Input 1"), (mixer, "Right", out, "Input 2")]
        return [out, mixer, source, echo], audio

    def test_effect_on_a_channel(self):
        """An effect sounds the same on a channel as on a return, and it can use other sends."""
        devices, audio = self.rack("Return 1 %s")
        first, remarks = self.play(*devices, audio=audio)
        self.assertEqual(remarks, [])
        devices, audio = self.rack("Channel 2 %s", **{"Channel 2 Aux 2 Send": 100})
        second, remarks = self.play(*devices, audio=audio)
        self.assertEqual(remarks, [])
        self.assertGreater(loudness(first), 0.001)
        self.assertLess(max(abs(a - b) for a, b in zip(first, second)), 1e-6)

    def test_send_of_a_returned_channel(self):
        """What an effect sends back to a channel reaches the next effect."""
        devices, audio = self.rack("Channel 2 %s", **{"Channel 2 Aux 2 Send": 100})
        mixer, filter_ = devices[1], device("ECF-42 Filter", Enabled=1)
        audio += both(mixer, "Send 2 %s", filter_, "%s")
        without, _ = self.play(*devices, filter_, audio=audio)
        audio += both(filter_, "%s", mixer, "Return 2 %s")
        sound, remarks = self.play(*devices, filter_, audio=audio)
        self.assertEqual(remarks, [])
        self.assertGreater(max(abs(a - b) for a, b in zip(sound, without)), 0.001)

    def test_circle(self):
        """A send that comes back into its own channel goes around, one block later each time."""
        out, source = hardware(), synth()
        mixer = device("Mixer 14:2", **{"Channel 1 Aux 1 Send": 100, "Channel 2 Aux 1 Send": 64})
        audio = [
            (source, "Out", mixer, "Channel 1 Left"),
            (mixer, "Left", out, "Input 1"),
            (mixer, "Right", out, "Input 2"),
        ]
        dry, _ = self.play(out, source, mixer, audio=audio)
        audio += both(mixer, "Send 1 %s", mixer, "Channel 2 %s")
        sound, remarks = self.play(out, source, mixer, audio=audio)
        self.assertEqual(remarks, [])
        wet = [a - b for a, b in zip(sound, dry)]
        kept = fader(64)
        self.assertLess(max(map(abs, wet[:BLOCK])), 1e-6)
        for i in range(BLOCK, len(wet), 251):
            self.assertAlmostEqual(wet[i], dry[i - BLOCK] + kept * wet[i - BLOCK], delta=0.002)

    def test_endless_circle(self):
        """A sound that gets louder each time never settles, which is mentioned."""
        out, source = hardware(), synth()
        mixer = device("Mixer 14:2", **{"Channel 1 Aux 1 Send": 100, "Channel 2 Aux 1 Send": 110})
        audio = [
            (source, "Out", mixer, "Channel 1 Left"),
            (mixer, "Left", out, "Input 1"),
            *both(mixer, "Send 1 %s", mixer, "Channel 2 %s"),
        ]
        sound, remarks = self.play(out, source, mixer, audio=audio)
        self.assertEqual(len(remarks), 1)
        self.assertGreater(loudness(sound), 0.001)

    def delay_circle(self, feedback):
        """A delay between a send and the channel it comes back into, with a tick going in."""
        out, source = hardware(), synth(Amp_Env_Decay=0, Amp_Env_Sustain=0)
        echo = device("DDL-1 Delay", Enabled=1, Unit=0, Feedback=0, **{"Dry/Wet Balance": 127})
        echo.values["DelayTime (ms)"] = 10
        settings = {"Channel 1 Aux 1 Send": 100, "Channel 2 Aux 1 Send": feedback}
        mixer = device("Mixer 14:2", **settings)
        audio = [
            (source, "Out", mixer, "Channel 1 Left"),
            (mixer, "Send 1 Left", echo, "Left"),
            (echo, "Left", mixer, "Channel 2 Left"),
            (mixer, "Left", out, "Input 1"),
        ]
        return self.play(out, source, mixer, echo, audio=audio)

    def test_effect_in_a_circle(self):
        """An effect inside a circle hears what came around in the round before."""
        once, _ = self.delay_circle(0)
        again, remarks = self.delay_circle(90)
        self.assertEqual(remarks, [])
        later = slice(RATE // 10, RATE // 5)  # long after the first echo
        self.assertLess(loudness(once[later]), 1e-6)
        self.assertGreater(loudness(again[later]), 1e-4)

    def test_send_behind_a_circle(self):
        """An effect on a send gets the sound of a circle in front of it.

        The effect also gets it at a mixer whose main output has no cable.
        """
        out, source, echo = hardware(), synth(), device("DDL-1 Delay", Enabled=1)
        echo.values["Dry/Wet Balance"] = 127
        ring = device("Mixer 14:2", **{"Channel 2 Aux 1 Send": 64})
        side = device("Mixer 14:2", **{"Channel 1 Aux 1 Send": 100})
        audio = [
            (source, "Out", ring, "Aux 1 Chain Left"),
            *both(ring, "Send 1 %s", ring, "Channel 2 %s"),
            *both(ring, "%s", side, "Channel 1 %s"),
            (side, "Send 1 Left", echo, "Left"),
            (echo, "Left", out, "Input 1"),
        ]
        sound, remarks = self.play(out, source, ring, side, echo, audio=audio)
        self.assertEqual(remarks, [])
        self.assertGreater(loudness(sound), 0.001)

    def test_circle_without_a_channel(self):
        """A circle through a Spider and a delay goes around as well as one through a mixer.

        The mixer only turns the sound down on its way back, so the player finds the circle.
        """
        found = []
        for level in (0, 60):
            out = hardware()
            source = synth(Amp_Env_Decay=0, Amp_Env_Sustain=0)
            hub, back = device("Spider Audio"), device("Mixer 14:2", Channel_1_Level=level)
            echo = device("DDL-1 Delay", Enabled=1, Unit=0, Feedback=0, **{"Dry/Wet Balance": 127})
            echo.values["DelayTime (ms)"] = 10
            audio = [
                (source, "Out", hub, "Merge Input 1 Left"),
                *both(hub, "Merge Output %s", echo, "%s"),
                *both(echo, "%s", hub, "Split Input %s"),
                *both(hub, "Split Output 1 %s", back, "Channel 1 %s"),
                *both(back, "%s", hub, "Merge Input 2 %s"),
                (hub, "Split Output 2 Left", out, "Input 1"),
            ]
            sound, remarks = self.play(out, source, hub, back, echo, audio=audio)
            self.assertEqual(remarks, [])
            found.append(loudness(sound[RATE // 10 : RATE // 5]))  # long after the first echo
        self.assertLess(found[0], 1e-7)
        self.assertGreater(found[1], 1e-5)

    def test_outputs_behind(self):
        devices, audio = self.rack("Channel 2 %s")
        rack, mixer = Rack(*devices, audio=audio), devices[1]
        self.assertEqual(outputs_behind(rack, mixer, "Channel 1"), set())
        self.assertEqual(outputs_behind(rack, mixer, "Channel 2"), {"Send 1"})

    def test_spider(self):
        """Two copies of a sound that are merged again are twice as loud."""
        out, source, hub = hardware(), synth(), device("Spider Audio")
        audio = [
            (source, "Out", hub, "Split Input Left"),
            *both(hub, "Split Output 1 %s", hub, "Merge Input 1 %s"),
            *both(hub, "Split Output 2 %s", hub, "Merge Input 3 %s"),
        ]
        single = [*audio, (hub, "Split Output 3 Left", out, "Input 1")]
        merged = [*audio, (hub, "Merge Output Left", out, "Input 1")]
        once, _ = self.play(out, source, hub, audio=single)
        twice, remarks = self.play(out, source, hub, audio=merged)
        self.assertEqual(remarks, [])
        self.assertAlmostEqual(loudness(twice) / loudness(once), 2, places=5)

    def test_combinator(self):
        """The main switch chooses between silence, the devices inside and the sound as it is."""
        found = []
        for switch in range(3):
            out, source, inside = hardware(), synth(), device("D-11 Dist", Enabled=1)
            combinator = device("Combinator", Enabled=switch)
            audio = [
                (source, "Out", combinator, "Combi Input Left"),
                (combinator, "To Devices Output L", inside, "Left"),
                (inside, "Left", combinator, "From Devices Input L"),
                (combinator, "Combi Output Left", out, "Input 1"),
            ]
            found.append(self.play(out, source, combinator, inside, audio=audio)[0])
        off, on, bypassed = found
        self.assertIsNone(off)
        self.assertNotAlmostEqual(loudness(on), loudness(bypassed), places=3)

    def test_unknown_cable(self):
        """A cable for a signal that a device does not know is mentioned."""
        out, source, other = hardware(), synth(), synth()
        audio = [(source, "Out", out, "Input 1")]
        cv = [(other, "LFO1 Modulation Output", source, "Some Input")]
        _, remarks = self.play(out, source, other, audio=audio, cv=cv)
        self.assertEqual(len(remarks), 1)
        self.assertIn("Some Input", remarks[0])


if __name__ == "__main__":
    unittest.main()
