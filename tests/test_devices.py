"""Checks of the table of devices."""

import unittest

from .rack import DEVICES


class Devices(unittest.TestCase):
    def test_jacks_have_names_of_their_own(self):
        """No two jacks of a device that go the same way have the same name."""
        for info in DEVICES.by_name.values():
            for kind in ("audio", "CV", "MIDI"):
                for side in ("in", "out"):
                    names = list(info.jacks(kind, side).values())
                    with self.subTest(device=info.name, jacks=f"{kind} {side}"):
                        self.assertEqual(len(names), len(set(names)))


if __name__ == "__main__":
    unittest.main()
