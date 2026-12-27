"""Checks of what is read from the Reason 3 CD."""

import tempfile
import unittest

from unreason.disc import Disc, find_keys, read_installer

from .songs import disc


class Missing(unittest.TestCase):
    def test_no_installer(self):
        """A directory without the installer of Reason 3 is refused with a clear message."""
        with tempfile.TemporaryDirectory() as directory, self.assertRaises(FileNotFoundError):
            Disc(directory)

    def test_no_keys(self):
        with self.assertRaisesRegex(ValueError, "modulus"):
            find_keys(bytes(100_000))

    def test_not_an_installer(self):
        with tempfile.NamedTemporaryFile() as f:
            f.write(bytes(10_000))
            f.flush()
            with self.assertRaises(ValueError):
                read_installer(f.name, "Reason.exe")


@unittest.skipUnless(disc(), "needs UNREASON_CD")
class Found(unittest.TestCase):
    def test_keys(self):
        keys = disc().keys
        self.assertEqual(keys.modulus.bit_length(), 1023)
        self.assertEqual(len(keys.table_key), 32)
        self.assertEqual([len(rows) for rows in keys.rounds], [4, 4])

    def test_graintables(self):
        self.assertEqual(len(disc().graintables), 82)


if __name__ == "__main__":
    unittest.main()
