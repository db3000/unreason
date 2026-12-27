"""Reading songs and patches must not lose or change anything."""

import unittest

from unreason.document import decode, encode
from unreason.files import read_song

from .songs import keys, songs


def raw_chunks(chunks, parent=""):
    for chunk in chunks:
        ((key, value),) = chunk.items()
        if isinstance(value, list):
            yield from raw_chunks(value, key)
        elif value and "raw" in value and parent != "FORM EMBF":
            yield f"{key} in {parent}"


@unittest.skipUnless(keys(), "needs UNREASON_CD")
class Formats(unittest.TestCase):
    def test_every_file(self):
        """Every song converts to plain values and back to the same bytes."""
        for path in songs(".rns", ".rps", ".zyp"):
            with self.subTest(path):
                data = read_song(path, keys())
                chunks = decode(data)
                self.assertEqual(encode(chunks), data)
                unknown = list(raw_chunks(chunks))
                if "STRE in CAT SQCT" not in unknown:  # only in songs from Reason 3 and later
                    self.assertEqual(unknown, [])


if __name__ == "__main__":
    unittest.main()
