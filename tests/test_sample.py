"""The sample song must sound the way it did when its MP3 file was made.

The MP3 file comes from unreason itself, so this finds what a change does to the sound. It does
not show how close the sound is to Reason. After a change that is meant to be heard, make the
file again with the command line.
"""

import contextlib
import io
import os
import re
import subprocess
import tempfile
import unittest
from statistics import fmean

from imageio_ffmpeg import get_ffmpeg_exe

from unreason.cli import main

from .songs import SAMPLE, SAMPLE_MP3, disc

BANDS = (20, 200), (200, 2000), (2000, 16000)  # Hz
WINDOW = 1102  # frames, or 25 milliseconds, as longer windows miss a hit that comes too late
SECOND = 40  # windows
QUIET = -60  # decibels, below which differences do not matter
CLOSE = 0.5  # decibels on average over a second


def levels(path, low, high):
    """The loudness of a band in each window, in decibels."""
    key = "lavfi.astats.Overall.RMS_level"
    filters = (
        f"highpass=f={low},lowpass=f={high},asetnsamples={WINDOW},"
        f"astats=metadata=1:reset=1,ametadata=print:key={key}:file=-"
    )
    command = [get_ffmpeg_exe(), "-v", "error", "-i", path, "-af", filters, "-f", "null", "-"]
    text = subprocess.run(command, capture_output=True, check=True, text=True).stdout
    return [max(QUIET, float(level)) for level in re.findall(re.escape(key) + r"=(\S+)", text)]


def differences(path, other, band):
    """How far apart the levels of two files are in each second, in decibels."""
    pairs = list(zip(levels(path, *band), levels(other, *band), strict=True))
    for start in range(0, len(pairs), SECOND):
        yield fmean(abs(a - b) for a, b in pairs[start : start + SECOND])


@unittest.skipUnless(disc(), "needs UNREASON_CD")
class Sample(unittest.TestCase):
    def test_sound(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "new.mp3")
            with contextlib.redirect_stdout(io.StringIO()):
                main([SAMPLE, path])
            for band in BANDS:
                for second, difference in enumerate(differences(path, SAMPLE_MP3, band)):
                    with self.subTest(band=band, second=second):
                        self.assertLess(difference, CLOSE)


if __name__ == "__main__":
    unittest.main()
