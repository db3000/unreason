"""Finds the songs that the tests run on, and the keys on the Reason 3 CD.

The tests that read songs run when UNREASON_CD names the directory with the files of the Reason 3
CD, and are skipped otherwise. They use the sample song in the directory data, and those in the
directory that UNREASON_SONGS names, if it is set.
"""

import functools
import glob
import os

from unreason.disc import Disc

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
SAMPLE = os.path.join(DATA, "One Block Later.rns")
SAMPLE_MP3 = os.path.join(DATA, "One Block Later.mp3")


def songs(*endings):
    """The songs with these endings, also from directories inside of the two.

    Args:
        *endings: Endings of file names, in lower case, such as ".rns".

    Returns:
        The paths of the files, sorted.
    """
    found = []
    for directory in filter(None, (DATA, os.environ.get("UNREASON_SONGS"))):
        found += glob.glob(os.path.join(glob.escape(directory), "**", "*"), recursive=True)
    return sorted(path for path in found if path.lower().endswith(tuple(endings)))


@functools.cache
def disc():
    """The Reason 3 CD in the directory of UNREASON_CD, or None."""
    directory = os.environ.get("UNREASON_CD")
    return Disc(directory) if directory else None


def keys():
    """The keys on the Reason 3 CD, or None without UNREASON_CD."""
    return disc() and disc().keys
