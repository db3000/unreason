"""Finds the samples and loops of a song, in the ReFills that are there or in the song itself.

A ReFill (.rfl) is a sound bank for Reason, and a song names each sound by its place in one, or
by its place among the sounds that were stored in the song file. The Malstrom plays graintables
instead, which come with the Reason program (see graintables.py).
"""

import struct

from ..graintables import read_graintable
from ..refill import Shelf
from ..rex import Loop
from ..samples import read_sample


class Library:
    """The sounds stored in a song, and those on the Reason 3 CD.

    The disc is a Disc, from disc.py. problems and missing collect what the user should know
    after playing a song, and unreadable has the ReFills that could not be opened.

    Args:
        disc: The Reason 3 CD, as a Disc.
        song: The Song whose sounds are wanted.

    Attributes:
        shelf: The ReFills in the directory of the disc, as a Shelf.
        unreadable: The lines that describe ReFills that could not be opened.
        problems: Texts about sounds that are stored in a way that is not read yet.
        missing: The ReFills, files and graintables that were needed but not found, by name.
        cache: The decoded sounds, by their place or the name of a graintable.
    """

    def __init__(self, disc, song):
        self.song = song
        self.disc = disc
        self.shelf = Shelf(disc.directory, disc.keys)
        self.unreadable = self.shelf.unreadable
        self.problems = []
        self.missing = set()
        self.cache = {}

    def sample(self, place):
        """The sample for a record in a patch, or None if it is missing.

        Args:
            place: The record of a sample in a patch, with in_refill and reference.

        Returns:
            A Sample, or None.
        """
        return self._get(place, read_sample, "DWoP")

    def loop(self, place):
        """The REX2 loop for a record in a Dr. REX patch, or None if it is missing.

        Args:
            place: The record of the loop in the patch, with in_refill and reference.

        Returns:
            A Loop, or None.
        """
        return self._get(place, Loop, "REX2")

    def graintable(self, name):
        """The sound of a Malstrom oscillator, or None without the installer of Reason.

        Args:
            name: The name of the graintable, as the patch gives it.

        Returns:
            What read_graintable() gives: the settings of the graintable and its sound, or None.
        """
        if name not in self.disc.graintables:
            self.missing.add(f"the graintable {name}")
            return None
        if name not in self.cache:
            self.cache[name] = read_graintable(self.disc.graintables[name])
        return self.cache[name]

    def _add_problem(self, place, text):
        problem = f"{self.song.file_name(place)} {text}, which is not done yet"
        if problem not in self.problems:
            self.problems.append(problem)

    def _get(self, place, decode, stored_as):
        """A sound, where stored_as is the format that decode reads in a song."""
        key = place["in_refill"], place["reference"]
        if key not in self.cache:
            try:
                if place["in_refill"]:
                    data = self._find_in_refill(place)
                else:
                    data = self._find_in_song(place, stored_as)
            except (IndexError, KeyError, TypeError) as error:
                raise ValueError("The song refers to a sound that it does not hold") from error
            self.cache[key] = self._decode(place, decode, data) if data else None
        return self.cache[key]

    def _decode(self, place, decode, data):
        """A sound decoded from its bytes, or None if they are damaged, which goes in problems."""
        try:
            return decode(data)
        except (ValueError, KeyError, IndexError, ZeroDivisionError, struct.error):
            problem = f"{self.song.file_name(place)} is damaged, so it was left out"
            if problem not in self.problems:
                self.problems.append(problem)
            return None

    def _find_in_song(self, place, stored_as):
        """The bytes of a sound stored in the song, or None if they are in another format."""
        sound = self.song.embedded[place["reference"]]
        if sound.format == stored_as:
            return sound.data
        self._add_problem(place, f"is stored as {sound.format}")
        return None

    def _find_in_refill(self, place):
        """The bytes of a sound in a ReFill, or None if no ReFill here has it."""
        reference = self.song.references[place["reference"]]
        inside = reference["refill"]
        path = "/".join(inside["path"][1:]) if inside else ""
        refill = self.shelf.holding(path, reference["refill_name"])
        if refill:
            return refill.get(path)
        self.missing.add(reference["refill_name"] or reference["file"])
        return None
