"""Reading ReFills (.rfl), the sound banks of Reason.

Reason only opens a ReFill when one of the original banks from its own CD is there, because part
of the key is read from that bank. The same is true here. On the Reason 3 CD that bank is the
Orkester Sound Bank, of type "Propellerheads Custom ReFill", and on the Reason 2.5 CD it is the
Factory Sound Bank, of type "Propellerheads Factory ReFill". Their names do not matter.

A ReFill is one encrypted file with a directory of the files inside it, such as samples, REX loops
and patches, by their paths. A song refers to such a file by the name of the ReFill and its path.
"""

import functools
import glob
import mmap
import os
import struct
from typing import NamedTuple

from . import crypto
from .fields import TEXT, Reader

# Banks that come with Reason have keys between their data: 2048 blocks of 64 KB.
WITH_KEYS = (b"Propellerheads Factory ReFill\x1a", b"Propellerheads Custom ReFill\x1a")
PROOF_START, PROOF_STEP, PROOF_SIZE = 0x1400000, 0x38000, 0x80
PROOF_BLOCK, PROOF_BLOCKS = 0x10000, 2048
SAMPLE = 11
DIRECTORY = 0x108


class Entry(NamedTuple):
    """A file in the directory of a ReFill.

    Attributes:
        kind: A number for the kind of file, as the directory has it.
        start: Where the file starts, from the base of the ReFill's data.
        size: The length of the file in bytes.
    """

    kind: int
    start: int
    size: int


def find_refills(directory):
    """The paths of all ReFills in a directory and the directories inside it.

    Args:
        directory: The directory to look in.

    Returns:
        The sorted paths of the .rfl files, in any case.
    """
    pattern = os.path.join(glob.escape(directory), "**", "*.[rR][fF][lL]")
    return sorted(path for path in glob.glob(pattern, recursive=True) if os.path.isfile(path))


def find_proof(paths):
    """Return an original bank with keys among some ReFills, or None.

    A bank of the Factory type is taken before one of the Custom type.

    Args:
        paths: The paths of the ReFills.

    Returns:
        The path of the first bank whose file starts with a type from WITH_KEYS, or None.
    """
    for kind in WITH_KEYS:
        for path in paths:
            try:
                with open(path, "rb") as f:
                    if f.read(len(kind)) == kind:
                        return path
            except OSError:
                continue  # Shelf says which ReFills cannot be read
    return None


def proof_key(number, proof, keys):
    """Return the key stored at a numbered place in an original bank.

    Args:
        number: The number of the key, as the encryption of a ReFill asks for it.
        proof: The path of the original bank, or None.
        keys: The crypto.Keys from Reason.exe.

    Returns:
        The key, 16 bytes.

    Raises:
        ValueError: When there is no original bank.
    """
    if proof is None:
        raise ValueError("The Orkester Sound Bank from the Reason 3 CD is required")
    # The keys lie PROOF_SIZE bytes apart, in blocks of PROOF_BLOCK every PROOF_STEP bytes.
    high, low = divmod(number * PROOF_SIZE, PROOF_BLOCK)
    with open(proof, "rb") as f:
        f.seek(PROOF_START + high * PROOF_STEP + low)
        block = int.from_bytes(f.read(PROOF_SIZE), "big")
    return (crypto.rsa(block, keys.modulus) >> 256 & crypto.LOW_128).to_bytes(16, "big")


class WithoutKeys:
    """The bytes of a bank that comes with Reason, where the blocks of keys are left out.

    It is sliced like bytes, and only takes slices.

    Args:
        raw: The bytes of the whole file, with the keys.
    """

    def __init__(self, raw):
        self.raw = raw

    def __len__(self):
        return len(self.raw) - PROOF_BLOCKS * PROOF_BLOCK

    def __getitem__(self, part):
        pos, end, _ = part.indices(len(self))
        out = b""
        # Copy up to the next block of keys at a time, skipping the blocks in front of each part.
        while pos < end:
            block, inside = divmod(pos - PROOF_START, PROOF_STEP - PROOF_BLOCK)
            blocks = min(max(block + 1, 0), PROOF_BLOCKS)  # the key blocks in front of this place
            room = PROOF_STEP - PROOF_BLOCK - inside if blocks < PROOF_BLOCKS else end - pos
            size = min(end - pos, room)
            start = pos + blocks * PROOF_BLOCK
            out += self.raw[start : start + size]
            pos += size
        return out


class DirectoryReader(Reader):
    """Reads values from a ReFill, decrypting only the chunks that are read.

    Args:
        refill: The ReFill to read.
        pos: Where to start, in the decrypted data.
    """

    def __init__(self, refill, pos):
        self.refill = refill
        self.pos = pos

    def take(self, count):
        """The next bytes.

        Args:
            count: How many bytes to read.

        Returns:
            The bytes, after which the reader stands.
        """
        self.pos += count
        return self.refill.read(self.pos - count, count)


class ReFill:
    """A ReFill, where proof is the path of an original bank or None.

    Args:
        path: The path of the .rfl file.
        proof: The path of an original bank, or None.
        keys: The crypto.Keys from Reason.exe.

    Attributes:
        path: The path of the .rfl file.
        name: The name of the ReFill, by which songs refer to it.
        about: The text about it, from its directory.
        url: The web address in it.
        copyright: Its copyright notice.
        base: Where the data of the files starts.
        files: The Entry of every file, by its path with / between directories.
        names: The paths of the files, by their paths in lower case.

    Raises:
        ValueError: When the ReFill cannot be decrypted or its directory read.
    """

    def __init__(self, path, proof, keys):
        self.path = path
        try:
            with open(path, "rb") as f:
                raw = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            if raw[: raw.find(b"\x1a") + 1] in WITH_KEYS:
                raw = WithoutKeys(raw)
            file = crypto.EncryptedFile(raw, lambda number: proof_key(number, proof, keys), keys)
            self.chunk = functools.lru_cache(maxsize=64)(file.chunk)
            self._read_directory()
        # ValueError is also what mmap raises for an empty file, which a failed copy leaves.
        except (OSError, ValueError, struct.error, IndexError) as error:
            raise self._problem(error) from error

    def _problem(self, error):
        name = os.path.join(*os.path.abspath(self.path).split(os.sep)[-2:])
        return ValueError(f"The ReFill {name} cannot be read: {error}")

    def _read_directory(self):
        r = DirectoryReader(self, DIRECTORY)
        self.name, self.about, self.url, self.copyright = (TEXT.read(r) for _ in range(4))
        count, _, self.base = (r.number("I") for _ in range(3))
        if self.read(0x0C, 5) >= bytes.fromhex("bc01020000"):
            r.take(13)  # Reason 3 puts a program version here
        self.files = {}
        for _ in range(count):
            name = TEXT.read(r).replace(":", "/")
            self.files[name] = Entry(r.number("B"), r.number("I"), r.number("I"))
            r.take(1)
        self.names = {name.lower(): name for name in self.files}

    def read(self, start, size):
        """Decrypted bytes, from the chunks that hold them.

        Args:
            start: Where to start, in the decrypted data.
            size: How many bytes to read.

        Returns:
            The bytes.
        """
        first, last = start // crypto.CHUNK, (start + size - 1) // crypto.CHUNK
        data = b"".join(self.chunk(i) for i in range(first, last + 1))
        return data[start - first * crypto.CHUNK :][:size]

    def has(self, name):
        """Whether the ReFill holds a file, given its path in any case."""
        return name.lower() in self.names

    def get(self, name):
        """Return the contents of a file, given its path inside the ReFill.

        Args:
            name: The path, with / between directories, in any case.

        Returns:
            The bytes of the file.

        Raises:
            ValueError: When the file cannot be decrypted.
        """
        entry = self.files[self.names[name.lower()]]
        try:
            return self.read(self.base + entry.start, entry.size)
        except (ValueError, struct.error, IndexError) as error:
            raise self._problem(error) from error


class Shelf:
    """The ReFills in a directory and the directories inside it.

    The ReFills that could not be opened are described in unreadable.

    Args:
        directory: The directory of the Reason 3 CD.
        keys: The crypto.Keys from Reason.exe.

    Attributes:
        refills: The ReFills that were opened, in the order of their paths.
        unreadable: A message for each ReFill that could not be opened.
    """

    def __init__(self, directory, keys):
        paths = find_refills(directory)
        proof = find_proof(paths)
        self.refills = []  # in the order of their paths
        self.unreadable = []
        for path in paths:
            try:
                self.refills.append(ReFill(path, proof, keys))
            except (OSError, ValueError) as error:
                self.unreadable.append(str(error))

    def holding(self, path, name=None):
        """The first ReFill with a file, among those with a name if one is given, or None.

        There can be several versions of a ReFill, under the same name.

        Args:
            path: The path of the file inside the ReFill.
            name: The name of the ReFill, or None for any. Defaults to None.

        Returns:
            The ReFill, or None.
        """
        for refill in self.refills:
            if (name is None or refill.name == name) and refill.has(path):
                return refill
        return None
