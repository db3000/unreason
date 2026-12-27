"""The Reason 3 CD, which holds everything that this program takes from Reason.

Reason's own program is in "Install Reason.exe", an installer made with Inno Setup 4.2.2. This
module reads two files out of it in memory, without running or installing anything: Reason.exe,
which holds the keys of Reason's file encryption, and Reason.rpcp, which holds the graintables of
the Malstrom. Nothing of either is stored. The keys are found by the fingerprints below, so this
program contains no part of them.

The graintables are the short sounds that the Malstrom synthesizer plays (graintables.py says
more), and Reason.rpcp is the file of Reason that holds them. Inno Setup keeps each file packed
with LZMA in a chunk of its own, marked by "zlb" and byte 26, and lists the files in its setup
data, which is packed in blocks.
"""

import functools
import glob
import hashlib
import lzma
import mmap
import os
import re
import struct
import zlib

from .crypto import Keys
from .graintables import find_records

INSTALLER = "install reason.exe"
SETUP_DATA = rb"Inno Setup Setup Data \(4\.2\.2\)"
CHUNK_MARK = b"zlb\x1a"
ENTRY_SIZE = 69  # bytes of each file's entry in the installer

# The length of each key, a checksum of its first 16 bytes, and the first half of its SHA-256.
FINGERPRINTS = {
    "modulus": (128, 0xC5C2F78B, "a306c21be41ee90673cfa334606b4c0b"),
    "table key": (32, 0xF20A8759, "cbeb95724b050bdfa18659865777cef7"),
    "round 1 row 0": (64, 0xB45F1AFD, "e23db64298c0e7b5baa3097f3cd1e703"),
    "round 1 row 1": (64, 0x5B6EA8D7, "b4c901d51c2f0361fc3ec4582dad6184"),
    "round 1 row 2": (64, 0x13AFA756, "20ef5a7e3914f2470a953c336243c626"),
    "round 1 row 3": (64, 0xA0513685, "0ed27215b883fa83f4aca90c9958f527"),
    "round 2 row 0": (64, 0x51E0372D, "b5774096c6feecea5fa5599c296040f1"),
    "round 2 row 1": (64, 0x6E826C44, "53f5723d7b0519c125cd3aa0e5dcabc5"),
    "round 2 row 2": (64, 0x08282874, "744917d63efe3d375e007ad3d5da2f83"),
    "round 2 row 3": (64, 0xF856A763, "c7b5f15d8e5d6026d44c0201a26056f7"),
}


class Disc:
    """The files of the Reason 3 CD in a directory, or in the directories inside it.

    Args:
        directory: The directory that holds the files of the CD.

    Attributes:
        directory: The directory, as given.
        installer: The path of "Install Reason.exe", the first one found in the directory.

    Raises:
        FileNotFoundError: When the directory holds no "Install Reason.exe".
    """

    def __init__(self, directory):
        self.directory = directory
        pattern = os.path.join(glob.escape(directory), "**", "*")
        names = sorted(glob.glob(pattern, recursive=True))
        found = [name for name in names if os.path.basename(name).lower() == INSTALLER]
        if not found:
            raise FileNotFoundError(
                f'The directory {directory} does not hold "Install Reason.exe" from the Reason 3 CD'
            )
        self.installer = found[0]

    @functools.cached_property
    def keys(self):
        """The keys of Reason's file encryption, found in Reason.exe, as Keys."""
        return find_keys(read_installer(self.installer, "Reason.exe"))

    @functools.cached_property
    def graintables(self):
        """The graintables of the Malstrom, by name."""
        return find_records(read_installer(self.installer, "Reason.rpcp"))


def find_keys(program):
    """Find the keys in Reason.exe, by their fingerprints.

    Args:
        program: The contents of Reason.exe (bytes).

    Returns:
        The Keys.

    Raises:
        ValueError: When a key is not found.
    """
    # At every fourth byte, a cheap checksum of 16 bytes finds a candidate, and the SHA-256 of
    # the key's whole length confirms it.
    starts = {crc: name for name, (_, crc, _) in FINGERPRINTS.items()}
    found = {}
    for pos in range(0, len(program) - 16, 4):
        name = starts.get(zlib.crc32(program[pos : pos + 16]))
        if name and name not in found:
            size, _, digest = FINGERPRINTS[name]
            if hashlib.sha256(program[pos : pos + size]).hexdigest()[:32] == digest:
                found[name] = program[pos : pos + size]
    missing = set(FINGERPRINTS) - set(found)
    if missing:
        raise ValueError(f"Reason.exe on this CD lacks the {', '.join(sorted(missing))}")

    def rows(round_):
        # The four rows of a round, each sixteen 32-bit words.
        return [list(struct.unpack("<16I", found[f"round {round_} row {k}"])) for k in range(4)]

    return Keys(
        modulus=int.from_bytes(found["modulus"], "big"),
        table_key=found["table key"],
        rounds=(rows(1), rows(2)),
    )


# The installer.


def read_installer(path, name):
    """The contents of one file in an Inno Setup 4.2.2 installer, checked against its hash.

    Args:
        path: The path of the installer.
        name: The name of the file in it, such as Reason.exe. Case does not matter.

    Returns:
        The contents of the file (bytes).

    Raises:
        OSError: When the installer cannot be opened.
        ValueError: When the installer is not that of Reason 3, does not hold the file, or the
            file does not match its MD5 hash.
    """
    with open(path, "rb") as f:
        if not os.fstat(f.fileno()).st_size:  # mmap refuses an empty file
            raise ValueError(f"The installer {path} is empty")
        data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    try:
        setup = [match.start() for match in re.finditer(SETUP_DATA, data)]
        if not setup:
            raise ValueError(f"The file {path} is not the installer of Reason 3")
        # The setup data starts with a 64-byte mark, and has two blocks: the header, with the
        # names of the files, and the entries, with the size and hash of each one.
        header, end = _block(data, setup[-1] + 64)
        entries, _ = _block(data, end)
        # The files are stored in the order of their names, after the uninstaller.
        names = []
        for match in re.finditer(rb"(?s)(.{4})\{app\}\\", header):
            length = struct.unpack("<I", match[1])[0]
            found = header[match.end() : match.start() + 4 + length].decode("latin-1")
            if "." in found.rpartition("\\")[2] and found not in names:
                names.append(found)
        index = next((i for i, n in enumerate(names) if n.lower() == name.lower()), None)
        if index is None:
            raise ValueError(f"The installer {path} holds no {name}")
        chunk = index + 1  # chunk 0 is the uninstaller
        chunks = [match.start() for match in re.finditer(re.escape(CHUNK_MARK), data)]
        entry = entries[ENTRY_SIZE * chunk : ENTRY_SIZE * (chunk + 1)]
        size, digest = struct.unpack("<Q", entry[20:28])[0], entry[36:52]  # MD5 of the file
        last = chunks[chunk + 1] if chunk + 1 < len(chunks) else setup[-1]
        contents = _unlzma(data[chunks[chunk] + 4 : last])[:size]
        # Programs are stored with the filter that _undo_calls takes off, so try again without.
        if hashlib.md5(contents).digest() != digest:
            contents = _undo_calls(contents)
        if hashlib.md5(contents).digest() != digest:
            raise ValueError(f"The file {name} in {path} is damaged")
        return contents
    except (struct.error, lzma.LZMAError, IndexError, EOFError) as error:
        raise ValueError(f"The installer {path} is damaged, or is not that of Reason 3") from error
    finally:
        data.close()


def _unlzma(data):
    """Unpack LZMA data that starts with its properties byte and dictionary size."""
    # The properties byte packs three numbers of the LZMA coder: (pb * 5 + lp) * 9 + lc.
    first = data[0]
    lc, lp, pb = first % 9, first // 9 % 5, first // 45
    size = struct.unpack("<I", data[1:5])[0]
    settings = {"id": lzma.FILTER_LZMA1, "lc": lc, "lp": lp, "pb": pb, "dict_size": size}
    return lzma.LZMADecompressor(lzma.FORMAT_RAW, filters=[settings]).decompress(data[5:])


def _block(data, at):
    """A block of the setup data: a checksum, its size, and LZMA data in parts of 4096 bytes,
    each behind a checksum of its own. Returns the unpacked block and where the next begins.
    """
    size = struct.unpack("<I", data[at + 4 : at + 8])[0]
    pos, end, packed = at + 9, at + 9 + size, b""  # checksum, size, packed flag
    while pos < end:
        part = data[pos + 4 : min(pos + 4100, end)]
        if zlib.crc32(part) != struct.unpack("<I", data[pos : pos + 4])[0]:
            raise ValueError("The setup data of the installer is damaged")
        packed += part
        pos += 4 + len(part)
    return _unlzma(packed), end


def _undo_calls(data):
    """Undo the filter that Inno Setup puts on programs, which makes the targets of calls and
    jumps absolute so that they pack better.
    """
    out = bytearray(data)
    left = target = 0
    for i, byte in enumerate(data):
        if left:
            target = (target + byte) & 0xFFFFFFFF
            out[i] = target & 255
            target >>= 8
            left -= 1
        elif byte in (0xE8, 0xE9):  # call and jmp, followed by a 32-bit target
            target = -(i + 5) & 0xFFFFFFFF
            left = 4
    return bytes(out)
