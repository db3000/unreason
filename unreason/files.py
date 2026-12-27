"""Reading songs and writing results.

A song is a .rns file, or a .rps for a published song, which Reason locks so that it can be played
but not changed. Inside, a song is made of chunks (see chunks.py). Encrypted songs and patches need
the keys from the Reason 3 CD, which disc.py finds and crypto.py uses.
"""

import os
import zlib

from .chunks import split_chunks
from .crypto import load


def is_encrypted(raw):
    """Whether the bytes of a file are encrypted, and not plain chunks.

    A published song starts with a FORM of the kind RPS2 that wraps its encrypted part.

    Args:
        raw: The whole file (bytes).

    Returns:
        True unless the file is plain chunks.
    """
    return not (raw[:4] in (b"CAT ", b"FORM") and raw[8:12] != b"RPS2")


def read_song(path, keys=None):
    """Return the decoded data of a song or patch, encrypted or not.

    The keys are those that disc.py finds, and only an encrypted file needs them.

    Args:
        path: The file of the song or patch.
        keys: The Keys from the Reason 3 CD, or None.

    Returns:
        The decoded bytes, which are chunks.

    Raises:
        OSError: When the file cannot be opened.
        ValueError: When the file cannot be decoded, or is encrypted and there are no keys.
    """
    with open(path, "rb") as f:
        raw = f.read()
    if not is_encrypted(raw):
        return raw
    if keys is None:
        raise ValueError(f"The song {path} is encrypted, which needs the keys from the Reason 3 CD")
    try:
        return load(raw, keys)
    except (ValueError, KeyError, zlib.error) as error:
        raise ValueError(f"The song {path} could not be read: {error}") from error


def read_splash(path):
    """The picture that Reason shows when it opens a published song, or None.

    It is a JPEG file. Published songs have it in front of the encrypted part, among the texts
    for web sites. Other songs have it with everything else, as the splash of a Song.

    Args:
        path: The file of the song.

    Returns:
        The bytes of the JPEG file, or None if the song is not published or has no picture.
    """
    with open(path, "rb") as f:
        raw = f.read()
    if raw[:4] != b"FORM" or raw[8:12] != b"RPS2":
        return None
    try:
        for _, item in split_chunks(dict(split_chunks(raw[12:]))[b"CAT "][4:]):
            parts = dict(split_chunks(item[4:]))
            if parts[b"WWID"].endswith(b"SONGSPLASH"):
                return parts[b"BODY"]
    except (ValueError, KeyError):
        pass  # a song can be played without its picture
    return None


def check_new(path):
    """Make sure that nothing is at a path yet.

    Args:
        path: Where a file is to be written.

    Raises:
        FileExistsError: When something is already there.
    """
    if os.path.exists(path):
        raise FileExistsError(f"The file {path} already exists, so nothing was written")


def write_new(path, data):
    """Write a file, but never over an existing one.

    Args:
        path: Where to write it.
        data: What to write (bytes).

    Raises:
        FileExistsError: When something is already there.
    """
    check_new(path)
    with open(path, "xb") as f:
        f.write(data)
