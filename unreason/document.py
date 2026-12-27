"""Turn decoded song data into plain Python values and back.

decode() returns nested lists, dicts, strings and numbers, and encode() turns
them back into the same bytes. A chunk that is not understood, or that would not
come back exactly the same, is kept as {"raw": ...}.

A chunk is a tagged piece of the file (see chunks.py), and its layout says what its bytes mean
(see layouts.py). A patch holds the sound settings of one device, in a FORM PTCH: inside the
device in a song, or alone in a patch file.
"""

import struct

from .chunks import CONTAINERS, split_chunks
from .devices import add_names
from .fields import Reader
from .layouts import BODIES, DEVICE_BODY, LAYOUTS, PATCH_BODY


def raw(data):
    """A chunk that is kept as it is: as hex text if it is short, and as bytes if not.

    Args:
        data: The bytes of the chunk.

    Returns:
        A dict with the one key "raw".
    """
    return {"raw": data.hex(" ") if len(data) <= 512 else data}


def _decode_leaf(tag, data, parent, device):
    """A chunk that holds no others as a value, or as raw() when its layout does not fit."""
    if not data:
        return None
    layout = LAYOUTS.get((parent, tag))
    kind = None
    if tag == "BODY" and parent in ("DEVI", "PTCH") and device:
        table = PATCH_BODY if parent == "PTCH" else DEVICE_BODY
        kind = table.get(device["type"]) or table.get(device.get("model"))
        layout = BODIES.get(kind)
    if layout is None:
        return raw(data)
    try:
        r = Reader(data)
        value = layout.read(r)
        if r.pos != len(data) or layout.write(value) != data:
            return raw(data)
    except (ValueError, struct.error, KeyError):
        return raw(data)
    return {"layout": kind, **value} if kind else value


def _decode(data, parent="", device=None):
    """The chunks in some data as a list of dicts with one key each, under the kind parent."""
    out = []
    parts = split_chunks(data)
    if parent in ("DEVI", "PTCH"):
        # Older songs give the model of a device only in its patch.
        for tag, body in parts:
            if tag == b"DESC":
                device = {**(device or {}), **_decode_leaf("DESC", body, parent, None)}
    for tag, body in parts:
        name = tag.decode("latin-1")
        if tag in CONTAINERS:
            kind = body[:4].decode("latin-1")
            out.append({f"{name.strip()} {kind}": _decode(body[4:], kind, device)})
        else:
            out.append({name: _decode_leaf(name, body, parent, device)})
    return out


def raw_bytes(value):
    """The bytes of a chunk that was kept with raw().

    Args:
        value: The dict that raw() made.

    Returns:
        The bytes of the chunk.
    """
    data = value["raw"]
    return bytes.fromhex(data) if isinstance(data, str) else data


def _encode_leaf(tag, value, parent):
    if value is None:
        return b""
    if "raw" in value:
        return raw_bytes(value)
    layout = BODIES[value["layout"]] if "layout" in value else LAYOUTS[parent, tag]
    return layout.write(value)


def _encode(chunks, parent=""):
    out = b""
    for chunk in chunks:
        ((key, value),) = chunk.items()
        name, _, kind = key.partition(" ")
        try:
            if name.ljust(4).encode("latin-1") in CONTAINERS and len(kind) == 4:
                tag = name.ljust(4)
                body = kind.encode("latin-1") + _encode(value, kind)
            else:
                tag = key
                body = _encode_leaf(tag, value, parent)
        except (ValueError, TypeError, KeyError, struct.error) as error:
            raise ValueError(f"The field {key}: {error}") from error
        out += tag.encode("latin-1") + struct.pack(">I", len(body)) + body + b"\0" * (len(body) % 2)
    return out


def decode(data):
    """The chunks of a decrypted song or patch as plain values, with the names for the reader.

    Args:
        data: The bytes that crypto.load() gives.

    Returns:
        A list of dicts with one key each: the tag of a chunk, or the tag and kind of a container.

    Raises:
        ValueError: When the values would not encode back to the same bytes.
    """
    chunks = _decode(data)
    add_names(chunks)
    if _encode(chunks) != data:
        raise ValueError("The decoded data does not convert back to the same file")
    return chunks


def encode(chunks):
    """The bytes of chunks as decode() gives them.

    Args:
        chunks: A list of dicts with one key each, as decode() returns.

    Returns:
        The bytes of the chunks.

    Raises:
        ValueError: When a chunk does not fit its layout; the message starts with its key.
    """
    return _encode(chunks)
