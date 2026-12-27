"""The chunks that a decoded song is made of.

A chunk is a 4-letter tag, a 4-byte size and data. The containers "CAT ", "FORM"
and "LIST" start with the kind of thing they hold, followed by more chunks.
This is the layout of the IFF format, where a chunk of odd size is followed by a zero byte.
"""

import struct

CONTAINERS = (b"CAT ", b"FORM", b"LIST")


def split_chunks(data):
    """Return (tag, data) for each chunk, and check that nothing is left over.

    Args:
        data: The bytes of the chunks, one after the other.

    Returns:
        A list of (tag, data) pairs of bytes. The data of a container still starts with its kind.

    Raises:
        ValueError: When bytes are left over, or a chunk runs past the end or has bad padding.
    """
    pos = 0
    out = []
    while pos < len(data):
        if pos + 8 > len(data):
            raise ValueError("There are stray bytes after the last chunk")
        size = struct.unpack(">I", data[pos + 4 : pos + 8])[0]
        end = pos + 8 + size
        if end > len(data) or data[end : end + size % 2] not in (b"", b"\0"):
            raise ValueError(f"The chunk at {pos} is damaged")
        out.append((data[pos : pos + 4], data[pos + 8 : end]))
        pos = end + size % 2
    return out


def find(chunks, *path):
    """Return the contents of every chunk at a path such as "CAT RS10", "SNGI".

    Args:
        chunks: Decoded chunks, as document.decode() gives them: a list of dicts with one key each.
        *path: The key of the chunk at each level, a container written as its tag and its kind.

    Returns:
        A list of the values found at the end of the path, which may be empty.
    """
    found = [c[path[0]] for c in chunks if path[0] in c]
    return found if len(path) == 1 else [x for f in found for x in find(f, *path[1:])]


def tree(data, depth=0):
    """Describe every chunk on a line of its own.

    A container shows its kind and size, and is followed by its chunks, indented. Any other chunk
    shows its size and the start of its data, with a dot for each byte that is not printable.

    Args:
        data: The bytes of the chunks.
        depth: How far in the lines are indented, two spaces for each step. Defaults to 0.

    Returns:
        A list of lines of text.
    """
    lines = []
    for tag, body in split_chunks(data):
        name = "  " * depth + tag.decode("latin-1")
        if tag in CONTAINERS:
            lines.append(f"{name} {body[:4].decode('latin-1')} {len(body)}")
            lines += tree(body[4:], depth + 1)
        else:
            text = "".join(chr(c) if 32 <= c < 127 else "." for c in body[:48])
            lines.append(f"{name} {len(body)} {text}")
    return lines
