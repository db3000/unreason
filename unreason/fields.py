"""Building blocks for describing binary layouts.

Each block has read(reader), which returns a plain value, and write(value),
which returns the bytes for it. A layout is described once and works both ways.

All numbers are big-endian, as Reason stores them. A varlen is a whole number in the
variable-length form of MIDI files: seven bits to a byte, the highest first, with the top bit set
in every byte but the last.
"""

import struct

from .music import note_name, note_number


class Reader:
    """Data that is read from the start on, a piece at a time.

    Args:
        data: The data (bytes).

    Attributes:
        data: The data.
        pos: Where the next read starts.
    """

    def __init__(self, data):
        self.data = data
        self.pos = 0

    def take(self, count):
        """The next bytes of the data.

        Args:
            count: How many bytes to take.

        Returns:
            The bytes, as a slice of the data.

        Raises:
            ValueError: When the data has fewer bytes left, or the count is below 0.
        """
        if count < 0 or self.pos + count > len(self.data):
            raise ValueError("The data ends too early")
        self.pos += count
        return self.data[self.pos - count : self.pos]

    def number(self, kind):
        """The next number of the data.

        Args:
            kind: The struct format of the number, such as "I" for an unsigned 32-bit one.

        Returns:
            The number.
        """
        return struct.unpack(">" + kind, self.take(struct.calcsize(kind)))[0]

    def varlen(self):
        """The next number of the data in the variable-length form of MIDI files.

        Returns:
            The number.
        """
        value = 0
        while True:
            byte = self.number("B")
            value = value << 7 | byte & 127
            if byte < 128:
                return value


def varlen(value):
    """The bytes of a number in the variable-length form of MIDI files.

    Args:
        value: The number, which is a time between events.

    Returns:
        The bytes.

    Raises:
        ValueError: When the number is below 0, so the events are not in time order.
    """
    if value < 0:
        raise ValueError("Events have to be in time order")
    out = [value & 127]
    while value > 127:
        value >>= 7
        out.insert(0, value & 127 | 128)
    return bytes(out)


class Number:
    """A number of a fixed size.

    Args:
        kind: The struct format of the number, such as "H" for an unsigned 16-bit one.
    """

    def __init__(self, kind):
        self.kind = kind

    def read(self, r):
        """The number.

        Args:
            r: The Reader, which moves past what it reads.
        """
        return r.number(self.kind)

    def write(self, value):
        """The bytes of a number."""
        return struct.pack(">" + self.kind, value)


class Flag:
    """A byte that is 0 for false and 1 for true."""

    def read(self, r):
        """The flag, as True or False.

        Args:
            r: The Reader, which moves past what it reads.

        Raises:
            ValueError: When the byte is neither 0 nor 1.
        """
        value = r.number("B")
        if value > 1:
            raise ValueError("Not a flag")
        return bool(value)

    def write(self, value):
        """The byte of a flag.

        Raises:
            ValueError: When the value is not True or False.
        """
        if value not in (True, False):
            raise ValueError(f"The value {value!r} should be true or false")
        return bytes([value])


class Choice:
    """A number shown as a name. Numbers without a name stay numbers.

    Args:
        kind: The struct format of the number.
        names: The names, as a dict by number, or as a list for the numbers from 0 on.
    """

    def __init__(self, kind, names):
        self.number = Number(kind)
        self.names = dict(names if isinstance(names, dict) else enumerate(names))
        self.codes = {name: code for code, name in self.names.items()}

    def read(self, r):
        """The name of the number, or the number if it has no name.

        Args:
            r: The Reader, which moves past what it reads.
        """
        value = self.number.read(r)
        return self.names.get(value, value)

    def write(self, value):
        """The bytes of a name, or of a number.

        Raises:
            ValueError: When the value is a name that is not one of the names.
        """
        if isinstance(value, str):
            if value not in self.codes:
                raise ValueError(f"The value {value!r} is not one of {', '.join(self.codes)}")
            value = self.codes[value]
        return self.number.write(value)


class Hex:
    """Bytes of a fixed number, shown in hex with spaces between them, as in "00 1f".

    Args:
        size: How many bytes.
    """

    def __init__(self, size):
        self.size = size

    def read(self, r):
        """The bytes in hex.

        Args:
            r: The Reader, which moves past what it reads.
        """
        return r.take(self.size).hex(" ")

    def write(self, value):
        """The bytes for text in hex.

        Raises:
            ValueError: When it is not the right number of bytes.
        """
        data = bytes.fromhex(value)
        if len(data) != self.size:
            raise ValueError(f"The value {value!r} has {len(data)} bytes instead of {self.size}")
        return data


class Chars:
    """Text of a fixed length, padded with zeros.

    Args:
        size: The length in bytes.
    """

    def __init__(self, size):
        self.size = size

    def read(self, r):
        """The text, without the zeros.

        Args:
            r: The Reader, which moves past what it reads.
        """
        return r.take(self.size).rstrip(b"\0").decode("latin-1")

    def write(self, value):
        """The bytes of a text, padded with zeros.

        Raises:
            ValueError: When the text is too long.
        """
        data = value.encode("latin-1")
        if len(data) > self.size:
            raise ValueError(f"The value {value!r} is too long")
        return data.ljust(self.size, b"\0")


class Text:
    """Text with its length in front.

    Reason 3 stores text that Latin-1 has no characters for as UTF-8, behind a mark.
    """

    wide = 0xFFFFFFFF  # the length that stands for the mark
    version = b"\xbc\x01\0\0\0"

    def read(self, r):
        """The text.

        Args:
            r: The Reader, which moves past what it reads.

        Raises:
            ValueError: When the mark is not followed by the version that is known.
        """
        size = r.number("I")
        if size != self.wide:
            return r.take(size).decode("latin-1")
        if r.take(len(self.version)) != self.version:
            raise ValueError("Unknown kind of text")
        return r.take(r.number("I")).decode("utf-8")

    def write(self, value):
        """The bytes of a text, in Latin-1 if it can be, and otherwise in UTF-8 behind the mark."""
        try:
            mark, data = b"", value.encode("latin-1")
        except UnicodeEncodeError:
            mark = struct.pack(">I", self.wide) + self.version
            data = value.encode("utf-8")
        return mark + struct.pack(">I", len(data)) + data


class Data:
    """Bytes with their number in front."""

    def read(self, r):
        """The bytes.

        Args:
            r: The Reader, which moves past what it reads.
        """
        return bytes(r.take(r.number("I")))

    def write(self, value):
        """The bytes with their number in front."""
        return struct.pack(">I", len(value)) + value


class Version:
    """A version number such as 2.5, as the byte 0xBC and four numbers of a byte each.

    The last two are left out of the text when both are 0.
    """

    def read(self, r):
        """The version, as text.

        Args:
            r: The Reader, which moves past what it reads.

        Raises:
            ValueError: When the first byte is not 0xBC.
        """
        data = r.take(5)
        if data[0] != 0xBC:
            raise ValueError("No version marker")
        parts = data[1:] if data[3:] != b"\0\0" else data[1:3]
        return ".".join(map(str, parts))

    def write(self, value):
        """The bytes of a version given as text."""
        parts = [int(p) for p in value.split(".")]
        return bytes([0xBC] + parts + [0] * (4 - len(parts)))


class List:
    """Items of one kind, with their number in front, or a fixed number of them.

    Args:
        item: The block for each item.
        count: The struct format of the number in front. Defaults to "I".
        size: The number of items, when it is fixed and not stored. Defaults to None.
    """

    def __init__(self, item, count="I", size=None):
        self.item = item
        self.count = count
        self.size = size

    def read(self, r):
        """The items, as a list.

        Args:
            r: The Reader, which moves past what it reads.

        Raises:
            ValueError: When the number is larger than the data could hold.
        """
        count = self.size if self.size is not None else r.number(self.count)
        if count > len(r.data):
            raise ValueError("Impossible count")
        return [self.item.read(r) for _ in range(count)]

    def write(self, value):
        """The bytes of a list of items.

        Raises:
            ValueError: When the list does not have the fixed number of items.
        """
        if self.size is not None and len(value) != self.size:
            raise ValueError(f"Expected {self.size} entries, found {len(value)}")
        head = b"" if self.size is not None else struct.pack(">" + self.count, len(value))
        return head + b"".join(map(self.item.write, value))


class Optional:
    """A flag byte, followed by the item if the flag is set.

    Args:
        item: The block for the item.
    """

    def __init__(self, item):
        self.item = item

    def read(self, r):
        """The item, or None if the flag is not set.

        Args:
            r: The Reader, which moves past what it reads.
        """
        return self.item.read(r) if Flag().read(r) else None

    def write(self, value):
        """The bytes of an item, or of no item for None."""
        return b"\0" if value is None else b"\1" + self.item.write(value)


class Row:
    """Several values on one line, written as a list.

    Args:
        *items: The block for each value, in order.
    """

    def __init__(self, *items):
        self.items = items

    def read(self, r):
        """The values, as a list.

        Args:
            r: The Reader, which moves past what it reads.
        """
        return [item.read(r) for item in self.items]

    def write(self, value):
        """The bytes of a list of values.

        Raises:
            ValueError: When the list does not have a value for each block.
        """
        if len(value) != len(self.items):
            raise ValueError(f"Expected {len(self.items)} values in {value!r}")
        return b"".join(i.write(v) for i, v in zip(self.items, value))


class Struct:
    """Named fields.

    A field with a third entry exists from that version on, and one with a fourth
    entry only before that version.

    Args:
        *fields: The fields in order, each a tuple of its name, its block, and maybe the
            versions, as text such as "2.5". The version of the struct is its field "version",
            which comes before any field that depends on it.
    """

    def __init__(self, *fields):
        self.fields = fields

    @staticmethod
    def _present(field, out):
        """Whether a field is there, for the version of the values read so far."""
        limits = [[int(part) for part in version.split(".")] for version in field[2:]]
        if not limits:
            return True
        version = [int(part) for part in out["version"].split(".")]
        return limits[0] <= version and all(version < limit for limit in limits[1:])

    def read(self, r):
        """The values of the fields that are there, by name, as a dict.

        Args:
            r: The Reader, which moves past what it reads.
        """
        out = {}
        for field in self.fields:
            if self._present(field, out):
                out[field[0]] = field[1].read(r)
        return out

    def write(self, value):
        """The bytes of a dict of values, for the fields that are there in its version.

        Raises:
            ValueError: When a field that is there has no value.
        """
        out = b""
        for field in self.fields:
            if self._present(field, value):
                if field[0] not in value:
                    raise ValueError(f"The field {field[0]!r} is missing")
                out += field[1].write(value[field[0]])
        return out


U8, S8, U16, S16, U32, S32 = map(Number, "BbHhIi")
VERSION, TEXT, FLAG = Version(), Text(), Flag()


class NoteName:
    """A key as a byte, shown as the name of the note."""

    def read(self, r):
        """The name of the note.

        Args:
            r: The Reader, which moves past what it reads.
        """
        return note_name(r.number("B"))

    def write(self, value):
        """The byte of a note given by its name."""
        return bytes([note_number(value)])


NOTE = NoteName()
