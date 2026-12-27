"""The patterns of the Redrum and the Matrix, with their steps shown as text.

The Redrum is the drum machine of Reason, with ten drums, and the Matrix is a step sequencer that
sends a note, a gate and a curve to other devices through CV cables. Each holds 32 patterns,
A1 to D8, and a pattern is a row of steps for each drum, or for each part of the Matrix.
"""

import struct

from .fields import FLAG, U8, U16, U32, VERSION, Choice, Struct
from .music import STEP_SIZES, note_name, note_number


def read_steps(r, count):
    """Read one row of steps. A byte with the top bit set repeats the next one.

    The low 7 bits of such a byte say how many times.

    Args:
        r: The Reader.
        count: How many steps the row has.

    Returns:
        A list of the steps, as numbers.

    Raises:
        ValueError: When a repeat runs past the end of the row.
    """
    row = []
    while len(row) < count:
        byte = r.number("B")
        row += [r.number("B")] * (byte & 127) if byte & 128 else [byte]
    if len(row) != count:
        raise ValueError("A pattern row is too long")
    return row


def write_steps(row):
    """The bytes for a row of steps, where a step that repeats is written once with its count.

    Args:
        row: A list of steps, as numbers below 128.

    Returns:
        The bytes, as read_steps() reads them.
    """
    out = b""
    pos = 0
    while pos < len(row):
        end = pos
        while end < len(row) and row[end] == row[pos]:
            end += 1
        out += bytes([end - pos | 128, row[pos]]) if end - pos > 1 else bytes([row[pos]])
        pos = end
    return out


def draw(row):
    """Show steps as text, with a dot for an empty one.

    The dots at the end are left out, so an empty row is "".

    Args:
        row: A list of steps, as numbers from 0 to 9.

    Returns:
        The text, with a digit for each step.
    """
    return "".join(str(v) if v else "." for v in row).rstrip(".")


def undraw(text, count):
    """The steps of a row that draw() shows as text, with empty ones at the end.

    Args:
        text: The text, with a digit or a dot for each step.
        count: How many steps the row has.

    Returns:
        A list of the steps, as numbers.

    Raises:
        ValueError: When the text has more than count steps.
    """
    row = [0 if c == "." else int(c) for c in str(text).ljust(count, ".")]
    if len(row) != count:
        raise ValueError(f"The pattern row {text!r} has more than {count} steps")
    return row


class Patterns:
    """The 32 patterns of a Redrum or Matrix, where empty ones are left out.

    A subclass reads and writes the rows of a pattern, and gives the tail: the fields that
    follow the patterns.

    Attributes:
        head: The fields in front of each pattern: its length, resolution and shuffle.
        plain: How an empty pattern looks, which is the same as a pattern that is left out.
    """

    head = Struct(("steps", U8), ("resolution", Choice("B", STEP_SIZES)), ("shuffle", FLAG))
    plain = {"steps": 16, "resolution": "1/16", "shuffle": False}

    @staticmethod
    def name(index):
        """The name of a pattern by its number from 0, such as "A1" for 0 and "D8" for 31."""
        return "ABCD"[index // 8] + str(index % 8 + 1)

    def read(self, r):
        """Read the patterns.

        Args:
            r: The Reader.

        Returns:
            A dict with the version, the patterns that are not empty by name, and the tail.

        Raises:
            ValueError: When there are not 32 patterns.
        """
        out = {"version": VERSION.read(r)}
        if r.number("I") != 32:
            raise ValueError("Expected 32 patterns")
        out["patterns"] = {}
        for i in range(32):
            pattern = self.head.read(r)
            pattern.update(self.read_rows(r))
            if pattern != self.plain:
                out["patterns"][self.name(i)] = pattern
        out.update(self.tail.read(r))
        return out

    def write(self, value):
        """The bytes of patterns as read() gives them, with the ones left out made empty.

        Args:
            value: The dict that read() returns.

        Returns:
            The bytes.

        Raises:
            ValueError: When there is a pattern with a name that does not exist.
        """
        unknown = set(value["patterns"]) - set(map(self.name, range(32)))
        if unknown:
            raise ValueError(f"There is no pattern {', '.join(map(str, unknown))}")
        out = VERSION.write(value["version"]) + struct.pack(">I", 32)
        for i in range(32):
            pattern = {**self.plain, **value["patterns"].get(self.name(i), {})}
            out += self.head.write(pattern) + self.write_rows(pattern)
        return out + self.tail.write(value)


class RedrumPatterns(Patterns):
    """The patterns of a Redrum, with rows of 64 steps of hits and flams for ten drums."""

    tail = Struct()

    def read_rows(self, r):
        """Read the hits and flams of each drum, where empty ones are left out.

        Args:
            r: The Reader.

        Returns:
            {"drums": {number: {"hits": text, "flam": text}}}, or {} if all are empty.
        """
        drums = {}
        for drum in range(1, 11):
            lane = {key: draw(read_steps(r, 64)) for key in ("hits", "flam")}
            lane = {key: row for key, row in lane.items() if row}
            if lane:
                drums[drum] = lane
        return {"drums": drums} if drums else {}

    def write_rows(self, pattern):
        """The bytes of the rows of a pattern as read_rows() gives them.

        Args:
            pattern: The pattern, with the drums that are not empty.

        Returns:
            The bytes.
        """
        out = b""
        for drum in range(1, 11):
            lane = pattern.get("drums", {}).get(drum, {})
            for key in ("hits", "flam"):
                out += write_steps(undraw(lane.get(key, ""), 64))
        return out


class MatrixPatterns(Patterns):
    """The patterns of a Matrix, with rows of 32 steps for its curve, notes and gates."""

    tail = Struct(("selected_bank", U32), ("show_curve", U16), ("octave", U32))
    plain = {
        **Patterns.plain,
        "curve": [0] * 32,
        "notes": [note_name(60)] * 32,
        "gate": [0] * 32,
        "tie": "",
    }

    def read_rows(self, r):
        """Read the curve, the notes, the gates and the ties of a pattern.

        Args:
            r: The Reader.

        Returns:
            A dict with the lists "curve", "notes" (as names) and "gate", and the text "tie".

        Raises:
            ValueError: When a row has a type other than 0.
        """
        rows = []
        for _ in range(3):
            if r.number("B"):
                raise ValueError("Unknown row type")
            rows.append(read_steps(r, 32))
        return {
            "curve": rows[0],
            "notes": list(map(note_name, rows[1])),
            # The lowest bit of a gate step is the tie, which keeps the gate open all through it.
            "gate": [v & 126 for v in rows[2]],
            "tie": draw([v & 1 for v in rows[2]]),
        }

    def write_rows(self, pattern):
        """The bytes of the rows of a pattern as read_rows() gives them.

        Args:
            pattern: The pattern.

        Returns:
            The bytes.

        Raises:
            ValueError: When a row does not have 32 steps.
        """
        rows = (
            pattern["curve"],
            list(map(note_number, pattern["notes"])),
            [v | t for v, t in zip(pattern["gate"], undraw(pattern["tie"], 32))],
        )
        if any(len(row) != 32 for row in rows):
            raise ValueError("A Matrix row has to have 32 steps")
        return b"".join(b"\0" + write_steps(row) for row in rows)
