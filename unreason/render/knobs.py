"""How devices follow their knobs and CV inputs while a song plays.

A knob is any setting of a device, which automation in the song can move. A CV input (CV is
short for control voltage) takes a control signal from another device by cable, as cv.py works it
out, and its trim knob scales the signal. Time runs in blocks of 64 frames here, and a device
reads its knobs once in eight of them, at its turn.
"""

import math
from bisect import bisect_left, bisect_right

from ..song import EXTERNAL
from .buffers import scaled
from .formulas import BLOCK, RATE

TURNS = 8  # Reason reads the knobs of a device once in so many blocks


def next_turn(block, turn):
    """The first block from this one on that has a turn. Without a turn, every block has it.

    Args:
        block: The number of the block.
        turn: The number of the first block in which the device reads its knobs, from 0 to 7,
            or None.

    Returns:
        The number of the block.
    """
    return block if turn is None else block + (turn - block) % TURNS


class Knobs:
    """The knobs of a device, and the signals at its CV inputs.

    Functions that work something out from them get a function to read them with. It takes the
    name of a knob or an input, and an input without a cable is always 0.

    Args:
        device: The device.
        song: The song, for its time.
        frames: How many frames the song plays.
        cv: The Signals of the song's CV cables, or None if there are none.

    Attributes:
        signals: The signals of the CV inputs that have been asked for, by name, after trim.
    """

    def __init__(self, device, song, frames, cv=None):
        self.device = device
        self.song = song
        self.frames = frames
        self.cv = cv
        self.signals = {}

    def is_knob(self, name):
        """Whether a name is that of a knob, and not that of a CV input.

        Args:
            name: The name of a knob or of a CV input.

        Returns:
            True for a knob, including the external modulation that some devices have.
        """
        return name in self.device.settings or name == EXTERNAL

    def signal(self, name):
        """The signal at a CV input after its trim knob, or None without a cable.

        Args:
            name: The name of the input.

        Returns:
            A ctypes array with a number for every block, or None. It is kept for later calls.
        """
        if name not in self.signals:
            self.signals[name] = self.cv and self.cv.trimmed(self.device, name)
        return self.signals[name]

    def untrimmed(self, name):
        """The signal at an input for a gate, where the trim knob does not count.

        Args:
            name: The name of the input.

        Returns:
            The signal as it comes from the cable, or None without one.
        """
        return self.cv and self.cv.into(self.device, name)

    def scaled(self, name, scale):
        """The signal at a CV input after its trim knob, times a number, or None.

        Args:
            name: The name of the input.
            scale: The number to multiply it by.

        Returns:
            The scaled signal, or None without a cable.
        """
        return scaled(self.signal(name), scale)

    def reader(self, block, time):
        """The function that reads the knobs at a moment, given in blocks and in ticks.

        Args:
            block: The block, for the CV inputs.
            time: The moment in ticks, for the knobs.

        Returns:
            A function that takes the name of a knob or input and returns its value.
        """

        def now(name):
            if self.is_knob(name):
                return self.device.at(name, time)
            signal = self.signal(name)
            return signal[block] if signal else 0

        return now

    def after(self, block):
        """The function that reads the knobs as they stand at the end of a block.

        Args:
            block: The block. Before block 0, the knobs are read at the start.

        Returns:
            A function as reader makes.
        """
        if block < 0:
            return self.reader(0, 0)
        # Just before the first frame of the next block, so that a move there does not count.
        return self.reader(block, self.song.ticks(((block + 1) * BLOCK - 1e-6) / RATE))

    def changes(self, turn, names=None):
        """The blocks in which the device finds that a knob or a signal has moved.

        The device looks once in eight blocks, and the turn is the number of that block, or None
        if it looks in all of them. The names say which knobs and inputs matter, if that is not all.

        Args:
            turn: The device's turn, from 0 to 7, or None.
            names: The names of the knobs and inputs that matter, or None for all knobs and the
                inputs read so far. Defaults to None.

        Returns:
            The numbers of the blocks, in order, all within the song.
        """
        blocks = set()
        for name in filter(self.is_knob, names or self.device.settings):
            for time, _ in self.device.automated(name):
                blocks.add(next_turn(int(self.song.seconds(time) * RATE) // BLOCK, turn))
        # Without names, every input counts that a function has asked for.
        inputs = [n for n in names if not self.is_knob(n)] if names else list(self.signals)
        # A signal can change at any block, so then the device looks at every one of its turns.
        if any(self.signal(name) for name in inputs):
            blocks.update(range(turn or 0, self.frames // BLOCK, 1 if turn is None else TURNS))
        return sorted(block for block in blocks if block < self.frames // BLOCK)

    @staticmethod
    def between(blocks, first, last):
        """Those of some blocks in order that come after the first and before the last one.

        Args:
            blocks: The numbers of the blocks, in order.
            first: The block after which to start.
            last: The block before which to stop.

        Returns:
            The list of the blocks in between.
        """
        return blocks[bisect_right(blocks, first) : bisect_left(blocks, last)]

    def follow(self, work_out, turn, names=None, late=False):
        """Work something out at the start, and again whenever a knob or a signal moves.

        If the knobs are read late, at the end of their block, they count from the next block on.
        The other arguments are as in changes. Returns pairs of the first block and the result.

        Args:
            work_out: A function that takes a function to read the knobs with, as reader makes.
            turn: The device's turn, as in changes.
            names: The knobs and inputs that matter, as in changes. Defaults to None.
            late: Whether the knobs are read at the end of their block. Defaults to False.

        Returns:
            A list of (block, result), the first one for block 0.
        """
        results = [(0, work_out(self.reader(0, 0)))]
        for block in self.changes(turn, names):
            results.append((block + late, work_out(self.after(block))))
        return results

    def table(self, work_out, turn, names=None, late=False):
        """The settings for a loop in Cython, as an array with a row for every change.

        The function makes a structure. A row begins with the frame from which it counts, and
        the last one is never reached. The other arguments are as in follow.

        Args:
            work_out: A function as in follow, which returns a ctypes structure with a field
                start.
            turn: The device's turn, as in changes.
            names: The knobs and inputs that matter, as in changes. Defaults to None.
            late: Whether the knobs are read at the end of their block. Defaults to False.

        Returns:
            A ctypes array of the structures, with one more row at the end whose start is
            infinity.
        """
        rows = self.follow(work_out, turn, names, late)
        table = (type(rows[0][1]) * (len(rows) + 1))(*(settings for _, settings in rows))
        for row, (block, _) in zip(table, rows):
            row.start = block * BLOCK
        table[len(rows)].start = math.inf
        return table
