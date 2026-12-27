"""How an instrument hands its notes to its voices, and how the pitch glides between them.

The SubTractor, NN-19, Dr. REX and NN-XT do it in the same way. A slot plays one note at a time.
It has one voice, or in the NN-XT one for each zone that the note plays.

The number of slots is the polyphony of the device. In legato mode a note that comes while a slot
still holds one does not start the envelopes again, but only moves the pitch. With portamento the
pitch glides from the last note to the new one instead of jumping there.
"""

import math
from dataclasses import dataclass, field
from itertools import pairwise
from typing import NamedTuple

from ... import native
from ...native import settings
from ...song import Note
from ..buffers import curve
from ..formulas import BLOCK, filter_leak

Goal = settings("sampler", "Goal")


def glide_keep(portamento):
    """How much of the way to a goal is left after a block. Even at zero, it takes a few.

    Args:
        portamento: The Portamento knob, from 0 to 127.

    Returns:
        The part of the way that is left, as filter_leak gives it.
    """
    return filter_leak(7 * (127 - portamento))


@dataclass
class Phrase(Note):
    """What a slot plays from one start of its envelopes to the next.

    In legato mode, later notes only change the pitch and the velocity. They are in the moves,
    which are notes as well.

    Attributes:
        number: Counts all phrases of the keyboard.
        stop: In ticks, when another note takes the slot, or infinity.
        moves: The later notes of a legato phrase.
    """

    number: int = 0  # counts all phrases of the keyboard
    stop: float = math.inf  # in ticks, when another note takes the slot
    moves: list = field(default_factory=list)

    @property
    def notes(self):
        """The note that starts the phrase, and then its moves."""
        return [self, *self.moves]


class Turn(NamedTuple):
    """A new goal for the pitch of a slot.

    Attributes:
        time: When it comes, in ticks.
        key: The key of the note that sets the goal.
        starts: Whether a phrase starts here.
        jumps: Whether the pitch gets there at once.
    """

    time: int
    key: int
    starts: bool  # whether a phrase starts here
    jumps: bool  # whether the pitch gets there at once


class Glide(NamedTuple):
    """How the pitch of a slot moves.

    Attributes:
        cents: A curve of the pitch above that of the phrase, or None if it stands still.
        goals: The Goals of the pitch, in time order.
    """

    cents: object  # a curve, or None if it stands still
    goals: list

    def at(self, block):
        """The pitch itself in a block, on the scale of the goals.

        Args:
            block: The number of the block.

        Returns:
            The pitch: that of the last goal, or with a glide, that of the goal that started the
            phrase plus the curve.
        """
        before = [goal for goal in self.goals if goal.block <= block]
        if self.cents is None:
            return before[-1].cents
        return next(goal.cents for goal in reversed(before) if goal.starts) + self.cents[block]


class Slot:
    """A place for one note at a time on a Keyboard, with what it plays.

    Attributes:
        phrases: The Phrases that it plays, in time order.
        turns: The Turns of its pitch, in time order.
        note: The note whose key is down, or None.
        end: When the phrase is let go, in ticks.
        silent: When it can no longer be heard, in ticks.
        order: The count of its last note among all notes.
    """

    def __init__(self):
        self.phrases = []
        self.turns = []
        self.note = None  # the note whose key is down
        self.end = 0  # when the phrase is let go, which the sustain pedal can delay
        self.silent = 0  # when it can no longer be heard
        self.order = 0  # of the last note among all notes

    def pitch(self, keep, frames, frame, cents, changes=()):
        """The pitch above that of the note that started the phrase, in cents for every block.

        What a pitch keeps of its distance to a goal after a block is given by glide_keep. The
        frame is a function of a time in ticks. The function cents works out the pitch for a key
        and a block. The changes are blocks in which that may give something else, because a knob
        has moved. Returns a Glide.

        Args:
            keep: What the pitch keeps of its distance to a goal after a block.
            frames: The length of the song in frames.
            frame: A function that gives the frame of a time in ticks.
            cents: A function that gives the pitch for a key and a block.
            changes: The blocks in which a knob has moved.

        Returns:
            A Glide, whose curve is None when the pitch only ever jumps.
        """
        # In the same block a change comes before a turn. A change keeps the key of the last turn.
        moments = [(block, 0, None) for block in changes]
        moments += [(frame(turn.time) // BLOCK, 1, turn) for turn in self.turns]
        goals, last = [], None
        for block, _, turn in sorted(moments, key=lambda moment: moment[:2]):
            last = turn or last
            if last:
                starts, jumps = (turn.starts, turn.jumps) if turn else (False, False)
                goals.append(Goal(block, cents(last.key, block), starts, jumps))
        if all(
            after.cents == before.cents or (after.starts and after.jumps)
            for before, after in pairwise(goals)
        ):
            return Glide(None, goals)
        out = curve([], frames)
        native.sampler.glide_signal((Goal * len(goals))(*goals), keep, out)
        return Glide(out, goals)


class Keyboard:
    """Hands notes to a number of slots.

    A note goes to the first slot that is silent. Without one, it takes the place of the oldest
    note that was let go, or else of the oldest note. In legato mode, a note that has to take the
    place of one that is still held does not start anew. The slow argument says whether there is
    portamento. The function silent takes a phrase and the time in ticks of its end, which is
    infinite while the key is down. It returns the time from which the slot is free again, as a
    sample can end before its key is let go.

    Args:
        slots: How many slots there are, at least one.
        silent: The function that says when a slot is free again.
        legato: Whether the keyboard is in legato mode.
        slow: Whether there is portamento.
        returns: Whether a single slot goes back to a key that is still down. Defaults to True.

    Attributes:
        slots: The Slots.
        down: The notes that are held, by key.
        leads: Pairs of a time and the slot of each note that started while no key was down.
        count: How many notes were started.
        phrases: How many phrases were started.
    """

    def __init__(self, slots, silent, legato=False, slow=False, returns=True):
        self.slots = [Slot() for _ in range(max(slots, 1))]
        self.silent = silent
        self.legato = legato
        self.slow = slow
        # A single slot goes back to the lowest key that is still down when one is let go.
        self.returns = returns and len(self.slots) == 1
        self.down = {}  # the notes that are held, by key
        self.sustained = 0  # until when the pedal holds a note
        # The slots of the notes that started while no other key was down, with their times. The
        # envelopes at the CV outputs are those of the last one.
        self.leads = []
        self.count = 0  # of the notes that were started
        self.phrases = 0

    def play(self, notes, released):
        """Return the slots with what they play. Released is a function for the end of a note.

        That end is later than the note itself if the sustain pedal is down.

        Args:
            notes: The Notes to play.
            released: A function that gives the end of a note in ticks.

        Returns:
            The list of Slots.
        """
        # At the same time, a note ends before another one starts.
        events = [(note.start + note.length, 0, note) for note in notes]
        events += [(note.start, 1, note) for note in notes]
        for time, begins, note in sorted(events, key=lambda event: event[:2]):
            if begins:
                slot = self.press(time, note, note.velocity)
                if not self.down and self.sustained <= time:
                    self.leads.append((time, slot))
                self.down[note.key] = note
            else:
                self.let_go(time, note, released(note))
        return self.slots

    def choose(self, time):
        """The slot for a note that starts at a time, in ticks."""
        silent = [slot for slot in self.slots if slot.silent <= time]
        if silent:
            return silent[0]
        loose = [slot for slot in self.slots if slot.note is None]
        return min(loose or self.slots, key=lambda slot: slot.order)

    def press(self, time, note, velocity):
        """Give a note to a slot, where it starts a phrase or, in legato mode, moves the pitch.

        Args:
            time: When the key goes down, in ticks.
            note: The Note.
            velocity: Its velocity, which is the last one when a single slot goes back to a key.

        Returns:
            The Slot that plays it.
        """
        slot = self.choose(time)
        self.count += 1
        held = slot.end > time
        starts = not (self.legato and held and slot.silent > time)
        # What the first note would glide from is not stored in the song.
        jumps = not self.slow or (starts and self.legato) or not slot.turns
        slot.turns.append(Turn(time, note.key, starts, jumps))
        if starts:
            if held:
                slot.phrases[-1].length = time - slot.phrases[-1].start
            if slot.phrases:
                slot.phrases[-1].stop = time
            slot.phrases.append(Phrase(time, note.key, velocity, 0, self.phrases))
            self.phrases += 1
        else:
            slot.phrases[-1].moves.append(Note(time, note.key, velocity, 0))
        slot.note, slot.end, slot.order = note, math.inf, self.count
        slot.silent = self.silent(slot.phrases[-1], math.inf)
        self.velocity = velocity
        return slot

    def let_go(self, time, note, end):
        """Let go of a note. A single slot may go back to the lowest key that is still down.

        Args:
            time: When the key comes up, in ticks.
            note: The Note.
            end: When the note ends, in ticks, later than the time if the sustain pedal holds it.
        """
        if self.down.get(note.key) is note:
            del self.down[note.key]
        if end > time:
            self.sustained = max(self.sustained, end)
        for slot in self.slots:
            if slot.note is note:
                if self.returns and self.down and end == time:
                    self.press(time, self.down[min(self.down)], self.velocity)
                    return
                phrase = slot.phrases[-1]
                phrase.length = end - phrase.start
                slot.note, slot.end = None, end
                slot.silent = self.silent(phrase, end)
