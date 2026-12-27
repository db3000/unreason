"""The control signals between devices, which Reason calls CV and gates.

A signal has one number for every block of 64 frames, as in Reason. Most run from
0 to 1. The signals themselves are made by the devices: see sources.py for those that do nothing
else, and the method control of the instruments. An effect fills its Outlets while it runs.

A gate signal is above 0 while a note is held, and its level gives the velocity. A CV signal
gives a key, or turns a knob of the device that it goes to.
"""

import ctypes

from ..song import Automation, Note, Track
from .buffers import curve
from .formulas import BLOCK, RATE, clamp
from .instruments import INSTRUMENTS
from .knobs import TURNS
from .sources import SOURCES

MIDDLE = 64  # the key that a gate plays if there is no cable for the notes
SILENT = 0.001


def cut_off(level):
    """A velocity or a key from the signal for it, as most instruments work it out.

    Args:
        level: The level of the signal, from 0 to 1.

    Returns:
        A whole number from 0 to 127, rounded down.
    """
    return clamp(int(level * 127), 0, 127)


def rounded(level):
    """The same as the SubTractor, the Redrum and the Combinator do it.

    Args:
        level: The level of the signal, from 0 to 1.

    Returns:
        A whole number from 0 to 127, rounded to the nearest.
    """
    return clamp(round(level * 127), 0, 127)


def at_least_one(level):
    """The same as the ECF-42 does it, where a gate is open or closed first of all.

    Args:
        level: The level of the signal, from 0 to 1.

    Returns:
        0 for a signal of SILENT or less, and otherwise a whole number from 1 to 127.
    """
    return clamp(int(level * 127), 1, 127) if level > SILENT else 0


# How a device gets notes through its cables: the input for the gate, the input for the key if
# there is one, and how it works out its numbers. The Redrum asks for its hits itself.
MONO = "Mono Gate Input", "Mono CV Input"
NOTE_INPUTS = {
    "SubTractor": (*MONO, rounded),
    "Combinator": (*MONO, rounded),
    "ECF-42 Filter": ("Env Gate", None, at_least_one),
}
USUAL_INPUTS = (*MONO, cut_off)


class Outlets:
    """The CV outputs of an effect that have a cable. The effect fills them while it runs.

    Args:
        jacks: The names of the outputs that have a cable.
        frames: The length of the song in frames.

    Attributes:
        signals: The signal of each output, by its name.
        taken: The names of the outputs that the effect asked for.
    """

    def __init__(self, jacks, frames):
        self.signals = {jack: curve([], frames) for jack in jacks}
        self.taken = set()

    def get(self, jack):
        """The empty signal for a jack, or None without a cable.

        Args:
            jack: The name of the output.

        Returns:
            The signal, which the effect fills in, or None.
        """
        if jack in self.signals:
            self.taken.add(jack)
        return self.signals.get(jack)

    def filled(self, jack):
        """The signal of a jack, or None if the effect does not know this output.

        Args:
            jack: The name of the output.

        Returns:
            The signal, or None if the effect never asked for it.
        """
        return self.signals[jack] if jack in self.taken else None


class Signals:
    """The signals of all CV cables in a song, which are worked out when a device asks for them.

    The signals of effects depend on sound, so there is a function to get those. It takes the
    device and the jack.

    Args:
        song: The Song.
        frames: The length of the song in frames.
        library: The Library, for instruments that make signals. Defaults to None.
        of_effect: The function for the signals of effects. Defaults to one that gives None.

    Attributes:
        blocks: The number of blocks that a signal has.
        cables: The CV cables of the song.
        ready: The signals that come out of the devices, by number and jack.
        players: The instruments that were asked for signals, by number.
        connected: The numbers of the devices that got their notes.
        followed: The inputs that were asked for, by number and jack.
    """

    def __init__(self, song, frames, library=None, of_effect=None):
        self.song = song
        self.frames = frames
        self.library = library
        self.of_effect = of_effect or (lambda device, jack: None)
        self.blocks = frames // BLOCK + 1
        self.cables = [cable for cable in song.cables if cable.kind == "CV"]
        self.ready = {}  # the signals that come out of the devices, by number and jack
        self.players = {}  # the instruments that were asked for signals, by number
        self.connected = set()  # the numbers of the devices that got their notes
        self.followed = set()  # the inputs that were asked for, by number and jack

    def connect(self):
        """Give the devices the notes and the automation that come through their cables.

        The Combinators go first, because they pass everything on to the devices inside.
        """
        everything = self.song.devices.values()
        for device in sorted(everything, key=lambda device: device.info.name != "Combinator"):
            self.connect_device(device)

    def connect_device(self, device):
        """Give one device the notes through its cables, and a Combinator its rotaries, once."""
        if device.number in self.connected:
            return
        self.connected.add(device.number)
        notes = self.gate_notes(device)
        if notes:
            self.song.add_track(Track(device.name, device, notes, []))
        if device.info.name == "Combinator":
            self.turn_rotaries(device)

    def gate_notes(self, device):
        """The notes that a device gets through its cables.

        Args:
            device: The device.

        Returns:
            A list of Note, which is empty without a cable at its gate.
        """
        gate, pitch, number = NOTE_INPUTS.get(device.info.name, USUAL_INPUTS)
        return self.notes(device, gate, number, pitch)

    def turn_rotaries(self, combinator):
        """Turn a signal at a rotary into automation, which goes on to the devices inside.

        The signal is read as often as Reason reads the knobs, and added to the rotary.

        Args:
            combinator: The Combinator.
        """
        for name in (f"Rotary {k}" for k in range(1, 5)):
            signal = self.trimmed(combinator, name + " CV In", 127)
            if signal is None:
                continue
            events, before = [], None
            for block in range(0, self.blocks, TURNS):
                time = self.ticks(block) if block else 0
                knob = combinator.at(name, time)
                value = clamp(round(knob + signal[block]), 0, 127)
                # When the rotary's own automation moves, a value is written here as well, after it.
                if (knob, value) != before:
                    events.append((time, value))
                    before = knob, value
            lane = Automation(combinator.settings[name].controller, name, events)
            self.song.add_track(Track(combinator.name, combinator, [], [lane]))

    def signal(self, numbers):
        """A signal with these numbers, as a ctypes array of floats as long as the song.

        Args:
            numbers: An iterable of numbers, one for each block, at most blocks of them.

        Returns:
            The signal, where blocks without a number are 0.
        """
        return (ctypes.c_float * self.blocks)(*numbers)

    def into(self, device, jack):
        """The signal at an input as it comes, or None if there is no cable.

        Args:
            device: The device.
            jack: The name of the CV input.

        Returns:
            The signal, or None.
        """
        for cable in self.cables:
            if cable.target is device and cable.input == jack:
                self.followed.add((device.number, jack))
                return self.out_of(cable.source, cable.output)
        return None

    def trimmed(self, device, jack, scale=1):
        """The signal at an input after its trim knob.

        Args:
            device: The device.
            jack: The name of the CV input.
            scale: What the signal is multiplied by as well. Defaults to 1.

        Returns:
            A new signal, or None if there is no cable.
        """
        signal = self.into(device, jack)
        if signal is None:
            return None
        scale *= device.trim(jack)
        return self.signal(value * scale for value in signal)

    def out_of(self, device, jack):
        """The signal at an output, or None if there is none or it is not done.

        Each signal is made once. A cable that leads back to a signal that is being made gets None.

        Args:
            device: The device.
            jack: The name of the CV output.

        Returns:
            The signal, or None.
        """
        key = device.number, jack
        if key not in self.ready:
            self.ready[key] = None  # for a cable that leads back
            self.ready[key] = self.make(device, jack)
        return self.ready[key]

    def make(self, device, jack):
        """Work out the signal at an output: by a source, an instrument or an effect.

        Args:
            device: The device.
            jack: The name of the CV output.

        Returns:
            The signal, or None if there is none or it is not done.
        """
        if device.info.name in SOURCES:
            return SOURCES[device.info.name](self, device, jack)
        kind = INSTRUMENTS.get(device.info.name)
        if kind is None:
            self.connect()  # as the sound in an effect may come from any device
            return self.of_effect(device, jack)
        if device.number not in self.players:
            self.connect_device(device)
            made = kind(device, self.song, self.library, self.frames, self)
            self.players[device.number] = made
        return self.players[device.number].control(jack)

    def ignore(self, device, jacks):
        """Count CV inputs of a device as followed, because they do not matter.

        Args:
            device: The device.
            jacks: The names of the CV inputs.
        """
        self.followed.update((device.number, jack) for jack in jacks)

    def not_followed(self, numbers):
        """The cables into these devices that were not used.

        Args:
            numbers: The numbers of the devices.

        Returns:
            A list of the CV cables whose input was never asked for.
        """
        return [
            cable
            for cable in self.cables
            if cable.target.number in numbers
            and (cable.target.number, cable.input) not in self.followed
        ]

    def hits(self, device, drum):
        """The notes for a drum of a Redrum.

        Args:
            device: The Redrum.
            drum: The number of the drum, from 1 to 10.

        Returns:
            A list of Note, all on the middle key.
        """
        return self.notes(device, f"Gate In {drum}", rounded)

    def notes(self, device, gate, number, pitch=None):
        """The notes that a gate and a signal for the key play.

        The number is a function that works out velocities and keys. A note starts whenever the
        gate opens, and also when the key changes while it is open. They all end when it closes.

        Args:
            device: The device.
            gate: The name of the input for the gate.
            number: The function that turns a level into a velocity or a key.
            pitch: The name of the input for the key, or None to play the key MIDDLE.

        Returns:
            A list of Note, with times in ticks. A note still open at the end lasts to the end.
        """
        gate, pitch = self.into(device, gate), pitch and self.into(device, pitch)
        if gate is None:
            return []
        notes, playing = [], []
        velocity = last = 0
        for block, level in enumerate(gate):
            before, velocity = velocity, number(level)
            if not velocity:
                if before:
                    for note in playing:
                        note.length = self.ticks(block) - note.start
                    playing = []
                continue
            # A tenth of a key more, so a signal just under a key is not taken for the one below.
            key = MIDDLE if pitch is None else number(pitch[block] + 0.1 / 127)
            if not before or key != last:
                last = key
                playing.append(Note(self.ticks(block), key, velocity, 0))
                notes.append(playing[-1])
        for note in playing:
            note.length = self.song.end - note.start
        return notes

    def block(self, time):
        """The block for a moment in ticks.

        Args:
            time: The moment in ticks.

        Returns:
            The number of the block, at most the number of blocks.
        """
        return min(int(self.song.seconds(time) * RATE) // BLOCK, self.blocks)

    def ticks(self, block):
        """The moment of a block in ticks, well inside of its first frame.

        Args:
            block: The number of the block.

        Returns:
            The moment in ticks.
        """
        return self.song.ticks((block * BLOCK + 0.5) / RATE)
