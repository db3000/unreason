"""What all instruments have in common: the list of them, and where they get everything from."""

import math

from ..formulas import frame_at

INSTRUMENTS: dict[str, type] = {}  # by the names that the devices have in devices.json


def instrument(name):
    """Put a class into the list of instruments.

    Args:
        name: The name of the device in devices.json, such as "Malstrom".

    Returns:
        A class decorator that adds the class to INSTRUMENTS and returns it unchanged.
    """

    def add(kind):
        INSTRUMENTS[name] = kind
        return kind

    return add


class Instrument:
    """A device that makes sound from the notes or patterns that it has.

    The cv is the Signals of the song, and the inputs are the buffers from its audio jacks, by
    name. Both may be None.

    Args:
        device: The device in the song that the instrument plays.
        song: The Song that the device is in.
        library: The Library that the samples and graintables come from.
        frames: The number of frames to make.
        cv: The Signals of the song, for what the CV and gate cables bring. Defaults to None.
        inputs: The sounds at its audio inputs, by the name of the jack. Defaults to None, which
            is kept as an empty dictionary.

    Attributes:
        device: The device that it plays.
        song: The song.
        library: Where the sounds come from.
        frames: The number of frames to make.
        cv: The Signals of the song, or None.
        inputs: The sounds at its audio inputs, by the name of the jack.
    """

    def __init__(self, device, song, library, frames, cv=None, inputs=None):
        self.device = device
        self.song = song
        self.library = library
        self.frames = frames
        self.cv = cv
        self.inputs = inputs or {}

    @staticmethod
    def is_played(device):
        """Whether a device has anything to play.

        Args:
            device: The device in the song.

        Returns:
            True if it has notes in the sequencer. Instruments that play patterns have their own.
        """
        return bool(device.notes)

    def play(self):
        """The sound of the main outputs, or a dictionary of sounds by pair of outputs.

        The result is None if a sample is missing.

        Raises:
            NotImplementedError: Always, as each instrument has its own.
        """
        raise NotImplementedError

    def control(self, jack):
        """The signal at a CV output, or None if it is not done. It can be asked without a cable.

        Args:
            jack: The name of the CV output.
        """
        return None

    def frame(self, time):
        """The frame for a moment in ticks, on the grid of blocks. It can be infinite.

        Args:
            time: The moment in ticks from the start of the song, or math.inf.

        Returns:
            The frame, or math.inf for a moment that never comes.
        """
        return frame_at(self.song.seconds(time)) if time < math.inf else time
