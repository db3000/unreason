"""Devices and racks that the tests put together themselves."""

import math

from unreason.devices import HARDWARE, Devices
from unreason.music import TICKS_PER_BEAT
from unreason.render.formulas import BLOCK, RATE
from unreason.song import Automation, Cable, Device, Note, Song, Track

FRAMES = RATE // BLOCK * BLOCK  # a second in whole blocks, as the player uses
SECOND = 2 * TICKS_PER_BEAT  # at 120 beats per minute
DEVICES = Devices()


def device(name, notes=(), moves=None, patch=None, state=None, trims=None, **settings):
    """A device by its name in devices.json, where an underscore in a setting stands for a space.

    Times are in seconds. The notes have a start, a key, a velocity and a length, and the moves
    are the automation, which has pairs of a time and a value for each setting.

    Args:
        name: The device's name in devices.json.
        notes: Tuples of a start, a key, a velocity and a length.
        moves: For each setting by name, the pairs of a time and a value of its automation.
        patch: The body of the device's patch. Defaults to an empty one.
        state: The body of the device itself. Defaults to an empty one.
        trims: The knobs next to the CV inputs, by jack. Defaults to none.
        **settings: Values of settings, with underscores for spaces in their names.

    Returns:
        The Device, with a track of its own when it has notes or moves.
    """
    out = Device(0, name, "", DEVICES.by_name[name], {}, patch or {}, state or {}, [], trims or {})
    out.values.update({name.replace("_", " "): value for name, value in settings.items()})
    unknown = set(out.values) - set(out.settings)
    assert not unknown, unknown
    notes = [
        Note(round(start * SECOND), key, velocity, round(length * SECOND))
        for start, key, velocity, length in notes
    ]
    lanes = []
    for setting, events in (moves or {}).items():
        events = [(round(time * SECOND), value) for time, value in events]
        lanes.append(Automation(out.settings[setting].controller, setting, events))
    if notes or lanes:
        out.add_track(Track(name, out, notes, lanes))
    return out


class Rack(Song):
    """A song of one second with these devices.

    A cable has a device, its output, another device and its input. The devices get their numbers
    in the order in which they come.

    Args:
        *devices: The devices of the rack, numbered from 1.
        audio: The audio cables, each a tuple of the arguments of a Cable after its kind.
        cv: The CV cables, in the same form.
        shuffle: The song's pattern shuffle. Defaults to 0.
    """

    def __init__(self, *devices, audio=(), cv=(), shuffle=0):
        self.info = {"tempo": 120_000, "end": SECOND, "pattern_shuffle": shuffle}
        self.references = self.embedded = self.tracks = []
        self.cables = [Cable("audio", *cable) for cable in audio]
        self.cables += [Cable("CV", *cable) for cable in cv]
        self.devices = dict(enumerate(devices, 1))
        for number, item in self.devices.items():
            item.number = number


def hardware():
    """The device that stands for the hardware interface, where the sound leaves the rack."""
    return device(DEVICES.by_type[HARDWARE].name)


def loudness(sound):
    """The root mean square of a list of samples."""
    return math.sqrt(sum(v * v for v in sound) / len(sound))
