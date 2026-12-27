"""The devices of Reason, with the names of their settings, automation lists and jacks.

A device is one unit in Reason's rack: an instrument, an effect, the mixer or a router. Its
settings are its knobs, sliders and buttons; an automation list is where the sequencer records how
one of them moves; and its jacks are the sockets on its back for audio, MIDI and CV cables. A
Combinator holds other devices, and its own controls move their settings.
"""

import json
import os
from dataclasses import dataclass, field, replace
from typing import NamedTuple

from .chunks import find

HARDWARE, MIXER, SUBTRACTOR, NN19, DR_REX, REDRUM, REVERB = range(7)
DELAY, DISTORTION, MATRIX, ENVELOPE_FILTER, CHORUS, PHASER, COMPRESSOR, EQUALIZER = range(7, 15)
MALSTROM, NNXT = 17, 18
COMBINATOR = "Combinator Of Devices"
NO_TYPE = 255  # devices added in Reason 2.5 and 3, which are told apart by their model

# Added to the ID of a setting where a Combinator refers to it.
SHORT_TARGET, LONG_TARGET = 1000, 2000

# The automation lists that belong to no knob of their own. Lists up to 127 are MIDI controllers.
MOD_WHEEL, BREATH, PATTERN_SELECT, EXPRESSION, SUSTAIN_PEDAL, PATTERN_ENABLE = 1, 2, 3, 11, 64, 92
AFTERTOUCH, PITCH_BEND = 253, 255
GENERAL_LISTS = {
    MOD_WHEEL: "Mod Wheel",
    BREATH: "Breath",
    PATTERN_SELECT: "Pattern Select",
    EXPRESSION: "Expression",
    SUSTAIN_PEDAL: "Sustain Pedal",
    PATTERN_ENABLE: "Pattern Enable",
    AFTERTOUCH: "Aftertouch",
    PITCH_BEND: "Pitch Bend",
}
# The lists that are part of playing, and that a Combinator passes on to its devices. What list
# 254 is for is not known.
PLAYING = (MOD_WHEEL, BREATH, EXPRESSION, SUSTAIN_PEDAL, AFTERTOUCH, 254, PITCH_BEND)

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "devices.json")


class Setting(NamedTuple):
    """A knob, slider or button of a kind of device, as devices.json has it.

    Attributes:
        id: Its number among the short or the long settings.
        name: Its name, such as "Amp Env Attack".
        default: Where it stands at first.
        low: The lowest value.
        high: The highest value.
        controller: The number of its automation list, or None.
    """

    id: int
    name: str
    default: int
    low: int
    high: int
    controller: int  # number of its automation list, or None


@dataclass
class Info:
    """What is known about a kind of device. The tables of jacks have their names by number.

    Short settings are kept as single bytes in a song, and long ones as 32-bit numbers.

    Attributes:
        type: The number of the kind of device in a song, or NO_TYPE.
        model: The name of the model in a song, which tells apart the devices of NO_TYPE.
        name: The name of the device, such as "SubTractor".
        settings: The short settings, as Setting.
        long_settings: The long settings, as Setting.
        audio_in: The names of the audio inputs, by number.
        midi_in: The names of the MIDI inputs, by number.
        cv_in: The names of the CV inputs, by number.
        audio_out: The names of the audio outputs, by number.
        midi_out: The names of the MIDI outputs, by number.
        cv_out: The names of the CV outputs, by number.
        named: All settings, short and long, by name.
    """

    type: int | None
    model: str | None
    name: str
    settings: list
    long_settings: list
    audio_in: dict
    midi_in: dict
    cv_in: dict
    audio_out: dict
    midi_out: dict
    cv_out: dict
    named: dict = field(init=False, repr=False)  # all settings, short and long, by name

    def __post_init__(self):
        self.named = {setting.name: setting for setting in (*self.settings, *self.long_settings)}

    def setting(self, name):
        """A setting, short or long, by its name.

        Args:
            name: The name of the setting.

        Returns:
            The Setting.
        """
        return self.named[name]

    def numbered(self, long=False):
        """The short or the long settings by their IDs.

        Args:
            long: Whether to give the long settings. Defaults to False.

        Returns:
            A dictionary of Setting by ID.
        """
        return {setting.id: setting for setting in (self.long_settings if long else self.settings)}

    def jacks(self, kind, side):
        """The names of the jacks for a kind of cable, where side is "in" or "out".

        Args:
            kind: The kind of cable: "audio", "MIDI" or "CV".
            side: "in" or "out".

        Returns:
            The names of the jacks, by number.
        """
        return getattr(self, f"{kind.lower()}_{side}")


UNKNOWN = Info(None, None, "unknown device", [], [], {}, {}, {}, {}, {}, {})


def _info(entry):
    """The Info for an entry of devices.json, whose numbers of jacks are strings there."""

    def convert(key, value):
        if key.endswith("settings"):
            return [Setting(*row) for row in value]
        return {int(k): v for k, v in value.items()} if isinstance(value, dict) else value

    return Info(**{key: convert(key, value) for key, value in entry.items()})


class Devices:
    """The table of all devices, from devices.json.

    Attributes:
        by_model: The Info of each kind of device, by its model.
        by_type: The Info of each kind of device that has a type of its own, by type.
        by_name: The Info of each kind of device, by its name.
    """

    def __init__(self):
        with open(PATH, encoding="utf-8") as f:
            entries = [_info(entry) for entry in json.load(f)]
        self.by_model = {info.model: info for info in entries}
        self.by_type = {info.type: info for info in entries if info.type != NO_TYPE}
        self.by_name = {info.name: info for info in entries}

    def get(self, about):
        """Find a device by its DESC chunk. Older songs give the model only in the patch.

        Args:
            about: The contents of the DESC chunk of a device or a patch.

        Returns:
            The Info, or a copy of UNKNOWN with the name of the model, if there is one.
        """
        info = self.by_model.get(about.get("model")) or self.by_type.get(about["type"])
        return info or replace(UNKNOWN, name=about.get("model") or UNKNOWN.name)


def add_names(chunks):
    """Fill in the names that are only there for the reader.

    The names of settings, of the devices and settings that a Combinator moves, of the ends of
    cables and of automation lists are added to the chunks, which are changed in place.

    Args:
        chunks: The decoded chunks of a song or a patch, as document.decode() makes them.
    """
    tables = Devices()
    rack = {}
    for device in find(chunks, "CAT RS10", "CAT DEVL", "FORM DEVI"):
        about = find(device, "DESC")[0]
        info = tables.get(about)
        rack[about["number"]] = (about["name"], info)
        for part in [device, *find(device, "FORM PTCH")]:
            _name_settings(part, info)
    for body in find(chunks, "CAT RS10", "CAT DEVL", "FORM DEVI", "FORM PTCH", "BODY"):
        if (body or {}).get("layout") == "Combinator patch":
            _name_targets(body, rack)
    for patch in find(chunks, "FORM PTCH"):
        _name_settings(patch, tables.get(find(patch, "DESC")[0]))
    for cable in find(chunks, "CAT RS10", "CAT CCTL", "CNCT"):
        source, target = _jack(cable, "from", "out", rack), _jack(cable, "to", "in", rack)
        cable["label"] = f"{source} -> {target}"
    for track in find(chunks, "CAT RS10", "CAT SQCT", "CAT TRCT", "FORM TRFM"):
        head = find(track, "TRDC")[0]
        head["device_name"], info = rack.get(head["device"], (None, UNKNOWN))
        names = GENERAL_LISTS | {s.controller: s.name for s in info.named.values()}
        for body in find(track, "TRBY"):
            for lane in body.get("automation", ()):
                lane["name"] = names.get(lane["controller"])


def _jack(cable, end, side, rack):
    """Name one end of a cable, as in "Mixer 1, Channel 1 Left"."""
    number, jack = cable[end]
    device, info = rack.get(number, ("?", UNKNOWN))
    return f"{device}, {info.jacks(cable['type'], side).get(jack, f'jack {jack}')}"


def _name_targets(combinator, rack):
    """Name the devices in a Combinator and the settings that its controls move."""
    for item in combinator["devices"]:
        item["name"], info = rack.get(item["device"], (None, UNKNOWN))
        names = {LONG_TARGET + i: s.name for i, s in info.numbered(long=True).items()}
        names |= {SHORT_TARGET + i: s.name for i, s in info.numbered().items()}
        for route in item["rotaries"] + item["buttons"] + item["others"]:
            route["target_name"] = names.get(route["target"])


def _name_settings(chunks, info):
    """Name the settings in the PARM and TRIM chunks of a device or a patch."""
    short = {i: setting.name for i, setting in info.numbered().items()}
    long = {i: setting.name for i, setting in info.numbered(long=True).items()}
    for tag, key, names in (
        ("PARM", "settings", short),
        ("PARM", "long_settings", long),
        ("TRIM", "settings", info.cv_in),
    ):
        for block in find(chunks, tag):
            for row in (block or {}).get(key, ()):
                row[1] = names.get(row[0])
