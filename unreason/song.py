"""A song as devices, cables and tracks, ready to be converted or played.

The song is read from its chunks (see chunks.py), the tagged pieces that Reason's files are made
of. Each device in the rack has a patch, the settings of its sound, which Reason can also save
as a file of its own, and a state of its own. A track of the sequencer plays notes into one
device and moves its knobs with automation lists, one for each controller. A Combinator is a
device that holds other devices and passes its notes and the movements of its rotaries and
buttons on to them.
"""

import math
import re
from bisect import bisect_right
from dataclasses import dataclass, field
from functools import cached_property

from .chunks import find
from .devices import (
    AFTERTOUCH,
    BREATH,
    COMBINATOR,
    EXPRESSION,
    LONG_TARGET,
    MIXER,
    PLAYING,
    SHORT_TARGET,
    SUSTAIN_PEDAL,
    Devices,
    Info,
)
from .document import decode, raw_bytes
from .music import TICKS_PER_BEAT, note_number

# A device can be moved by one controller that it has no knob for. One of its settings selects
# aftertouch, expression or breath. This name stands for the position of that controller.
EXTERNAL = "External Modulation"
EXTERNAL_SELECTORS = ("Ext Mod Select", "External Controller Source")
EXTERNAL_LISTS = (AFTERTOUCH, EXPRESSION, BREATH)
LINE_END = re.compile("\r\n|[\r\n\u2028\u2029]")
# Characters that Windows has where Latin-1 has none, such as curly quotes. The others go.
WINDOWS = {0: ""} | {k: bytes([k]).decode("cp1252", "ignore") for k in range(0x80, 0xA0)}
PLACEHOLDER = "Add text about Song here"  # the comment of a song where nobody wrote one
NO_TRIM = 64  # where the trim knobs next to the CV inputs stand at first
PEDAL_DOWN = 64  # the value of the sustain pedal from which it is down


@dataclass
class Note:
    """A note on a track.

    Attributes:
        start: When it starts, in ticks.
        key: Its MIDI key number.
        velocity: How hard it is played, from 0 to 127.
        length: How long it is, in ticks.
    """

    start: int
    key: int
    velocity: int
    length: int


@dataclass
class Automation:
    """The automation list of one controller on a track.

    Attributes:
        controller: The number of the list, as the settings in devices.json have it.
        name: Its name, as the song gives it.
        events: The events, each a pair of ticks and value.
    """

    controller: int
    name: str
    events: list


@dataclass
class Track:
    """A track of the sequencer.

    Attributes:
        name: Its name.
        device: The Device that it plays, or None.
        notes: Its Notes.
        automation: Its Automation lists.
    """

    name: str
    device: "Device"
    notes: list
    automation: list


@dataclass
class Embedded:
    """A sound that is stored in the song.

    DWoP is the packed format of Reason's samples (see samples.py), and a REX file is a loop
    cut into slices (see rex.py).

    Attributes:
        file: The name of its file.
        format: The four letters of the format it is stored in.
        data: The stored file.
    """

    file: str
    format: str  # DWoP for a sample, REX2 or REX for a loop
    data: bytes


def _within(setting, value):
    """A value of a setting, moved into its range from low to high.

    A damaged song can hold any number, and the audio code takes the range on trust.

    Args:
        setting: The Setting.
        value: The value from the song.

    Returns:
        The value, or the nearest end of the range.
    """
    return min(max(value, setting.low), setting.high)


@dataclass
class Device:
    """A device in the rack, with its settings and the tracks that play it.

    Attributes:
        number: The number of the device in the song.
        name: The name that the author gave it.
        patch_name: The name of its patch.
        info: What is known about its kind of device.
        values: The settings that are stored, by name.
        patch: The BODY of the patch.
        state: The BODY of the device itself.
        tracks: The Tracks that play it, those passed on by a Combinator too.
        trims: The trim knobs next to the CV inputs, by jack.
        settings: Every setting of its kind of device, by name.
        selector: The name of the setting that selects the controller for EXTERNAL, or None.
    """

    number: int
    name: str
    patch_name: str
    info: Info
    values: dict  # settings by name
    patch: dict  # the BODY of the patch
    state: dict  # the BODY of the device itself
    tracks: list = field(default_factory=list)
    trims: dict = field(default_factory=dict)  # the knobs next to the CV inputs, by jack

    def __post_init__(self):
        self.settings = self.info.named
        self.selector = next((name for name in EXTERNAL_SELECTORS if name in self.settings), None)

    def add_track(self, track):
        """Have a track play the device, and forget the automation worked out so far.

        Args:
            track: The Track.
        """
        self.tracks.append(track)
        self.__dict__.pop("_automation", None)

    def __getitem__(self, name):
        """The value of a setting, by the name it has in devices.json, within its range."""
        setting = self.settings[name]
        return _within(setting, self.values.get(name, setting.default))

    def trim(self, jack):
        """How much of a signal the trim knob of a CV input lets through, from 0 to 1.

        Args:
            jack: The name of the CV input.

        Returns:
            The knob's position over 127, which is about a half where it stands at first.
        """
        return min(max(self.trims.get(jack, NO_TRIM), 0), 127) / 127

    def at(self, name, time):
        """The value of a setting at a moment in the song, in ticks.

        Args:
            name: The name of the setting, or EXTERNAL.
            time: The moment, in ticks.

        Returns:
            The value of the last event at or before the moment, or else the stored value
            (0 for EXTERNAL).
        """
        events = self._automation[name]
        index = bisect_right(events, (time, math.inf))
        if index:
            return events[index - 1][1]
        return 0 if name == EXTERNAL else self[name]

    @cached_property
    def _automation(self):
        """The automation events of every setting, by name, as automated gives them."""
        return {name: self.automated(name) for name in (*self.settings, EXTERNAL)}

    def automated(self, name):
        """The automation events of a setting as (ticks, value), in time order.

        Args:
            name: The name of the setting, or EXTERNAL for the controller that its selector
                chooses.

        Returns:
            The list of events, empty for a setting that cannot be automated.
        """
        if name == EXTERNAL:
            return self.events(EXTERNAL_LISTS[self[self.selector]]) if self.selector else []
        setting = self.settings[name]
        if setting.controller is None:
            return []
        return [(time, _within(setting, value)) for time, value in self.events(setting.controller)]

    def events(self, controller):
        """The events of an automation list as (ticks, value), in time order.

        Args:
            controller: The number of the list.

        Returns:
            The events of that list on all the device's tracks.
        """
        return sorted(
            tuple(event)
            for track in self.tracks
            for lane in track.automation
            if lane.controller == controller
            for event in lane.events
        )

    @property
    def type(self):
        """The number of its kind of device."""
        return self.info.type

    @property
    def notes(self):
        """The notes of all its tracks, in time order."""
        return sorted((n for track in self.tracks for n in track.notes), key=lambda n: n.start)


@dataclass
class Cable:
    """A cable from a jack of one device to a jack of another.

    Attributes:
        kind: "audio", "MIDI" or "CV".
        source: The Device that it comes from.
        output: The name of the jack that it comes from, or "" if it is not known.
        target: The Device that it goes to.
        input: The name of the jack that it goes to, or "" if it is not known.
    """

    kind: str
    source: Device
    output: str
    target: Device
    input: str


def hears(item, note):
    """Whether a device in a Combinator gets a note.

    Args:
        item: The record of the device in the Combinator's patch, with its key and velocity
            ranges.
        note: The Note.

    Returns:
        True if the device receives notes and the note is in both ranges.
    """
    return (
        item["receives_notes"]
        and note_number(item["low_key"]) <= note.key <= note_number(item["high_key"])
        and item["low_velocity"] <= note.velocity <= item["high_velocity"]
    )


def moved(combinator, item, device, track):
    """The automation of a device that follows from the controls of its Combinator.

    Each rotary, button or other control of the Combinator can be routed to a setting of the
    device, between a minimum and a maximum.

    Args:
        combinator: The Combinator.
        item: The record of the device in the Combinator's patch, with its routes.
        device: The device in the Combinator.
        track: A track of the Combinator.

    Yields:
        An Automation of the device for each routed control that the track moves.
    """
    # The targets of the routes number the short settings and the long ones from two bases.
    settings = {SHORT_TARGET + i: setting for i, setting in device.info.numbered().items()}
    settings |= {LONG_TARGET + i: setting for i, setting in device.info.numbered(True).items()}
    routes = [(f"Rotary {k}", route) for k, route in enumerate(item["rotaries"], 1)]
    routes += [(f"Button {k}", route) for k, route in enumerate(item["buttons"], 1)]
    routes += [(route["source"], route) for route in item["others"]]
    for source, route in routes:
        setting = settings.get(route["target"])
        control = combinator.settings.get(source)
        if setting is None or setting.controller is None or control is None:
            continue
        low, span = route["minimum"], route["maximum"] - route["minimum"]
        for lane in track.automation:
            if lane.controller == control.controller:
                # The control's whole range maps onto the route's range.
                events = [(time, low + int(span * v / control.high)) for time, v in lane.events]
                yield Automation(setting.controller, setting.name, events)


def tidy(text):
    """A text of the author with plain line ends, without blank lines around it.

    Args:
        text: The text as the song has it, or None.

    Returns:
        The tidied text, which is empty for None.
    """
    lines = LINE_END.split((text or "").translate(WINDOWS))
    return "\n".join(line.rstrip() for line in lines).strip()


class Song:
    """A song as devices, cables and tracks.

    Args:
        data: The decoded data of the song, as read_song returns it.

    Attributes:
        info: The settings of the sequencer, such as its tempo, end and pattern shuffle.
        about: The texts of the Song Information window, or an empty dict.
        splash: The splash picture as JPEG data, or None.
        references: The records of the sound files that the song uses from ReFills or disk.
        embedded: The Embedded sounds that are stored in the song.
        devices: The Devices, by number.
        cables: The Cables.
        tracks: The Tracks of the sequencer.
    """

    def __init__(self, data):
        song = find(decode(data), "CAT RS10")[0]
        tables = Devices()
        devices = [self._device(c, tables) for c in find(song, "CAT DEVL", "FORM DEVI")]
        self.info = find(song, "CAT SQCT", "TRDC")[0]
        self.about = next(iter(find(song, "USRI")), None) or {}
        # The picture that Reason shows when it opens the song, a JPEG file. A published song has
        # it somewhere else, where read_splash finds it.
        self.splash = next((raw_bytes(picture) for picture in find(song, "SPLH") if picture), None)
        self.references = find(song, "CAT REFS", "REFE")
        self.embedded = [self._embedded(c) for c in find(song, "CAT REFS", "FORM EMBF")]
        self.devices = {device.number: device for device in devices}
        self.cables = [self._cable(c) for c in find(song, "CAT CCTL", "CNCT")]
        self.tracks = [self._track(t) for t in find(song, "CAT SQCT", "CAT TRCT", "FORM TRFM")]
        # Only now that all devices are there can a Combinator pass its tracks on to them.
        for device in devices:
            if device.info.model == COMBINATOR:
                for track in device.tracks:
                    self._pass_on(track)

    @staticmethod
    def _embedded(chunks):
        """An Embedded sound, from the chunks of its FORM EMBF."""
        about, body = find(chunks, "EMBD")[0], find(chunks, "BODY")[0]
        return Embedded(about["file"], about["stored_as"]["code"].strip(), raw_bytes(body))

    @staticmethod
    def _device(chunks, tables):
        """A Device, from the chunks of its FORM DEVI and the Devices table of what is known."""
        about, patch = find(chunks, "DESC")[0], find(chunks, "FORM PTCH")[0]
        values = {}
        # The settings in the patch come after those of the device, and win.
        for block in find(chunks, "PARM") + find(patch, "PARM"):
            for key in ("settings", "long_settings"):
                values.update({name: value for _, name, value in (block or {}).get(key, ())})
        return Device(
            about["number"],
            about["name"],
            find(patch, "DESC")[0]["name"],
            tables.get(about),
            values,
            (find(patch, "BODY") or [None])[0],
            (find(chunks, "BODY") or [None])[0],
            trims={
                jack: value
                for block in find(chunks, "TRIM")
                for _, jack, value in (block or {}).get("settings", ())
            },
        )

    def _cable(self, cable):
        """A Cable, from its CNCT record, with the jacks by name."""
        kind, (source, output), (target, into) = cable["type"], cable["from"], cable["to"]
        source, target = self.devices[source], self.devices[target]
        return Cable(
            kind,
            source,
            source.info.jacks(kind, "out").get(output, ""),
            target,
            target.info.jacks(kind, "in").get(into, ""),
        )

    def _track(self, chunks):
        """A Track, from the chunks of its FORM TRFM, which is added to its device."""
        head, body = find(chunks, "TRDC")[0], find(chunks, "TRBY")[0]
        track = Track(
            head["name"],
            self.devices.get(head["device"]),
            [Note(n[0], note_number(n[1]), n[2], n[3]) for n in body["notes"]],
            [Automation(a["controller"], a["name"], a["events"]) for a in body["automation"]],
        )
        if track.device:
            track.device.add_track(track)
        return track

    def add_track(self, track):
        """Have a track play its device, and pass it on if the device is a Combinator.

        Args:
            track: The Track, which must have a device.
        """
        track.device.add_track(track)
        if track.device.info.model == COMBINATOR:
            self._pass_on(track)

    def _pass_on(self, track):
        """Give the devices in a Combinator its notes, and the movements of its controls."""
        combinator = track.device
        for item in (combinator.patch or {}).get("devices", ()):
            device = self.devices.get(item["device"])
            if device:
                device.add_track(
                    Track(
                        f"{track.name}, {device.name}",
                        device,
                        [note for note in track.notes if hears(item, note)],
                        [
                            *(lane for lane in track.automation if lane.controller in PLAYING),
                            *moved(combinator, item, device, track),
                        ],
                    )
                )

    @property
    def tempo(self):
        """The tempo in beats per minute."""
        return self.info["tempo"] / 1000

    @property
    def subtitle(self):
        """What the author had Reason show behind the file name, in the title bar of the window."""
        return tidy(self.about.get("title"))

    @property
    def comment(self):
        """What the author wrote about the song."""
        comment = tidy(self.about.get("comment"))
        return "" if comment == PLACEHOLDER else comment

    @property
    def end(self):
        """Where the song ends, in ticks."""
        return self.info["end"]

    def file_name(self, sample):
        """The name of the file that a device uses, from the record in its patch.

        Args:
            sample: The record, which says whether it is in a ReFill and which reference it is.

        Returns:
            The name of the file.
        """
        if sample["in_refill"]:
            return self.references[sample["reference"]]["file"]
        return self.embedded[sample["reference"]].file

    def released(self, device, note):
        """When a note ends, in ticks, which is later if the sustain pedal is down.

        Args:
            device: The device that plays the note, for its sustain pedal.
            note: The Note.

        Returns:
            The end of the note, or where the pedal is next let up after it, or the end of the
            song if it never is.
        """
        end = note.start + note.length
        down = False
        for time, value in device.events(SUSTAIN_PEDAL):
            if time > end and (not down or value < PEDAL_DOWN):
                return time if down else end
            down = value >= PEDAL_DOWN
        return self.end if down else end

    def seconds(self, ticks):
        """A time in ticks, in seconds."""
        return ticks / TICKS_PER_BEAT * 60 / self.tempo

    def ticks(self, seconds):
        """A time in seconds, in ticks."""
        return seconds * self.tempo / 60 * TICKS_PER_BEAT

    def audio_from(self, device):
        """The audio cables that come out of a device."""
        return [c for c in self.cables if c.kind == "audio" and c.source is device]

    def audio_to(self, device):
        """The audio cables that go into a device."""
        return [c for c in self.cables if c.kind == "audio" and c.target is device]

    def mixer_channel(self, device):
        """Follow the cables from a device to a mixer. Returns the mixer and channel.

        Where a device has several audio outputs, the first cable is followed on.

        Args:
            device: The device to start from.

        Returns:
            A tuple of the mixer Device and the number of its channel, or None if the cables
            reach no mixer.
        """
        seen = []
        while device and device not in seen:
            seen.append(device)
            cables = self.audio_from(device)
            for cable in cables:
                channel = re.match(r"Channel (\d+) ", cable.input)
                if cable.target.type == MIXER and channel:
                    return cable.target, int(channel[1])
            device = cables[0].target if cables else None
        return None
