"""The layout of every chunk in a decoded song or patch from Reason 3 or earlier.

LAYOUTS gives the layout for a chunk, by the kind of chunk around it and its tag.
The BODY chunks depend on the device and are in BODIES.

A layout has read(reader) and write(value), as in fields.py, so one description of the bytes of
a chunk works both ways. A patch (FORM PTCH) holds the sound of a device: its samples, its REX
loop, the graintables of a Malstrom or the devices of a Combinator. A ReFill is a sound bank,
and a reference names a sound by its place in one, or by its place among the sounds stored in the
song.
"""

import struct

from . import devices as kinds
from .fields import (
    FLAG,
    NOTE,
    S8,
    S16,
    S32,
    TEXT,
    U8,
    U16,
    U32,
    VERSION,
    Chars,
    Choice,
    Data,
    Hex,
    List,
    Optional,
    Reader,
    Row,
    Struct,
    varlen,
)
from .music import LFO_STEPS, QUANTIZE, SNAP
from .patterns import MatrixPatterns, RedrumPatterns

# File references.

IN_REFILL = Struct(("name", TEXT), ("path", List(TEXT)))
ON_DISK = Struct(
    ("version", VERSION),
    ("volume", TEXT),
    ("unknown", Hex(1)),
    ("path", List(TEXT)),
    ("in_refill", FLAG, "1.4"),
)


class Disk:
    """Where the file was on the author's disk. Only the version if unknown."""

    def read(self, r):
        """Read the value.

        Args:
            r: The Reader.

        Returns:
            The value, as plain Python values.
        """
        version = r.take(5)
        if not FLAG.read(r):
            return {"version": VERSION.read(Reader(version))}
        # The flag sits between the version and the rest of the fields.
        rest = Reader(version + r.data[r.pos :])
        value = ON_DISK.read(rest)
        r.take(rest.pos - 5)
        return value

    def write(self, value):
        """The bytes of a value as read() gives it.

        Args:
            value: The value.

        Returns:
            The bytes.
        """
        present = "path" in value
        data = ON_DISK.write(value) if present else VERSION.write(value["version"])
        return data[:5] + bytes([present]) + data[5:]


FILE_KIND = Choice("B", {12: "REX loop", 13: "sample"})
PLACE = (("refill_version", VERSION), ("refill", Optional(IN_REFILL)), ("disk", Disk()))
LOCATION = Struct(("version", VERSION), *PLACE)
REFERENCE = Struct(
    ("version", VERSION),
    ("reference_version", VERSION),
    ("loose_file", Optional(Struct(("unknown", U32), ("path", List(TEXT))))),
    *PLACE,
    ("file", TEXT),
    ("refill_name", TEXT),
    ("refill_url", TEXT),
    ("kind", FILE_KIND),
    ("refill_title", TEXT),
)
FILE_TYPE = Struct(("name", TEXT), ("extensions", TEXT), ("code", Chars(4)))
EMBEDDED = Struct(
    ("version", VERSION),
    ("file", TEXT),
    ("type", FILE_TYPE),
    ("stored_as", FILE_TYPE),
    ("kind", FILE_KIND),
    *PLACE,
    ("creator_code", Optional(Chars(4))),
)
# The reference is a place in the list of ReFill sounds, or of the sounds stored in the song.
SAMPLE = Struct(("version", VERSION), ("in_refill", FLAG), ("reference", U32))


BROWSED = Struct(
    ("version", VERSION),
    ("name", TEXT),
    ("flag", FLAG),
    ("refill", Optional(Struct(("version", VERSION), ("place", Optional(IN_REFILL))))),
    ("disk", Optional(Disk())),
)
# What Reason 3 remembers of the last visit to its browser.
BROWSER = Struct(
    ("version", VERSION),
    ("kind", Chars(4)),
    ("selected", S32),
    ("files", List(BROWSED)),
    ("folder", BROWSED),
    ("columns", List(U16, size=4)),
    ("unknown", Hex(4)),
)


# Settings. The names are only there for the reader and are skipped on writing.


class Settings:
    """Rows of ID, name and value. Devices without settings have no lists.

    Args:
        **lists: The struct code of the values of each list, by the name of the list.

    Attributes:
        lists: The same, as a dict.
    """

    def __init__(self, **lists):
        self.lists = lists

    def read(self, r):
        """Read the lists, each with a count in front, until the data ends.

        Args:
            r: The Reader.

        Returns:
            A dict with the version and each list that is there, as rows of [ID, None, value].
        """
        out = {"version": VERSION.read(r)}
        for key, kind in self.lists.items():
            if r.pos < len(r.data):
                out[key] = [[r.number("B"), None, r.number(kind)] for _ in range(r.number("B"))]
        return out

    def write(self, value):
        """The bytes of a value as read() gives it.

        Args:
            value: The value.

        Returns:
            The bytes.
        """
        out = VERSION.write(value["version"])
        for key, kind in self.lists.items():
            if key in value:
                out += bytes([len(value[key])])
                out += b"".join(struct.pack(">B" + kind, row[0], row[2]) for row in value[key])
        return out


# The knobs of a device, where the long settings take four bytes, and the trim knobs of its CV
# inputs.
KNOBS = Settings(settings="b", long_settings="i")
TRIMS = Settings(settings="B")


# Patches.

CODES = {
    "LFO 1 waveform": {
        101: "triangle",
        102: "inverted sawtooth",
        103: "sawtooth",
        104: "square",
        105: "random",
        106: "soft random",
    },
    "LFO 1 mode": {87: "group rate", 88: "tempo sync", 89: "free run"},
    "Filter mode": {64: "notch", 63: "HP 12", 62: "BP 12", 65: "LP 6", 61: "LP 12", 60: "LP 24"},
    "Spread mode": {87: "key", 88: "key 2", 89: "jump"},
}

SIX = (
    "filter frequency",
    "mod envelope decay",
    "LFO 1",
    "filter resonance",
    "volume",
    "LFO 1 rate",
)
FIVE = ("filter frequency", "mod envelope decay", "volume", "volume attack", "sample start")


def group(names, item):
    """A Struct with a field of the same kind for each name.

    Args:
        names: The names of the fields.
        item: The layout of each field.

    Returns:
        The Struct.
    """
    return Struct(*((name, item) for name in names))


def timed(*names):
    """Times that are each followed by a flag for the minimum value.

    Args:
        *names: The names of the times.

    Returns:
        A tuple of fields for a Struct: each name, and the name with " at minimum" after it.
    """
    return tuple(f for n in names for f in ((n, S32), (n + " at minimum", FLAG)))


# A zone of the NN-XT: a sample, the keys and velocities that play it, and its own settings.
ZONE = Struct(
    ("Group", U32),
    ("Low key", NOTE),
    ("High key", NOTE),
    ("Low velocity", U8),
    ("High velocity", U8),
    ("Root key", NOTE),
    ("Sample tune", S16),
    ("Sample start", U32),
    ("Sample end", U32),
    ("Loop start", U32),
    ("Loop end", U32),
    ("Sample length", U32),
    ("Play mode", Choice("B", ("FW", "FW-LOOP", "FW-BW", "FW-SUS", "BW"))),
    ("Output", U8),
    ("Fade in", U8),
    ("Fade out", U8),
    ("Alternate", FLAG),
    ("Modulation amount", group(SIX, S32)),
    ("Velocity amount", group(FIVE, S32)),
    ("Mod wheel on", group(SIX, FLAG)),
    ("External controller on", group(SIX, FLAG)),
    ("LFO 1 key sync", FLAG),
    ("LFO 1 rate", S32),
    ("LFO 1 synced rate", Choice("B", LFO_STEPS)),
    *timed("LFO 1 delay"),
    ("LFO 1 waveform", Choice("B", CODES["LFO 1 waveform"])),
    ("LFO 1 to pitch", S32),
    ("LFO 1 to filter", S32),
    ("LFO 1 to volume", S32),
    ("LFO 1 mode", Choice("B", CODES["LFO 1 mode"])),
    ("LFO 2 rate", S32),
    *timed("LFO 2 delay"),
    ("LFO 2 to pitch", S32),
    ("LFO 2 to pan", S32),
    *timed("Mod envelope delay", "Mod envelope attack", "Mod envelope hold"),
    ("Mod envelope decay", S32),
    ("Mod envelope sustain", S32),
    ("Mod envelope release", S32),
    ("Mod envelope key to decay", S32),
    ("Mod envelope to filter", S32),
    ("Mod envelope to pitch", S32),
    ("Pitch bend range", U8),
    ("Octave", S8),
    ("Semitone", S16),
    ("Fine tune", S16),
    ("Pitch keyboard tracking", S32),
    ("Filter on", FLAG),
    ("Filter frequency", S32),
    ("Filter resonance", S32),
    ("Filter mode", Choice("B", CODES["Filter mode"])),
    ("Filter keyboard tracking", S32),
    *timed("Amp envelope delay", "Amp envelope attack", "Amp envelope hold"),
    ("Amp envelope decay", S32),
    ("Amp envelope sustain", S32),
    ("Amp envelope release", S32),
    ("Amp envelope key to decay", S32),
    ("Amp envelope gain", S32),
    ("Pan", S32),
    ("Spread mode", Choice("B", CODES["Spread mode"])),
    ("Spread", S32),
)

NNXT = Struct(
    ("version", VERSION),
    ("groups_version", VERSION),
    (
        "groups",
        List(
            Struct(
                ("voices", U8),
                ("key mode", Choice("B", {46: "legato", 47: "retrigger"})),
                ("portamento", U8),
                ("LFO 1 rate", S32),
            )
        ),
    ),
    ("zones_version", VERSION),
    ("zones", List(ZONE)),
)


class NNXTPatch:
    """An NN-XT patch, with the sample of each zone moved into the zone.

    In the file, the samples of all zones come after the zones.
    """

    def read(self, r):
        """Read the value.

        Args:
            r: The Reader.

        Returns:
            The value, as plain Python values.
        """
        out = NNXT.read(r)
        for zone in out["zones"]:
            zone["Sample"] = Optional(SAMPLE).read(r)
        out["patch_loaded_from"] = LOCATION.read(r)
        out["sample_loaded_from"] = LOCATION.read(r)
        return out

    def write(self, value):
        """The bytes of a value as read() gives it.

        Args:
            value: The value.

        Returns:
            The bytes.
        """
        return (
            NNXT.write(value)
            + b"".join(Optional(SAMPLE).write(z["Sample"]) for z in value["zones"])
            + LOCATION.write(value["patch_loaded_from"])
            + LOCATION.write(value["sample_loaded_from"])
        )


class DrRexPatch:
    """The patch of a Dr. REX, which has no slices if it has no loop.

    Attributes:
        head: The fields in front of the slices, with the place of the loop.
        slices: The pitch, level, pan and decay of each slice.
    """

    head = Struct(("version", VERSION), ("loop", Optional(SAMPLE)))
    slices = List(Struct(("pitch", S8), ("level", U8), ("pan", S8), ("decay", U8)))

    def read(self, r):
        """Read the value.

        Args:
            r: The Reader.

        Returns:
            The value, as plain Python values.
        """
        out = self.head.read(r)
        out["slices"] = self.slices.read(r) if out["loop"] else []
        out["loaded_from"] = LOCATION.read(r)
        return out

    def write(self, value):
        """The bytes of a value as read() gives it.

        Args:
            value: The value.

        Returns:
            The bytes.
        """
        slices = self.slices.write(value["slices"]) if value["loop"] else b""
        return self.head.write(value) + slices + LOCATION.write(value["loaded_from"])


# A Combinator. A target is 1000 plus the ID of a setting, or 2000 plus that of a long one.
# Each device inside gets the notes of a range of keys and velocities, and the rotaries, buttons
# and other controls of the Combinator each turn a setting of it between a minimum and a maximum.

ROUTE = (("target", S32), ("minimum", S32), ("maximum", S32))
CONTROLS = ("", *(f"{kind} {k}" for kind in ("Rotary", "Button") for k in range(1, 5)))
COMBINATOR = Struct(
    ("version", VERSION),
    (
        "devices",
        List(
            Struct(
                ("device", U32),
                ("low_key", NOTE),
                ("high_key", NOTE),
                ("low_velocity", U8),
                ("high_velocity", U8),
                ("receives_notes", FLAG),
                ("rotaries", List(Struct(*ROUTE))),
                ("buttons", List(Struct(*ROUTE))),
                ("others", List(Struct(("source", Choice("I", CONTROLS)), *ROUTE))),
            )
        ),
    ),
    ("unknown", Hex(1)),
    ("labels_visible", FLAG),
    ("rotary_labels", List(TEXT)),
    ("button_labels", List(TEXT)),
    ("selected_device", S32),
    ("backdrop", Optional(Data())),
    ("loaded_from", LOCATION),
    ("panel_flags", Hex(2)),
)


class RedrumBody:
    """The patterns of a Redrum, and its browser if the song is from Reason 3."""

    patterns = RedrumPatterns()

    def read(self, r):
        """Read the value.

        Args:
            r: The Reader.

        Returns:
            The value, as plain Python values.
        """
        out = self.patterns.read(r)
        if r.pos < len(r.data):
            out["browser"] = BROWSER.read(r)
        return out

    def write(self, value):
        """The bytes of a value as read() gives it.

        Args:
            value: The value.

        Returns:
            The bytes.
        """
        browser = BROWSER.write(value["browser"]) if "browser" in value else b""
        return self.patterns.write(value) + browser


BODIES = {
    "SubTractor patch": Struct(("version", VERSION), ("loaded_from", LOCATION)),
    "Malstrom patch": Struct(
        ("version", VERSION),
        ("oscillator_a", Optional(TEXT)),
        ("oscillator_b", Optional(TEXT)),
        ("loaded_from", LOCATION),
    ),
    "NN-19 patch": Struct(
        ("version", VERSION),
        (
            "samples",
            List(
                Struct(
                    ("sample", SAMPLE),
                    ("root_key", NOTE),
                    ("tune", S8),
                    ("level", U8),
                    ("loop", U8),
                )
            ),
        ),
        ("key_zones", List(Struct(("low_key", NOTE), ("high_key", NOTE), ("sample", S32)))),
        ("patch_loaded_from", LOCATION, "2.6"),
        ("sample_loaded_from", LOCATION, "2.6"),
    ),
    "NN-XT patch": NNXTPatch(),
    "Dr. REX patch": DrRexPatch(),
    "Redrum patch": Struct(
        ("version", VERSION),
        ("samples", List(Optional(SAMPLE), size=10)),
        ("kit_loaded_from", LOCATION, "1.1"),
        ("samples_loaded_from", List(LOCATION, size=10), "1.1"),
    ),
    "Combinator patch": COMBINATOR,
    "Redrum patterns": RedrumBody(),
    "Matrix patterns": MatrixPatterns(),
    "NN-XT panel": Struct(
        ("version", VERSION), ("panel_flags", Hex(2)), ("browser", BROWSER, "1.2")
    ),
    "RV7000 panel": Struct(
        ("version", VERSION),
        ("panel_flags", Hex(1)),
        ("panel_flags 2", Hex(1), "1.2"),
        ("browser", BROWSER, "1.2"),
    ),
    "Combinator panel": Struct(("version", VERSION), ("panel_flags", Hex(3)), ("browser", BROWSER)),
    "Scream 4 panel": Struct(("version", VERSION), ("panel_flags", Hex(1)), ("browser", BROWSER)),
    "instrument panel": Struct(("version", VERSION), ("browser", BROWSER)),
    "effect panel": Struct(("version", VERSION), ("panel_flags", Hex(1))),
}
# The layouts of the BODY of a patch and of a device, by the type of the device or its model.
PATCH_BODY = {
    kinds.SUBTRACTOR: "SubTractor patch",
    kinds.NN19: "NN-19 patch",
    kinds.DR_REX: "Dr. REX patch",
    kinds.REDRUM: "Redrum patch",
    kinds.MALSTROM: "Malstrom patch",
    kinds.NNXT: "NN-XT patch",
    kinds.COMBINATOR: "Combinator patch",
}
EFFECTS = (
    kinds.REVERB,
    kinds.DELAY,
    kinds.DISTORTION,
    kinds.ENVELOPE_FILTER,
    kinds.CHORUS,
    kinds.PHASER,
    kinds.COMPRESSOR,
    kinds.EQUALIZER,
    "BV-511 Digital Vocoder",
    "UN-16 Unison",
    "MClass High Definition Equalizer",
    "MClass Maximizer",
    "MClass Stereo Compressor",
    "MClass Stereo StereoImager",
)
INSTRUMENTS = (kinds.SUBTRACTOR, kinds.NN19, kinds.DR_REX, kinds.MALSTROM)
DEVICE_BODY = {
    **dict.fromkeys(INSTRUMENTS, "instrument panel"),
    kinds.REDRUM: "Redrum patterns",
    kinds.MATRIX: "Matrix patterns",
    **dict.fromkeys(EFFECTS, "effect panel"),
    kinds.NNXT: "NN-XT panel",
    "RV7000 Reverb": "RV7000 panel",
    kinds.COMBINATOR: "Combinator panel",
    "Scream 4 Distortion": "Scream 4 panel",
}


# The sequencer.


def write_events(rows, rest):
    """Write rows that start with a time, where rest() gives the bytes after it.

    Each time is written as the ticks since the row before it.

    Args:
        rows: The rows, in time order.
        rest: A function that takes a row and gives the bytes for the rest of it.

    Returns:
        The bytes: the number of rows, then the rows.
    """
    out = struct.pack(">I", len(rows))
    now = 0
    for row in rows:
        out += varlen(row[0] - now) + rest(row)
        now = row[0]
    return out


class Notes:
    """Notes as (time, key, velocity, length), with times counted from 0."""

    def read(self, r):
        """Read the notes.

        Args:
            r: The Reader.

        Returns:
            A list of [time, key, velocity, length], where the key is a name such as "C3".
        """
        now = 0
        notes = []
        for _ in range(r.number("I")):
            now += r.varlen()
            notes.append([now, NOTE.read(r), r.number("B"), r.varlen()])
        return notes

    def write(self, value):
        """The bytes of a value as read() gives it.

        Args:
            value: The value.

        Returns:
            The bytes.
        """
        return write_events(value, lambda n: NOTE.write(n[1]) + bytes([n[2]]) + varlen(n[3]))


NOTES = Notes()


class Track:
    """The notes, automation and groups of one track."""

    def read(self, r):
        """Read the track.

        Args:
            r: The Reader.

        Returns:
            A dict with the notes, the automation of each controller that has events, and the
            groups.
        """
        notes = NOTES.read(r)
        # A list of events for every controller number, most of them empty.
        lists = []
        for index in range(256):
            now = 0
            events = []
            for _ in range(r.number("I")):
                now += r.varlen()
                events.append([now, r.number("h")])
            if events:
                lists.append({"controller": index, "name": None, "events": events})
        now = 0
        groups = []
        for _ in range(r.number("I")):
            now += r.varlen()
            groups.append([now, r.varlen()])
        return {"notes": notes, "automation": lists, "groups": groups}

    def write(self, value):
        """The bytes of a track as read() gives it.

        Args:
            value: The track.

        Returns:
            The bytes.

        Raises:
            ValueError: When two lists of automation are for the same controller.
        """
        out = [NOTES.write(value["notes"])]
        lists = {a["controller"]: a["events"] for a in value["automation"]}
        if len(lists) != len(value["automation"]):
            raise ValueError("A controller is listed twice in one track")
        for index in range(256):
            out.append(write_events(lists.get(index, []), lambda e: struct.pack(">h", e[1])))
        out.append(write_events(value["groups"], lambda g: varlen(g[1])))
        return b"".join(out)


# Reason 3 stores wider numbers in chunks of version 2.0, and has some chunks more.
SEQUENCER = Struct(
    ("version", VERSION),
    ("tracks", U32),
    ("click", FLAG),
    ("snap", FLAG),
    ("end", U32),
    ("arrange_snap", Choice("I", SNAP)),
    ("edit_snap", Choice("I", SNAP)),
    ("tempo", U32),
    ("beats_per_bar", U8),
    ("beat_unit", U8),
    ("loop", FLAG),
    ("left_locator", U32),
    ("right_locator", U32),
    ("pattern_shuffle", U8),
    ("keyboard_track", U32),
    ("quantize_while_recording", FLAG, "1.3"),
    ("click_level", U8, "1.4"),
    ("record_mode", Choice("B", {31: "replace", 32: "overdub"}), "1.4"),
    ("quantize", Choice("B", {77 + i: n for i, n in enumerate(QUANTIZE)}), "1.4"),
    ("quantize_strength", U16, "1.5"),
)
TRACK_HEAD = Struct(
    ("version", VERSION),
    ("name", TEXT),
    ("device", U16, "1.0", "2.0"),
    ("device", U32, "2.0"),
    ("unknown", U8),
)


# The windows.

WINDOW = Struct(
    ("version", VERSION),
    ("open", FLAG),
    ("state", Choice("B", {7: "normal", 8: "maximized", 9: "minimized"})),
    ("rectangle", List(S32, size=4)),
)
SHOWN = (("shown", FLAG), ("height", S32))
LANE = Struct(*SHOWN, ("scroll", S32))
FLAT_LANE = Struct(*SHOWN)


class TrackView:
    """How a track looks in the sequencer window: its lanes, and which controllers are shown.

    Attributes:
        parts: The fields after the version, and after the unused number of version 1.0.
    """

    parts = Struct(
        ("lanes_version", VERSION),
        ("drum", LANE),
        ("key", LANE),
        ("rex", LANE),
        ("pattern", FLAT_LANE),
        ("velocity", FLAT_LANE),
        ("controller", FLAT_LANE),
        ("controller_scroll", S32),
        ("controllers", List(S32)),
    )

    def read(self, r):
        """Read the value.

        Args:
            r: The Reader.

        Returns:
            The value, as plain Python values.
        """
        out = {"version": VERSION.read(r)}
        if out["version"] == "1.0":
            out["unused"] = r.number("i")
        out.update(self.parts.read(r))
        return out

    def write(self, value):
        """The bytes of a value as read() gives it.

        Args:
            value: The value.

        Returns:
            The bytes.
        """
        out = VERSION.write(value["version"])
        if value["version"] == "1.0":
            out += S32.write(value["unused"])
        return out + self.parts.write(value)


WINDOWS = Struct(
    ("version", VERSION),
    (
        "rack",
        Struct(
            ("version", VERSION),
            ("window", WINDOW),
            ("transport_folded", FLAG),
            ("front_visible", FLAG),
            ("rack_height", S32),
            ("scroll", S32),
            ("panes", Choice("I", ("both", "rack only", "sequencer only"))),
        ),
    ),
    (
        "sequencer",
        Struct(
            ("version", VERSION),
            ("window", WINDOW),
            ("transport_folded", FLAG),
            ("view", Choice("B", {14: "arrange"})),
            ("scroll_ticks", S32),
            ("arrange_scroll", S32),
            ("tracks", List(TrackView())),
            ("edit_track", S32),
            ("arrange_zoom", S32),
            ("note_lane_zoom", S32),
            ("controller_lane_zoom", S32),
            ("arrange_time_zoom", S32),
            ("edit_time_zoom", S32),
            ("arrange_snap", Choice("I", SNAP)),
            ("edit_snap", Choice("I", SNAP)),
        ),
    ),
    ("window_in_front", Choice("B", ("rack", "sequencer"))),
)


# Everything else.


HEAD = Struct(("signature", Hex(4)), ("version", VERSION), ("text", Chars(247)))
DEVICE = Struct(
    ("version", VERSION),
    ("type", U8),
    ("number", U8, "1.0", "2.0"),
    ("number", U32, "2.0"),
    ("name", TEXT),
    ("folded", FLAG),
    ("unknown", Hex(8)),
    ("model", TEXT, "1.3"),
)
PATCH = Struct(("version", VERSION), ("type", U8), ("name", TEXT), ("model", TEXT, "1.3"))
CABLE = Struct(
    ("version", VERSION),
    ("type", Choice("B", {0: "audio", 1: "MIDI", 2: "CV"})),
    ("to", Row(U8, U8), "1.0", "2.0"),
    ("from", Row(U8, U8), "1.0", "2.0"),
    ("to", Row(U32, U32), "2.0"),
    ("from", Row(U32, U32), "2.0"),
)
SONG = Struct(
    ("version", VERSION),
    ("milliseconds", U32),
    ("tempo", U32),
    ("end", U32),
    ("beats_per_bar", U8, "1.2"),
    ("beat_unit", U8, "1.2"),
    ("unknown_version", VERSION, "1.2"),
)
AUTHOR = Struct(
    ("version", VERSION),
    ("title", TEXT),
    ("comment", TEXT),
    ("website", TEXT),
    ("email", TEXT),
    ("show_on_open", FLAG),
    ("registration", Hex(88)),
)

REMOTE = Struct(
    ("version", VERSION),
    ("device", U8),
    ("setting", U32),
    ("kind", U8),
    ("midi_channel", U8),
    ("key_or_controller", U8),
    ("unknown", U32),
)

# A knob on a control surface that was tied to one setting of a device.
OVERRIDE = Struct(
    ("version", VERSION),
    ("surface", TEXT),
    ("maker", TEXT),
    ("model", TEXT),
    ("control", TEXT),
    ("unknown", Hex(10)),
    ("device", U32),
    ("setting", TEXT),
)

LAYOUTS = {
    ("RS10", "HEAD"): HEAD,
    ("RS10", "GLOB"): Struct(("version", VERSION), ("rack_scroll", S32)),
    ("RS10", "USRI"): AUTHOR,
    ("RS10", "SNGI"): SONG,
    ("REFS", "REFE"): REFERENCE,
    ("EMBF", "EMBD"): EMBEDDED,
    ("DEVI", "DESC"): DEVICE,
    ("PTCH", "DESC"): PATCH,
    ("DEVI", "PARM"): KNOBS,
    ("PTCH", "PARM"): KNOBS,
    ("DEVI", "TRIM"): TRIMS,
    ("CCTL", "CNCT"): CABLE,
    ("SQCT", "TRDC"): SEQUENCER,
    ("SQCT", "SQUG"): Struct(("user_groove", NOTES)),
    ("TRFM", "TRDC"): TRACK_HEAD,
    ("SQCT", "STRE"): Struct(("version", VERSION), ("selected_tracks", List(U32))),
    ("SOVL", "SOVR"): OVERRIDE,
    ("KMPL", "KMAP"): REMOTE,
    ("MMPL", "MMAP"): REMOTE,
    ("TRFM", "TRBY"): Track(),
    ("", "DINF"): WINDOWS,
}
