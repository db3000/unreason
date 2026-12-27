"""Turn a song into a MIDI file that an ordinary MIDI player can play.

The instruments are General MIDI ones picked by name, and the volume, pan and reverb come from
the mixer channel each device is plugged into. Drum tracks go to the General MIDI drum channel
with guessed sounds. What patterns and gates play is on tracks of its own.

General MIDI is the standard set of 128 instruments, picked by program number, and of drum
sounds, picked by key on the drum channel, that every MIDI player has. A gate is a signal on a
cable that starts and ends notes, as a Matrix sends it; a pattern is a sequence of steps that a
Redrum or a Matrix plays by itself.
"""

import io
import re

import mido

from .devices import AFTERTOUCH, DR_REX, MALSTROM, PITCH_BEND, REDRUM, SUBTRACTOR
from .music import TICKS_PER_BEAT
from .render.notes import played_tracks
from .render.sources import SOURCES

PIANO, LEAD_SYNTH, MELODIC_TOM, SYNTH_DRUM = 0, 81, 117, 118  # General MIDI programs
SNARE, KICK, CLOSED_HAT, HIGH_CONGA = 38, 36, 42, 62  # and keys of drums
DRUM_CHANNEL = 9  # channel 10, counted from 0
TICKS = 960  # a beat, which every player can handle. In a song it is TICKS_PER_BEAT
# The first pattern that a name matches picks the program, so the more particular ones come first.
INSTRUMENTS = [
    (re.compile(words, re.I), program)
    for words, program in (
        (r"e.?piano|rhodes", 5),
        (r"slap", 36),
        (r"piano", 0),
        (r"organ", 16),
        (r"horn", 60),
        (r"trumpet", 56),
        (r"trombone", 57),
        (r"tuba", 58),
        (r"brass", 61),
        (r"double bass|contra ?bass", 43),
        (r"cello", 42),
        (r"viola", 41),
        (r"violin", 40),
        (r"harp", 46),
        (r"string", 48),
        (r"flute", 73),
        (r"clarinet|clar\b", 71),
        (r"bassoon", 70),
        (r"oboe", 68),
        (r"sax", 65),
        (r"choir|voice|vox", 52),
        (r"charango|guitar", 24),
        (r"bass", 36),
        (r"vibra", 11),
        (r"marimba", 12),
        (r"bell", 14),
        (r"pad", 89),
    )
]
# The same for the drum sound of a Redrum sample, by its file name.
DRUMS = [
    (re.compile(words, re.I), key)
    for words, key in (
        (r"kick|bass ?drum|bd", 36),
        (r"snare|sd|rim", 38),
        (r"clap", 39),
        (r"open.?h|ohh?", 46),
        (r"hat|hh|hse", 42),
        (r"crash|cym", 49),
        (r"ride", 51),
        (r"tom", 45),
        (r"shaker|maraca", 70),
        (r"tamb", 54),
        (r"cowbell", 56),
    )
]
NOTE_JACK = re.compile(r"Mono (Gate|CV) Input|Gate In \d")
HAND_DRUM = re.compile(r"djembe|conga|bongo|hand", re.I)


def first_match(table, *names):
    """The value of the first pattern in a table that matches a name, trying the names in turn.

    Args:
        table: Pairs of a compiled pattern and a value.
        *names: The names to try, which may be None.

    Returns:
        The value, or None if nothing matches.
    """
    for name in names:
        for pattern, value in table:
            if pattern.search(name or ""):
                return value
    return None


def text(value, charset="latin-1"):
    """A text as the string that mido writes as its bytes in a charset.

    mido writes every text as Latin-1, so a text in another charset goes in as the Latin-1
    reading of its bytes.

    Args:
        value: The text.
        charset: The charset of the bytes in the file. Defaults to "latin-1".

    Returns:
        A string of the characters 0 to 255, with "?" for what the charset cannot hold.
    """
    return value.encode(charset, "replace").decode("latin-1")


def track_of(events, end):
    """A MIDI track from events at absolute times, which ends at a time.

    Args:
        events: Triples of (time in ticks, order, message). Events at the same time go in the
            order of their second number.
        end: The time of the end of the track, in ticks.

    Returns:
        The mido.MidiTrack, with the time of each message counted from the one before.
    """
    track, now = mido.MidiTrack(), 0
    for time, _, message in sorted(events, key=lambda e: e[:2]):
        track.append(message.copy(time=time - now))
        now = time
    track.append(mido.MetaMessage("end_of_track", time=max(0, end - now)))
    return track


def drum_key(song, track, note):
    """Guess the General MIDI drum sound for a note.

    A Redrum note is guessed from the file name of the sample of its drum, and a note of another
    device from the name of its track, or else from where it falls in the bar.

    Args:
        song: The Song.
        track: The track that plays the note.
        note: The note.

    Returns:
        A key of the General MIDI drums.
    """
    if track.device.type == REDRUM:
        samples = (track.device.patch or {}).get("samples") or []
        drum = note.key - 36  # the first drum plays on key 36
        sample = samples[drum] if 0 <= drum < len(samples) else None
        file = song.file_name(sample) if sample else ""
        if HAND_DRUM.search(file + track.name):
            return HIGH_CONGA + drum % 3
        return first_match(DRUMS, file) or SNARE
    if re.search("hat|perc|shak", track.name, re.I):
        return CLOSED_HAT
    # On a beat, a kick and a snare in turn, and between the beats a hi-hat.
    beat = note.start / TICKS_PER_BEAT % song.info["beats_per_bar"]
    if abs(beat - round(beat)) < 0.03:
        return SNARE if round(beat) % 2 else KICK
    return CLOSED_HAT


def controller_message(channel, number, value, signed):
    """Return a MIDI message for one automation event, or None if there is none.

    Args:
        channel: The MIDI channel, from 0 to 15.
        number: The number of the controller, or PITCH_BEND or AFTERTOUCH.
        value: The value of the event.
        signed: Whether the value goes below 0, with 0 in the middle.

    Returns:
        The mido.Message, or None for a controller number that MIDI keeps for the modes
        of a channel.
    """
    if number == PITCH_BEND:
        return mido.Message("pitchwheel", channel=channel, pitch=min(max(value, -8192), 8191))
    value = min(max(value + 64 if signed else value, 0), 127)
    if number == AFTERTOUCH:
        return mido.Message("aftertouch", channel=channel, value=value)
    if number < 120:
        return mido.Message("control_change", channel=channel, control=number, value=value)
    return None


def instrument(track):
    """Pick a General MIDI instrument from the names of the patch and the track.

    Args:
        track: The track, whose device may be None.

    Returns:
        A program number from 0 to 127.
    """
    kind = track.device.type if track.device else None
    if kind in (DR_REX, REDRUM):
        return MELODIC_TOM if HAND_DRUM.search(track.name) else SYNTH_DRUM
    program = first_match(INSTRUMENTS, track.device.patch_name if track.device else "", track.name)
    if program is None:
        return LEAD_SYNTH if kind in (SUBTRACTOR, MALSTROM) else PIANO
    return program


def channel_setup(song, track, channel):
    """The instrument, volume, pan and reverb of a track.

    The volume, the pan and the reverb, which is taken to be on the first send, come from the
    channel of the mixer that the device is plugged into.

    Args:
        song: The Song.
        track: The track.
        channel: The MIDI channel, from 0 to 15.

    Returns:
        Events for track_of at the time 0.
    """
    level, pan, send = 100, 0, 0
    place = track.device and song.mixer_channel(track.device)
    if place:
        mixer, number = place
        level, pan, send = (
            mixer[f"Channel {number} {name}"] for name in ("Level", "Pan", "Aux 1 Send")
        )
    # A program change, then controllers 7 (volume), 10 (pan) and 91 (reverb).
    return [
        (0, 1, mido.Message("program_change", channel=channel, program=instrument(track))),
        *(
            (0, 2, mido.Message("control_change", channel=channel, control=number, value=value))
            for number, value in ((7, level), (10, 64 + pan), (91, send))
        ),
    ]


class Converter:
    """The tracks of a song as MIDI tracks, with a channel for each device.

    Every MIDI port has 16 channels, of which one is for drums, so each port takes 15 devices.
    The drums of all devices share the drum channel.

    Args:
        song: The Song.
        only: Text that the names of the tracks to keep have, in any case, or None for all.
            Defaults to None.

    Attributes:
        song: The Song.
        tracks: The tracks of the sequencer, and those that patterns and gates play.
        places: The port and the number among its 15 channels, for each owner.
        ready: The owners whose channels have an instrument.
        left_out: What could not go into the file, as texts for the user.
    """

    def __init__(self, song, only=None):
        self.song = song
        self.tracks = [*song.tracks, *played_tracks(song)]
        if only:
            self.tracks = [t for t in self.tracks if only.lower() in self.track_name(t).lower()]
        # Those that play something get the first channels, as simple players only have 16.
        busy = sorted(self.tracks, key=lambda track: not track.notes)
        owners = dict.fromkeys(self.owner(track) for track in busy if not self.is_drum(track))
        self.places = {owner: divmod(number, 15) for number, owner in enumerate(owners)}
        self.ready = set()  # the owners whose channels have an instrument
        self.left_out = set()

    @staticmethod
    def scale(time):
        """A time in the ticks of the song, in those of the MIDI file."""
        return round(time * TICKS / TICKS_PER_BEAT)

    @staticmethod
    def is_drum(track):
        """Whether a track goes to the General MIDI drum channel."""
        return track.device and track.device.type in (DR_REX, REDRUM)

    @staticmethod
    def track_name(track):
        """The name that --only looks at: that of the device's first track, as for the sound."""
        device = track.device
        if not device:
            return track.name
        return device.tracks[0].name if device.tracks else device.name

    @staticmethod
    def owner(track):
        """What has a channel: a device with all its tracks, or a track without a device."""
        return track.device.number if track.device else track.name

    def tempo_track(self, title):
        """The events of the first track: the title, the tempo, the time signature and the texts.

        Args:
            title: The title of the file.

        Returns:
            Events for track_of.
        """
        info = self.song.info
        about = filter(None, (self.song.subtitle, self.song.comment))
        signature = {"numerator": info["beats_per_bar"], "denominator": info["beat_unit"]}
        # The tempo is in microseconds a beat, from thousandths of a beat a minute.
        return [
            (0, 0, mido.MetaMessage("track_name", name=text(title))),
            (0, 1, mido.MetaMessage("set_tempo", tempo=round(60e9 / info["tempo"]))),
            (0, 2, mido.MetaMessage("time_signature", **signature)),
            *((0, 3, mido.MetaMessage("text", text=text(t, "cp1252"))) for t in about),
        ]

    def track(self, track):
        """The events of the MIDI track for a track of the song.

        Args:
            track: The track.

        Returns:
            Events for track_of: its names, the setup of its channel the first time that the
            channel is used, its notes and its automation.
        """
        events = [(0, 0, mido.MetaMessage("track_name", name=text(track.name)))]
        if track.device:
            name = text(track.device.name)
            events.append((0, 0, mido.MetaMessage("instrument_name", name=name)))
        if self.is_drum(track):
            return events + self.notes(track, DRUM_CHANNEL, drums=True)
        owner = self.owner(track)
        port, channel = self.places[owner]
        channel += channel >= DRUM_CHANNEL  # the drum channel is skipped
        if len(self.places) > 15:  # a port prefix, for players with more than 16 channels
            events.append((0, 0, mido.MetaMessage("midi_port", port=port)))
        if owner not in self.ready:
            self.ready.add(owner)
            events += channel_setup(self.song, track, channel)
        return events + self.notes(track, channel) + self.automation(track, channel)

    def notes(self, track, channel, drums=False):
        """The note on and note off events of a track.

        Args:
            track: The track.
            channel: The MIDI channel.
            drums: Whether the keys are turned into General MIDI drums. Defaults to False.

        Returns:
            Events for track_of. Every note lasts a tick at least.
        """
        events = []
        for note in track.notes:
            key, velocity = note.key, note.velocity
            if drums:
                key = drum_key(self.song, track, note)
                if track.device.type == DR_REX and re.search("hat", track.name, re.I):
                    velocity = velocity * 2 // 3
            start = self.scale(note.start)
            end = max(self.scale(note.start + note.length), start + 1)
            # A note on with velocity 0 would be a note off. At the same time, offs go first.
            on = {"channel": channel, "note": key}
            events += [
                (start, 5, mido.Message("note_on", **on, velocity=max(velocity, 1))),
                (end, 4, mido.Message("note_off", **on, velocity=64)),
            ]
        return events

    def automation(self, track, channel):
        """The controller events of the automation of a track, up to the end of the song.

        What has no MIDI controller is added to left_out.

        Args:
            track: The track.
            channel: The MIDI channel.

        Returns:
            Events for track_of.
        """
        settings = track.device.info.settings if track.device else []
        signed = {setting.controller for setting in settings if setting.low < 0}
        events = []
        for lane in track.automation:
            for time, value in lane.events:
                message = controller_message(
                    channel, lane.controller, value, lane.controller in signed
                )
                if message is None:
                    name = lane.name or lane.controller
                    self.left_out.add(
                        f"{name} on {track.name}, because MIDI has no controller for it"
                    )
                elif time <= self.song.end:
                    events.append((self.scale(time), 3, message))
        return events


def is_control(cable):
    """Whether a cable carries a control signal for something else than notes.

    Args:
        cable: A cable of the song.

    Returns:
        True for a CV cable that goes neither to a note input nor to a device that passes it on.
    """
    passed_on = cable.target.info.name in SOURCES
    return cable.kind == "CV" and not passed_on and not NOTE_JACK.match(cable.input)


def to_midi(song, title, only=None):
    """Return the MIDI file for a song, and a list of what had to be left out.

    Args:
        song: The Song.
        title: The title, which goes into the first track.
        only: Text that the names of the tracks to keep have, in any case, or None for all.
            A device's name is that of its first track, as for the sound. Defaults to None.

    Returns:
        The bytes of a MIDI file of type 1, and a list of texts for the user.

    Raises:
        ValueError: When no track has the text of only.
    """
    converter = Converter(song, only)
    if only and not converter.tracks:
        raise ValueError("There was nothing to play, so nothing was written")
    end = converter.scale(song.end)
    file = mido.MidiFile(type=1, ticks_per_beat=TICKS)
    file.tracks.append(track_of(converter.tempo_track(title), end))
    file.tracks += [track_of(converter.track(track), end) for track in converter.tracks]
    left_out = sorted(converter.left_out)
    if any(map(is_control, song.cables)):
        left_out.append("what CV cables control besides notes")
    out = io.BytesIO()
    file.save(file=out)
    return out.getvalue(), left_out
