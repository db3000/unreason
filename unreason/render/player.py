"""Plays a song by following the cables of its rack.

The player starts at the hardware interface and asks every device for its sound, which asks for
the sounds that go into it. What the devices do is in the packages instruments and effects, and
in routers.py for those that only pass sounds on.

The hardware interface is the device at the top of a rack, whose inputs are what Reason plays out
loud. Sounds go between devices on pairs of jacks, a left and a right one with the same name, which
jacks.py works out. A pair is known by the number of its device and that name.
"""

import math
import os
import subprocess
from collections import Counter
from dataclasses import dataclass, field

from imageio_ffmpeg import get_ffmpeg_exe
from mutagen.id3 import APIC, COMM, ID3, TBPM, TIT2, TIT3

from .. import devices
from ..jacks import main_pair, pair, pairs
from . import effects
from .buffers import audio_buffer
from .cv import Outlets, Signals
from .formulas import BLOCK, RATE
from .instruments import INSTRUMENTS
from .knobs import Knobs
from .routers import ROUTERS

TAIL = 4  # seconds after the end of the song, for the reverb
ROUNDS = 50  # at most, for a sound that goes in a circle
SETTLED = 1e-3  # how much a round may still change then
JPEG = b"\xff\xd8\xff"  # how a JPEG file starts, which a cover has to be


@dataclass
class Report:
    """What the player tells the user about a song.

    Attributes:
        played: The names of the tracks or devices that made a sound.
        left_out: The names of those that could not be played, each with the reason.
        remarks: Notes about what could not be done as in Reason, most with the name of a device.
    """

    played: list = field(default_factory=list)
    left_out: list = field(default_factory=list)
    remarks: list = field(default_factory=list)


class Circles:
    """Sounds that go in a circle, from the output of a device back into it.

    Reason passes such a sound on in its next block. The player makes the whole sound at once, so
    it goes around again and again, each time with what came out before, until that does not change
    any more.

    Args:
        frames: The length of every sound.

    Attributes:
        sounds: What goes into the circles, by the key of a place in them.
        used: How often a sound that changes from round to round was asked for.
        change: How much the sounds have changed in this round, at most.
    """

    def __init__(self, frames):
        self.frames = frames
        self.sounds = {}  # what goes into the circles, by the key of a place in them
        self.used = 0  # how often a sound that changes from round to round was asked for
        self.change = 0  # how much the sounds have changed in this round

    def feed(self, key):
        """The sound that a circle has at some place, or None in the first round.

        Args:
            key: The place in the circle, which is from now on one of its places.

        Returns:
            A copy of the sound, or None.
        """
        self.used += 1  # what comes of it changes from round to round
        sound = self.sounds.setdefault(key, None)
        return sound and sound.copy()

    def carry(self, key, sound):
        """Take what comes out at the place, which goes in again in the next round.

        It is taken one block later, as Reason passes it on. Only the places that feed asked for
        count, and None is left out.

        Args:
            key: The place in the circle.
            sound: The Stereo that comes out there, or None.
        """
        if key not in self.sounds or sound is None:
            return
        if self.sounds[key] is None:
            self.sounds[key] = audio_buffer(self.frames)
        change = self.sounds[key].pass_on(sound)
        self.change = max(self.change, change)


class Player:
    """Plays the rack of a song, for one sound of the whole song.

    Args:
        song: The Song.
        library: The Library that finds the samples.
        only: Text that the names of the tracks to play have, in any case, or None for all.
            Defaults to None.
        progress: A function that is called with each device whose sound is done, which may
            come again in later rounds, or None. Defaults to None.

    Attributes:
        frames: The length of the sound, the song and TAIL, in whole blocks.
        cv: The Signals of the CV cables.
        report: The Report of what was played, after play.
    """

    def __init__(self, song, library, only=None, progress=None):
        self.song = song
        self.library = library
        self.only = (only or "").lower()
        self.progress = progress
        # The effects work on whole blocks, and some of them on pairs of frames.
        self.frames = math.ceil((song.seconds(song.end) + TAIL) * RATE / BLOCK) * BLOCK
        self.outlets = {}  # the CV outputs of the effects, by device number
        self.cv = Signals(song, self.frames, library, self.control)
        self.circles = Circles(self.frames)
        self.kept = {}  # what does not change from round to round, by device number and pair
        links = {
            (self.key(cable.source, cable.output), self.key(cable.target, cable.input))
            for cable in song.cables
            if cable.kind == "audio"
        }
        # How many pairs of input jacks each pair of output jacks has cables to.
        self.links = Counter(source for source, _ in links)
        self.start()
        self.cv.connect()

    def start(self):
        """Forget everything that belongs to one round."""
        self.report = Report()
        self.sounds = {}  # what comes out of the devices, by device number and pair of jacks
        self.busy = set()  # the pairs that are being worked out
        self.moving = set()  # the pairs whose sound depends on a circle
        self.heard = set()  # the numbers of the devices that a sound was asked from
        self.circles.change = 0
        self.users = Counter(self.links)  # how many still have to get each sound

    @staticmethod
    def key(device, jack):
        """The device number and the name of the pair that a jack belongs to."""
        return device.number, pair(jack)[0]

    def play(self):
        """Return the finished sound, or None if there is none.

        Without circles one round is enough. Otherwise the rounds go on until the sounds in the
        circles settle, or ROUNDS were played, and the report stays the one of the first round.

        Returns:
            A Stereo, or None.
        """
        sound, report = self.round(), self.report
        if not self.circles.sounds:
            return sound
        for _ in range(ROUNDS):
            self.start()
            sound = self.round()
            if self.circles.change < SETTLED:
                break
        else:
            report.remarks.append("a sound that goes in a circle did not settle")
        self.report = report  # what is played does not change after the first round
        return sound

    def round(self):
        """Play the song once, from the hardware interface.

        Returns:
            The sound at the pair of jacks of the first cable into the hardware interface, or None.
        """
        hardware = next(d for d in self.song.devices.values() if d.type == devices.HARDWARE)
        cables = self.song.audio_to(hardware)
        sound = self.into(hardware, pair(cables[0].input)[0])[0] if cables else None
        for cable in self.cv.not_followed(self.heard):
            self.remark(cable.target, f"the cable into its {cable.input} is not followed yet")
        return sound

    def into(self, device, name):
        """The sound at a pair of input jacks, and whether only the left one has a cable.

        Args:
            device: The device that gets the sound.
            name: The name of the pair.

        Returns:
            A tuple of the Stereo, or None if no sound comes in, and whether it is mono.
        """
        cables = {}
        for cable in self.song.audio_to(device):
            jack, side = pair(cable.input)
            if jack == name:
                cables[side] = cable
        ends = {side: (cable.source, *pair(cable.output)) for side, cable in cables.items()}
        sounds = {}
        for source, jacks, _ in ends.values():
            if (source.number, jacks) not in sounds:
                sounds[source.number, jacks] = self.sound(source, jacks)
        if all(sound is None for sound in sounds.values()):
            return None, False
        straight = all(side in ends and ends[side][2] == side for side in (0, 1))
        if len(sounds) == 1 and straight:  # both sides come from the same pair, as they are
            return next(iter(sounds.values())), False
        out = audio_buffer(self.frames)
        for side in (0, 1):
            # A sound on the left side only goes to both sides, but not the other way round.
            source, jacks, from_side = ends.get(side) or ends.get(0) or (None, None, 0)
            sound = sounds.get((source.number, jacks)) if source else None
            if sound is not None:
                out.copy_side(side, sound, from_side)
        return out, self.one_sided(device, name)

    def one_sided(self, device, name):
        """Whether a pair of input jacks only has a cable on the left side.

        Args:
            device: The device.
            name: The name of the pair.

        Returns:
            True if there is no cable on the right side.
        """
        ends = [pair(cable.input) for cable in self.song.audio_to(device)]
        return (name, 1) not in ends

    def into_tracked(self, device, name):
        """The sound at a pair of input jacks as into gives it, and whether it hangs on a circle.

        Args:
            device: The device that gets the sound.
            name: The name of the pair.

        Returns:
            A tuple of the sound and whether it is mono, as into gives them, and whether a sound
            of a circle was asked for on the way.
        """
        used = self.circles.used
        sound, mono = self.into(device, name)
        return sound, mono, self.circles.used != used

    def last_round(self, device, name):
        """What came into a pair of input jacks in the last round, or None in the first round.

        A device that cannot wait for the sound of these jacks takes this instead, which puts the
        sound in a circle.

        Args:
            device: The device that gets the sound.
            name: The name of the pair.

        Returns:
            A Stereo, or None.
        """
        return self.circles.feed((device.number, "into " + name))

    def next_round(self, device, name):
        """Keep what comes into a pair of input jacks now, for last_round in the next round.

        Args:
            device: The device that gets the sound.
            name: The name of the pair.
        """
        self.circles.carry((device.number, "into " + name), self.into(device, name)[0])

    def sound(self, device, name):
        """What comes out of a pair of jacks, in a buffer that may be changed.

        If it depends on itself, this is what came out in the last round. The last device to ask
        gets the buffer itself, and the others a copy.

        Args:
            device: The device.
            name: The name of the pair of output jacks.

        Returns:
            A Stereo, or None for silence.
        """
        key = device.number, name
        if key in self.busy and key not in self.sounds:
            return self.circles.feed(key)
        self.prepare(device, name)
        if key in self.moving:
            self.circles.used += 1
        self.users[key] -= 1
        sound = self.sounds[key]
        if sound is not None and (self.users[key] > 0 or key in self.kept):
            return sound.copy()
        self.sounds[key] = None
        return sound

    def prepare(self, device, name):
        """Work out what comes out of a pair of jacks, if that has not been done.

        Args:
            device: The device.
            name: The name of the pair of output jacks.
        """
        key = device.number, name
        if key in self.sounds:
            return
        self.heard.add(device.number)
        if key in self.kept:
            self.sounds[key] = self.kept[key]
            return
        self.busy.add(key)
        used = self.circles.used
        found = self.render(device, name)
        self.busy.discard(key)
        if self.progress:
            self.progress(device)
        for jacks, sound in found.items():
            self.offer(device, jacks, sound, self.circles.used != used)
        self.sounds.setdefault(key, None)
        self.circles.carry(key, self.sounds[key])

    def control(self, device, jack):
        """The signal at a CV output of an effect, or None if it is not done or leads back.

        Args:
            device: The effect.
            jack: The name of the CV output.

        Returns:
            The signal, or None.
        """
        name = main_pair(device.info.audio_out)
        if (device.number, name) in self.busy:
            return None
        self.prepare(device, name)
        outlets = self.outlets.get(device.number)
        return outlets and outlets.filled(jack)

    def offer(self, device, jacks, sound, moving):
        """Keep a sound for the devices at the other end of the cables. None is silence.

        A sound that depends on a circle is moving, as it changes from round to round. The
        others are kept for the next rounds.

        Args:
            device: The device that makes the sound.
            jacks: The name of the pair of output jacks.
            sound: The Stereo, or None.
            moving: Whether it depends on a circle.
        """
        key = self.key(device, jacks)
        if self.users[key] <= 0:
            return
        self.sounds[key] = sound
        if moving:
            self.moving.add(key)
        elif self.circles.sounds:
            self.kept[key] = sound

    def render(self, device, name):
        """Work out the sound of a pair of jacks. Returns it by name, maybe with others.

        Args:
            device: The device.
            name: The name of the pair of output jacks.

        Returns:
            A dict of Stereo sounds or None, by the names of their pairs.
        """
        if device.info.name in ROUTERS:
            return ROUTERS[device.info.name](self, device, name)
        if device.info.name in INSTRUMENTS or not device.info.audio_in:
            sound = self.instrument(device)
            return sound if isinstance(sound, dict) else {name: sound}
        return self.effect(device)

    def instrument(self, device):
        """The sound of an instrument, which goes in the report.

        A device that is not among the tracks to play, or that plays nothing, makes no sound.

        Args:
            device: The instrument.

        Returns:
            A Stereo, a dict of them by the names of their pairs, or None.
        """
        name = device.tracks[0].name if device.tracks else device.name
        if self.only not in name.lower():
            self.heard.discard(device.number)
            return None
        kind = INSTRUMENTS.get(device.info.name)
        inputs = {jack: self.into(device, jack)[0] for jack in device.info.audio_in.values()}
        sound = None
        if kind:
            if not kind.is_played(device) and not any(inputs.values()):
                self.heard.discard(device.number)  # its CV inputs do not matter then
                return None
            sound = kind(device, self.song, self.library, self.frames, self.cv, inputs).play()
        if sound is None:
            reason = "its samples were not found" if kind else f"no {device.info.name} yet"
            self.report.left_out.append(f"{name} ({reason})")
        elif sound:
            self.report.played.append(name)
        return sound

    def effect(self, device):
        """The sound of an effect at its main outputs, and at the others that have a cable.

        Args:
            device: The effect.

        Returns:
            A dict of Stereo sounds by the names of their pairs, empty if nothing comes in and
            no CV goes out.
        """
        main_in, main_out = main_pair(device.info.audio_in), main_pair(device.info.audio_out)
        sound, mono = self.into(device, main_in)
        jacks = {cable.output for cable in self.cv.cables if cable.source is device}
        if sound is None and not jacks:
            self.heard.discard(device.number)
            return {}
        if sound is None:  # its CV outputs still follow its other inputs
            sound = audio_buffer(self.frames)
        others = pairs(device.info.audio_in) - {main_in}
        outside = {name: self.into(device, name)[0] for name in others}
        extra = {
            name: audio_buffer(self.frames)
            for name in pairs(device.info.audio_out) - {main_out}
            if self.users[device.number, name]
        }
        outlets = self.outlets[device.number] = Outlets(jacks, self.frames)
        knobs = Knobs(device, self.song, self.frames, self.cv)
        remark = effects.apply(knobs, sound, mono, outside | extra, outlets)
        if remark:
            self.remark(device, remark)
        return {main_out: sound, **extra}

    def remark(self, device, text):
        """Add a note about a device to the report."""
        self.report.remarks.append(f"{device.name}: {text}")


def save(sound, path, title, **about):
    """Write an MP3 file. Returns the seconds that were too loud.

    Like the output of Reason, those parts are clipped. What else the file says about the song
    goes to write_tag.

    Args:
        sound: The Stereo, which is clipped in place.
        path: Where to write the file, which must not be there yet.
        title: The title of the song.
        **about: The other arguments of write_tag.

    Returns:
        The seconds that were too loud.
    """
    clipped = sound.clip() / RATE
    # ffmpeg makes the MP3 from the floats, and the tag is put in front of it afterwards.
    source = f"-hide_banner -loglevel error -n -f f32le -ar {RATE} -ac 2 -i pipe:"
    codec = "-c:a libmp3lame -q:a 0 -f mp3 -id3v2_version 0"  # version 0 stands for no tag
    # ffmpeg takes a name with a colon in it, such as "Remix: take 2.mp3", for a protocol, and
    # "file:" says that it is a file.
    target = "file:" + os.path.abspath(path)
    done = subprocess.run(
        [get_ffmpeg_exe(), *source.split(), *codec.split(), target],
        input=bytes(sound),
        stderr=subprocess.PIPE,
    )
    if done.returncode:
        message = done.stderr.decode(errors="replace").strip()
        raise OSError(f"The ffmpeg program could not write {path}: {message}")
    write_tag(path, title, **about)
    return clipped


def write_tag(path, title, subtitle="", comment="", tempo=0, picture=None):
    """Put an ID3v2.3 tag in front of an MP3 file, without the frames for what is empty.

    ffmpeg can write a tag as well, but it puts the comment into a frame that few players show.

    Args:
        path: The MP3 file.
        title: The title of the song.
        subtitle: The subtitle. Defaults to "".
        comment: The comment. Defaults to "".
        tempo: The tempo in beats per minute, which is rounded; 0 leaves it out.
        picture: The bytes of the front cover, which are left out unless they are a JPEG file.
            Defaults to None.
    """
    tag = ID3()
    tempo_text = str(round(tempo)) if tempo else ""
    for frame, text in ((TIT2, title), (TIT3, subtitle), (TBPM, tempo_text)):
        if text:
            tag.add(frame(encoding=1, text=text))  # 1 is UTF-16
    if comment:
        tag.add(COMM(encoding=1, lang="XXX", desc="", text=comment))  # XXX for no language
    if picture and picture.startswith(JPEG):
        tag.add(APIC(encoding=0, mime="image/jpeg", type=3, desc="", data=picture))  # 3: cover
    tag.save(path, v2_version=3)
