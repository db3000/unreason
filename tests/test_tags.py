"""Checks of what the MP3 and MIDI files say about a song."""

import os
import struct
import tempfile
import unittest

from mido import MetaMessage
from mutagen.id3 import ID3

from unreason.document import encode
from unreason.files import read_splash
from unreason.midi import Converter
from unreason.render.player import write_tag
from unreason.song import Song

from .rack import Rack, device


def frames(title, **about):
    """The frames of the ID3 tag that write_tag puts in a file, by name."""
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "song.mp3")
        open(path, "wb").close()
        write_tag(path, title, **about)
        with open(path, "rb") as f:
            assert f.read(4) == b"ID3\3"
        return {frame.FrameID: frame for frame in ID3(path).values()}


def song(title="", comment=""):
    out = Rack()
    out.about = {"title": title, "comment": comment, "email": "me@example.org"}
    out.info |= {"beat_unit": 4, "beats_per_bar": 4}
    return out


class Tags(unittest.TestCase):
    def test_tag(self):
        comment = "För dig\n" * 40  # long enough for a size of more than 7 bits
        found = frames("Song", subtitle="(live)", comment=comment, tempo=122.6)
        self.assertEqual(found["TIT2"].text, ["Song"])
        self.assertEqual(found["TIT3"].text, ["(live)"])
        self.assertEqual(found["TBPM"].text, ["123"])
        self.assertEqual((found["COMM"].lang, found["COMM"].desc), ("XXX", ""))
        self.assertEqual(found["COMM"].text, [comment])

    def test_picture(self):
        cover = frames("Song", picture=b"\xff\xd8\xffpicture")["APIC"]
        self.assertEqual((cover.mime, cover.type, cover.desc), ("image/jpeg", 3, ""))
        self.assertEqual(cover.data, b"\xff\xd8\xffpicture")
        self.assertEqual(set(frames("Song", picture=b"not a JPEG")), {"TIT2"})

    def test_splash_of_a_song(self):
        """A song that is not published has its picture among its chunks."""
        sequencer = {"CAT SQCT": [{"TRDC": {"raw": b"x"}}]}
        for chunks, expected in (([{"SPLH": {"raw": b"picture"}}], b"picture"), ([], None)):
            self.assertEqual(Song(encode([{"CAT RS10": [*chunks, sequencer]}])).splash, expected)

    def test_splash(self):
        """The picture is found in a published song, and nothing breaks without one."""

        def chunk(tag, data):
            return tag + struct.pack(">I", len(data)) + data + b"\0" * (len(data) % 2)

        def item(name, data):
            head = b"\xbc\1\0\0\0\0" + struct.pack(">I", len(name)) + name
            return chunk(b"FORM", b"WWWI" + chunk(b"WWID", head) + chunk(b"BODY", data))

        jpeg = b"\xff\xd8\xff\xe0picture"
        text, picture = item(b"MORETEXT", b"Hello"), item(b"SONGSPLASH", jpeg)
        for items, expected in (
            (text + picture, jpeg),
            (text, None),
            (b"damaged", None),
        ):
            song = chunk(b"FORM", b"RPS2" + chunk(b"CAT ", b"WWWI" + items) + chunk(b"BODY", b"x"))
            for data, found in ((song, expected), (chunk(b"CAT ", b"RS10"), None)):
                with self.subTest(items), tempfile.TemporaryDirectory() as directory:
                    path = os.path.join(directory, "song")
                    with open(path, "wb") as f:
                        f.write(data)
                    self.assertEqual(read_splash(path), found)

    def test_empty(self):
        self.assertEqual(set(frames("Song")), {"TIT2"})

    def test_texts(self):
        """Texts of an author from any system come out with plain line ends."""
        for text, tidy in (
            ("\r\n one  \r\n\r\ntwo\r", "one\n\ntwo"),
            ("one\u2029two", "one\ntwo"),
            ("It\x92s\0 \x81here", "It’s here"),
            ("Add text about Song here", ""),
            (" ", ""),
            (None, ""),
        ):
            with self.subTest(text):
                self.assertEqual(song(comment=text).comment, tidy)

    def test_midi(self):
        """The MIDI file has the subtitle and the comment, but not the email address."""
        track = Converter(song("(live)", "Hello")).tempo_track("Song")
        texts = [message for _, _, message in track]
        self.assertEqual(texts[0], MetaMessage("track_name", name="Song"))
        self.assertEqual(texts[3:], [MetaMessage("text", text=t) for t in ("(live)", "Hello")])

    def test_midi_track(self):
        """A track has its own name and that of its device."""
        lead = device("SubTractor", [(0, 60, 100, 0.5)])
        lead.name, lead.tracks[0].name = "Lead", "Melody"
        rack = Rack(lead)
        rack.tracks = lead.tracks
        names = [message for _, _, message in Converter(rack).track(lead.tracks[0])[:2]]
        expected = [
            MetaMessage("track_name", name="Melody"),
            MetaMessage("instrument_name", name="Lead"),
        ]
        self.assertEqual(names, expected)


if __name__ == "__main__":
    unittest.main()
