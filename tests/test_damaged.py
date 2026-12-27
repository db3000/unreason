"""Checks that damaged files and odd command lines end with a message, and not a crash."""

import contextlib
import io
import os
import shutil
import struct
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

from unreason import cli
from unreason.disc import read_installer
from unreason.refill import Shelf
from unreason.render.buffers import audio_buffer
from unreason.render.library import Library
from unreason.render.player import save
from unreason.samples import read_sample

from . import test_instruments
from .rack import Rack, device


def sample(frames=100, channels=1, bits=16, rate=44100, looped=0, start=0, end=0, data=None):
    """A DWOP header with bytes behind it, as many as the values by default."""
    header = struct.pack(">I4B3IB", frames, 60, 0, looped, channels, start, end, rate, bits)
    return b"DWOP\0" + header + (bytes(frames * channels) if data is None else data)


class Settings(unittest.TestCase):
    def test_within_range(self):
        """A song can hold any number for a setting, and the audio code gets one in range."""
        curve = "Modulator A Curve"  # from 0 to 31
        synth = device("Malstrom", Polyphony=127, moves={curve: [(0, 120), (0.5, -120)]})
        self.assertEqual(synth["Polyphony"], 16)
        self.assertEqual([value for _, value in synth.automated(curve)], [31, 0])

    def test_malstrom(self):
        """These hung or crashed the process before."""
        grain = test_instruments.Grain()
        for settings in (
            {"Polyphony": -1},
            {"Polyphony": 127},
            {"Modulator_A_Curve": 120, "Modulator_A_On/Off": 1, "Modulator_A_To_Index": 63},
            {"Modulator_A_Curve": -120, "Modulator_A_On/Off": 1, "Modulator_A_To_Index": 63},
        ):
            with self.subTest(settings=settings):
                self.assertGreater(test_instruments.loudness(grain.play(**settings)), 0)


class Samples(unittest.TestCase):
    def test_damaged_headers(self):
        for data in (
            b"DWOP\0short",
            sample(channels=3),
            sample(channels=0),
            sample(bits=0),
            sample(bits=32),
            sample(rate=0),
            sample(frames=0),
            sample(frames=10**9, data=bytes(100)),
        ):
            with self.subTest(data=data[:26]), self.assertRaises(ValueError):
                read_sample(data)

    @mock.patch("unreason.samples.unpack")  # the audio does not matter here
    def test_loop_inside_the_sample(self, _):
        self.assertEqual(read_sample(sample(looped=1, start=10, end=5000)).loop, (10, 100))
        self.assertIsNone(read_sample(sample(looped=1, start=200, end=5000)).loop)

    def test_damaged_sound_is_left_out(self):
        library = Library.__new__(Library)
        library.song = SimpleNamespace(file_name=lambda place: "Kick.wav")
        library.problems = []
        self.assertIsNone(library._decode({}, read_sample, b"DWOP\0short"))
        self.assertEqual(library.problems, ["Kick.wav is damaged, so it was left out"])


class Files(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.directory)

    def path(self, name, data=b""):
        path = os.path.join(self.directory, name)
        with open(path, "wb") as f:
            f.write(data)
        return path

    def test_installer(self):
        for data in (b"", b"no setup data here"):
            with self.subTest(data=data), self.assertRaises(ValueError):
                read_installer(self.path("Install Reason.exe", data), "Reason.exe")

    def test_unreadable_refills(self):
        """An empty ReFill, as a failed copy leaves, and a directory named like one are skipped."""
        self.path("Empty.rfl")
        os.mkdir(os.path.join(self.directory, "Directory.rfl"))
        shelf = Shelf(self.directory, None)
        self.assertEqual(shelf.refills, [])
        self.assertEqual(len(shelf.unreadable), 1)

    def test_colon_in_name(self):
        """ffmpeg takes a name with a colon for a protocol unless it is told it is a file."""
        path = os.path.join(self.directory, "Remix: take 2.mp3")
        save(audio_buffer(4410), path, "Remix")
        self.assertTrue(os.path.getsize(path) > 0)


class CommandLine(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.directory)

    def run_cli(self, *args):
        """The message that the command exits with, with a Disc that needs no CD."""
        disc = SimpleNamespace(keys=None, directory=self.directory)
        with (
            mock.patch("unreason.disc.Disc", return_value=disc),
            contextlib.redirect_stdout(io.StringIO()),
            self.assertRaises(SystemExit) as stop,
        ):
            cli.main([*args, "--cd", self.directory])
        text = str(stop.exception.code)
        self.assertTrue(text.startswith("Error: "), text)
        return text

    def test_format_of(self):
        self.assertEqual(cli.format_of("song.mid", None), "mid")
        self.assertEqual(cli.format_of("song.MIDI", None), "mid")
        self.assertEqual(cli.format_of("song.mp3", None), "mp3")
        self.assertEqual(cli.format_of("Song v1.2", None), "mp3")
        self.assertEqual(cli.format_of("Song v1.2", "mid"), "mid")
        self.assertEqual(cli.format_of("song", None), "mp3")
        with self.assertRaises(ValueError):
            cli.format_of("song.mid", "mp3")

    def test_missing_directory(self):
        out = os.path.join(self.directory, "missing", "song.mp3")
        self.assertIn("does not exist", self.run_cli("song.rns", out))

    def test_not_a_song(self):
        for data in (b"FORM\0\0\0\4RS10", b"FORM\0\0\1\0PTCH" + bytes(8)):
            path = os.path.join(self.directory, "not a song.rns")
            with open(path, "wb") as f:
                f.write(data)
            with self.subTest(data=data):
                out = os.path.join(self.directory, "out.mid")
                self.assertIn("not a Reason song", self.run_cli(path, out))


class Output(unittest.TestCase):
    run_cli = CommandLine.run_cli

    def setUp(self):
        self.directory = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.directory)

    def song(self):
        song = Rack(device("SubTractor", [(0, 60, 100, 0.5)]))
        song.about = {"title": "(live)", "comment": "First line\nSecond line", "email": "a@b.c"}
        song.info |= {"beat_unit": 4, "beats_per_bar": 3}
        song.tracks = [track for item in song.devices.values() for track in item.tracks]
        return song

    def test_describe(self):
        lines = cli.describe(self.song(), "Song")
        self.assertEqual(lines[:3], ["Title: Song", "Subtitle: (live)", "Author: a@b.c"])
        self.assertIn("Tracks: 1, 1 with notes", lines)
        self.assertIn("Devices: 1", lines)
        self.assertEqual(lines[-3:], ["Comment:", "  First line", "  Second line"])
        self.assertTrue(any(line.endswith(" BPM, 3/4") for line in lines))

    def test_missing_samples(self):
        """Without --skip-missing-samples, an MP3 that lacks some sounds is not written."""
        library = SimpleNamespace(missing={"Orkester"}, problems=[], unreadable=[])
        report = SimpleNamespace(played=["Bass"], left_out=[], remarks=[])
        player = SimpleNamespace(play=lambda: None, report=report)
        path = os.path.join(self.directory, "song.mp3")
        with (
            mock.patch("unreason.render.library.Library", return_value=library),
            mock.patch("unreason.render.player.Player", return_value=player),
            mock.patch("unreason.render.player.save", return_value=0) as save,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            with self.assertRaisesRegex(ValueError, "--skip-missing-samples"):
                cli.render_audio(self.song(), None, path, "Song", None, None)
            save.assert_not_called()
            cli.render_audio(self.song(), None, path, "Song", None, None, skip_missing=True)
            save.assert_called_once()

    def test_tempo_0(self):
        path = os.path.join(self.directory, "song.rns")
        with open(path, "wb") as f:
            f.write(b"FORM\0\0\0\4RS10")
        out = os.path.join(self.directory, "out.mid")
        with mock.patch("unreason.song.Song", return_value=SimpleNamespace(tempo=0)):
            self.assertIn("tempo of 0", self.run_cli(path, out))

    def test_debug(self):
        """With --debug, the error itself comes out, with its traceback."""
        out = os.path.join(self.directory, "missing", "song.mp3")
        with self.assertRaises(FileNotFoundError):
            cli.main(["song.rns", out, "--cd", self.directory, "--debug"])

    def test_missing_sounds(self):
        """The message says what can be done about each kind of missing sound."""
        library = SimpleNamespace(missing={"Orkester"}, problems=[])
        self.assertIn("Copy the ReFills", cli.missing_sounds(library))
        library = SimpleNamespace(missing={"the graintable Saw"}, problems=["X is damaged"])
        text = cli.missing_sounds(library)
        self.assertNotIn("Copy the ReFills", text)
        self.assertIn("not in the installer", text)
        self.assertIn("damaged or stored in a way not read yet", text)

    def test_bad_reference(self):
        library = Library.__new__(Library)
        library.song = SimpleNamespace(references=[], embedded=[])
        library.cache = {}
        with self.assertRaisesRegex(ValueError, "does not hold"):
            library.sample({"in_refill": False, "reference": 3})

    def test_parser_text(self):
        """Help and argparse's own errors start with capital letters."""
        help_text = cli.parser().format_help()
        self.assertTrue(help_text.startswith("Usage: "))
        self.assertIn("\nOptions:\n", help_text)
        with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
            cli.parser().parse_args([])
        self.assertIn("\nError: The following arguments are required", err.getvalue())

    def test_message(self):
        self.assertEqual(cli.message(ValueError("odd")), "Odd")
        missing = FileNotFoundError(2, "No such file or directory", "song.rns")
        self.assertEqual(cli.message(missing), "No such file or directory: song.rns")


if __name__ == "__main__":
    unittest.main()
