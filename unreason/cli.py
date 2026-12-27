"""The command line of unreason."""

import argparse
import os
import re
import struct
import sys

from .files import check_new, read_song, read_splash, write_new

ERROR = "Error: "  # in front of the message of an error that ends the command
GRAINTABLE = "the graintable "  # how the Library names a missing graintable
FORMATS = {"mp3": (".mp3",), "mid": (".mid", ".midi")}  # and the endings that suit them
CD_VARIABLE = "UNREASON_CD"


def title_of(path):
    """The title of a song, which is the name of its file.

    Args:
        path: The path of the song.

    Returns:
        The file's name without its directory and ending, and without " (decoded)" at the end.
    """
    return re.sub(r" \(decoded\)$", "", os.path.splitext(os.path.basename(path))[0])


def describe(song, title, picture=None):
    """The lines that tell what is in a song, before it is played.

    Args:
        song: The Song.
        title: The title, from the file's name.
        picture: The splash picture as JPEG data, or None.

    Returns:
        A list of lines such as "Tempo: 124 BPM, 4/4", leaving out what the song does not have.
    """
    from .devices import HARDWARE
    from .song import tidy

    minutes, seconds = divmod(round(song.seconds(song.end)), 60)
    info, about = song.info, song.about
    played = sum(1 for track in song.tracks if track.notes)
    rack = [d for d in song.devices.values() if d.info.type != HARDWARE]
    author = ", ".join(filter(None, (tidy(about.get("website")), tidy(about.get("email")))))
    lines = [
        f"Title: {title}",
        f"Subtitle: {song.subtitle}" if song.subtitle else "",
        f"Author: {author}" if author else "",
        f"Tempo: {song.tempo:g} BPM, {info['beats_per_bar']}/{info['beat_unit']}",
        f"Length: {minutes}:{seconds:02}",
        f"Tracks: {len(song.tracks)}, {played} with notes",
        f"Devices: {len(rack)}",
        "Cover picture: yes" if picture else "",
    ]
    if song.comment:
        lines += ["Comment:", *(f"  {line}" for line in song.comment.splitlines())]
    return [line for line in lines if line]


def render_audio(song, disc, path, title, only, picture, skip_missing=False):
    """Play a song and write it as an MP3 file, printing what was played and left out.

    Args:
        song: The Song.
        disc: The Disc, for the sounds of the Reason 3 CD.
        path: The MP3 file to write.
        title: The title of the song.
        only: Text that the names of the tracks to play must have, or None for all of them.
        picture: The splash picture of the song as JPEG data, or None.
        skip_missing: Whether to write the file when sounds are missing or cannot be read,
            without the devices that need them. Defaults to False.

    Raises:
        ValueError: When nothing was played, or sounds are missing and skip_missing is False,
            so no file is written.
    """
    from tqdm import tqdm

    from .devices import HARDWARE
    from .render.library import Library
    from .render.player import Player, save

    library = Library(disc, song)
    rack = [device for device in song.devices.values() if device.info.type != HARDWARE]
    # On a terminal, a bar shows how many devices are done. Some may never be asked for, such
    # as those without a cable or outside --only, so the bar is filled up at the end.
    with tqdm(total=len(rack), desc="Playing", unit=" devices", disable=None) as bar:
        done = set()

        def progress(device):
            if device.number not in done:
                done.add(device.number)
                bar.set_postfix_str(device.name, refresh=False)
                bar.update()

        player = Player(song, library, only, progress)
        sound = player.play()
        bar.set_postfix_str("")
        bar.update(bar.total - bar.n)
    report = player.report
    for heading, lines in (
        ("Note", library.problems),
        ("Played", report.played),
        ("Left out", report.left_out),
        ("Note", report.remarks),
    ):
        for line in lines:
            print(f"{heading}: {line}")
    if library.missing:
        print("Sounds needed from: " + ", ".join(sorted(library.missing)))
        for line in library.unreadable:
            print(f"Note: {line}")
    if not report.played:
        raise ValueError("There was nothing to play, so nothing was written")
    if (library.missing or library.problems) and not skip_missing:
        raise ValueError(missing_sounds(library))
    clipped = save(
        sound,
        path,
        title,
        subtitle=song.subtitle,
        comment=song.comment,
        tempo=song.tempo,
        picture=picture,
    )
    if clipped:
        print(f"Note: clipped where it was too loud, for {clipped:.3f} seconds in all")


def missing_sounds(library):
    """The message for a song that cannot be played whole, which says what can be done.

    Args:
        library: The Library after playing, with what was missing and what could not be read.

    Returns:
        The message, which names --skip-missing-samples.
    """
    graintables = {name for name in library.missing if name.startswith(GRAINTABLE)}
    steps = []
    if library.missing - graintables:
        steps.append("Copy the ReFills named above into the same directory as the CD files.")
    if graintables:
        steps.append("The graintables named above are not in the installer on the CD.")
    if library.problems:
        steps.append("The sounds in the notes above are damaged or stored in a way not read yet.")
    return " ".join(
        [
            "Some sounds are missing or could not be read, so nothing was written.",
            *steps,
            "With --skip-missing-samples, the MP3 file is written without the devices that need "
            "them.",
        ]
    )


def render_midi(song, path, title, only=None):
    """Write a song as a MIDI file, printing what it cannot hold.

    Args:
        song: The Song.
        path: The MIDI file to write.
        title: The title of the song.
        only: Text that the names of the tracks to keep must have, or None for all of them.
            Defaults to None.
    """
    from .midi import to_midi

    data, left_out = to_midi(song, title, only)
    for text in left_out:
        print("Left out:", text)
    write_new(path, data)


def render(args):
    """Read the song that the command line names and write it in the format asked for.

    Args:
        args: The parsed command line.

    Raises:
        OSError: When a file cannot be opened, or the output cannot be written.
        ValueError: When the output does not end like a file of the format, no directory of the
            Reason 3 CD is given, or a file is damaged.
    """
    from .disc import Disc
    from .song import Song

    kind = format_of(args.output, args.format)
    check_new(args.output)
    check_directory(args.output)
    directory = args.cd or os.environ.get(CD_VARIABLE)
    if not directory:
        raise ValueError(f"Say where the Reason 3 CD is, with --cd or {CD_VARIABLE}")
    disc = Disc(directory)
    data = read_song(args.song, disc.keys)
    try:
        song = Song(data)
    except (ValueError, KeyError, IndexError, TypeError, struct.error) as error:
        raise ValueError(f"The file {args.song} is not a Reason song, or it is damaged") from error
    # Every time in the song is worked out from its tempo, so a tempo of 0 cannot be played.
    if song.tempo <= 0:
        raise ValueError(f"The song {args.song} has a tempo of {song.tempo:g}, so it is damaged")
    title = title_of(args.song)
    picture = read_splash(args.song) or song.splash
    for line in describe(song, title, picture):
        print(line)
    if kind == "mid":
        render_midi(song, args.output, title, args.only)
    else:
        render_audio(song, disc, args.output, title, args.only, picture, args.skip_missing_samples)


def format_of(path, asked):
    """The format to write: the one asked for, or else the one that the ending of the file names.

    Args:
        path: The file to write.
        asked: The format of --format, or None.

    Returns:
        "mp3" or "mid". A file with no ending, or one that no format has, is MP3 unless --format
        says otherwise.

    Raises:
        ValueError: When the ending is that of the other format.
    """
    ending = os.path.splitext(path)[1].lower()
    named = next((kind for kind, endings in FORMATS.items() if ending in endings), None)
    if asked and named and named != asked:
        raise ValueError(f"The file {path} does not end like a file of the format {asked}")
    return asked or named or "mp3"


def check_directory(path):
    """Make sure that the directory of a file to write is there and can be written in.

    Playing a song can take minutes, so this is checked first.

    Args:
        path: The file to write.

    Raises:
        FileNotFoundError: When the directory is missing.
        PermissionError: When the directory cannot be written in.
    """
    directory = os.path.dirname(os.path.abspath(path))
    if not os.path.isdir(directory):
        raise FileNotFoundError(f"The directory {directory} does not exist, so nothing was written")
    if not os.access(directory, os.W_OK):
        raise PermissionError(
            f"The directory {directory} cannot be written in, so nothing was written"
        )


class Formatter(argparse.HelpFormatter):
    """The help of argparse, with "Usage:" in place of "usage:"."""

    def add_usage(self, usage, actions, groups, prefix=None):
        super().add_usage(usage, actions, groups, "Usage: " if prefix is None else prefix)


class Parser(argparse.ArgumentParser):
    """An argparse parser whose help and errors start with capital letters."""

    def __init__(self, **options):
        super().__init__(formatter_class=Formatter, add_help=False, **options)
        self._positionals.title = "Arguments"
        self._optionals.title = "Options"
        self.add_argument("-h", "--help", action="help", help="Show this help and exit")

    def error(self, message):
        """Print the usage and the error after "Error: ", with a capital letter."""
        self.print_usage(sys.stderr)
        self.exit(2, f"{ERROR}{message[:1].upper()}{message[1:]}\n")


def parser():
    """The parser of the command line.

    Returns:
        The Parser.
    """
    top = Parser(
        prog="unreason",
        description=(
            "Play a song made with Propellerhead Reason 3 or earlier (.rns or .rps) and save it "
            "as MP3, or turn it into a MIDI file. It needs your own Reason 3 CDs, for the samples "
            "and keys. An existing file is never overwritten."
        ),
    )
    top.add_argument("song", help="The song, .rns or .rps")
    top.add_argument("output", help="The file to write")
    top.add_argument(
        "--format",
        choices=sorted(FORMATS),
        help="The format: mp3 for the sound, mid for a MIDI file; the default comes from the "
        "ending of the output, or else is mp3",
    )
    top.add_argument(
        "--cd",
        metavar="directory",
        help=f"Where the files of the Reason 3 CD are; the default is ${CD_VARIABLE}",
    )
    top.add_argument(
        "--only", metavar="text", help="Play or write only tracks with this text in their name"
    )
    top.add_argument(
        "--debug",
        action="store_true",
        help="Show the whole traceback of an error, and not only its message",
    )
    top.add_argument(
        "--skip-missing-samples",
        action="store_true",
        help="Write the MP3 file even when sounds are missing or cannot be read, without the "
        "devices that need them; otherwise nothing is written then",
    )
    return top


def main(argv=None):
    """Run the command, which exits with the message of an error when there is one.

    The errors that a file or the command line can cause end with their message and no
    traceback: OSError for files that cannot be opened or written, ValueError for files that are
    damaged or not what they should be, and ImportError when the audio code was not compiled.
    With --debug they keep their traceback, which shows where in the code they came from.

    Args:
        argv: The arguments, without the program's name, or None for those of sys.argv.
            Defaults to None.
    """
    args = parser().parse_args(argv)
    try:
        render(args)
    except (OSError, ValueError, ImportError) as error:
        if args.debug:
            raise
        sys.exit(ERROR + message(error))


def message(error):
    """The text that the command exits with for an error, starting with a capital letter.

    Args:
        error: The exception.

    Returns:
        Its message. An OSError of Python's own, such as for a file that is not there, says
        what went wrong and with which file, as in "No such file or directory: song.rns".
    """
    text = str(error)
    if isinstance(error, OSError) and error.strerror and error.filename:
        text = f"{error.strerror}: {error.filename}"
    return text[:1].upper() + text[1:]
