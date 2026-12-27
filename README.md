# unreason

Hear your old Reason songs again. unreason plays songs made with Propellerhead Reason 3 (circa 2005) and earlier and saves them as MP3 files, or turns them into MIDI files, without installing or running legacy Reason. Each command converts one song, so it can be automated to convert a whole collection at once. The tool reads .rns songs and published .rps songs. Songs from later versions of Reason are not supported. There is also no support for editing or creating new songs, only rendering existing ones.

unreason emulates Reason's instruments and effects: it reads a song and plays it much as Reason does. It contains none of Reason's own resources, so it needs your Reason 3 CDs for the samples, graintables and keys, along with copies of any other sound banks that your songs use.

## Installation

Install with `pip install .` in this directory. It needs Python 3.11 or later, a C compiler and the Python development headers, because pip compiles the audio code: on Linux, for example `gcc` and `python3-dev`; on macOS, the Xcode Command Line Tools; on Windows, the Microsoft C++ Build Tools.

Copy the files from your own Reason 3 CDs into one directory: at least `Install Reason.exe`, `Factory Sound Bank.rfl` and `Orkester.rfl`. The installer is only read, never run. To play songs that use other ReFills, copy those `.rfl` files in the same directory or a directory inside it.

## Usage

```
unreason song.rns song.mp3 --cd ~/reason3cd
unreason song.rns drums.mp3 --cd ~/reason3cd --only Drums
unreason song.rns song.mid --cd ~/reason3cd
```

The ending of the output file picks MP3 or MIDI. `--format mp3` or `--format mid` picks it for a file with another ending, which is otherwise MP3. `--only` plays just the tracks with that text in their name, or puts just those into the MIDI file. If a sound that the song uses is missing or cannot be read, no MP3 file is written, and the command says which ReFills it needs; `--skip-missing-samples` writes the file anyway, without the devices that need those sounds: an instrument that lacks one of its samples is left out whole. An error ends the command with its message after `Error:`; `--debug` shows its whole traceback as well.

The MIDI file is for listening in an ordinary MIDI player. The instruments are General MIDI ones picked by the names of the devices, and the volume, pan and reverb come from the mixer. The tracks of the Redrum and the Dr. REX play General MIDI drums, whose sounds are guessed, so different drums can end up with the same one. What a device plays from the patterns of a Redrum, or gets from a Matrix or another device through its gate, is on a track of its own. The command says what a MIDI file cannot hold.

The title of an MP3 or MIDI file is the name of the song's file. The texts from Reason's Song Information window go along: the "text in window title" as the subtitle, and the comment. An MP3 also gets the tempo, and the splash picture of the song, if it has one, as its cover. A MIDI file has the name of each track and of the device that it plays. The web page and email address of the author are left out, and so are the registration details that Reason stores in a song.

Instead of `--cd`, the directory can be given in the variable `UNREASON_CD`. An existing file is never overwritten. The command first shows what the song holds: its title and texts, the author's web page and email address, the tempo, the length, and the tracks and devices. While the song plays, a bar shows how many devices are done. At the end, the command lists what was played and what was left out, and why.

There is a sample song to try in `tests/data`, called `One Block Later.rns`, with the MP3 file that unreason makes from it.

## Development

```sh
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/ruff format --check .
.venv/bin/ruff check .
.venv/bin/mypy
.venv/bin/pytest
```

The audio code is written in Cython in the `.pyx` files of `unreason/native`, so after a change to one of them, run the `pip install -e ".[dev]"` to recompile them.

Most of the tests build mocks around components and need nothing else. Tests that read songs run when `UNREASON_CD` is set to the directory of the Reason 3 CD, and are skipped otherwise. These tests use the sample song in `tests/data`, and also the songs in the directory that `UNREASON_SONGS` names, if it is set.

## Disclaimer

unreason is an independent project. It is not affiliated with, endorsed by or supported by Reason Studios AB, formerly Propellerhead Software. Reason, ReFill, Redrum, Malstrom, Dr. REX and the other names of Reason's devices are trademarks of Reason Studios AB, and they are used here only to say which files and devices this program works with.

The file formats and the devices were worked out for the sole purpose of allowing old songs to be heard and kept without installing the legacy program on a current computer. This program contains no code, samples, keys or other files of Reason. You need your own copy of the Reason 3 CD, and you are responsible for having the right to use it. unreason reads ReFills only to play songs. Please respect the licenses of the sound banks you use.

## License

MIT License

Copyright (c) 2026 Danny Beer

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.