"""The small effects: compressor, delay, phaser, distortion, chorus, unison, filter and EQ.

In Reason these are the half-rack effects, small devices half the height of the others in the
rack, each with a few knobs and CV inputs. Their sound is made in native/half_racks.pyx, and this
module turns their knobs into the settings that it takes.
"""

from ... import native
from ...music import LFO_STEPS
from ...native import settings
from ..formulas import (
    BLOCK,
    FILTER_TOP,
    RATE,
    RESONANCE_TOP,
    attack_time,
    clamp,
    frame_at,
    level,
    lfo_rate,
    note_value,
    peq2_bell,
    quarter_time,
)
from ..parts import FILTERS, Envelope, bells
from .base import dry_wet, effect

Compressor, Delay, Phaser, Fold, Chorus, Unison, Trigger, Wah = (
    settings("half_racks", name)
    for name in ("Compressor", "Delay", "Phaser", "Fold", "Chorus", "Unison", "Trigger", "Wah")
)

FINE = 256  # parts of a frame in which the CF-101 counts its delay


def turned(now, knob, cv):
    """A knob from 0 to 127 that a CV input turns further.

    Args:
        now: The function that reads the knobs and inputs.
        knob: The name of the knob.
        cv: The name of the CV input, whose signal from -1 to 1 counts as 127 steps either way.
    """
    return clamp(round(now(knob) + 127 * now(cv)), 0, 127)


def wave_rate(now, song):
    """Speed in Hz of the triangle in the CF-101 and the PH-90.

    Args:
        now: The function that reads the knobs and inputs.
        song: The Song, for its tempo when the speed follows it.
    """
    rate = turned(now, "Rate", "Rate CV")
    if now("LFO Sync Enable"):
        return song.tempo / 60 / note_value(LFO_STEPS[rate >> 3])
    return lfo_rate(rate) / 4


@effect("COMP-01 Compressor", turn=4)
def compressor(sound):
    """The COMP-01 compressor.

    Args:
        sound: The Sound, which is changed in place.
    """

    # The share of the way to the loudness that its measure moves at each step.
    def speed(value):
        return 1 - 0.25 ** (BLOCK / RATE / quarter_time(value))

    def settings(now):
        ratio = (now("Ratio") / 127 * 3) ** 2
        ratio += max(ratio - 4, 0) * 2.5 + 1
        threshold = level(now("Threshold")) + 0.02
        return Compressor(
            attack=speed(now("Attack") // 2),
            release=speed(56 + now("Release") // 2),
            threshold=threshold,
            slope=1 / ratio,
            makeup=1 + 0.02 * ratio * (1 - 1 / ratio) / threshold,
        )

    sound.process(native.half_racks.compressor, settings)


@effect("DDL-1 Delay", turn=4)
def delay(sound):
    """The DDL-1 delay, which counts its time in milliseconds or in steps of the song.

    Args:
        sound: The Sound, which is changed in place.
    """

    def settings(now):
        if now("Unit"):
            # A step is a 16th, or an 8th triplet. The tempo is in thousandths of a beat per
            # minute, so the length comes out in milliseconds.
            beat = 60_000_000 // (3 if now("Step Length") else 4)
            length = now("DelayTime (steps)") * beat // sound.song.info["tempo"]
        else:
            length = now("DelayTime (ms)")
        return Delay(
            input=0.5 if sound.mono else 1,
            length=clamp(length * RATE // 1000, 1, 2 * RATE - 1),
            feedback=clamp(now("Feedback") / 127 + now("Feedback CV"), -1, 1),
            pan=clamp(now("Pan") / 63.5 + now("Pan CV"), -1, 1),
            **dry_wet(now("Dry/Wet Balance")),
        )

    sound.process(native.half_racks.delay, settings)


@effect("PH-90 Phaser", turn=4, late=True)
def phaser(sound):
    """The PH-90 phaser.

    Args:
        sound: The Sound, which is changed in place.
    """

    def settings(now):
        return Phaser(
            frequency=now("Frequency") / 127 * FILTER_TOP,
            split=0.24 * FILTER_TOP * now("Split") / 127 + 0.02,
            resonance=round((1 - now("Width") / 127) * RESONANCE_TOP * 0.7),
            feedback=0.92 * now("Feedback") / 127,
            depth=FILTER_TOP / 2 * now("Frequency Modulation") / 127,
            rate=wave_rate(now, sound.song),
            sample_rate=RATE,
        )

    sound.process(native.half_racks.phaser, settings, sound.knobs.scaled("Freq CV", FILTER_TOP / 2))


@effect("D-11 Dist", turn=4)
def foldback(sound):
    """The D-11 distortion, which folds the sound back where it goes past a threshold.

    Args:
        sound: The Sound, which is changed in place.
    """

    def settings(now):
        threshold = 0.05 * level(127 - turned(now, "Amount", "Amount CV")) + 0.005
        fold = 0.5 - now("Foldback") / 127
        gain = (0.15 / (threshold + 0.05)) ** 2
        if fold > 0:
            gain *= now("Foldback") / 127 + 0.2
        return Fold(threshold=threshold, fold=fold, gain=max(gain, 1))

    sound.process(native.half_racks.foldback, settings)


@effect("Chorus/Flanger", turn=4, late=True)
def chorus(sound):
    """The CF-101 chorus and flanger, which counts its delay in parts of a frame.

    Args:
        sound: The Sound, which is changed in place.
    """

    def settings(now):
        milliseconds = 20 * (now("Delay") / 127 + now("Delay CV")) + 0.1
        return Chorus(
            delay=milliseconds * FINE * RATE / 1000,
            depth=10 * now("Modulation Amount") / 127 * FINE * RATE / 1000,
            feedback=0.95 * now("Feedback") / 63.5,
            rate=wave_rate(now, sound.song),
            sample_rate=RATE,
            dry=not now("Send/Insert Mode"),
            mono=sound.mono,
        )

    sound.process(native.half_racks.chorus, settings)


@effect("UN-16 Unison", turn=4, late=True)
def unison(sound):
    """The UN-16 unison, which plays the sound as 16, 8 or 4 detuned voices.

    Args:
        sound: The Sound, which is changed in place.
    """

    def settings(now):
        return Unison(
            voices=(16, 8, 4)[now("Voice Count")],
            blocks=20000 // (clamp(now("Detune") + int(127 * now("Detune CV")), 0, 127) + 4),
            mono=sound.mono,
            **dry_wet(now("Dry/Wet")),
        )

    sound.process(native.half_racks.unison, settings)


@effect("ECF-42 Filter", turn=5, late=True)
def envelope_filter(sound):
    """The ECF-42 filter, whose envelope the notes of the device start.

    Args:
        sound: The Sound, which is changed in place.
    """

    def settings(now):
        mode, share = (("BP 12", 0.8), ("LP 12", 1), ("LP 24", 0.65))[now("Mode")]
        resonance = min((now("Resonance") / 127 + now("Resonance CV")) * RESONANCE_TOP, 31)
        decay = clamp(int(now("Decay") + 127 * now("Decay CV")), 0, 127)
        return Wah(
            type=FILTERS.index(mode),
            cutoff=8 * now("Frequency"),
            resonance=clamp(round(resonance * share), 0, RESONANCE_TOP),
            amount=FILTER_TOP * now("Env Amount") / 127,
            by_velocity=FILTER_TOP * now("Velocity") / 63.5,
            env=Envelope(
                attack=attack_time(now("Attack")),
                decay=quarter_time(decay),
                sustain=level(now("Sustain")),
                release=quarter_time(now("Release")),
            ),
            sample_rate=RATE,
            mono=sound.mono,
        )

    # Each note starts the envelope, with its velocity.
    seconds = sound.song.seconds
    triggers = [
        Trigger(
            start=frame_at(seconds(note.start)),
            end=frame_at(seconds(note.start + note.length)),
            velocity=note.velocity / 127,
        )
        for note in sound.device.notes
    ]
    table = (Trigger * len(triggers))(*triggers)
    moves = sound.knobs.scaled("Freq CV", FILTER_TOP)
    sound.process(native.half_racks.envelope_filter, settings, moves, table)


@effect("PEQ-2 EQ", turn=5)
def equalizer(sound):
    """The PEQ-2 equalizer, with one or two bells.

    Args:
        sound: The Sound, which is changed in place.
    """

    def settings(now):
        bands = []
        for number, band in enumerate(("Filter A", "Filter B")[: 1 + now("Filter B On/Off")], 1):
            place = now(f"{band} Freq") / 127 + now(f"Filter {number} Freq CV")
            q, gain = now(f"{band} Q"), now(f"{band} Gain")
            bands.append(peq2_bell(127 * clamp(place, 0, 1), q, gain))
        return bells(bands)

    sound.process(native.half_racks.two_bands, settings)
