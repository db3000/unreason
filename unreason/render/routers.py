"""The devices that only mix sounds or pass them on: mixers, the Combinator and Spider Audio.

To add one, write a function with the decorator router on top. The function takes the player,
the device and the name of a pair of output jacks. It asks player.into for what comes in, and
returns the sound of that pair in a dictionary, maybe with those of other pairs. None stands for
silence. A device that has to wait for one of its own outputs, as the mixer does for a send,
takes what came in during the last round from player.last_round, and hands what comes in now
to player.next_round.

The Combinator of Reason 3 is a frame around a group of devices, with an input and an output of
its own; the Spider Audio merges up to four cables into one, or splits one into four.
"""

from collections.abc import Callable

from ..jacks import pair
from .buffers import audio_buffer
from .effects import OFF, ON
from .knobs import Knobs
from .mixer import CHANNELS, LineMixer, Mixer

ROUTERS: dict[str, Callable] = {}  # by the names that the devices have in devices.json


def router(name):
    """Put a function into the list of routers.

    Args:
        name: The name of the device, as in devices.json.

    Returns:
        The decorator, which gives back the function unchanged.
    """

    def add(function):
        ROUTERS[name] = function
        return function

    return add


@router("Combinator")
def combinator(player, device, name):
    """The input of a Combinator goes to its devices, and their sound to the output.

    The output is silent while the Combinator is switched off, and passes the input on unchanged
    while it is bypassed.

    Args:
        player: The Player, which gives what comes in.
        device: The device.
        name: The name of the pair of output jacks that is wanted.

    Returns:
        {name: sound}, where the sound is None for silence.
    """
    switch = device["Enabled"]
    if name == "Combi Output" and switch == OFF:
        return {name: None}
    inside = name == "Combi Output" and switch == ON
    return {name: player.into(device, "From Devices Input" if inside else "Combi Input")[0]}


@router("Spider Audio")
def spider(player, device, name):
    """One half of a Spider adds four sounds together, and the other makes four copies of one.

    Args:
        player: The Player, which gives what comes in.
        device: The device.
        name: The name of the pair of output jacks that is wanted.

    Returns:
        {name: sound} for the merged output, or the four split outputs by name; None is silence.
    """
    if name != "Merge Output":
        sound, _ = player.into(device, "Split Input")
        copies = [f"Split Output {k}" for k in range(1, 5)]
        return {copy: sound and sound.copy() for copy in copies}
    inputs = [player.into(device, f"Merge Input {k}")[0] for k in range(1, 5)]
    if not any(inputs):
        return {name: None}
    out = audio_buffer(player.frames)
    for sound in filter(None, inputs):
        out.mix(sound, 1, 1)
    return {name: out}


@router("Mixer 14:2")
def big_mixer(player, device, name):
    """The Mixer 14:2, as mix() does it.

    Args:
        player: The Player, which gives what comes in.
        device: The device.
        name: The name of the pair of output jacks that is wanted.

    Returns:
        {"": sound}, the sound of its main outputs.
    """
    return mix(Mixer, player, device)


@router("Line Mixer 6:2")
def line_mixer(player, device, name):
    """The Line Mixer 6:2, as mix() does it.

    Args:
        player: The Player, which gives what comes in.
        device: The device.
        name: The name of the pair of output jacks that is wanted.

    Returns:
        {"": sound}, the sound of its main outputs.
    """
    return mix(LineMixer, player, device)


def mix(kind, player, device):
    """Mix the channels, the sends and what comes back from them, for a kind of mixer.

    An effect can send its sound back to a channel instead of a return. Such a channel has to
    wait for its send, and a send for all channels that use it. If they wait for each other, the
    sound goes in a circle, and the channel gets what came back in the last round.

    Args:
        kind: The class of the mixer, Mixer or LineMixer.
        player: The Player, which gives what comes in.
        device: The mixer.

    Returns:
        {"": sound}, the sound of its main outputs. The sends are offered to the player as they
        are finished.
    """
    jacks = {pair(cable.input)[0] for cable in player.song.audio_to(device)}
    channels = [c for c in CHANNELS if f"Channel {c}" in jacks]
    sides = {pair(cable.output) for cable in player.song.audio_from(device)}
    mono_sends = [bus for bus in kind.buses if (kind.send_jack(bus), 1) not in sides]
    mixer = kind(Knobs(device, player.song, player.frames, player.cv), channels, mono_sends)
    channels = [c for c in channels if mixer.audible(c)]
    behind = {c: outputs_behind(player.song, device, f"Channel {c}") for c in channels}
    audible = list(channels)
    buses = list(kind.buses)
    circles = []  # the channels that get what came in during the last round
    moving = set()  # the inputs whose sound depends on a circle
    sounding = set()  # the channels that have a sound

    def heard(name):
        """The sound at a pair of inputs, which counts as moving if it hangs on a circle."""
        sound, mono, moves = player.into_tracked(device, name)
        if moves:
            moving.add(name)
        return sound, mono

    def finish_send(bus):
        """Add what is chained into a send, and offer the send to the player."""
        chained, _ = heard(f"Aux {bus} Chain")
        if chained is not None:
            mixer.add_to_send(bus, chained)
        inputs = [f"Channel {c}" for c in audible if mixer.uses(c, bus)]
        changes = bool(moving & {*inputs, f"Aux {bus} Chain"})
        player.offer(device, kind.send_jack(bus), mixer.finish_send(bus), changes)
        buses.remove(bus)

    def finish_channel(channel):
        """Add the sound of a channel to the mixer."""
        sound, mono = heard(f"Channel {channel}")
        if sound is not None:
            mixer.add(channel, sound, mono)
            sounding.add(channel)
        channels.remove(channel)

    # Finish a channel whose sound does not wait for an unfinished send, or else a send that no
    # channel left still feeds. When neither is possible, the first channel takes the last round.
    while channels or buses:
        waiting = {kind.send_jack(bus) for bus in buses}
        ready = [c for c in channels if not behind[c] & waiting]
        done = [bus for bus in buses if not any(mixer.uses(c, bus) for c in channels)]
        if ready:
            finish_channel(ready[0])
        elif done:
            finish_send(done[0])
        else:
            channel = channels.pop(0)
            name = f"Channel {channel}"
            circles.append(name)
            moving.add(name)
            sound = player.last_round(device, name)
            sounding.add(channel)
            if sound is not None:
                mixer.add(channel, sound, player.one_sided(device, name))
    for name in circles:
        player.next_round(device, name)
    for bus in kind.buses:
        back, _ = player.into(device, kind.return_jack(bus))
        if back is not None:
            mixer.add_return(bus, back)
    chained, _ = player.into(device, "Chain")
    if chained is not None:
        mixer.mix(mixer.out, chained, 1.0, 1.0)
    # The CV inputs of a channel without sound do not matter.
    silent = tuple(f"Channel {c} " for c in CHANNELS if c not in sounding)
    unused = [jack for jack in device.info.cv_in.values() if jack.startswith(silent)]
    player.cv.ignore(device, unused)
    return {"": mixer.finish()}


def outputs_behind(song, device, name):
    """The outputs of a device whose sound comes back into a pair of its own input jacks.

    Args:
        song: The Song, which knows the cables.
        device: The device.
        name: The name of the pair of input jacks.

    Returns:
        The set of the names of those pairs of output jacks.
    """
    cables = [cable for cable in song.audio_to(device) if pair(cable.input)[0] == name]
    found, seen = set(), set()
    while cables:
        cable = cables.pop()
        if cable.source is device:
            found.add(pair(cable.output)[0])
        elif cable.source.number not in seen:
            seen.add(cable.source.number)
            cables += song.audio_to(cable.source)
    return found
