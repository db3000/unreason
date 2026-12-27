"""The parts that instruments and effects share, as native/parts.pxd describes them.

A bell is a band of an equalizer that raises or lowers the sound around one frequency.
"""

import ctypes

from .. import native

# The filter types and the LFO waveforms, in the order of their numbers in native/parts.pxd.
FILTERS = ("notch", "HP 12", "BP 12", "LP 6", "LP 12", "LP 24")
PAIR = ctypes.c_double * 2  # such as the two gains that the phrases of a slot share
WAVEFORMS = ("triangle", "inverted sawtooth", "sawtooth", "square", "random", "soft random")

# The ctypes structures of an envelope and an LFO, as native/parts.pxd defines them.
Envelope = native.settings("parts", "Envelope")
Lfo = native.settings("parts", "Lfo")


def bells(bands):
    """The settings for one or two bells, for the PEQ-2 and the RV7000.

    Args:
        bands: Up to two tuples of four numbers, as formulas.bell makes them.

    Returns:
        An Equalizer of native/half_racks.pyx; a band that is not given adds nothing.
    """
    settings = native.settings("half_racks", "Equalizer")()
    for band, numbers in enumerate(bands):
        b1, b2, taken, gain = numbers
        settings.b1[band], settings.b2[band] = b1, b2
        settings.input[band], settings.gain[band] = taken, gain
    return settings
