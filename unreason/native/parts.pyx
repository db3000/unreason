# cython: language_level=3
"""The structures of parts.pxd that Python fills in, for native.settings.

Used by render/parts.py, for Envelope and Lfo.
"""

from .parts cimport Envelope, Lfo

# An empty one of each, and its size, as native.settings takes them.
cdef Envelope _envelope
cdef Lfo _lfo
SETTINGS = {
    "Envelope": (_envelope, sizeof(Envelope)),
    "Lfo": (_lfo, sizeof(Lfo)),
}
