"""The instruments.

To add one, write a class derived from Instrument with a method play, put the decorator instrument
from base.py on top, and import its module below. The class can also have a method control, for
its CV outputs, which send control signals such as an envelope to other devices through cables.
"""

from . import drrex, malstrom, nn19, nnxt, redrum, subtractor  # noqa: F401
from .base import INSTRUMENTS, Instrument

__all__ = ["INSTRUMENTS", "Instrument"]
