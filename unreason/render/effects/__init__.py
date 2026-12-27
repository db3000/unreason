"""The effects.

To add one, write a function that takes a Sound, with the decorator effect from base.py on top,
and import its module below. The function works out the settings for a loop in Cython from
the knobs. Automation, CV and the main switch are taken care of in base.py.

The modules are half_racks for the small effects, mclass for the MClass mastering effects, reverb
for the RV-7, rv7000 for the RV7000, scream for the Scream 4 and vocoder for the BV512.
"""

# Importing the modules puts their effects into EFFECTS.
from . import half_racks, mclass, reverb, rv7000, scream, vocoder  # noqa: F401
from .base import EFFECTS, OFF, ON, Sound, apply

__all__ = ["EFFECTS", "OFF", "ON", "Sound", "apply"]
