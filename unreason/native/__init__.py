"""The audio code, in Cython, which setup.py compiles when the package is installed.

Each device is a module of its own, which the Python code of the device uses by its name, as in
native.half_racks.compressor. buffers has the Stereo sounds and the curves that they share, and
parts.pxd the envelopes, LFOs, filters and the rest. Python fills in the settings of a device with
ctypes structures that settings() makes from the device's own definitions.
"""

import ctypes
import functools
import importlib

# The compiled modules, and the Python code that uses each one.
MODULES = {
    "buffers": "render/buffers.py, and the player, mixer and routers through Stereo",
    "parts": "render/parts.py, for Envelope and Lfo",
    "half_racks": "render/effects/half_racks.py, and render/effects/rv7000.py for two_bands",
    "mclass": "render/effects/mclass.py",
    "reverb": "render/effects/reverb.py",
    "rv7000": "render/effects/rv7000.py",
    "scream": "render/effects/scream.py",
    "vocoder": "render/effects/vocoder.py",
    "mixing": "render/mixer.py, and follow_gain for panel.py and rv7000.py",
    "malstrom": "render/instruments/malstrom.py",
    "subtractor": "render/instruments/subtractor.py",
    "sampler": "render/instruments/voice.py, panel.py and keys.py",
    "rexloop": "rex.py",
    "unpack": "samples.py",
}


def __getattr__(name):
    """A module of the compiled code, such as native.half_racks, loaded when it is first used.

    Raises:
        AttributeError: When there is no compiled module of that name.
    """
    if name not in MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return compiled(name)


@functools.cache
def compiled(name):
    """A module of the compiled code, by its name.

    Args:
        name: The name of the module, one of MODULES.

    Returns:
        The module.

    Raises:
        ImportError: When the module cannot be imported, most often because it was not compiled.
    """
    try:
        return importlib.import_module(f".{name}", __name__)
    except ImportError as error:
        raise ImportError(
            f"The audio code could not be loaded ({error}). It is compiled when unreason is "
            "installed, by running pip install . in its directory."
        ) from error


@functools.cache
def settings(module, name):
    """The ctypes structure for a structure of settings that a Cython module defines.

    The module has the structure in SETTINGS, as an empty one and its size, and its fields come
    from there in their order: doubles, ints, arrays of them, the structures of parts.pxd and other
    structures in the SETTINGS of the module.

    Args:
        module: The name of the compiled module.
        name: The name of the structure in its SETTINGS.

    Returns:
        A subclass of ctypes.Structure with the same fields as the Cython structure.

    Raises:
        TypeError: When its size differs from the one in Cython, so the fields do not match.
    """
    empty, size = compiled(module).SETTINGS[name]
    fields = [(f, ctype(v, module)) for f, v in empty.items()]
    made = type(name, (ctypes.Structure,), {"_fields_": fields})
    if ctypes.sizeof(made) != size:
        raise TypeError(
            f"The structure {name} has {ctypes.sizeof(made)} bytes in Python, but {size} in Cython"
        )
    return made


def ctype(value, module):
    """The ctypes type of a field, for its value in an empty structure from a Cython module.

    Args:
        value: The value of the field in the empty structure: a float, an int, a list or a dict.
        module: The name of the compiled module that the structure is from.

    Returns:
        The ctypes type, which is another structure for a field that is one.

    Raises:
        TypeError: When a field is a structure that neither the module nor parts defines.
    """
    if isinstance(value, float):
        return ctypes.c_double
    if isinstance(value, int):
        return ctypes.c_longlong  # a whole number or a flag
    if isinstance(value, list):
        return ctype(value[0], module) * len(value)
    fields = tuple(value)
    for owner in (module, "parts"):  # another structure of the module, or an Envelope or Lfo
        for name, (empty, _) in compiled(owner).SETTINGS.items():
            if tuple(empty) == fields:
                return settings(owner, name)
    raise TypeError(f"A structure in {module} has a field of a structure that is not known")


def stereo(data=None, frames=0):
    """A Stereo of a ctypes array of frames, which it does not copy, or of silent frames.

    Args:
        data: A ctypes array of floats, left and right in turn, or None for silence.
            Defaults to None.
        frames: How many silent frames to make when there is no data. Defaults to 0.

    Returns:
        The Stereo, from the compiled buffers module.
    """
    return compiled("buffers").Stereo(data, frames)
