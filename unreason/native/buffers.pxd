# The two kinds of sound data that the devices share: a stereo sound of the whole song, and a
# curve with a number for every block.

from .parts cimport BLOCK

cdef enum:                                  # the sides of a frame
    LEFT = 0
    RIGHT = 1


# The fields of Stereo, as buffers.pyx fills them in.
cdef class Stereo:
    cdef readonly object data               # the ctypes array, as Python reads it
    cdef float[:, ::1] frames               # a row of a left and a right side for every frame


# A curve is one number for every block of BLOCK frames, or nothing, which counts as 0.
ctypedef struct Curve:
    const float *numbers                    # NULL if there is no curve


cdef inline Curve curve_of(const float[::1] numbers):
    """A curve from an array of floats, or from None.

    Args:
        numbers: One float for every block, or None.

    Returns:
        A Curve that points into the array, or one without numbers.
    """
    cdef Curve curve
    curve.numbers = &numbers[0] if numbers is not None else NULL
    return curve


cdef inline double at(Curve curve, long t) noexcept nogil:
    """The number of a curve for the block with frame t.

    Args:
        curve: The curve.
        t: A frame of the sound.

    Returns:
        The number for that block, or 0 if there is no curve.
    """
    return curve.numbers[t // BLOCK] if curve.numbers != NULL else 0


cdef inline double at_or(Curve curve, long t, double otherwise) noexcept nogil:
    """The number of a curve for the block with frame t, or another one if there is no curve.

    Args:
        curve: The curve.
        t: A frame of the sound.
        otherwise: What to return if there is no curve.

    Returns:
        The number for that block, or otherwise.
    """
    return curve.numbers[t // BLOCK] if curve.numbers != NULL else otherwise
