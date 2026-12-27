# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
"""A stereo sound of the whole song, and the sums and products of curves.

Used by render/buffers.py, and the player, mixer and routers through Stereo.

A Stereo keeps its frames in a ctypes array, which Python reads as left and right in turn, and
Cython sees the same memory as a row of two sides for every frame. The mixers, the player
and the routers add sounds together with its methods.

A curve is a ctypes array of floats with one number for every block of BLOCK frames, such as the
signal of a CV cable or the goals of a gain; None stands for a curve that is 0 throughout.
"""

import ctypes

from libc.math cimport fabs, fabsf, fmax, fmaxf, fminf

__all__ = ["Stereo", "add", "scaled"]

cdef inline long _same_length(float[:, ::1] to, const float[:, ::1] sound) except -1:
    """The number of frames of two sounds, which have to be as long as each other."""
    if to.shape[0] != sound.shape[0]:
        raise ValueError(f"A sound of {sound.shape[0]} frames for one of {to.shape[0]}")
    return to.shape[0]


cdef inline int _check_curve(const float[::1] numbers, long frames) except -1:
    """Make sure that a curve has a number for every block of a sound."""
    if numbers.shape[0] * BLOCK < frames:
        raise ValueError(f"A curve of {numbers.shape[0]} blocks for {frames} frames")
    return 0


cdef class Stereo:
    """A stereo sound, or the silence of a number of frames.

    The data is a ctypes array of floats with left and right in turn. A Stereo made from one uses
    that array and does not copy it. In Python a Stereo reads like that array, as left and right
    in turn, and in Cython its frames are rows of a left and a right side.

    Args:
        data: A ctypes array of floats, another Stereo whose array is shared, or None for
            silence. Defaults to None.
        frames: The number of frames of the silence, when there is no data. Defaults to 0.

    Attributes:
        data: The ctypes array, with left and right in turn.
    """

    def __init__(self, data=None, long frames=0):
        if data is None:
            data = (ctypes.c_float * (2 * frames))()
        if isinstance(data, Stereo):
            data = data.data
        self.data = data
        self.frames = memoryview(data).cast("B").cast("f", (len(data) // 2, 2))

    @property
    def frame_count(self):
        """The number of frames."""
        return self.frames.shape[0]

    def __len__(self):
        """The number of floats, two for every frame."""
        return len(self.data)

    def __getitem__(self, index):
        return self.data[index]

    def __setitem__(self, index, value):
        self.data[index] = value

    def __bytes__(self):
        return bytes(self.data)

    def copy(self):
        """A new Stereo with a copy of the frames."""
        return Stereo(type(self.data).from_buffer_copy(self.data))

    def silence(self, long first, long last):
        """Make the frames from the first to the last silent.

        Args:
            first: The first frame.
            last: The frame after the last one.
        """
        self.frames[first:last, :] = 0

    def side(self, int side):
        """The numbers of one side, where 0 is left and 1 is right, as a list.

        Args:
            side: 0 or 1.

        Returns:
            A list with a float for every frame.
        """
        return [self.frames[i, side] for i in range(self.frames.shape[0])]

    # ---- adding sounds together ----

    def mix(self, Stereo sound, double left, double right):
        """Add a sound to this one, with a gain for each side.

        Args:
            sound: A Stereo as long as this one.
            left: The gain of the left side.
            right: The gain of the right side.

        Raises:
            ValueError: When the sound has another length.
        """
        cdef float[:, ::1] to = self.frames
        cdef const float[:, ::1] frames = sound.frames
        cdef long i
        for i in range(_same_length(to, frames)):
            to[i, LEFT] += frames[i, LEFT] * left
            to[i, RIGHT] += frames[i, RIGHT] * right

    def mix_moving(self, Stereo sound, const float[::1] left not None,
                   const float[::1] right not None):
        """Add a sound with a curve of goals for the gain of each side.

        In every block a gain gets halfway to the goal of that block.

        Args:
            sound: A Stereo as long as this one.
            left: The curve of goals for the gain of the left side.
            right: The curve of goals for the gain of the right side.

        Raises:
            ValueError: When the sound has another length or a curve is too short.
        """
        cdef float[:, ::1] to = self.frames
        cdef const float[:, ::1] frames = sound.frames
        cdef long count = _same_length(to, frames), i
        cdef Curve goals[2]
        cdef double gain[2]
        cdef double step[2]
        cdef int c
        _check_curve(left, count)
        _check_curve(right, count)
        goals[LEFT], goals[RIGHT] = curve_of(left), curve_of(right)
        for c in range(2):
            gain[c] = at(goals[c], 0)
        for i in range(count):
            for c in range(2):
                if i % BLOCK == 0:
                    step[c] = (at(goals[c], i) - gain[c]) / 2 / BLOCK
                to[i, c] += frames[i, c] * gain[c]
                gain[c] += step[c]

    def add_sum(self, Stereo sound):
        """Add the sum of the left and the right side of a sound to both sides of this one.

        Args:
            sound: A Stereo as long as this one.

        Raises:
            ValueError: When the sound has another length.
        """
        cdef float[:, ::1] to = self.frames
        cdef const float[:, ::1] frames = sound.frames
        cdef float both
        cdef long i
        for i in range(_same_length(to, frames)):
            both = frames[i, LEFT] + frames[i, RIGHT]
            to[i, LEFT] += both
            to[i, RIGHT] += both

    def copy_side(self, int side, Stereo sound, int from_side):
        """Copy one side of a sound to a side of this one, where 0 is left and 1 is right.

        Args:
            side: The side of this sound that is written.
            sound: A Stereo as long as this one.
            from_side: The side of the sound that is read.

        Raises:
            ValueError: When a side is not 0 or 1, or the sound has another length.
        """
        cdef float[:, ::1] to = self.frames
        cdef const float[:, ::1] frames = sound.frames
        cdef long i
        if not (0 <= side <= 1 and 0 <= from_side <= 1):
            raise ValueError("A side is 0 or 1")
        for i in range(_same_length(to, frames)):
            to[i, side] = frames[i, from_side]

    def pass_on(self, Stereo sound):
        """Take a sound one block later, as a sound in a circle is passed on.

        The first block becomes silent. The sound may be this one.

        Args:
            sound: A Stereo as long as this one.

        Returns:
            How far it is from what was here before, at most.

        Raises:
            ValueError: When the sound has another length.
        """
        cdef float[:, ::1] to = self.frames
        cdef const float[:, ::1] frames = sound.frames
        cdef double most = 0
        cdef float later
        cdef long i
        cdef int c
        for i in range(_same_length(to, frames) - 1, -1, -1):   # from the end, as it may be itself
            for c in range(RIGHT, LEFT - 1, -1):
                later = frames[i - BLOCK, c] if i >= BLOCK else 0
                most = fmax(most, fabs(<double>later - to[i, c]))
                to[i, c] = later
        return most

    def scale(self, double gain):
        """Make the sound louder or softer.

        Args:
            gain: The number that every frame is multiplied by.
        """
        cdef float[:, ::1] frames = self.frames
        cdef long i
        cdef int c
        for i in range(frames.shape[0]):
            for c in range(2):
                frames[i, c] *= gain

    def clip(self):
        """Hold the sound within full scale.

        Returns:
            The number of frames that were too loud.
        """
        cdef float[:, ::1] frames = self.frames
        cdef long count = 0, i
        cdef int c
        for i in range(frames.shape[0]):
            if fabsf(frames[i, LEFT]) > 1 or fabsf(frames[i, RIGHT]) > 1:
                count += 1
            for c in range(2):
                frames[i, c] = fminf(1, fmaxf(-1, frames[i, c]))
        return count


def add(first, second):
    """The sum of two curves, either of which may be None.

    Args:
        first: A curve, or None.
        second: A curve, or None.

    Returns:
        A new curve as long as the first, the other curve when one is None, or None if both are.
    """
    if first is None or second is None:
        return second if first is None else first
    cdef const float[::1] a = first, b = second
    out = type(first)()                     # where the second is shorter, the rest is 0
    cdef float[::1] total = out
    cdef Py_ssize_t i
    for i in range(min(a.shape[0], b.shape[0])):
        total[i] = <double>a[i] + b[i]
    return out


def scaled(numbers, double scale):
    """A curve times a number. It may be None.

    Args:
        numbers: A curve, or None.
        scale: The number to multiply by.

    Returns:
        A new curve, or None.
    """
    if numbers is None:
        return None
    cdef const float[::1] given = numbers
    out = type(numbers)()
    cdef float[::1] product = out
    cdef Py_ssize_t i
    for i in range(product.shape[0]):
        product[i] = given[i] * scale
    return out
