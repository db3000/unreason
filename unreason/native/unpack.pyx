# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
"""Unpacking of the compressed samples that Reason calls DWOP.

Used by samples.py.

Every sample value is predicted from the ones before it in five ways, which are the value itself
and its first to fourth differences. The way that has lately given the smallest numbers is used,
and only the error is stored.

The errors take fewer bits when they have lately been small. A stereo sample keeps its right
side as the difference from the left one.
"""

from libc.stdint cimport int32_t, uint8_t, uint32_t
from libc.string cimport memcpy

__all__ = ["unpack_sample"]

cdef enum:
    WAYS = 5
    TOO_MANY_MISSING = 64                   # bits past the end, after which the data is cut off
    LARGEST_STEP = 0x7FFFFFFF               # a larger one only comes from broken data

ctypedef struct Predictor:
    int32_t d[WAYS]                         # the value and its differences, all doubled
    uint32_t size[WAYS]                     # how large each way has lately been

ctypedef struct Bits:
    const uint8_t *data
    size_t bits, pos
    int missing                             # bits that were asked for past the end
    bint broken                             # whether the data cannot be read on


cdef inline int _next_bit(Bits *b) noexcept nogil:
    """The next bit, highest first in every byte, or 0 past the end, which is counted."""
    cdef int v
    if b.pos >= b.bits:
        b.missing += 1
        return 0
    v = b.data[b.pos >> 3] >> (7 - (b.pos & 7)) & 1
    b.pos += 1
    return v


cdef inline bint _read_error(Bits *b, uint32_t size, uint32_t *error) noexcept nogil:
    """Read an error. A row of zeros counts how many steps it is up from 0, and then come the
    bits of what is left. Returns False if the data ended long before, or is broken."""
    cdef uint32_t step = (size * 3 + 36) >> 7, base = 0, range_ = 2, v = 0, spare
    cdef int run = 7, count = 0
    while not _next_bit(b):
        if b.missing > TOO_MANY_MISSING:
            return False
        base += step
        run -= 1
        if run == 0:                        # every seven steps they get four times as large
            step <<= 2
            run = 7
    if step > LARGEST_STEP:                 # the range would run over, and the C never ended
        b.broken = True
        return False
    while step >= range_:
        range_ <<= 1
        count += 1
    while count > 0:                        # then as many bits as the range needs
        v = v << 1 | _next_bit(b)
        count -= 1
    spare = range_ - step
    if v >= spare:
        v = spare + 2 * (v - spare) + _next_bit(b)
    error[0] = v + base
    return True


cdef inline int32_t _next_value(Predictor *p, Bits *b) noexcept nogil:
    """The next value of one side, or 0 when the error cannot be read."""
    cdef int best = 0, i
    cdef uint32_t v = 0
    cdef int32_t s
    cdef int32_t old[WAYS - 1]
    cdef int32_t *d = p.d
    for i in range(1, WAYS):                # the way that has lately given the smallest numbers
        if p.size[i] < p.size[best]:
            best = i
    if not _read_error(b, p.size[best], &v):
        return 0
    # All values are kept doubled. An odd number stands for a negative one.
    s = ~<int32_t>v if v & 1 else <int32_t>v
    # The best way gets the error, the ways below it add up again and those above take
    # differences, so that all five follow the new value.
    memcpy(old, d, sizeof(old))
    d[best] = s
    for i in range(best - 1, -1, -1):
        d[i] += d[i + 1]
    for i in range(best + 1, WAYS):
        d[i] = d[i - 1] - old[i - 1]
    for i in range(WAYS):
        p.size[i] += (~d[i] if d[i] < 0 else d[i]) - (p.size[i] >> 5)
    return d[0] >> 1


def unpack_sample(const uint8_t[::1] data, int channels, int shift, int32_t[::1] out):
    """Unpack a sample into out, which has room for all its frames.

    Every value is shifted up to make it 24 bits.

    Args:
        data: The packed sample.
        channels: 1 for mono, 2 for stereo.
        shift: How many bits every value is shifted up.
        out: Room for all values, the sides of a frame in turn.

    Returns:
        The number of bits read, or -1 if the data ends too early or is broken.

    Raises:
        ValueError: When channels is less than 1.
    """
    cdef Predictor p[2]
    cdef Bits b
    cdef int32_t left
    cdef long frames, i
    cdef int c, k
    if channels < 1:
        raise ValueError("A sample has one channel or more")
    frames = out.shape[0] // channels
    for c in range(2):
        for k in range(WAYS):
            p[c].d[k] = 0
            p[c].size[k] = 2560             # how large every way is taken to be at first
    b.data = &data[0] if data.shape[0] else NULL
    b.bits = data.shape[0] * 8
    b.pos = 0
    b.missing = 0
    b.broken = False
    for i in range(frames):
        left = _next_value(&p[0], &b)
        out[i * channels] = left * (1 << shift)
        if channels == 2:                   # the right side is kept as the difference from the left
            out[2 * i + 1] = (left + _next_value(&p[1], &b)) * (1 << shift)
        if b.missing > TOO_MANY_MISSING or b.broken:
            return -1
    return <long>b.pos
