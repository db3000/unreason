"""The encryption around the songs, patches and ReFills of Reason.

Reason's encryption keys are not embedded in this module.

Decryption notes:
1. The RSA block at the end of a file, raised to the power E modulo the modulus, gives a 20-bit
   number in its lowest 128 bits. The MD5 hash of the encrypted table of checks folds down to 20
   bits, and both together with XOR give the number of the table's key.
2. For a song, that number is encrypted with Blowfish under the table key, which gives the key
   of the table. A ReFill takes its key from the original bank instead, as refill.py shows.
3. The table is decrypted with Blowfish, and it has to fold down to the same number.
4. Each chunk of 16 KB has its own key: its entry in the table, less the hash of its second half.
   A stream cipher that is set up from that key and the two rounds of tables decrypts the chunk,
   and the hash of the first half has to equal the key.
"""

import math
import struct
import zlib
from typing import NamedTuple

from Crypto.Cipher import Blowfish

from .chunks import split_chunks

M = 0xFFFFFFFF  # keeps a number to 32 bits
LOW_128 = (1 << 128) - 1
CHUNK = 0x4000  # 16 KB
CODEC_ID = 0xE71FDE31  # marks an encrypted file at 0x78, followed by CHUNK
RSA_E = 0xF893  # the exponent of the RSA block


class Keys(NamedTuple):
    """The keys of Reason's file encryption, as disc.py finds them.

    Attributes:
        modulus: The modulus of the RSA block.
        table_key: The Blowfish key that turns the number of a song into the key of its table.
        rounds: The tables of the stream cipher for the 16 KB chunks.
    """

    modulus: int
    table_key: bytes  # 32 bytes
    rounds: tuple  # the tables of the stream cipher for its two rounds, four rows each


FILL = (0, 0x55555555, 0xAAAAAAAA, 0xFFFFFFFF)
# After each block of 64 bytes, the first pad table trades places with the one at this place.
SWAPS = (1, 2, 1, 2, 1, 3, 2, 1, 2, 1, 2, 3)
# Word i of a 64-byte block uses entry (a * i + b) mod 16 of each table.
PICKS = [tuple((a * i + b) % 16 for a, b in ((3, 3), (5, 10), (7, 5), (11, 12))) for i in range(16)]


MD5_START = (0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476)
MD5_SHIFTS = ((7, 12, 17, 22), (5, 9, 14, 20), (4, 11, 16, 23), (6, 10, 15, 21))


MD5_K = [int(abs(math.sin(i + 1)) * 2**32) & M for i in range(64)]


def md5_block(state, words):
    """Run the MD5 compression function on one block of 16 words.

    Args:
        state: The four words of the state so far.
        words: The 16 words of the block.

    Returns:
        A list of the four words of the new state.
    """
    a, b, c, d = state
    for i in range(64):
        if i < 16:
            f, g = (b & c) | (~b & d), i
        elif i < 32:
            f, g = (d & b) | (~d & c), (5 * i + 1) % 16
        elif i < 48:
            f, g = b ^ c ^ d, (3 * i + 5) % 16
        else:
            f, g = c ^ (b | (~d & M)), 7 * i % 16
        f = (a + f + MD5_K[i] + words[g]) & M
        r = MD5_SHIFTS[i // 16][i % 4]
        a, d, c, b = d, c, b, (b + (f << r | f >> (32 - r))) & M
    return [(x + y) & M for x, y in zip(state, (a, b, c, d))]


def table_hash(words):
    """Hash the encrypted check table. This is MD5 without the length field.

    Args:
        words: The 32-bit words of the table.

    Returns:
        The four words of the hash.
    """
    state = MD5_START
    padded = list(words) + [0x80]
    padded += [0] * (-len(padded) % 16)
    for i in range(0, len(padded), 16):
        state = md5_block(state, padded[i : i + 16])
    return state


def chunk_hash(index, data):
    """Return the 32-bit check value for half a chunk.

    Every 29 words are combined with XOR into one, and the results go through
    MD5 with a starting state that depends on the chunk number.

    Args:
        index: The number of the chunk, from 0.
        data: The bytes of half a chunk.

    Returns:
        The check value, as a number.
    """
    state = [(s + index) & M for s in MD5_START]
    count = len(data) // 4
    words = struct.unpack(f"<{count}I", data[: 4 * count])
    folded = []
    pos = 0
    while count - pos >= 29:
        x = 0
        for w in words[pos : pos + 29]:
            x ^= w
        folded.append(x)
        pos += 29
        if len(folded) == 16:
            state = md5_block(state, folded)
            folded = []
    left = count - pos
    x = 0
    for w in words[pos:]:
        x ^= w
    tail = data[4 * count :] + b"\x80"
    x ^= int.from_bytes(tail, "little") ^ ((28 - left) & M)
    folded.append(x)
    folded += [0] * (16 - len(folded))
    return sum(md5_block(state, folded)) & M


class ChunkCipher:
    """The cipher used for the 16 KB chunks, with a 32-bit key.

    Args:
        key: The 32-bit key of the chunk.
        rounds: The tables of its two rounds, as in Keys.
    """

    def __init__(self, key, rounds):
        self.key = self.state = key
        self.mix = [[v] * 16 for v in FILL]
        self.pads = [[v] * 16 for v in FILL]
        for tables, target in zip(rounds, (self.mix, self.pads)):
            for i in range(4):
                pad = self._pad(tables[i:] + tables[:i])
                target[i][:] = [x ^ y for x, y in zip(target[i], pad)]
                self._step()

    def _pad(self, tables):
        s = self.state
        a, b, c, d = tables
        return [
            a[(s + p) % 16]
            ^ b[((s >> 4) + q) % 16]
            ^ c[((s >> 8) + r) % 16]
            ^ d[((s >> 12) + t) % 16]
            for p, q, r, t in PICKS
        ]

    def _step(self):
        s = self.state
        m = self.mix
        self.state = (
            s
            + self.key
            + m[0][s >> 16 & 15]
            + m[1][s >> 20 & 15]
            + m[2][s >> 24 & 15]
            + m[3][s >> 28]
        ) & M

    def apply(self, data):
        """Encrypt or decrypt some data, which is the same for this stream cipher.

        Args:
            data: The bytes.

        Returns:
            The bytes, each combined with XOR with the pad of the cipher.
        """
        pads = list(self.pads)
        out = bytearray()
        for n, pos in enumerate(range(0, len(data), 64)):
            block = data[pos : pos + 64]
            pad = struct.pack("<16I", *self._pad(pads))
            out += bytes(x ^ y for x, y in zip(block, pad))
            self._step()
            k = SWAPS[n % 12]
            pads[0], pads[k] = pads[k], pads[0]
        return bytes(out)


class EncryptedFile:
    """An encrypted song or ReFill, which is decrypted one 16 KB chunk at a time.

    A table at the end of the file holds a check value for every chunk. An RSA
    block in front of the table holds a number, and make_key turns that number
    into the Blowfish key of the table. The decrypted table has to fold down to the
    same number.

    Args:
        raw: The bytes of the whole file.
        make_key: The function that turns the number into the key of the table (bytes).
        keys: The Keys.

    Attributes:
        size: The length of the encrypted data, without the head, the RSA block and the table.
        chunks: The number of chunks.
        table: The decrypted table, with an entry for every chunk.

    Raises:
        ValueError: When the file is not an encrypted Reason file, or its end is damaged.
    """

    HEAD = RSA_BLOCK = 0x80  # the bytes in front of the data, and those of the RSA block

    def __init__(self, raw, make_key, keys):
        if raw[0x78:0x80] != struct.pack(">2I", CODEC_ID, CHUNK):
            raise ValueError("This is not an encrypted Reason file")
        self.raw = raw
        self.rounds = keys.rounds
        self.size, self.chunks = split_size(len(raw))
        block = self.HEAD + self.size
        table = block + self.RSA_BLOCK
        words = struct.unpack(f">{(len(raw) - table) // 4}I", raw[table:])
        secret = int.from_bytes(raw[block:table], "big")
        if secret >= keys.modulus:
            raise ValueError("The end of the file is damaged or missing")
        number = rsa(secret, keys.modulus) & LOW_128 ^ fold(table_hash(words[: self.chunks]))
        table_bytes = Blowfish.new(make_key(number), Blowfish.MODE_ECB).decrypt(raw[table:])
        self.table = struct.unpack(f">{len(words)}I", table_bytes)
        if fold(table_hash(self.table[: self.chunks])) != number:
            raise ValueError("The table at the end of the file is damaged")

    def chunk(self, index):
        """Decrypt one chunk and check it.

        Args:
            index: The number of the chunk, from 0.

        Returns:
            The decrypted bytes.

        Raises:
            ValueError: When the check fails.
        """
        start = self.HEAD + index * CHUNK
        data = self.raw[start : min(self.HEAD + self.size, start + CHUNK)]
        half = len(data) // 2
        key = (self.table[index] - chunk_hash(index, data[half:])) & M
        plain = ChunkCipher(key, self.rounds).apply(data)
        if chunk_hash(index, plain[:half]) != key:
            raise ValueError(f"Part {index} of the file is damaged")
        return plain


def split_size(length):
    """Find the size of the data and the number of chunks from the size of the file.

    Args:
        length: The length of the file in bytes.

    Returns:
        (size, chunks): the length of the data in bytes, and the number of chunks.

    Raises:
        ValueError: When no number of chunks fits the length.
    """
    room = length - EncryptedFile.HEAD - EncryptedFile.RSA_BLOCK
    for chunks in range(1, room // CHUNK + 2):
        # The table has a word for each chunk, made up to an even number for Blowfish.
        size = room - 4 * (chunks + chunks % 2)
        if (size + CHUNK - 1) // CHUNK == chunks:
            return size, chunks
    raise ValueError("The file has an impossible length")


def rsa(number, modulus):
    """The RSA block raised to the power RSA_E modulo the modulus.

    Args:
        number: The RSA block, as a number.
        modulus: The modulus, as in Keys.

    Returns:
        The result, as a number.
    """
    return pow(number, RSA_E, modulus)


def fold(digest):
    """Combine the four words of a hash into 20 bits.

    The 128 bits are cut into pieces of 20 from the low end, which are combined with XOR.

    Args:
        digest: The four 32-bit words of the hash.

    Returns:
        The 20-bit number.
    """
    value = int.from_bytes(struct.pack(">4I", *digest), "big")
    out = 0
    while value:
        out ^= value & 0xFFFFF
        value >>= 20
    return out


def load(raw, keys):
    """Return the decoded data of a song or patch, whatever its wrapper.

    Args:
        raw: The bytes of the file.
        keys: The Keys.

    Returns:
        The decrypted chunks of the song or patch, as bytes, which are decompressed if need be.

    Raises:
        ValueError: When the file is not encrypted the way Reason does it, or is damaged.
    """
    # A published song (FORM RPS2) holds the encrypted file in its BODY, from this word on.
    if raw[:4] == b"FORM" and raw[8:12] == b"RPS2":
        raw = dict(split_chunks(raw[12:]))[b"BODY"]
        raw = raw[raw.index(b"Propellerheads") :]
    table_cipher = Blowfish.new(keys.table_key, Blowfish.MODE_ECB)
    file = EncryptedFile(raw, lambda number: table_cipher.encrypt(number.to_bytes(16, "big")), keys)
    data = b"".join(file.chunk(i) for i in range(file.chunks))
    # The data of zlib starts with 0x78.
    return zlib.decompress(data) if data[:1] == b"\x78" else data
