"""Little-endian binary reader and SCS token decoding shared by the map parsers."""
from __future__ import annotations

import struct

TOKEN_LETTERS = "\x000123456789abcdefghijklmnopqrstuvwxyz_"


def token_to_str(n: int) -> str:
    out = []
    while True:
        out.append(TOKEN_LETTERS[n % 38])
        n //= 38
        if n == 0:
            break
    return "".join(out).replace("\x00", "")


def str_to_token(s: str) -> int:
    n = 0
    for ch in reversed(s):
        n = n * 38 + TOKEN_LETTERS.index(ch)
    return n


class Reader:
    __slots__ = ("buf", "pos")

    def __init__(self, buf: bytes, pos: int = 0):
        self.buf = buf
        self.pos = pos

    def _s(self, fmt, size):
        v = struct.unpack_from(fmt, self.buf, self.pos)
        self.pos += size
        return v

    def u8(self):
        v = self.buf[self.pos]
        self.pos += 1
        return v

    def i8(self):
        return self._s("<b", 1)[0]

    def u16(self):
        return self._s("<H", 2)[0]

    def i16(self):
        return self._s("<h", 2)[0]

    def u32(self):
        return self._s("<I", 4)[0]

    def i32(self):
        return self._s("<i", 4)[0]

    def u64(self):
        return self._s("<Q", 8)[0]

    def f32(self):
        return self._s("<f", 4)[0]

    def f3(self):
        return self._s("<3f", 12)

    def f4(self):
        return self._s("<4f", 16)

    def token(self):
        return token_to_str(self.u64())

    def str64(self):
        n = self.u64()
        s = self.buf[self.pos:self.pos + n].decode("utf-8", "replace")
        self.pos += n
        return s

    def skip(self, n):
        self.pos += n

    def arr(self, fn, count=None, counter="u32"):
        n = getattr(self, counter)() if count is None else count
        return [fn() for _ in range(n)]

    def eof(self):
        return self.pos >= len(self.buf)
