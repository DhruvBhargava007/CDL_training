"""Read-only reader for SCS HashFS archives (.scs) of ATS/ETS2 1.50+ (HashFS v2), plus v1 for older mods.

Format (guided by truckermudgeon/maps `scs-archive.ts` and sk-zk/TruckLib's HashFs reader):

v2 header (little endian): magic "SCS#", u16 version=2, u16 salt, 4cc hash method "CITY", u32 entry count,
u32 entry table compressed size, u32 metadata table size, u32 metadata table compressed size, u64 entry table
offset, u64 metadata table offset, u64 security descriptor offset, u8 platform.
Both tables are zlib streams (stored raw when compressed size == size). Entry: u64 CityHash64(path), u32
metadata index, u16 metadata count, u8 flags (bit 0 = directory), u8 pad. Metadata table = u32 words; for entry
word i: low 24 bits = word index of its record, high 8 bits = record type. Plain/directory records (type & 0x80):
u32 (compressed size | compression << 28), u32 size, u32 unknown, u32 offset / 16. Compression 0 = none,
1 = zlib, 3 = GDeflate (textures only, not supported here). Directory content: u32 n, n u8 name lengths, names;
a leading "/" marks a subdirectory.

v1 header: magic, u16 version=1, u16 salt, "CITY", u32 entry count, u32 entry table offset; entries of 32 bytes:
u64 hash, u64 offset, u32 flags (1 = directory, 2 = compressed), u32 crc, u32 size, u32 compressed size.
Directory content is a newline-separated text list ("*" prefix = subdirectory).

Paths are hashed without a leading slash ("" is the root); a non-zero salt is prepended as decimal text.
This module never writes to the archive files.
"""
from __future__ import annotations

import os
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

M64 = (1 << 64) - 1
K0 = 0xC3A5C85C97CB3127
K1 = 0xB492B66FBE98F273
K2 = 0x9AE16A3B2F90404F
KMUL = 0x9DDFEA08EB382D69


# ---- CityHash64 (Google CityHash v1.0.3, as used by SCS) ---------------------------------------------------------------------
def _f64(s, i):
    return int.from_bytes(s[i:i + 8], "little")


def _f32(s, i):
    return int.from_bytes(s[i:i + 4], "little")


def _rot(v, n):
    return v if n == 0 else ((v >> n) | (v << (64 - n))) & M64


def _smix(v):
    return v ^ (v >> 47)


def _h16(u, v, mul=KMUL):
    a = ((u ^ v) * mul) & M64
    a ^= a >> 47
    b = ((v ^ a) * mul) & M64
    b ^= b >> 47
    return (b * mul) & M64


K3 = 0xC949D7C7509E6557


def _len0to16(s, n):
    if n > 8:
        a = _f64(s, 0)
        b = _f64(s, n - 8)
        return _h16(a, _rot((b + n) & M64, n)) ^ b
    if n >= 4:
        a = _f32(s, 0)
        return _h16((n + (a << 3)) & M64, _f32(s, n - 4))
    if n > 0:
        a, b, c = s[0], s[n >> 1], s[n - 1]
        y = (a + (b << 8)) & 0xFFFFFFFF
        z = (n + (c << 2)) & 0xFFFFFFFF
        return (_smix(((y * K2) ^ (z * K3)) & M64) * K2) & M64
    return K2


def _len17to32(s, n):
    a = (_f64(s, 0) * K1) & M64
    b = _f64(s, 8)
    c = (_f64(s, n - 8) * K2) & M64
    d = (_f64(s, n - 16) * K0) & M64
    return _h16((_rot((a - b) & M64, 43) + _rot(c, 30) + d) & M64,
                (a + _rot(b ^ K3, 20) - c + n) & M64)


def _len33to64(s, n):
    z = _f64(s, 24)
    a = (_f64(s, 0) + (n + _f64(s, n - 16)) * K0) & M64
    b = _rot((a + z) & M64, 52)
    c = _rot(a, 37)
    a = (a + _f64(s, 8)) & M64
    c = (c + _rot(a, 7)) & M64
    a = (a + _f64(s, 16)) & M64
    vf = (a + z) & M64
    vs = (b + _rot(a, 31) + c) & M64
    a = (_f64(s, 16) + _f64(s, n - 32)) & M64
    z = _f64(s, n - 8)
    b = _rot((a + z) & M64, 52)
    c = _rot(a, 37)
    a = (a + _f64(s, n - 24)) & M64
    c = (c + _rot(a, 7)) & M64
    a = (a + _f64(s, n - 16)) & M64
    wf = (a + z) & M64
    ws = (b + _rot(a, 31) + c) & M64
    r = _smix(((vf + ws) * K2 + (wf + vs) * K0) & M64)
    return (_smix((r * K0 + vs) & M64) * K2) & M64


def _weak32(s, i, a, b):
    w, x, y, z = _f64(s, i), _f64(s, i + 8), _f64(s, i + 16), _f64(s, i + 24)
    a = (a + w) & M64
    b = _rot((b + a + z) & M64, 21)
    c = a
    a = (a + x + y) & M64
    b = (b + _rot(a, 44)) & M64
    return (a + z) & M64, (b + c) & M64


def cityhash64(data: bytes | str) -> int:
    s = data.encode() if isinstance(data, str) else bytes(data)
    n = len(s)
    if n <= 16:
        return _len0to16(s, n)
    if n <= 32:
        return _len17to32(s, n)
    if n <= 64:
        return _len33to64(s, n)
    x = _f64(s, n - 40)
    y = (_f64(s, n - 16) + _f64(s, n - 56)) & M64
    z = _h16((_f64(s, n - 48) + n) & M64, _f64(s, n - 24))
    v = _weak32(s, n - 64, n, z)
    w = _weak32(s, n - 32, (y + K1) & M64, x)
    x = (x * K1 + _f64(s, 0)) & M64
    left = (n - 1) & ~63
    i = 0
    while True:
        x = (_rot((x + y + v[0] + _f64(s, i + 8)) & M64, 37) * K1) & M64
        y = (_rot((y + v[1] + _f64(s, i + 48)) & M64, 42) * K1) & M64
        x ^= w[1]
        y = (y + v[0] + _f64(s, i + 40)) & M64
        z = (_rot((z + w[0]) & M64, 33) * K1) & M64
        v = _weak32(s, i, (v[1] * K1) & M64, (x + w[0]) & M64)
        w = _weak32(s, i + 32, (z + w[1]) & M64, (y + _f64(s, i + 16)) & M64)
        z, x = x, z
        i += 64
        left -= 64
        if left == 0:
            break
    return _h16((_h16(v[0], w[0]) + _smix(y) * K1 + z) & M64, (_h16(v[1], w[1]) + x) & M64)


# ---- archive -------------------------------------------------------------------------------------------
class HashFsError(ValueError):
    pass


@dataclass(frozen=True)
class Entry:
    hash: int
    offset: int
    size: int
    csize: int
    compression: int  # 0 none, 1 zlib, 3 gdeflate
    is_dir: bool


V2_HEADER = struct.Struct("<4sHH4sIIIIQQQB")
V2_ENTRY = struct.Struct("<QIHBB")
V1_HEADER = struct.Struct("<4sHH4sII")
V1_ENTRY = struct.Struct("<QQIIII")
PLAIN, DIRECTORY, MIP_TAIL = 0x80, 0x81, 0x84


class HashFs:
    """One .scs archive, opened read-only. `read(path)` -> bytes, `listdir(path)` -> (subdirs, files)."""

    def __init__(self, path):
        self.path = Path(path)
        self._fh = open(self.path, "rb")  # noqa: SIM115 - read-only handle kept open, closed by close()
        head = self._fh.read(V2_HEADER.size)
        if head[:4] != b"SCS#":
            raise HashFsError(f"{self.path.name}: not a HashFS archive (zip mods are not supported)")
        self.version = struct.unpack_from("<H", head, 4)[0]
        self.entries: dict[int, Entry] = {}
        if self.version == 2:
            self._load_v2(head)
        elif self.version == 1:
            self._load_v1(head)
        else:
            raise HashFsError(f"{self.path.name}: unsupported HashFS version {self.version}")

    def close(self):
        self._fh.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _raw(self, offset, csize, size, compression=1):
        self._fh.seek(offset)
        buf = self._fh.read(csize)
        if len(buf) != csize:
            raise HashFsError(f"{self.path.name}: truncated read at {offset}")
        if compression == 0:
            return buf
        if compression == 1:
            return zlib.decompress(buf)
        raise HashFsError(f"{self.path.name}: unsupported compression {compression} (GDeflate textures)")

    def _load_v2(self, head):
        (_, _, self.salt, method, n, et_csize, mt_size, mt_csize, et_off, mt_off, _, _) = V2_HEADER.unpack(head)
        if method != b"CITY":
            raise HashFsError(f"{self.path.name}: unsupported hash method {method!r}")
        et = self._raw(et_off, et_csize, n * V2_ENTRY.size, 1 if et_csize != n * V2_ENTRY.size else 0)
        mt = self._raw(mt_off, mt_csize, mt_size, 1 if mt_csize != mt_size else 0)
        for i in range(n):
            h, mi, mc, flags, _ = V2_ENTRY.unpack_from(et, i * V2_ENTRY.size)
            rec = None
            for k in range(mc):
                word = struct.unpack_from("<I", mt, 4 * (mi + k))[0]
                typ, idx = word >> 24, word & 0xFFFFFF
                if typ in (PLAIN, DIRECTORY) or (typ == MIP_TAIL and rec is None):
                    rec = struct.unpack_from("<IIII", mt, 4 * idx)
                    if typ != MIP_TAIL:
                        break
            if rec is None:
                continue
            packed, size, _, off16 = rec
            self.entries[h] = Entry(h, off16 * 16, size & 0x0FFFFFFF, packed & 0x0FFFFFFF, packed >> 28,
                                    bool(flags & 1))

    def _load_v1(self, head):
        _, _, self.salt, _method, n, et_off = V1_HEADER.unpack(head[:V1_HEADER.size])
        self._fh.seek(et_off)
        et = self._fh.read(n * V1_ENTRY.size)
        for i in range(n):
            h, off, flags, _, size, csize = V1_ENTRY.unpack_from(et, i * V1_ENTRY.size)
            self.entries[h] = Entry(h, off, size, csize, 1 if flags & 2 else 0, bool(flags & 1))

    def hash_path(self, path: str) -> int:
        p = path.strip("/")
        if self.salt:
            p = f"{self.salt}{p}"
        return cityhash64(p)

    def entry(self, path: str) -> Entry | None:
        return self.entries.get(self.hash_path(path))

    def has(self, path: str) -> bool:
        return self.entry(path) is not None

    def read(self, path: str) -> bytes:
        e = self.entry(path)
        if e is None:
            raise FileNotFoundError(f"{path} not in {self.path.name}")
        return self.read_entry(e)

    def read_entry(self, e: Entry) -> bytes:
        if e.csize == 0:
            return b""
        return self._raw(e.offset, e.csize, e.size, e.compression)

    def listdir(self, path: str = "") -> tuple[list[str], list[str]] | None:
        e = self.entry(path)
        if e is None or not e.is_dir:
            return None
        data = self.read_entry(e)
        dirs, files = [], []
        if self.version == 1:
            for line in data.decode("utf-8", "replace").splitlines():
                if line:
                    (dirs.append(line[1:]) if line.startswith("*") else files.append(line))
            return dirs, files
        (n,) = struct.unpack_from("<I", data, 0)
        lens = data[4:4 + n]
        p = 4 + n
        for ln in lens:
            name = data[p:p + ln].decode("utf-8", "replace")
            p += ln
            (dirs.append(name[1:]) if name.startswith("/") else files.append(name))
        return dirs, files


class FileSystem:
    """Several archives layered like the game mounts them: later archives override earlier ones."""

    def __init__(self, archives):
        self.archives = list(archives)

    @classmethod
    def from_game_dir(cls, game_dir, names=None, include_dlc=True):
        game_dir = Path(game_dir)
        base = names or ["core.scs", "base.scs", "base_share.scs", "base_vehicle.scs", "base_map.scs",
                         "def.scs", "version.scs", "locale.scs", "effect.scs"]
        paths = [game_dir / n for n in base if (game_dir / n).exists()]
        if include_dlc and names is None:
            paths += sorted(p for p in game_dir.glob("dlc_*.scs"))
        if not paths:
            raise FileNotFoundError(f"no .scs archives in {game_dir}")
        return cls(HashFs(p) for p in paths)

    def close(self):
        for a in self.archives:
            a.close()

    def which(self, path):
        for a in reversed(self.archives):
            if a.has(path):
                return a
        return None

    def has(self, path):
        return self.which(path) is not None

    def read(self, path) -> bytes:
        a = self.which(path)
        if a is None:
            raise FileNotFoundError(path)
        return a.read(path)

    def listdir(self, path=""):
        dirs, files, seen = [], [], False
        for a in self.archives:
            r = a.listdir(path)
            if r is None:
                continue
            seen = True
            dirs += [d for d in r[0] if d not in dirs]
            files += [f for f in r[1] if f not in files]
        return (dirs, files) if seen else None


def default_game_dir() -> Path | None:
    env = os.environ.get("CDL_ATS_DIR")
    cands = [Path(env)] if env else []
    home = Path.home()
    cands += [home / "Library/Application Support/Steam/steamapps/common/American Truck Simulator",
              Path("C:/Program Files (x86)/Steam/steamapps/common/American Truck Simulator"),
              home / ".steam/steam/steamapps/common/American Truck Simulator"]
    for c in cands:
        if (c / "base_map.scs").exists() or (c / "def.scs").exists():
            return c
    return None
