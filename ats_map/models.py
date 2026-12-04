"""Model bounding boxes from .pmg headers (PMG version 21, ATS/ETS2 1.4x-1.62).

Header (after sk-zk/TruckLib Model.cs, truckermudgeon/maps model-pmg-parser.ts): u8 version (21), "gmP",
u32 pieces, u32 parts, u32 bones, u32 weight width, u32 locators, u64 skeleton hash, float3 bbox centre,
f32 bbox diagonal, float3 bbox start, float3 bbox end. Model space: x right, y up, z backward (-z = forward).
"""
from __future__ import annotations

import struct
from dataclasses import dataclass


class PmgFormatError(ValueError):
    pass


@dataclass(frozen=True)
class BBox:
    lo: tuple  # (x, y, z) model space
    hi: tuple

    @property
    def size(self):
        return tuple(h - lo for lo, h in zip(self.lo, self.hi))

    @property
    def center(self):
        return tuple((h + lo) / 2 for lo, h in zip(self.lo, self.hi))


def parse_pmg_bbox(buf: bytes) -> BBox:
    if len(buf) < 72:
        raise PmgFormatError("pmg too short")
    if buf[1:4] != b"gmP":
        raise PmgFormatError(f"not a pmg file (signature {buf[1:4]!r})")
    if buf[0] != 21:
        raise PmgFormatError(f"unsupported pmg version {buf[0]}")
    lo = struct.unpack_from("<3f", buf, 48)
    hi = struct.unpack_from("<3f", buf, 60)
    return BBox(lo, hi)


class ModelBoxes:
    """Cached bbox lookup by .pmd path (the .pmg next to it holds the header)."""

    def __init__(self, fs):
        self.fs = fs
        self._cache: dict[str, BBox | None] = {}
        self.missing: set = set()

    def get(self, pmd_path: str | None) -> BBox | None:
        if not pmd_path:
            return None
        if pmd_path in self._cache:
            return self._cache[pmd_path]
        p = pmd_path.lstrip("/")
        pmg = p[:-4] + ".pmg" if p.endswith(".pmd") else p
        box = None
        try:
            box = parse_pmg_bbox(self.fs.read(pmg))
        except (FileNotFoundError, PmgFormatError, ValueError):
            self.missing.add(pmd_path)
        self._cache[pmd_path] = box
        return box
