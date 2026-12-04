"""Minimal SII text reader for the definition files that map items reference by token.

Only what the extractor needs: unit name -> attributes (strings), for def/world/{model,sign,prefab,mover,curve_model}
*.sii and def/camera/cutscene*.sii. Binary (BSII) or encrypted (ScsC) SII files are skipped and reported.
"""
from __future__ import annotations

import re

UNIT_RE = re.compile(r"^\s*([\w]+)\s*:\s*([\w.]+)\s*\{(.*?)^\s*\}", re.DOTALL | re.MULTILINE)
ATTR_RE = re.compile(r"^\s*(\w+)(\[\d*\])?\s*:\s*(\"[^\"]*\"|[^\s#/]+)", re.MULTILINE)
KINDS = {"model": "model", "sign": "sign", "prefab": "prefab", "mover": "mover", "curve": "curve_model",
         "building": "building_model"}


def parse_sii(text: str) -> dict:
    """{unit name: (class, {attr: value or [values]})}; strings unquoted."""
    out = {}
    for cls, name, body in UNIT_RE.findall(text):
        attrs: dict = {}
        for key, idx, val in ATTR_RE.findall(body):
            v = val[1:-1] if val.startswith('"') else val
            if idx:
                if not isinstance(attrs.get(key), list):
                    attrs[key] = []  # "key: N" (count) is followed by "key[i]: value"
                attrs[key].append(v)
            else:
                attrs[key] = v
        out[name] = (cls, attrs)
    return out


class Defs:
    """Lazy index of world definitions: defs.get('model', token) -> attrs or None."""

    def __init__(self, fs):
        self.fs = fs
        self._units: dict[str, dict] = {}
        self.skipped: list[str] = []

    def _load(self, kind):
        if kind in self._units:
            return self._units[kind]
        prefix, folder = KINDS.get(kind, kind), "def/world"
        if kind == "cutscene":
            prefix, folder = "cutscene", "def/camera"
        units = {}
        listing = self.fs.listdir(folder)
        files = sorted(f for f in (listing[1] if listing else []) if f.startswith(prefix + ".") or f == prefix
                       + ".sii")
        for f in files:
            if not f.endswith((".sii", ".sui")):
                continue
            raw = self.fs.read(f"{folder}/{f}")
            if raw[:4] in (b"BSII", b"ScsC"):
                self.skipped.append(f"{folder}/{f}")
                continue
            for name, (_, attrs) in parse_sii(raw.decode("utf-8", "replace")).items():
                units[name] = attrs
        self._units[kind] = units
        return units

    def get(self, kind, token):
        units = self._load(kind)
        unit_prefix = "cutscene" if kind == "cutscene" else ("curve" if kind == "curve" else kind)
        return units.get(f"{unit_prefix}.{token}")

    def model_desc(self, kind, token):
        d = self.get(kind, token)
        return d.get("model_desc") if d else None
