"""Flatten frames to rows; one Parquet file per attempt."""
import json
import os
import re
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .geometry import hitch, wrap

PLACEMENT = ("x", "y", "z", "yaw", "pitch", "roll")


def flatten(msg: dict) -> dict:
    row = {k: v for k, v in msg.items() if k not in ("t", "ch")}
    for name, v in msg["ch"].items():
        if not isinstance(v, list):
            row[name] = v
            continue
        # The wire format does not tell vectors from indexed values; the names do.
        if name.endswith((".placement", "cabin.offset", "head.offset")):
            keys = PLACEMENT
        elif name.endswith((".linear", ".angular")):
            keys = "xyz"
        else:
            keys = range(len(v))
        for k, e in zip(keys, v):
            row[f"{name}.{k}"] = e
    for body in ("truck", "trailer"):
        key = f"{body}.world.placement.yaw"
        if row.get(key) is not None:
            row[key] = wrap(row[key])
    yaws = [row.get(f"{body}.world.placement.yaw") for body in ("truck", "trailer")]
    if row.get("trailer.connected") and None not in yaws:
        row["hitch"] = hitch(*yaws)
    return row


def attempt_meta(hello: dict, **extra) -> dict:
    """Per-attempt metadata. The game patch is the last token of game_name ("... 1.62.2.2s")."""
    name = hello.get("game_name")
    m = re.search(r"(\d+(?:\.\d+)+\w*)\s*$", name or "")
    return {"game_name": name, "game_version": m and m.group(1),
            "telemetry_game_version": hello.get("telemetry_game_version"),
            "plugin_version": hello.get("plugin_version"), **extra}


def write(path: Path, rows: list[dict], hello: dict, configs: dict, events: list[dict],
          attempt: dict | None = None) -> None:
    keys = list(dict.fromkeys(k for r in rows for k in r))
    table = pa.table({k: [r.get(k) for r in rows] for k in keys})
    meta = {"hello": hello, "configs": configs, "events": events,
            "attempt": attempt_meta(hello) if attempt is None else attempt}
    table = table.replace_schema_metadata({k: json.dumps(v) for k, v in meta.items()})
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    tmp = path.with_name(path.name + ".tmp")  # a crash never leaves a truncated .parquet
    pq.write_table(table, tmp, compression="zstd")
    os.replace(tmp, path)


def load(path) -> tuple[pa.Table, dict]:
    """Table and metadata. Files from before per-attempt metadata get it derived from hello."""
    t = pq.ParquetFile(path).read()
    raw = t.schema.metadata or {}
    meta = {k: json.loads(raw.get(k.encode(), d)) for k, d in
            (("hello", "{}"), ("configs", "{}"), ("events", "[]"), ("attempt", "null"))}
    if meta["attempt"] is None:
        meta["attempt"] = attempt_meta(meta["hello"])
    return t, meta
