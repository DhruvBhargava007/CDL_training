"""Obstacle kinds for display and summaries: building, cone, fence, trailer, pole, prop (pure Python). Cones and
kerbs (sidewalk curves) are SOFT (is_soft): course markers / low kerbs whose contact the CDL scoring counts as an
encroachment (cones, curb strikes); the rest are hard.

classify() works from what ats_map.extract knows about an obstacle (its label "<item>.<token> <model name>" or
"map polygon <colour>", source and size); kind_of() reads the `kind` key of a scenario obstacle dict (written by
ats_map.scenario since 2026-11-30; rl.expert.anywhere layouts use trailer / container40 / container20 / pole /
dumpster), falling back to shape alone for older scenarios. COLORS is the live map's palette.
"""
from __future__ import annotations

import re

KINDS = ("building", "cone", "kerb", "fence", "trailer", "pole", "prop")
SOFT_KINDS = ("cone", "kerb")  # course markers / kerbs: touching one is an encroachment penalty (CDL scoring)
COLORS = {"building": "#6d4c41", "cone": "#ff7a00", "kerb": "#bdc3c7", "fence": "#2c3e50", "trailer": "#8e44ad", "pole": "#16a085",
          "prop": "#7f8c8d"}
ALIASES = {"container40": "trailer", "container20": "trailer", "container": "trailer", "dumpster": "prop",
           "wall": "fence", "barrier": "fence"}
_RULES = (  # (kind, regex on the model / curve name), first match wins
    ("cone", r"cone"),
    ("kerb", r"sidewalk|kerb|curb"),
    ("trailer", r"trailer|container|semi"),
    ("fence", r"fence|wall|barrier|roadblock|gate|rail|cube_curve|guard|hedge|median"),
    ("pole", r"lamp|light|pole|post|hydrant|bollard|pillar|column|mast"),
    ("building", (r"building|garage|house|warehouse|shed|booth|admin|office|hall|mobileheim|silo|tank|"
                  r"heat_exchanger|depot|factory|store|shop")),
)


def classify(label="", source="", type_="rect", half_length=0.0, half_width=0.0, radius=0.0):
    """Kind of an extracted obstacle."""
    low = (label or "").lower()
    if low.startswith("map polygon"):
        return "building"
    name = low.split(" ", 1)[1] if " " in low else low
    for kind, rx in _RULES:
        if re.search(rx, name):
            return kind
    if low.startswith("curve."):
        return "fence"  # curve items are linear: fences, walls, kerbs, barriers, canals
    if type_ == "circle":
        return "cone" if radius <= 0.2 else "prop"
    long_, short = max(half_length, half_width) * 2, min(half_length, half_width) * 2
    if short <= 1.0 and long_ >= 3.0:
        return "fence"  # thin and long: a fence / wall / barrier segment
    if 10.0 <= long_ <= 17.5 and 2.2 <= short <= 2.8:
        return "trailer"
    if long_ * short >= 60.0:
        return "building"
    return "prop"


def kind_of(ob):
    """Kind of a scenario obstacle dict (its `kind`, else from its label, else from its shape)."""
    k = ob.get("kind")
    if k:
        k = ALIASES.get(k, k)
        return k if k in KINDS else "prop"
    return classify(ob.get("label", ""), "", ob.get("type", "rect"), ob.get("half_length", 0.0),
                    ob.get("half_width", 0.0), ob.get("radius", 0.0))


def is_soft(ob, soft=SOFT_KINDS):
    """A soft course marker (cone): scored as an encroachment, but not a hard obstacle for set-up / route planning."""
    return kind_of(ob) in soft
