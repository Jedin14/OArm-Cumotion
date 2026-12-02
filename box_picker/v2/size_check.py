"""v2 (25 Nov 2026): v1, plus the box size given checked against each box's faces measured from depth.

v2 finds boxes as v1 does (SAM 3.1 with the fine-tuned try6 scoring, cut-off 0.4, box_masks.select_masks'
rules, faces.split_doubles, the grid order), and uses the box size (the robot's
/beast_arm/held_object/fixed_size: height, width, depth mm) in two places:

  1. The stack rule (box_masks.select_masks): an outline holding 2 or more others is "a whole stack" only
     if those others are box-sized. On 25 Nov two thin strips at a box's end (try6: 0.53-0.82, no face)
     made v1 drop the box around them as a stack.
  2. A box must have a face of the box size, else it is left out (a box of another size, a carton panel,
     a strip). Seen, but none of the box size: no pick, and the loop says so (check the box size entered).

"A face of the box size": a front or top whose two edges are within TOL of one of the box's three faces
(height x width, height x depth, width x depth), any way round. Or, partly seen (half hidden, cut off,
a top seen flat with depth on part of it): one edge within TOL of a box face's edge and the other no
longer than that face's other edge (+ TOL), when SAM is sure of the outline (SURE_SCORE; the user's
choice, 25 Nov: "only if SAM is sure").

TOL from measure_sizes.py on the 738 hand-labelled frames with the real box sizes (test_box_sizes.json):
at 0.25, 2830 of 2835 real boxes pass (the 5 others have no face at all).
"""
import numpy as np

TOL = 0.25            # a face's edge this close (share) to the box's: the same
SURE_SCORE = 0.4      # partly seen faces count only from this SAM score (v1's cut-off)


def box_faces(size):
    """The three faces of a box (height, width, depth): (long, short) edges, mm."""
    h, w, d = (float(v) for v in size)
    return [tuple(sorted(p, reverse=True)) for p in ((h, w), (h, d), (w, d))]


def full_error(face_mm, size):
    """How far a measured face (long, short mm) is from a face of the box: the larger of its two
    edges' errors (share), for the box face it is nearest. 0 = exactly a face."""
    L, S = face_mm
    return float(min(max(abs(L - a) / a, abs(S - b) / b) for a, b in box_faces(size)))


def partial_error(face_mm, size):
    """The same for a face partly seen: one edge within e of an edge of a box face and the other
    no longer than that face's other edge by more than e."""
    L, S = face_mm
    best = np.inf
    for a, b in box_faces(size):
        for x, y, ex, ey in ((L, S, a, b), (L, S, b, a), (S, L, a, b), (S, L, b, a)):
            best = min(best, max(abs(x - ex) / ex, max(0.0, (y - ey) / ey)))
    return float(best)


def box_sized(box, size, score):
    """(True, "") if this faces.Box has a front or top of the box size, else (False, why)."""
    fs = [f for f in box.faces if f.kind in ("front", "top")]
    if not fs:
        return False, "no face"
    if min(full_error(f.size_mm, size) for f in fs) <= TOL:
        return True, ""
    if score >= SURE_SCORE and min(partial_error(f.size_mm, size) for f in fs) <= TOL:
        return True, ""
    f = max(fs, key=lambda f: f.area_mm2)
    return False, f"face {f.size_mm[0]:.0f} x {f.size_mm[1]:.0f} mm"
