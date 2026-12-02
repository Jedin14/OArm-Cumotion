"""v2 (25 Nov 2026) = v1 + the box size checked on each box's faces (size_check.py) + the pictures vote on
each box (detect_frames). Below: v1's notes, unchanged where v2 is the same.

v1 for the live pick loop (pick_loop.py): the same calls as the old picker's PickDetector
(vlm/molmo2-box-picking/pick_frame.py), with v1's grid order (grid_order.py) choosing the target.

    detector = GridDetector(score=0.4)                     # loads SAM 3.1 once (~5 s)
    result = detector.detect(colour, depth_m, intr, up)    # one frame
    result = detector.detect_frames([(colour, depth_m), ...], intr, up)   # robot stopped: n frames, one answer

result: the old picker's fields, so the robot side needs no change
    {"x_m", "y_m", "z_m"}  centre of the face to grip, camera coordinates (x right, y down, z away), metres
    "approach"             "front" or "top"
    "u", "v"               the same point in the picture, pixels
    "size_mm"              that face, long x short edge
    "num_boxes"            boxes found
    "top_only"             a grid box with no front in view, gripped by its top (worth telling a person)
    "frames", "agreeing"   detect_frames only: frames given, and how many found this target
plus v1's:
    "fallen"               the target has fallen out of the grid
    "cell"                 [layer, row, column] from 1 (layer 1 = front, row 1 = the highest row now in
                           that layer, column 1 = the leftmost box seen); null for a fallen box
    "box_size_mm"          the box size measured, [w, h, d] (d null when it can't be measured)
    "next"                 the next picks after this one (up to 3): [{"face", "fallen", "u", "v", "cell"}]
    "carton"               v2: {"found": true, "boxes_in", "left_out", "near_m"}: only the boxes in the
                           carton in front were used (left_out: how many were outside it);
                           {"found": false}: no carton found, every box used; null: carton check off
    "normal", "long"       a front pick only: the front's outward normal and long edge, camera
                           coordinates (grip_pose.py; over several frames, their median)
    "angles_deg"           a front pick only: its [roll, pitch, yaw] in the camera's view made level
                           (x forward, y left, z up): 0 0 0 = a front square to the camera. A top
                           pick: none, as before (the arm comes straight down)
    "gripper_mm"           the suction cup's diameter used (a front narrower than it: the top instead)

avoid: outlines of boxes passed over (T in the window): they are left out of the order.
With no target (None), self.res["carton"] says why: the carton in front may be empty; or
self.res["no_grip"]: the next box can't be gripped (its front is narrower than the cup and no top
is seen) -- the pick loop waits and raises a flag.

box_size: (height, width, depth) mm of the boxes, given (the robot's /beast_arm/held_object/fixed_size,
or --box-size): its depth sets the layers (grid_order.py, 5). The loop doesn't pick without it.
The front measured in the picture is compared with it: no face of the box within SIZE_WARN, any way
round (27 Nov 2026; before: height and width as entered, so boxes standing turned, e.g. 55 wide x 128
high with 125 x 125 x 55 entered, were warned about) -> self.res["size_warning"] (the size entered may be
another product's; partly hidden fronts can also measure short, so it only warns).
"""
import time

import numpy as np

import carton
import grid_order
import grip_pose
import size_check
from detect_cache import find_boxes
from pick_v1 import draw

SAME_TARGET_M = 0.02     # two answers this close (same face kind) are the same box (pick_loop's re-look)
SAME_PLACE = 0.5         # v2: outlines in two pictures overlapping this much (IoU) are the same box
BELOW_SCORE = 0.2        # show_scores: SAM's outlines down to this score are drawn too (grey); they are not used
SKIP_OVERLAP = 0.5       # an outline overlapping a passed-over one this much (of the smaller) is that box
SIZE_WARN = 0.25         # the front measured this much off the given box size (height or width): warn


def overlap(a, b):
    """Intersection over union of two (x1, y1, x2, y2) rectangles."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def iou(a, b):
    """Intersection over union of two outlines (bool HxW)."""
    inter = (a & b).sum()
    return float(inter) / max(1, int((a | b).sum()))


def passed_over(mask, avoid):
    return any((mask & m).sum() > SKIP_OVERLAP * min(mask.sum(), m.sum()) for m in avoid)


def size_warning(measured, given):
    """None, or why the front measured in the picture doesn't fit the given box size."""
    if not measured or not given or measured[0] is None or measured[1] is None:
        return None
    w, h = measured[0], measured[1]
    if len(given) >= 3 and all(v is not None for v in given[:3]):     # any face of the box, any way round
        if size_check.full_error(sorted((w, h), reverse=True), given[:3]) <= SIZE_WARN:
            return None
        return (f"the boxes look {w:.0f} wide x {h:.0f} high, no face of the box size given "
                f"({given[0]:.0f} x {given[1]:.0f} x {given[2]:.0f}): check the box size entered")
    gh, gw = given[0], given[1]
    if abs(w - gw) > SIZE_WARN * gw or abs(h - gh) > SIZE_WARN * gh:
        return (f"the boxes look {w:.0f} wide x {h:.0f} high, the box size given is {gw:.0f} x {gh:.0f}: "
                "check the box size entered")
    return None


def _keep_image(finder):
    if carton.keep_image(finder):
        return True
    print("carton check off: this box finder has no SAM processor to ask for the carton", flush=True)
    return False


def cell(p):
    return None if p["cell"] is None else [int(c) + 1 for c in p["cell"]]


def angles(normal, long, up):
    """[roll, pitch, yaw] deg of the face to grip, in the camera's view made level (grip_pose.py)."""
    return [round(a, 1) for a in grip_pose.rpy_deg(grip_pose.rotation(normal, long, *grip_pose.level_axes(up)))]


class GridDetector:
    """finder: a box_masks.BoxFinder to share (e.g. the old picker's, so SAM 3.1 is loaded once);
    None: load one. carton_check: v2, use only the boxes in the carton in front (carton.py)."""

    def __init__(self, score=0.4, prompt="box", finder=None, carton_check=True, scoring=None):
        if finder is None:
            from box_masks import BoxFinder
            finder = BoxFinder(prompt, score)
        self.finder = finder
        if scoring:                     # a fine-tuned scoring part: each outline the higher of the two (scoring.py)
            from scoring import add_tuned_scoring
            add_tuned_scoring(finder, scoring)
        self.carton_check = carton_check and _keep_image(finder)
        self.show_scores = False    # the pick loop's K: each box's SAM score on the picture, and the outlines under the cut-off
        self.can_see_below = carton.keep_image(finder)
        self.last = None        # (points, boxes, target index) of the frame used: the pick check reads it
        self.res = None         # grid_order's answer for that frame (picks without passed-over boxes)
        self.best_frame = None

    def look(self, color, depth_m, intr, up, box_size):
        """One picture: v1's boxes with v2's size check (size_check.py), the cartons, the boxes left out
        as not the box size, and (show_scores) SAM's outlines under the cut-off."""
        points, masks, scores, boxes, sam_s, left_out = find_boxes(self.finder, color, depth_m, intr, up, box_size)
        for b, s in zip(boxes, scores):
            b.score = float(s)                 # SAM's confidence (drawn with show_scores)
        below = self.below_cut(masks + [m for m, _, _ in left_out]) if self.show_scores and self.can_see_below else []
        cartons = carton.find_cartons(self.finder) if self.carton_check else None
        return {"points": points, "boxes": boxes, "depth": depth_m, "cartons": cartons, "left_out": left_out,
                "below": below, "sam_s": sam_s}

    def detect(self, color, depth_m, intr, up=(0.0, -1.0, 0.0), avoid=(), box_size=None, gripper_mm=None):
        """One picture: detect_frames with one frame."""
        return self.detect_frames([(color, depth_m)], intr, up, avoid, box_size, gripper_mm)

    def detect_frames(self, frames, intr, up=(0.0, -1.0, 0.0), avoid=(), box_size=None, gripper_mm=None):
        """[(colour, depth_m), ...] of one still scene -> one target dict, or None.

        v2 (25 Nov 2026): the pictures vote on each BOX, not on the target. Each picture's boxes
        (size_check.py) are matched across the pictures by place (outlines overlapping SAME_PLACE);
        a box counts when it is in more than half of them. The order runs once, on those boxes
        (each from the picture that has the most of them, else from one that found it), so the
        target and the next picks don't change with which picture is used. The target's grip point
        is the median over the pictures that found it (a top: the picture that found most of it);
        a front's orientation too. self.best_frame: the picture the boxes come from.
        self.res["size_mismatch"]: no box, but SAM outlined boxes in the carton with no face of the box
        size given -> {"seen", "faces" (why), "size"}: the size entered may be another product's."""
        up = np.asarray(up, float)
        t0 = time.time()
        looks = [self.look(c, d, intr, up, box_size) for c, d in frames]
        need = len(frames) // 2 + 1
        places = []                            # {"mask", "members": {frame: box index}}
        for i, lk in enumerate(looks):
            for k, b in enumerate(lk["boxes"]):
                best = max(places, key=lambda c: iou(c["mask"], b.mask), default=None)
                if best is not None and i not in best["members"] and iou(best["mask"], b.mask) >= SAME_PLACE:
                    best["members"][i] = k
                else:
                    places.append({"mask": b.mask, "members": {i: k}})
        kept = [c for c in places if len(c["members"]) >= need]
        ref = max(range(len(looks)), key=lambda i: (sum(i in c["members"] for c in kept), -i))
        points, boxes, src = [], [], []
        for c in kept:
            i = ref if ref in c["members"] else min(c["members"])
            k = c["members"][i]
            points.append(looks[i]["points"][k])
            boxes.append(looks[i]["boxes"][k])
            src.append(c)
        lk = looks[ref]
        res = grid_order.order({"boxes": boxes, "intr": intr, "up": up, "depth": lk["depth"], "cartons": lk["cartons"],
                                "box_depth": None if not box_size else box_size[2] / 1000.0,
                                "box_size": box_size, "gripper_mm": gripper_mm})
        picks = [p for p in res["picks"] if not passed_over(boxes[p["box"]].mask, avoid)]
        below = list(lk["below"]) + [(m, sc) for m, sc, _ in lk["left_out"]] if self.show_scores else []
        area = (res.get("carton") or {}).get("area")
        seen = [why for m, _, why in lk["left_out"]
                if area is None or (m & area).sum() >= carton.INSIDE * max(1, m.sum())]
        mismatch = None
        if not boxes and seen and box_size:    # SAM sees boxes, none of the size entered: say so, don't pick
            mismatch = {"seen": len(seen), "faces": seen[:4], "size": list(box_size)}
        self.best_frame = ref
        self.res = dict(res, picks=picks, size_warning=size_warning(res.get("box_size_mm"), box_size),
                        box_given_mm=None if not box_size else list(box_size),
                        show_scores=self.show_scores, below=below, score_cut=self.finder.score_threshold,
                        seen_in={k: len(c["members"]) for k, c in enumerate(src)}, frames=len(frames),
                        dropped=len(places) - len(kept), size_mismatch=mismatch)
        if not picks:
            self.last = (points, boxes, None)
            return None
        p = picks[0]
        t = p["box"]
        boxes[t].pick = p["face_obj"]          # the face v1 grips (faces.analyse may have chosen another)
        self.last = (points, boxes, t)
        # the same face in each picture that found this box
        same = []
        for i, k in src[t]["members"].items():
            fs = [f for f in looks[i]["boxes"][k].faces if f.kind == p["face"]]
            if fs:
                same.append(max(fs, key=lambda f: f.area_mm2))
        if p["face_obj"] not in same:
            same.append(p["face_obj"])
        if p["face"] == "top":                 # a top: the picture that found most of it
            f = max(same, key=lambda f: f.area_mm2)
            xyz, uv, size_mm = f.centroid, f.centroid_px, f.size_mm
        else:
            xyz = np.median([f.centroid for f in same], axis=0)
            uv = np.median([f.centroid_px for f in same], axis=0)
            size_mm = np.median([f.size_mm for f in same], axis=0)
        size = res["box_size_mm"]
        pose = {}
        if p["face"] == "front":               # the orientation, for the arm to set the cup on a front (24 Nov 2026)
            axes = [grip_pose.face_axes(f, intr) for f in same]
            normal, long = grip_pose.median_axes(axes, same.index(p["face_obj"]))
            pose = {"normal": [round(float(v), 4) for v in normal], "long": [round(float(v), 4) for v in long],
                    "angles_deg": angles(normal, long, up)}
        return {"x_m": round(float(xyz[0]), 4), "y_m": round(float(xyz[1]), 4), "z_m": round(float(xyz[2]), 4),
                "approach": p["face"], "u": round(float(uv[0]), 1), "v": round(float(uv[1]), 1),
                "size_mm": [round(float(v)) for v in size_mm], "num_boxes": len(boxes),
                **pose, "gripper_mm": gripper_mm,
                "top_only": p["face"] == "top" and not p["fallen"] and p["no_front"], "fallen": p["fallen"],
                "cell": cell(p),
                "box_size_mm": None if size is None else [None if v is None else round(v) for v in size],
                "next": [{"face": q["face"], "fallen": q["fallen"], "u": round(q["uv"][0], 1),
                          "v": round(q["uv"][1], 1), "cell": cell(q)} for q in picks[1:4]],
                "carton": carton.summary(res["carton"]), "box_given_mm": None if not box_size else list(box_size),
                "frames": len(frames), "agreeing": len(src[t]["members"]),
                "timings": {"sam_s": round(sum(l["sam_s"] for l in looks), 3), "total_s": round(time.time() - t0, 3)}}

    def below_cut(self, kept):
        """SAM's outlines from BELOW_SCORE up to the cut-off in the last picture, not on a box kept:
        [(mask, score)]. Only drawn (the pick loop's K), to see which box SAM was unsure of; not boxes."""
        import torch
        from box_masks import MAX_MASK_FRACTION
        proc = self.finder.processor
        if getattr(proc, "last_image", None) is None:
            return []
        cut = proc.confidence_threshold
        try:
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                proc.confidence_threshold = BELOW_SCORE
                state = proc.set_text_prompt(self.finder.prompt, dict(proc.last_image))
        finally:
            proc.confidence_threshold = cut
        masks, scores = state["masks"][:, 0].cpu().numpy(), state["scores"].float().cpu().numpy()
        taken = np.any(np.asarray(kept, bool), axis=0) if len(kept) else np.zeros(masks.shape[1:], bool)
        out = []
        for m, s in sorted(zip(masks, scores), key=lambda x: -x[1]):
            if s > self.finder.score_threshold or not m.any() or m.mean() >= MAX_MASK_FRACTION:
                continue
            if (m & taken).sum() > 0.5 * m.sum() or any((m & o).sum() > 0.5 * m.sum() for o, _ in out):
                continue                       # one of the boxes kept, or an outline already listed
            out.append((m, round(float(s), 2)))
        return out

    def annotate(self, color):
        """v1's view of the frame used: outlines, the order numbered, fallen boxes marked F."""
        return draw(color, self.last[1], self.res)
