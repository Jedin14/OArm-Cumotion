"""Find the boxes once in every labelled frame and save them, so the pick order can be
tried again and again without running SAM 3.1 (about 0.5 s a frame on the GPU).

For each frame in a recording's labels.json it runs the copied box-finding code:
SAM 3.1 outlines (box_masks.py), then each box's faces from depth (faces.analyse), and
two boxes pressed together in one outline split (faces.split_doubles), as pick_pipeline.run
does, and the cartons in view (carton.find_cartons, for v2). It saves cache/<recording>/<frame>.pkl.gz:
    {"stem", "shape", "intr": (fx, fy, cx, cy), "up", "points", "scores", "masks" (packed),
     "boxes": [faces.Box with mask=None and face pixels as int16], "sam_s",
     "cartons": {"masks" (packed), "scores"}}

Usage (from box_picking/v1/):
    ../../vlm/molmo2-box-picking/.venv/bin/python detect_cache.py ../../vlm/molmo2-box-picking/recordings/grid_part2
    ... detect_cache.py <recording> --score 0.4 --redo
    ... detect_cache.py <recording> --cartons      # add the cartons to frames saved without them
"""
import argparse
import gzip
import inspect
import json
import pickle
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from faces import Intrinsics, analyse, split_doubles, up_from_accel, up_from_pitch

HERE = Path(__file__).parent


def load_frame(folder, stem):
    """colour BGR, depth in metres, Intrinsics, up (camera frame), from a recorded frame.
    A frame with no accelerometer reading (the camera over ROS 2 may send none) counts as level."""
    meta = json.loads((folder / f"{stem}_meta.json").read_text())
    color = cv2.imread(str(folder / f"{stem}_color.png"))
    depth = cv2.imread(str(folder / f"{stem}_depth_mm.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0
    intr = Intrinsics(meta["fx"], meta["fy"], meta["cx"], meta["cy"])
    return color, depth, intr, up_from_accel(meta["accel"]) if meta.get("accel") else up_from_pitch(0)


_OWN = []


def own_box_masks():
    """This folder's box_masks.py (v2's stack rule), loaded from its file: on the robot, box_picker/src comes
    first on the import path and its box_masks.py (v1's) is the one imported by name."""
    if not _OWN:
        import importlib.util
        spec = importlib.util.spec_from_file_location("box_masks_v2", HERE / "box_masks.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _OWN.append(mod)
    return _OWN[0]


def find_boxes(finder, color, depth, intr, up, box_size=None):
    """pick_pipeline.run without choosing a target -> points, masks, scores, boxes, seconds in SAM, and
    v2's left out [(mask, score, why)].

    v2 (size_check.py): with the box size, SAM's stack rule counts only box-sized outlines, and a box
    without a face of the box size is left out (why: its face). No box size: as v1."""
    import size_check
    if "box_size" in inspect.signature(type(finder).__call__).parameters:
        points, masks, timings, scores = finder(color, depth, intr, up, box_size)
    else:                                   # the robot: box_picker/src's BoxFinder (v1's): v2's steps, on its SAM
        points, masks, timings, scores = own_box_masks().BoxFinder.__call__(finder, color, depth, intr, up, box_size)
    boxes = analyse(depth, masks, intr, up)
    halves = split_doubles(boxes)
    if any(len(h) == 2 for h in halves):
        centre = lambda m: (float(np.nonzero(m)[1].mean()), float(np.nonzero(m)[0].mean()))
        points = [q for p, h in zip(points, halves) for q in ([p] if len(h) == 1 else [centre(m) for m in h])]
        scores = [sc for sc, h in zip(scores, halves) for sc in [sc] * len(h)]
        masks = [m for h in halves for m in h]
        boxes = analyse(depth, masks, intr, up)
    left_out = []
    if box_size:
        verdicts = [size_check.box_sized(b, box_size, s) for b, s in zip(boxes, scores)]
        if not all(ok for ok, _ in verdicts):
            left_out = [(m, s, why) for m, s, (ok, why) in zip(masks, scores, verdicts) if not ok]
            keep = [i for i, (ok, _) in enumerate(verdicts) if ok]
            points, masks, scores = [points[i] for i in keep], [masks[i] for i in keep], [scores[i] for i in keep]
            boxes = analyse(depth, masks, intr, up)        # again: which box rests on which, without them
    return points, masks, scores, boxes, timings["sam_s"], left_out


def slim(box):
    """A Box without its outline (saved packed beside it) and with small face pixel arrays."""
    faces = [replace(f, pixels=f.pixels.astype(np.int16)) for f in box.faces]
    pick = None
    if box.pick is not None:
        pick = next((g for f, g in zip(box.faces, faces) if f is box.pick), replace(box.pick, pixels=box.pick.pixels.astype(np.int16)))
    return replace(box, mask=None, faces=faces, pick=pick)


def load_cache(path):
    """-> the saved dict, with each Box's mask (bool HxW) unpacked again."""
    with gzip.open(path, "rb") as fh:
        d = pickle.load(fh)
    h, w = d["shape"]
    unpack = lambda packed: np.unpackbits(packed)[: h * w].reshape(h, w).astype(bool)
    for b, packed in zip(d["boxes"], d["masks"]):
        b.mask = unpack(packed)
    if "cartons" in d:
        d["cartons"] = [(unpack(m), s) for m, s in zip(d["cartons"]["masks"], d["cartons"]["scores"])]
    return d


def save_cache(path, d):
    tmp = path.with_name(path.name + ".tmp")
    with gzip.open(tmp, "wb", compresslevel=3) as fh:
        pickle.dump(d, fh, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(path)


def pack_cartons(cartons):
    return {"masks": [np.packbits(m.ravel()) for m, _ in cartons], "scores": [s for _, s in cartons]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recording", type=Path)
    ap.add_argument("--score", type=float, default=0.4, help="SAM confidence cut-off (pick_loop uses 0.4)")
    ap.add_argument("--redo", action="store_true", help="run again on frames already saved")
    ap.add_argument("--cartons", action="store_true",
                    help="only add the cartons to frames saved without them (the boxes stay as saved)")
    ap.add_argument("--scoring", help="a fine-tuned scoring part next to SAM's own (scoring.py)")
    args = ap.parse_args()
    labels = json.loads((args.recording / "labels.json").read_text())["frames"]
    out = HERE / "cache" / args.recording.name
    out.mkdir(parents=True, exist_ok=True)
    if args.cartons:
        todo = [s for s in sorted(labels) if (out / f"{s}.pkl.gz").exists()
                and (args.redo or "cartons" not in load_cache(out / f"{s}.pkl.gz"))]
    else:
        todo = [s for s in sorted(labels) if args.redo or not (out / f"{s}.pkl.gz").exists()]
    print(f"{args.recording.name}: {len(labels)} labelled frames, {len(todo)} to run", flush=True)
    if not todo:
        return
    from box_masks import BoxFinder
    from carton import find_cartons, keep_image
    finder = BoxFinder("box", args.score)
    if args.scoring:
        from scoring import add_tuned_scoring
        add_tuned_scoring(finder, args.scoring)
    keep_image(finder)
    t0 = time.time()
    for n, stem in enumerate(todo, 1):
        color, depth, intr, up = load_frame(args.recording, stem)
        if args.cartons:
            d = load_cache(out / f"{stem}.pkl.gz")
            for b in d["boxes"]:
                b.mask = None
            d["cartons"] = pack_cartons(find_cartons(finder, color))
            save_cache(out / f"{stem}.pkl.gz", d)
            if n % 50 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)}  {len(d['cartons']['scores'])} cartons in {stem}", flush=True)
            continue
        points, masks, scores, boxes, sam_s, _ = find_boxes(finder, color, depth, intr, up)
        d = {"stem": stem, "shape": depth.shape, "intr": (intr.fx, intr.fy, intr.cx, intr.cy),
             "up": np.asarray(up, float), "points": points, "scores": scores,
             "masks": [np.packbits(m.ravel()) for m in masks], "boxes": [slim(b) for b in boxes], "sam_s": sam_s,
             "cartons": pack_cartons(find_cartons(finder))}
        save_cache(out / f"{stem}.pkl.gz", d)
        if n % 25 == 0 or n == len(todo):
            print(f"  {n}/{len(todo)}  {len(boxes)} boxes in {stem}  {(time.time() - t0) / n:.2f} s/frame", flush=True)


if __name__ == "__main__":
    main()
