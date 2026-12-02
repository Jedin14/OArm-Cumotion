# Pick verification — complete notes

This file is a reference for the box-picking verification work: what the
system is, how its pieces talk, every bug we hit during 27–30 Nov 2026, and
the exact fix for each one.

Owner: Sanjay (git user: HiIamSanjay).
Written with Claude (model: **Opus 4.7** — `claude-opus-4-7`).
Last updated: 2026-11-30.

---

## 1. Project overview

The system verifies a Beast arm robot's box picks against an external depth
camera, so that "did the pick actually succeed?" has two independent
witnesses:

- **The robot's own check** — Beast publishes a pick-progress status on ROS 2
  Humble topic `/beast_arm/arm_action/status`. It is the ground truth.
- **The PC's camera check** — a Molmo2 + depth-camera watcher looks at the
  pick target before and after the arm goes out, and calls the outcome.

Both verdicts feed into a single UI (the "pick loop") that shows PICK
SUCCESS / FAILED / CAN'T TELL per pick. Beast runs its own PICK ALL
sequence; the PC watches and adjudicates — **nothing is sent back to the
robot from the PC.**

Two check versions live side by side:

- **v1** — the original. Camera matches the before/after pictures.
- **v2** — v1 + the box size checked on the faces + a 5-picture vote (the
  camera has to agree with itself on 5 consecutive frames before deciding).
  v2 is the default; `picker_version:=v1` on the robot node switches back.

---

## 2. Architecture

```
            ROS 2 Humble                stdin pipe              key / screen
Beast arm ────────────────> robot_done.py ──────────> pick_loop.py ──────────> UI
          /beast_arm/        (sys Python 3.10,         (venv Py 3.11,
          arm_action/        has rclpy)                has OpenCV/SAM)
          status
          /beast_arm/
          vacuum_size
          (Int32 mm, latched)
                                                   depth camera (RealSense)
                                                           │
                                                           ▼
                                                   pick_watch.py
                                                   (camera watcher,
                                                    shared by v1 / v2)
```

### Why two Python processes?

ROS 2 Humble's rclpy is Python 3.10. The pick loop uses SAM 3.1 + the
project's `.venv` which is Python 3.11 and can't import rclpy. So
`robot_done.py` runs on the system Python 3.10, listens to ROS, and writes
plain words on stdout. `pick_loop.py` reads those on stdin. The launch
pattern (from the top of `robot_done.py`):

```bash
cd box_picking/v2
PY=../../vlm/molmo2-box-picking/.venv/bin/python
(source /opt/ros/humble/setup.bash && \
 /usr/bin/python3 robot_done.py) | $PY pick_loop.py --ros --check v2
```

### Robot topics the PC subscribes to

| Topic                             | Type      | Meaning                                            |
|-----------------------------------|-----------|----------------------------------------------------|
| `/beast_arm/arm_action/status`    | `String`  | Pick-progress words (see Section 3).               |
| `/beast_arm/vacuum_size`          | `Int32`   | Suction cup diameter in mm, latched.               |
| `/beast_arm/box_size`             | `Int32`   | Box face's short edge in mm, latched (v2 only).    |

Nothing is published back. The PC is strictly read-only.

---

## 3. stdin protocol: robot_done.py → pick_loop.py

Each word is one line. Order and meaning:

| Word                  | When                                         | What pick_loop does                                  |
|-----------------------|----------------------------------------------|------------------------------------------------------|
| `picking`             | arm_action becomes "picking" (arm leaves)    | Marks a new pick cycle; resets per-cycle state.      |
| `arm_back`            | arm_action becomes "checking" (arm returns)  | Sets `arm_out = True` so camera switches to after-mode. Stamps `arm_back_t`. Does NOT finalize. |
| `done picked`         | arm_action = "pick_complete"                 | Robot says SUCCESS. Overrides camera.                |
| `done missed`         | "pick_failed: missed" or "retrying: missed"  | Robot says MISSED. Overrides camera.                 |
| `done moved`          | "pick_failed: moved" or "retrying: moved"    | Robot says MOVED. Overrides camera.                  |
| `done dropped`        | "pick_failed: dropped" / "retrying: dropped" | Robot says DROPPED. Overrides camera.                |
| `done unverified`     | "pick_unverified: &lt;reason&gt;"                   | Robot can't tell. Falls back to camera (see below).  |
| `pick`                | Right after a `done` line                    | Pick loop takes its next picture at once (don't wait for the 3 s result-screen timeout). |

### Reason-text upgrades for `pick_unverified` (Rule A / Rule B)

When the robot says `pick_unverified`, its full status text usually carries
diagnostic percentages describing the pick face:

- **in front** — something closer than the face's original depth.
- **on it** — something at the face's original depth.
- **gone** — nothing where the face was.

`robot_done.py` inspects that text and can upgrade to `done picked`:

- **Rule A** — text contains `"box left its spot"` AND `gone` ≥
  `UNVERIFIED_PICKED_GONE_PCT` (**50 %**) → `picked`. Covers picks like
  pick 3 fallen box (60 % gone) and pick 43 (92 % gone).
- **Rule B** — `on it` ≤ `UNVERIFIED_PICKED_ON_IT_MAX_PCT` (**15 %**) →
  `picked`. Covers cascade picks where something fell into the slot and
  covers the face plane, but the target box is clearly gone (pick 1:
  "77 % in front, 0 % on it, 14 % gone").

A real miss has `on it` ≈ 50–95 % — well above the threshold, so it stays
`unverified` (which then falls back to the camera).

Code lives in `box_picking/v{1,2}/robot_done.py`:

```python
UNVERIFIED_PICKED_GONE_PCT = 50
UNVERIFIED_PICKED_ON_IT_MAX_PCT = 15
_GONE_RE  = re.compile(r"(\d+)%\s*gone\b",       re.IGNORECASE)
_ON_IT_RE = re.compile(r"(\d+)%\s*on\s+it\b",    re.IGNORECASE)

def verdict_from(word, reason, full=""):
    if word == "pick_complete":
        return "picked"
    if word == "pick_unverified":
        text = full.lower()
        if "box left its spot" in text:
            m = _GONE_RE.search(full)
            if m and int(m.group(1)) >= UNVERIFIED_PICKED_GONE_PCT:
                return "picked"
        m = _ON_IT_RE.search(full)
        if m and int(m.group(1)) <= UNVERIFIED_PICKED_ON_IT_MAX_PCT:
            return "picked"
        return "unverified"
    if word in ("pick_failed", "retrying"):
        return REASON_TO_OUTCOME.get(reason, "missed")   # unknown reason → missed
    return None
```

---

## 4. Finalize logic in pick_loop.py

Each pick cycle the loop watches four signals: `robot_outcome`,
`camera_outcome`, `arm_back_t`, and `camera_outcome_t`. Finalize order:

1. **Robot gave a definite verdict** (`picked` / `missed` / `moved` /
   `dropped`): take it. If camera disagreed, log it but still use robot.
2. **Camera has decided but robot has not** yet:
   - Wait up to `VERDICT_WAIT_FOR_DONE_S` (= **35 s**) for the robot, timed
     from `max(camera_outcome_t, arm_back_t)` so the window always spans
     the robot's own check (which only begins at `arm_back`).
   - If robot finally says `unverified`:
     - camera `missed` or `camera_moved` → show **UNVERIFIED** (don't trust
       a cascade miss over a real success).
     - camera confident (`picked` / `moved` / `dropped`) → use the camera's
       call.
   - Timeout with no robot word → fall back to camera.
3. **Robot said `unverified` but camera never decided**: wait
   `UNVERIFIED_CAMERA_GRACE_S` (= **5 s**) for the camera, then show
   UNVERIFIED so the UI never hangs silently (used to loop forever — see
   pick 43 below).

Key constants (all in `box_picking/v{1,2}/pick_loop.py`):

| Constant                      | Value | What it does                                                |
|-------------------------------|-------|-------------------------------------------------------------|
| `VERDICT_WAIT_FOR_DONE_S`     | 35.0  | Max wait for the robot's verdict after camera decides.      |
| `UNVERIFIED_CAMERA_GRACE_S`   | 5.0   | Max wait for camera when robot says unverified + camera None. |
| `RESULT_S`                    | 3.0   | A result stays on screen this long before the next target.  |
| `MIN_SHOW_S`                  | 1.5   | A result stays at least this long before `pick` can shortcut it. |

---

## 5. Problems and solutions (in the order we hit them)

### Problem 1 — pick 43 "status not showing" (hang)

**Symptom.** Robot said `pick_unverified: blocked` (arm in the way). Camera
never decided for this cycle. UI hung — "waiting for the robot" forever,
until Ctrl+C.

**Root cause.** The else-branch in finalize did `continue` with no exit
condition when both inputs were empty/unverified. The loop would never
produce an outcome.

**Fix.** Added `UNVERIFIED_CAMERA_GRACE_S = 5.0` and a new finalize branch
that — when robot says unverified and camera is still None — stamps a
`unverified_since` timestamp, waits 5 s for the camera, then finalizes as
`unverified`. UI now always shows a clear "CAN'T TELL: UNVERIFIED" banner
instead of hanging.

**Files.** `box_picking/v{1,2}/pick_loop.py` (added constant + new branch).

**Test.** `test_stale_done.py::pick_43_unverified_and_camera_never_decided`.

### Problem 2 — pick 3 fallen box called MISSED (should be SUCCESS)

**Symptom.** Robot successfully picked the bottom box; the upper box
stacked above fell into the just-emptied slot. Camera saw "box still
there" → called MISSED. Robot said `pick_unverified: box left its spot,
60 % gone`.

**Root cause.** The pick_loop just used the camera's call when the robot
said unverified. The robot's own reason text had a strong "box left its
spot + lots gone" signal that was ignored.

**Fix (two parts).**

1. **Rule A in `robot_done.py`**: when `pick_unverified` + `"box left its
   spot"` + `gone ≥ 50 %`, upgrade to `done picked` before even reaching
   the pick loop.
2. **Asymmetric fallback in `pick_loop.py`**: if the robot *still* says
   `unverified` (Rule A didn't fire) and the camera says `missed` /
   `camera_moved`, show UNVERIFIED instead of MISSED. A cascade miss
   shadowing a real success is worse than a UNVERIFIED banner.

**Files.** `box_picking/v{1,2}/robot_done.py` (Rule A + REGEX + new
caller), `box_picking/v{1,2}/pick_loop.py` (asymmetric fallback).

**Tests.** `test_robot_done.py::verdict_from_unverified_reason_upgrade`
(pick 3: 60 % gone + box-left → picked).
`test_stale_done.py::pick_3_unverified_vs_camera_missed_cascade`.

### Problem 3 — pick 1 cascade shown as "Can't Tell"

**Symptom.** Lower box picked; a different upper box fell down into the
view. Camera view target was filled with the fallen box. Robot said
`pick_unverified: 77 % in front, 0 % on it, 14 % gone`. No "box left its
spot" phrase → Rule A didn't fire. UI showed CAN'T TELL — should have
shown SUCCESS.

**Root cause.** Rule A was too strict (needed the literal phrase). Cases
where the arm or a cascade box blocks view share one property: whatever is
at the original face-plane depth is NOT the original box.

**Fix.** Added **Rule B** in `robot_done.py`: `on it ≤ 15 %` → `picked`.
Nothing is at the original face-plane depth, so whatever the camera sees
now is a different object. A real miss has `on it` ≈ 50 %+, so it stays
`unverified` and falls back to the camera.

**Files.** `box_picking/v{1,2}/robot_done.py` (Rule B + regex).

**Tests.** `test_robot_done.py::verdict_from_unverified_reason_upgrade`
(pick 1: 0 % on it → picked; real miss 75 % on it → unverified).

### Problem 4 — pick 12 success not shown (stale after 't' key)

**Symptom.** User pressed `t` (skip this target) *after* the robot had
already started the pick. The pick loop moved to a new target and reset
`picking_seen`. The robot's own pick (on the OLD target) carried on, and
its late verdict was then discarded as "stale" against the NEW cycle.

**Root cause.** `t` had no guard. The user could skip past a target the
robot was already working on.

**Fix.** In the `t` handler, refuse the skip while the robot is mid-pick:

```python
if key == "t":
    if uses_picking_signal and picking_seen and robot_outcome is None:
        log(f"pick {n}: the robot is already picking this box; "
            f"wait for its verdict before skipping (t ignored)")
        continue
    passed.append(before.target.copy())
    ...
```

**Files.** `box_picking/v{1,2}/pick_loop.py` (new guard in `t` handler).

**Tests.** `test_stale_done.py::pick_12_t_skip_while_picking_refused`.

### Problem 5 — large delay in showing status (first round)

**Symptom.** After the arm returned home, the UI sat on "waiting for the
robot's verdict" for up to 60 s. User complained the status should appear
near-immediately.

**Root cause.** `VERDICT_WAIT_FOR_DONE_S` was 60 s. The camera's call
wasn't used until the full window elapsed.

**Fix (first round).** Lowered `VERDICT_WAIT_FOR_DONE_S` from **60 → 15 s**
and added a "camera-confident shortcut": if the camera's call was
`picked` / `moved` / `dropped`, finalize at once without waiting for the
robot.

**Note.** This fix later caused Problem 7 (de-sync). It is NOT in effect
in the final version.

**Files.** `box_picking/v{1,2}/pick_loop.py`.

### Problem 6 — pick 3 success shown as MISSED (first round caused this)

**Symptom.** After Problem 5's fix, pick 3 (a tricky unverified → picked
upgrade case) was finalized by camera's MISSED before the robot had time
to speak. Robot's late `pick_unverified → picked` (via Rule A) arrived at
+32 s after arm_back — way past the 15 s window.

**Root cause.** The 15 s wait was timed from `camera_outcome_t`. In pick 3,
the camera decided ~15 s *before* arm_back. The wait expired *at*
arm_back — the moment the robot's internal check was just beginning.

**Fix.** Two sub-changes:

1. Stamp **`arm_back_t`** the first time the robot sends `arm_back` for a
   cycle.
2. Change the wait formula to **`wait_from = max(camera_outcome_t,
   arm_back_t)`** — the window now always spans the robot's own check
   period, not the time before it began.
3. Lengthened `VERDICT_WAIT_FOR_DONE_S` from **15 → 35 s** to cover the
   observed ~32 s between arm_back and pick_unverified with headroom.

**Files.** `box_picking/v{1,2}/pick_loop.py`.

**Tests.** `test_stale_done.py::pick_3_fallen_box_wait_times_from_arm_back_not_camera`.

### Problem 7 — pick 6 shown MISSED while actual last pick was pick 5 PICKED (de-sync)

**Symptom (from the 27 Nov 17:27 log).**

```
17:26:32 robot picking                    <- pick 5 starts
         (camera said picked, confident shortcut -> finalized pick 5 at once,
          PC advanced to cycle 6)
17:27:11 robot checking                   <- pick 6 "discarded stale 'arm_back'"
17:27:12 robot pick_complete              <- pick 6 "discarded stale 'done picked'"
         (pick 6 camera already said missed — accurately!
          35 s timeout -> pick 6 finalized MISSED)
```

The user's actual last physical pick (pick 5) was a success. The screen
showed pick 6 MISSED instead.

**Root cause.** The camera-confident shortcut (Problem 5's fix) let the PC
race ahead of the robot: finalize pick N on the camera alone, advance to
pick N+1 while the robot is still physically executing pick N, then
discard the robot's late pick-N verdict as "stale for pick N+1". Pick N+1
then times out MISSED because the box IS still there — the robot hasn't
touched it yet.

**Fix.** Removed the camera-confident shortcut. When the robot is in play
(`uses_picking_signal`), pick_loop waits up to 35 s for the robot's
verdict on **every** pick — confident or not. The robot's `done <X>\npick`
pair is what advances the PC, so PC and robot stay in lockstep.

Before:
```python
confident = camera_outcome in ("picked", "moved", "dropped")
wait_from = max(camera_outcome_t, arm_back_t or camera_outcome_t)
waiting = (not confident and robot_outcome is None and uses_picking_signal
           and (time.time() - wait_from) < VERDICT_WAIT_FOR_DONE_S)
```

After:
```python
wait_from = max(camera_outcome_t, arm_back_t or camera_outcome_t)
waiting = (robot_outcome is None and uses_picking_signal
           and (time.time() - wait_from) < VERDICT_WAIT_FOR_DONE_S)
```

Also simplified the camera-decision log line — no more
"finalising at once" branch.

**Trade-off.** When the camera's call is confident and the robot is slow,
the UI shows "waiting for the robot's verdict" for up to 35 s instead of
flashing the result instantly. That is the price of staying in sync — the
alternative was the wrong-status display in Problem 7.

**Files.** `box_picking/v{1,2}/pick_loop.py` (log line + waiting formula).

**Tests.**
- New: `test_stale_done.py::pick_6_desync_shortcut_caused_wrong_missed` —
  simulates the exact pick 5 / pick 6 timeline and asserts both finalize
  correctly with no stale discards.
- Rewritten: `test_stale_done.py::camera_confident_still_waits_for_robot_to_stay_in_sync`
  — flipped from the Problem 5 fix; confident camera calls now WAIT when
  robot is in play.

### Problem 8 — failure status shown late (10+ s blank screen after arm home)

**Symptom.** On successful picks, the status label (PICK SUCCESS) appeared
right as the arm got home. On failed picks the screen stayed blank / no
target for 10+ seconds before PICK FAILED: MISSED finally showed.

**Root cause.** The robot's own failure check is slower than its success
check — it needs to measure the face plane to decide the reason (missed /
moved / dropped). Pick_complete arrives within ~1 s of arm_back;
pick_failed: missed can take several seconds more. The lockstep fix
(Problem 7) makes the PC wait for that verdict before finalizing, which is
correct for sync but structurally slow on failures.

**Fix.** The camera is much faster than the robot's failure check — it
has usually decided "missed" while the robot is still measuring. Show the
camera's call as a PROVISIONAL result banner right away (same colour and
title as the final result stage, with the suffix
`(camera's call -- waiting for the robot)`). The robot's verdict is still
awaited in the background. On finalize:
- If the robot agrees → the provisional banner becomes the final result.
- If the robot disagrees → the final result replaces it (e.g. Rule B
  upgrades a cascade-case camera "missed" to PICK SUCCESS).

No de-sync risk: the PC does not advance to the next pick cycle until the
robot's verdict is in (or the 35 s timeout elapses). The lockstep
invariant from Problem 7 is preserved.

**Files.** `box_picking/v{1,2}/pick_loop.py` — the WAIT stage's main
`show()` call. The panel's "camera says X; waiting for the robot's verdict
(X / 35 s)" small line is kept alongside as the countdown.

**Trade-off.** The banner can flip during the wait (e.g. MISSED → PICK
SUCCESS when Rule B fires). That's the accurate call arriving, not a bug.

---

## 6. State machine summary (per pick cycle)

Per-cycle variables that reset on each `picking` or new target:

| Variable            | Reset to                     | Set to                                                |
|---------------------|------------------------------|-------------------------------------------------------|
| `arm_out`           | `False`                      | `True` when `arm_back` or `done` arrives, or `c` key. |
| `robot_outcome`     | `None`                       | Robot's verdict word (`picked` / `missed` / etc.).    |
| `camera_outcome`    | `None`                       | Camera watcher's first decision.                      |
| `camera_outcome_t`  | `None`                       | Time camera decided.                                  |
| `arm_back_t`        | `None`                       | Time `arm_back` first arrived for this cycle.         |
| `unverified_since`  | `None`                       | Time robot said `unverified` and camera was None.     |
| `picking_seen`      | `not uses_picking_signal`    | `True` on any `picking`. A `done` or `arm_back` before this is "stale" → discarded. |
| `robot_phase`       | `"idle"`                     | `"picking"` → `"arm_back"` (UI).                      |

Session-wide latch:

- `uses_picking_signal` — set `True` the first time `robot_done.py` ever
  sends `picking`. From then on, a bare `done` without a prior `picking`
  for the current cycle is treated as stale.

---

## 7. File inventory

### Production code

| File                                                                 | Role                                                             |
|----------------------------------------------------------------------|------------------------------------------------------------------|
| `box_picking/v2/pick_loop.py`                                        | **Main pick loop**, v2 (box-size + 5-picture vote). Default.     |
| `box_picking/v2/robot_done.py`                                       | ROS → stdin bridge, v2.                                          |
| `box_picking/v2/pick_watch.py`                                       | Camera watcher, v2.                                              |
| `box_picking/v1/pick_loop.py`                                        | v1 pick loop (kept in sync with v2 for the fixes above).         |
| `box_picking/v1/robot_done.py`                                       | v1 ROS bridge.                                                   |
| `box_picking/v1/pick_watch.py`                                       | v1 camera watcher.                                               |
| `vlm/molmo2-box-picking/pick_watch.py`                               | Shared watcher (by `.venv`).                                     |
| `PIck check files/box_picker_pickcheck_addon/box_picker/src/pick_watch.py` | ROS package copy of the watcher.                            |

All six modified files on this branch (`git status`):

```
 M "PIck check files/box_picker_pickcheck_addon/box_picker/src/pick_watch.py"
 M "PIck check files/box_picker_pickcheck_addon/box_picker/src/test_pick_watch.py"
 M box_picking/v1/pick_loop.py
 M box_picking/v1/pick_watch.py
 M box_picking/v1/robot_done.py
 M box_picking/v2/pick_loop.py
 M box_picking/v2/pick_watch.py
 M box_picking/v2/robot_done.py
 M vlm/molmo2-box-picking/pick_watch.py
 M vlm/molmo2-box-picking/test_pick_watch.py
```

### Scratch tests (not committed)

Under
`/tmp/claude-1000/-home-cmp-Applications-box-detection2--another-copy-/53a51b6f-97e4-435e-85f6-67534c90bd15/scratchpad/`
(session-local, wiped on reboot — move them into the repo if you want to
keep them):

| File                 | Suite                                              | Count    |
|----------------------|----------------------------------------------------|----------|
| `test_robot_done.py` | `verdict_from` + Rule A / Rule B + stale-discard   | 13/13 ✓ |
| `test_stale_done.py` | pick_loop finalize + lockstep + grace timing       | 20/20 ✓ |
| `test_result_hold.py`| result-stage minimum display + pick shortcut       | 6/6 ✓   |

---

## 8. Launch

```bash
cd box_picking/v2
PY=../../vlm/molmo2-box-picking/.venv/bin/python
(source /opt/ros/humble/setup.bash && \
 /usr/bin/python3 robot_done.py) | $PY pick_loop.py --ros --check v2
```

Or (v1):

```bash
cd box_picking/v1
(source /opt/ros/humble/setup.bash && \
 /usr/bin/python3 robot_done.py) | $PY pick_loop.py --ros --check v1
```

Robot node parameter `picker_version` (default `v2`) picks which to run on
the Beast side.

---

## 9. Model

All changes in this round were planned, edited and tested with
Claude — **Opus 4.7** (`claude-opus-4-7`), running inside Claude Code in
the VSCode extension. Knowledge cutoff: January 2026.

---

## 10. Redeploy checklist

For the current fixes (Problems 1–7):

- Copy / pull: `box_picking/v{1,2}/pick_loop.py` and
  `box_picking/v{1,2}/robot_done.py` to the PC running the pick loop.
- No ROS node restart needed on the robot side.
- Restart the pick loop and `robot_done.py` on the PC.
- Smoke check: one normal success should show PICK SUCCESS within a few
  seconds of `arm_back`; one deliberate miss should show PICK FAILED
  MISSED within the same window. A cascade (push a box into the picked
  slot after the pick) should show PICK SUCCESS (not MISSED) — Rule A or
  Rule B catches it.

