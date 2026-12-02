"""Check v1 on the PC with the robot's own picks: listens to the robot's /beast_arm/arm_action/status
and tells pick_loop.py each pick's outcome as the robot's OWN check sees it. Read only: nothing is
sent to the robot.

ROS 2 Humble's Python is 3.10 and the pick loop's .venv can't load rclpy, so this small node runs
with the system Python and writes words on stdout, which go into pick_loop.py's stdin:

    cd box_picking/v1
    PY=../../vlm/molmo2-box-picking/.venv/bin/python
    (source /opt/ros/humble/setup.bash && /usr/bin/python3 robot_done.py) | $PY pick_loop.py --ros --check v1

Each time the robot starts a new pick, it writes:
    picking     a new pick cycle has begun. Any "done <outcome>" or "arm_back" that lands BEFORE
                the next "picking" is from the PREVIOUS cycle (the camera-only verdict beat the
                robot's verdict to it) and the pick loop discards it (otherwise pick N+1 would get
                pick N's arm-out / verdict state and be called a success without the robot having
                even picked it; 26 Nov 2026).
    arm_back    arm_action is "checking": the arm is back at pre_pick and the robot is running its
                own check. The pick loop tells the camera watcher to switch to "arm out" mode (so
                the camera's view counts as the after-pick picture) but does NOT finalise yet -- the
                final verdict word (pick_complete / pick_failed / ...) comes right after.

Once the robot's own check has run, this writes:
    done picked         the robot's arm_action went to "pick_complete": the robot's own check says
                        SUCCESS. The loop takes this as the pick's final outcome, over the camera.
    done missed         arm_action went to "pick_failed: missed" or "retrying: missed": the robot's
                        own check says MISSED (the box is still in the carton). The loop takes this
                        over the camera.
    done moved          "pick_failed: moved" or "retrying: moved": the box was knocked or dragged,
                        not picked. The loop takes this over the camera.
    done dropped        "pick_failed: dropped" or "retrying: dropped": the box was lifted but fell
                        back into the carton. The loop takes this over the camera.
    done unverified     "pick_unverified: <reason>": the robot can't tell. The loop falls back to
                        the camera's verdict.
    pick    then the loop takes its next look at once (not after the 3 s the result stays on screen),
            so its "before" frames are taken before the robot's arm goes out again: the robot's
            PICK ALL starts the next pick within a few seconds, without waiting for the PC

The camera watches the pick all the while (it doesn't need an intermediate "arm back" signal: the
view tells the arm coming and going apart, and once the robot's verdict word arrives the loop uses
it as the final truth). "pick_failed:" / "retrying:" of a reason we don't recognise count as
MISSED, so an unknown failure still shows as a failure (not as a success).

Why NOT /beast_arm/status's `held` field: in practice its `held[tool_arm]` reflects the arm's pose
("in picking position" vs. "returning to home"), NOT whether a box is actually gripped by the
vacuum. A pick that failed can show `held: true` (the arm went through the picking motion), so
the old code's "gripper override" called failed picks SUCCESS (26 Nov 2026 log: pick 31 and pick 3
try 2 were called PICK SUCCESS while the robot itself said "pick_failed: missed" / "retrying:
missed"). The robot's own verdict word is the ground truth; we use nothing else here.

The order the arm_action goes through per pick is: picking (arm leaves), checking (arm back,
robot runs its own check), then the final verdict word (pick_complete / pick_failed: <reason> /
pick_unverified: <reason> / retrying: <reason>). We emit "done <outcome>" on the final verdict
word only, so pick_loop finalises with the robot's call. A latched "pick_complete" that arrives
before any "picking" (e.g. still there from the previous run) is ignored.

The check compares the picture pixel by pixel: the camera must not move between the PC's look and
the arm's return (a moved camera reads "can't tell: camera moved"). The PC's target is its own
choice; the robot's is Beast's: when they differ (e.g. after T on the PC, or a box the robot
skipped), the check judges the PC's box, not the one the robot took.

Tried live on 18 Nov 2026 with the robot's PICK ALL: on the picks where both chose the same box, the
check agreed with the robot (98.5% and 99.5% of the box's place gone, no other box disturbed).
"""
import argparse
import os
import re
import sys
import time

import rclpy
import rclpy.executors
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String

# The intermediate word: arm is back at pre_pick, robot is running its own check (no verdict yet).
ARM_BACK_WORD = "checking"
# The robot's final verdict words. pick_complete and pick_unverified map straight to one outcome;
# pick_failed and retrying need their reason (the first word after the colon, e.g. "missed").
VERDICT_WORDS = ("pick_complete", "pick_failed", "pick_unverified", "retrying")
# Map the reason on "pick_failed: <reason>" and "retrying: <reason>" to a camera-outcome-compatible
# verdict (missed / moved / dropped). Unknown reasons default to "missed" (a failure of some kind).
REASON_TO_OUTCOME = {"missed": "missed", "moved": "moved", "dropped": "dropped",
                     "no_contact": "missed"}             # arm never reached the box = missed

# When the robot says "pick_unverified", its full status text carries diagnostic info the robot
# itself wouldn't commit on: how much of the pick face is "in front" (something closer than the
# original face), "on it" (something right at the original face's depth), "gone" (nothing where
# the face was), and why the robot couldn't be sure (usually "something as big as a box stays at
# the picture's edge" = the arm, or a cascade box that fell down from above into the picked slot).
#
# We upgrade "unverified" to "picked" when EITHER:
#   (A) the text says "box left its spot" AND >= UNVERIFIED_PICKED_GONE_PCT is gone -- strong
#       signal from the robot's own check (27 Nov pick 3, pick 43: 60%, 92% gone), OR
#   (B) the "on it" fraction is <= UNVERIFIED_PICKED_ON_IT_MAX_PCT -- nothing is at the original
#       face's depth, so the original box is definitely not there; whatever is in view now (arm,
#       cascade box) is a different object (27 Nov pick 1 cascade: "77% in front, 0% on it, 14%
#       gone"; the upper box fell into the just-picked slot, actual was PICKED).
# A real missed pick (box still there) reads "on it: 50-95%", well above the threshold.
UNVERIFIED_PICKED_GONE_PCT = 50
UNVERIFIED_PICKED_ON_IT_MAX_PCT = 15
_GONE_RE = re.compile(r"(\d+)%\s*gone\b", re.IGNORECASE)
_ON_IT_RE = re.compile(r"(\d+)%\s*on\s+it\b", re.IGNORECASE)


def verdict_from(word, reason, full=""):
    """The robot's arm_action word + the colon-reason -> a camera-outcome-compatible verdict for
    the "done <verdict>" line (picked / missed / moved / dropped / unverified), or None if this
    word is not a final verdict (e.g. "checking", "picking"). `full` is the whole status message;
    for pick_unverified, its "box left its spot" + "X% gone" / "Y% on it" signals can upgrade the
    call to "picked" (see UNVERIFIED_PICKED_GONE_PCT and UNVERIFIED_PICKED_ON_IT_MAX_PCT)."""
    if word == "pick_complete":
        return "picked"
    if word == "pick_unverified":
        text = full.lower()
        # Rule A: explicit "box left its spot" + a high "gone" fraction.
        if "box left its spot" in text:
            m = _GONE_RE.search(full)
            if m and int(m.group(1)) >= UNVERIFIED_PICKED_GONE_PCT:
                return "picked"
        # Rule B: barely anything at the original face plane -> original box is gone (cascade /
        # arm / empty slot all count -- what matters is that the TARGET is not where it was).
        m = _ON_IT_RE.search(full)
        if m and int(m.group(1)) <= UNVERIFIED_PICKED_ON_IT_MAX_PCT:
            return "picked"
        return "unverified"
    if word in ("pick_failed", "retrying"):
        return REASON_TO_OUTCOME.get(reason, "missed")      # unknown failure reason -> missed
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--status", default="/beast_arm/arm_action/status",
                    help="the robot's pick-progress status topic (arm_action)")
    ap.add_argument("--no-look", action="store_true",
                    help="write only 'done ...': the loop then looks again when the result has been on screen for 3 s")
    args = ap.parse_args()

    rclpy.init()
    node = rclpy.create_node("pc_pick_check_listener")
    latched = QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
    arm_out = [False]            # "picking" seen since the last verdict (= there is a current cycle to verdict)
    arm_back_emitted = [False]   # "arm_back" was already sent for the current cycle (no double-emit)
    verdict_emitted = [False]    # "done <outcome>" was already sent for the current cycle (no double-emit)

    def _stop_quietly():
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        print("[robot] the pick loop has closed: stopping", file=sys.stderr, flush=True)
        raise SystemExit(0)

    def on_status(msg):
        s = msg.data.strip()
        print(f"[robot {time.strftime('%H:%M:%S')}] {s}", file=sys.stderr, flush=True)
        word = s.split(":")[0].split()[0] if s else ""
        reason = s.split(":", 1)[1].strip().split()[0] if ":" in s else ""

        if word == "picking":
            arm_out[0] = True
            arm_back_emitted[0] = False
            verdict_emitted[0] = False
            # Tell the loop a new pick cycle has begun, so a late "done" for the PREVIOUS one is
            # discarded instead of being read as THIS cycle's arm-out + verdict (see the docstring).
            try:
                print("picking", flush=True)
            except BrokenPipeError:
                _stop_quietly()
            return
        if word == ARM_BACK_WORD and arm_out[0] and not arm_back_emitted[0]:
            # Arm is back, robot is running its own check. Not a final verdict yet: tell the loop so
            # its camera watcher switches to "arm out" mode (the view counts as after-pick). The
            # actual verdict word follows and the loop finalises on THAT.
            arm_back_emitted[0] = True
            print(f"[robot] arm back ({s}); waiting for the robot's verdict", file=sys.stderr, flush=True)
            try:
                print("arm_back", flush=True)
            except BrokenPipeError:
                _stop_quietly()
            return
        outcome = verdict_from(word, reason, s)
        if outcome is not None and arm_out[0] and not verdict_emitted[0]:
            # The robot's final verdict word for the current cycle: tell the loop the outcome.
            arm_out[0] = False
            verdict_emitted[0] = True
            print(f"[robot] the robot's verdict: {word}" + (f" ({reason})" if reason else "") +
                  f" -> {outcome}", file=sys.stderr, flush=True)
            try:
                done_line = f"done {outcome}"
                print(done_line if args.no_look else f"{done_line}\npick", flush=True)
            except BrokenPipeError:
                _stop_quietly()

    node.create_subscription(String, args.status, on_status, latched)
    print(f"listening to {args.status} (nothing is sent to the robot)", file=sys.stderr, flush=True)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass


if __name__ == "__main__":
    main()
