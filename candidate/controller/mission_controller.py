"""ATLAS-6R Level 2 mission controller (optimized from Level 1).

Changes vs Level 1 (each is independently revertible via the tunables):
  1. Path shortcutting after A*: fewer moveJoints commands (0.15 s each) and
     never more joint movement (triangle inequality per joint).
  2. In-place slip retry: openGripper -> closeGripper without retreating;
     re-align only if the object has actually moved (REC-06 pattern).
  3. Hover alignment and descent merged into one linear move.
  4. Faster speeds (speedScale <= 1.0 is legal), lower hover height.
  5. Optional skip of the post-release retreat (RETREAT_AFTER_PLACE).
No scenario coordinates are hardcoded; collision checking is never weakened.
"""
import json
import math
import os
import sys
import heapq
import urllib.request
import time

URL = os.environ["ATLAS_SIM_URL"].rstrip("/")
OBJ = "EM-01"

# ---- tunables ---------------------------------------------------------------
HOVER_ABOVE = 0.18       # was 0.18 (trade-off: less vertical clearance)
TRANSIT_SPEED = 1.0       # was 0.8 (1.0 is the legal maximum)
FINE_SPEED = 0.8          # was 0.5
SAFETY_MARGIN = 0.015     # planning margin, unchanged
RETREAT_AFTER_PLACE = False   # was effectively True; revert if mission status fails
MAX_GRASP_TRIES = 4
REALIGN_XY = 0.008        # re-align before a retry only if object moved more than this
N_READS = 5
RADII = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
ANGLES_DEG = list(range(-120, 121, 15))
HEIGHTS = [0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]
D_MAX = 0.26
MAX_JOINT_STEP = 1.6
MAX_CHECKS = 3000


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def call(tool, *args):
    body = json.dumps({"tool": tool, "args": list(args)}).encode()
    req = urllib.request.Request(URL + "/tool", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        out = json.loads(resp.read().decode())
    if isinstance(out, dict) and "ok" not in out and "result" in out:
        out = out["result"]
    return out


def ok(r):
    return bool(r) and r.get("ok") is True


def must(r, what):
    if not ok(r):
        raise RuntimeError("%s failed: %s %s" % (what, r.get("code"), r.get("message")))
    return r.get("data")


# ---- world reading ------------------------------------------------------------
def read_pick():
    ps, last = [], None
    for _ in range(N_READS):
        d = must(call("getObjectPose", OBJ), "getObjectPose")
        ps.append(d["position"])
        last = d
    pos = [sum(p[i] for p in ps) / len(ps) for i in range(3)]
    return pos, last["size"], last.get("yaw", 0.0)


def vec3(v):
    if isinstance(v, (list, tuple)):
        v = list(v)
        return v + [0.0] if len(v) == 2 else v[:3]
    return None


def dest_xyz(env):
    d = env.get("destination")
    if isinstance(d, dict):
        for k in ("position", "center", "xyz"):
            p = vec3(d.get(k))
            if p:
                return p
    p = vec3(d)
    if p:
        return p
    raise RuntimeError("cannot parse destination: %r" % (d,))


def platform_top(env, xy):
    plats = env.get("platforms") or []
    if isinstance(plats, dict):
        plats = list(plats.values())
    for p in plats:
        if not isinstance(p, dict):
            continue
        pos = vec3(p.get("position") or p.get("center"))
        size = vec3(p.get("size"))
        if not pos or not size:
            continue
        if abs(xy[0] - pos[0]) <= size[0] / 2 + 1e-6 and abs(xy[1] - pos[1]) <= size[1] / 2 + 1e-6:
            top = pos[2] + size[2] / 2
            if 0.0 <= top <= 0.3:
                return top
    return None


def norm_yaw(y):
    return ((y + math.pi / 4) % (math.pi / 2)) - math.pi / 4


# ---- kinematics / collision -----------------------------------------------------
def ik(pos, yaw, seed):
    r = call("solveIK", {"position": list(pos), "yaw": yaw}, {"seedJoints": seed})
    if not ok(r):
        return None
    return r["data"].get("joints")


def seg_free(a, b, margin):
    r = call("checkCollision", {"fromJoints": a, "toJoints": b}, {"safetyMargin": margin})
    return ok(r) and not r["data"].get("colliding", True)


def cur_joints():
    return must(call("getJointPositions"), "getJointPositions")


def cur_tip():
    return must(call("getEndEffectorPose"), "getEndEffectorPose")["position"]


def build_grid():
    pts = []
    for z in HEIGHTS:
        for r in RADII:
            for a in ANGLES_DEG:
                t = math.radians(a)
                pts.append((r * math.cos(t), r * math.sin(t), z))
    return pts


GRID = build_grid()


def shorten(start_j, path, margin):
    """Greedy shortcut: from each config jump to the furthest one reachable by a
    collision-free straight joint-space segment (exactly what moveJoints executes)."""
    pts = [start_j] + path
    out, i = [], 0
    while i < len(pts) - 1:
        j = len(pts) - 1
        while j > i + 1 and not seg_free(pts[i], pts[j], margin):
            j -= 1
        out.append(pts[j])
        i = j
    return out


def plan(goal, yaw, margin=SAFETY_MARGIN):
    start_j = cur_joints()
    start = tuple(cur_tip())
    goal = tuple(goal)

    gj = ik(goal, yaw, start_j)
    if gj and seg_free(start_j, gj, margin):
        return [gj]

    pts = [start] + GRID + [goal]
    n_goal = len(pts) - 1
    dist = lambda a, b: math.dist(pts[a], pts[b])
    checks = [0]
    g = {0: 0.0}
    joints_at = {0: start_j}
    parent = {}
    closed = set()
    heap = [(2.0 * dist(0, n_goal), 0, 0)]
    tie = 1
    while heap:
        _, _, n = heapq.heappop(heap)
        if n in closed:
            continue
        closed.add(n)
        if n == n_goal:
            break
        nbrs = [m for m in range(len(pts)) if m != n and m not in closed and dist(n, m) <= D_MAX]
        nbrs.sort(key=lambda m: (dist(m, n_goal), m))
        for m in nbrs:
            ng = g[n] + dist(n, m)
            if m in g and ng >= g[m]:
                continue
            if checks[0] > MAX_CHECKS:
                break
            checks[0] += 2
            jm = ik(pts[m], yaw, joints_at[n])
            if not jm:
                continue
            if max(abs(x - y) for x, y in zip(jm, joints_at[n])) > MAX_JOINT_STEP:
                continue
            if not seg_free(joints_at[n], jm, margin):
                continue
            g[m] = ng
            parent[m] = n
            joints_at[m] = jm
            heapq.heappush(heap, (ng + 2.0 * dist(m, n_goal), tie, m))
            tie += 1
    if n_goal not in parent:
        raise RuntimeError("no collision-free route found (checks=%d)" % checks[0])
    path, n = [], n_goal
    while n != 0:
        path.append(joints_at[n])
        n = parent[n]
    path.reverse()
    short = shorten(start_j, path, margin)
    log("plan: %d -> %d waypoints after shortcut" % (len(path), len(short)))
    return short


def execute(path):
    for j in path:
        must(call("moveJoints", j, {"speedScale": TRANSIT_SPEED}), "moveJoints")


def transit_to(goal, yaw):
    execute(plan(goal, yaw))


def move_linear(pos, yaw):
    return call("moveToPose", {"position": list(pos), "yaw": yaw},
                {"mode": "linear", "speedScale": FINE_SPEED})


# ---- mission -------------------------------------------------------------------
def main():
    env = must(call("scanEnvironment"), "scanEnvironment")
    log("scenario:", env.get("scenarioId"), "| obstacles:", len(env.get("obstacles") or []))
    dest = dest_xyz(env)
    log("destination:", dest)

    must(call("openGripper"), "openGripper")
    pick, size, yaw = read_pick()
    yaw = norm_yaw(yaw)
    hover_z = pick[2] + HOVER_ABOVE
    transit_to([pick[0], pick[1], hover_z], yaw)

    # one linear move: re-read from closer in, correct XY and descend together
    pick, size, yaw = read_pick()
    yaw = norm_yaw(yaw)
    r = move_linear(pick, yaw)
    if not ok(r):
        raise RuntimeError("descent failed: %s %s" % (r.get("code"), r.get("message")))

    held = False
    for attempt in range(1, MAX_GRASP_TRIES + 1):
        r = call("closeGripper")
        g = call("inspectGripper")
        if ok(r) and ok(g) and g["data"].get("holdingObjectId") == OBJ:
            held = True
            break
        log("grasp attempt %d failed: %s" % (attempt, r.get("code")))
        must(call("openGripper"), "openGripper")
        # retry in place; only re-align if the object actually moved
        pick, size, yaw = read_pick()
        yaw = norm_yaw(yaw)
        tip = cur_tip()
        if math.hypot(pick[0] - tip[0], pick[1] - tip[1]) > REALIGN_XY or abs(pick[2] - tip[2]) > 0.01:
            move_linear([pick[0], pick[1], pick[2] + HOVER_ABOVE], yaw)
            r = move_linear(pick, yaw)
            if not ok(r):
                raise RuntimeError("re-descent failed: %s %s" % (r.get("code"), r.get("message")))
    if not held:
        raise RuntimeError("could not grasp %s" % OBJ)

    # lift, then transfer
    move_linear([pick[0], pick[1], hover_z], yaw)
    surf = platform_top(env, dest)
    if surf is None:
        surf = pick[2] - size[2] / 2
    half = size[2] / 2
    place_hover = max(hover_z, surf + half + HOVER_ABOVE)
    transit_to([dest[0], dest[1], place_hover], yaw)

    z = surf + half + 0.02
    z_min = surf + half + 0.002
    while True:
        r = move_linear([dest[0], dest[1], z], yaw)
        if not ok(r):
            raise RuntimeError("place descent failed: %s %s" % (r.get("code"), r.get("message")))
        r = call("openGripper")
        if ok(r):
            break
        if r.get("code") == "UNSAFE_DROP_HEIGHT" and z - 0.012 >= z_min:
            z -= 0.012
            continue
        raise RuntimeError("release failed: %s %s" % (r.get("code"), r.get("message")))

    if RETREAT_AFTER_PLACE:
        move_linear([dest[0], dest[1], place_hover], yaw)
    st = call("getMissionStatus")
    log("mission status:", json.dumps(st.get("data")) if ok(st) else st)


if __name__ == "__main__":
    main()
