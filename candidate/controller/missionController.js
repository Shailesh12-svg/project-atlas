/**
 * ATLAS-6R mission controller (JS port of mission_controller.py, Level 1 + 2).
 * Dynamic: reads objects/destination/obstacles from the simulator, plans with a
 * weighted A* over a 3D waypoint grid validated by solveIK + checkCollision,
 * shortcuts the path, retries gripper slips in place, releases low.
 * Tool calls mirror the HTTP API used by the Python controller: tools[name](...args).
 */
const OBJ = 'EM-01';
const HOVER_ABOVE = 0.18;
const TRANSIT_SPEED = 1.0;
const FINE_SPEED = 0.8;
const SAFETY_MARGIN = 0.015;
const RETREAT_AFTER_PLACE = false;
const MAX_GRASP_TRIES = 4;
const REALIGN_XY = 0.008;
const N_READS = 5;
const RADII = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70];
const ANGLES_DEG = []; for (let a = -120; a <= 120; a += 15) ANGLES_DEG.push(a);
const HEIGHTS = [0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90];
const D_MAX = 0.26;
const MAX_JOINT_STEP = 1.6;
const MAX_CHECKS = 3000;

const dist3 = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
const mod = (a, n) => ((a % n) + n) % n;
const normYaw = (y) => mod(y + Math.PI / 4, Math.PI / 2) - Math.PI / 4;
const ok = (r) => !!r && r.ok === true;

class MinHeap {
  constructor() { this.a = []; }
  get size() { return this.a.length; }
  push(item) {
    const a = this.a; a.push(item);
    let i = a.length - 1;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (this._lt(a[i], a[p])) { [a[i], a[p]] = [a[p], a[i]]; i = p; } else break;
    }
  }
  pop() {
    const a = this.a; const top = a[0]; const last = a.pop();
    if (a.length) {
      a[0] = last; let i = 0;
      for (;;) {
        const l = 2 * i + 1, r = l + 1; let m = i;
        if (l < a.length && this._lt(a[l], a[m])) m = l;
        if (r < a.length && this._lt(a[r], a[m])) m = r;
        if (m === i) break;
        [a[i], a[m]] = [a[m], a[i]]; i = m;
      }
    }
    return top;
  }
  _lt(x, y) { return x[0] < y[0] || (x[0] === y[0] && x[1] < y[1]); }
}

const GRID = [];
for (const z of HEIGHTS) for (const r of RADII) for (const a of ANGLES_DEG) {
  const t = (a * Math.PI) / 180;
  GRID.push([r * Math.cos(t), r * Math.sin(t), z]);
}

export async function runMission(tools, context = {}) {
  const call = async (name, ...args) => {
    const fn = tools[name];
    if (typeof fn !== 'function') throw new Error(`tool not available: ${name}`);
    return await fn.apply(tools, args);
  };
  const must = (r, what) => {
    if (!ok(r)) throw new Error(`${what} failed: ${r && r.code} ${r && r.message}`);
    return r.data;
  };

  const vec3 = (v) => (Array.isArray(v) ? (v.length === 2 ? [...v, 0] : v.slice(0, 3)) : null);
  const destXyz = (env) => {
    const d = env.destination;
    if (d && typeof d === 'object' && !Array.isArray(d)) {
      for (const k of ['position', 'center', 'xyz']) { const p = vec3(d[k]); if (p) return p; }
    }
    const p = vec3(d); if (p) return p;
    throw new Error('cannot parse destination');
  };
  const platformTop = (env, xy) => {
    let plats = env.platforms || [];
    if (!Array.isArray(plats)) plats = Object.values(plats);
    for (const p of plats) {
      if (!p || typeof p !== 'object') continue;
      const pos = vec3(p.position || p.center), size = vec3(p.size);
      if (!pos || !size) continue;
      if (Math.abs(xy[0] - pos[0]) <= size[0] / 2 + 1e-6 && Math.abs(xy[1] - pos[1]) <= size[1] / 2 + 1e-6) {
        const top = pos[2] + size[2] / 2;
        if (top >= 0 && top <= 0.3) return top;
      }
    }
    return null;
  };

  const readPick = async () => {
    const ps = []; let last = null;
    for (let i = 0; i < N_READS; i++) { last = must(await call('getObjectPose', OBJ), 'getObjectPose'); ps.push(last.position); }
    const pos = [0, 1, 2].map((i) => ps.reduce((s, p) => s + p[i], 0) / ps.length);
    return { pos, size: last.size, yaw: last.yaw ?? 0 };
  };

  const curJoints = async () => {
    if (typeof tools.getJointPositions === 'function') {
      const d = must(await call('getJointPositions'), 'getJointPositions');
      return Array.isArray(d) ? d : (d.joints || d.jointPositions);
    }
    const s = must(await call('getRobotState'), 'getRobotState');
    return s.joints || s.jointPositions;
  };
  const curTip = async () => {
    if (typeof tools.getEndEffectorPose === 'function') return must(await call('getEndEffectorPose'), 'getEndEffectorPose').position;
    return must(await call('getRobotState'), 'getRobotState').endEffectorPose.position;
  };

  const ik = async (pos, yaw, seed) => {
    const r = await call('solveIK', { position: [...pos], yaw }, { seedJoints: seed });
    return ok(r) ? r.data.joints : null;
  };
  const segFree = async (a, b, margin) => {
    const r = await call('checkCollision', { fromJoints: a, toJoints: b }, { safetyMargin: margin });
    return ok(r) && !(r.data.colliding ?? true);
  };
  const shorten = async (startJ, path, margin) => {
    const pts = [startJ, ...path]; const out = []; let i = 0;
    while (i < pts.length - 1) {
      let j = pts.length - 1;
      while (j > i + 1 && !(await segFree(pts[i], pts[j], margin))) j--;
      out.push(pts[j]); i = j;
    }
    return out;
  };

  const plan = async (goal, yaw, margin = SAFETY_MARGIN) => {
    const startJ = await curJoints();
    const start = [...(await curTip())];
    goal = [...goal];
    const gj = await ik(goal, yaw, startJ);
    if (gj && (await segFree(startJ, gj, margin))) return [gj];

    const pts = [start, ...GRID, goal];
    const nGoal = pts.length - 1;
    const d = (a, b) => dist3(pts[a], pts[b]);
    let checks = 0;
    const g = new Map([[0, 0]]);
    const jointsAt = new Map([[0, startJ]]);
    const parent = new Map();
    const closed = new Set();
    const heap = new MinHeap();
    heap.push([2.0 * d(0, nGoal), 0, 0]);
    let tie = 1;
    while (heap.size) {
      const [, , n] = heap.pop();
      if (closed.has(n)) continue;
      closed.add(n);
      if (n === nGoal) break;
      const nbrs = [];
      for (let m = 0; m < pts.length; m++) if (m !== n && !closed.has(m) && d(n, m) <= D_MAX) nbrs.push(m);
      nbrs.sort((p, q) => d(p, nGoal) - d(q, nGoal) || p - q);
      for (const m of nbrs) {
        const ng = g.get(n) + d(n, m);
        if (g.has(m) && ng >= g.get(m)) continue;
        if (checks > MAX_CHECKS) break;
        checks += 2;
        const jm = await ik(pts[m], yaw, jointsAt.get(n));
        if (!jm) continue;
        const prev = jointsAt.get(n);
        if (Math.max(...jm.map((x, i) => Math.abs(x - prev[i]))) > MAX_JOINT_STEP) continue;
        if (!(await segFree(prev, jm, margin))) continue;
        g.set(m, ng); parent.set(m, n); jointsAt.set(m, jm);
        heap.push([ng + 2.0 * d(m, nGoal), tie++, m]);
      }
    }
    if (!parent.has(nGoal)) throw new Error(`no collision-free route found (checks=${checks})`);
    const path = []; let n = nGoal;
    while (n !== 0) { path.push(jointsAt.get(n)); n = parent.get(n); }
    path.reverse();
    return await shorten(startJ, path, margin);
  };

  const transitTo = async (goal, yaw) => {
    for (const j of await plan(goal, yaw)) must(await call('moveJoints', j, { speedScale: TRANSIT_SPEED }), 'moveJoints');
  };
  const moveLinear = (pos, yaw) => call('moveToPose', { position: [...pos], yaw }, { mode: 'linear', speedScale: FINE_SPEED });

  // ---- mission ----
  const env = must(await call('scanEnvironment'), 'scanEnvironment');
  const dest = destXyz(env);

  must(await call('openGripper'), 'openGripper');
  let { pos: pick, size, yaw } = await readPick();
  yaw = normYaw(yaw);
  const hoverZ = pick[2] + HOVER_ABOVE;
  await transitTo([pick[0], pick[1], hoverZ], yaw);

  ({ pos: pick, size, yaw } = await readPick());
  yaw = normYaw(yaw);
  let r = await moveLinear(pick, yaw);
  if (!ok(r)) throw new Error(`descent failed: ${r.code} ${r.message}`);

  let held = false;
  for (let attempt = 1; attempt <= MAX_GRASP_TRIES; attempt++) {
    r = await call('closeGripper');
    const gi = await call('inspectGripper');
    if (ok(r) && ok(gi) && gi.data.holdingObjectId === OBJ) { held = true; break; }
    must(await call('openGripper'), 'openGripper');
    ({ pos: pick, size, yaw } = await readPick());
    yaw = normYaw(yaw);
    const tip = await curTip();
    if (Math.hypot(pick[0] - tip[0], pick[1] - tip[1]) > REALIGN_XY || Math.abs(pick[2] - tip[2]) > 0.01) {
      await moveLinear([pick[0], pick[1], pick[2] + HOVER_ABOVE], yaw);
      r = await moveLinear(pick, yaw);
      if (!ok(r)) throw new Error(`re-descent failed: ${r.code} ${r.message}`);
    }
  }
  if (!held) throw new Error(`could not grasp ${OBJ}`);

  await moveLinear([pick[0], pick[1], hoverZ], yaw);
  let surf = platformTop(env, dest);
  if (surf === null) surf = pick[2] - size[2] / 2;
  const half = size[2] / 2;
  const placeHover = Math.max(hoverZ, surf + half + HOVER_ABOVE);
  await transitTo([dest[0], dest[1], placeHover], yaw);

  let z = surf + half + 0.02;
  const zMin = surf + half + 0.002;
  for (;;) {
    r = await moveLinear([dest[0], dest[1], z], yaw);
    if (!ok(r)) throw new Error(`place descent failed: ${r.code} ${r.message}`);
    r = await call('openGripper');
    if (ok(r)) break;
    if (r.code === 'UNSAFE_DROP_HEIGHT' && z - 0.012 >= zMin) { z -= 0.012; continue; }
    throw new Error(`release failed: ${r.code} ${r.message}`);
  }
  if (RETREAT_AFTER_PLACE) await moveLinear([dest[0], dest[1], placeHover], yaw);

  const st = await call('getMissionStatus');
  return {
    controller: 'astar-shortcut-js',
    scenarioId: env.scenarioId,
    seed: context.seed ?? env.seed,
    missionStatus: ok(st) ? st.data : st,
  };
}

export default runMission;
