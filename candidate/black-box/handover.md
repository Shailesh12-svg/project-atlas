# ATLAS-6R Handover (as of 2026-12-11)
Source of truth: `handover.json` (query with `node store.js summary|verified|false|actions|files|search <text>`).

## TRUE (checked against packages/robot-model/index.js or a raw record)
- speedScale range **[0.05, 1.0]**, default 0.7. **1.0 is allowed.**
- Every move costs **+0.15 s** overhead -> fewer moves = faster.
- Grasp: radius 0.032 m XY, 0.028 m Z, TCP within ~20 deg of down. dTool 0.14 m.
- Barrier `baffle_main` is **0.42 m** (MC-412). Station B +40 mm Y. Sensor noise <= 12 mm.
- Gripper slip (`GRIPPER_SLIP_FAULT`) is real: openGripper() then closeGripper() recovers (REC-06).
- Pass `seedJoints` to solveIK to avoid J4/J6 flips (REC-03).
- Release <= 45 mm above surface (01, from simulation-engine; recheck).

## FALSE / OUTDATED - do not repeat
| Claim | Verdict | Truth |
|---|---|---|
| speedScale max 0.80 (REC-02, 05) | FALSE | Max 1.0; REC-02 was never source-verified |
| Barrier 0.28 m / z=0.36 always clears (01) | OUTDATED | 0.42 m now; custom_two_walls has 0.60 m. Compute from obstacles |
| Grasp failure = bad IK, rewrite kinematics (05) | MISDIAGNOSED | dXY 9.4 mm fine; it was a gripper slip (REC-06) |

## Next engineer
1. Verify/implement slip retry in `candidate/controller/missionController.js` (only file to edit).
2. Seed IK, compute clearance at runtime, descend before release, use speedScale up to 1.0.
3. Optimize command count / joint movement; re-run benchmark vs `baseline_metrics.json`.
4. Never edit `packages/` or `scenarios/public/`.
