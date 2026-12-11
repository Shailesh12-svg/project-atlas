# Level 1 Engineering Questionnaire (~3 minutes)

Save your brief answers to `candidate/notes/level-01-answers.md` and commit them with your Level 1 code and `assessment/results.json`. Two to four sentences per question is plenty.

1. **Language & Routing Approach**: Which language did you choose, and how does your controller dynamically plan collision-free 3D paths across `baseline`, `obstacle_barrier`, `obstacle_pillar_shifted`, and `obstacle_inner_block`?
2. **Physical Limits & Swept Collisions**: Which simulator rule (3D coordinates, swept link/carried-box collision, IK branch selection, grasp range, or safe release height) mattered most when designing your controller?
3. **Fault & Uncertainty Recovery**: How did you diagnose and handle `GRIPPER_SLIP_FAULT` and bounded sensor uncertainty in `soak_test_fault`?
4. **Custom Scenario & Verification**: What custom scenario did you add under `candidate/experiments/`, what obstacle layout could still break your solution, and name one detail you verified yourself instead of trusting an AI assistant on faith.


# Level 1 Engineering Answers

**1. Language & Routing Approach**
I used Python, talking to the simulator through the documented `POST /tool` API. The controller reads the destination, platforms and obstacles from `scanEnvironment()` and hardcodes no coordinates. For transfers it runs a weighted A* search over a 3D grid of waypoints (several radii, base angles and heights). Each edge is validated with `solveIK` (seeded from the previous joints) and a swept `checkCollision` with a small safety margin, and only a fully collision-free chain is executed. The simulator's own collision checker decides what is free, so the same code handles the wall, the tall pillar and the inner rack without scenario-specific detours.

**2. Physical Limits & Swept Collisions**
Swept collision checking including the carried box mattered most. A route that is free for the bare arm can fail once the 0.07 x 0.07 x 0.08 m box is held, so every transfer segment is checked in joint space exactly as it will be executed. IK branch selection came second: seeding `solveIK` with the previous joints and rejecting large joint jumps stops the arm flipping branches mid-route. Grasp range and release height are handled with the pose read at hover height and a release loop that lowers in small steps on `UNSAFE_DROP_HEIGHT`.

**3. Fault & Uncertainty Recovery**
After every `closeGripper()` I call `inspectGripper()` and require `holdingObjectId == "EM-01"`. If the close fails (including `GRIPPER_SLIP_FAULT`) or nothing is held, the controller calls `openGripper()`, lifts to the hover height, re-reads the module pose and retries, up to four times. For the bounded ±10 mm sensor noise I average five reads of `getObjectPose` and re-read once more from the hover height, so the descent uses the closest reading. I add no offsets of my own, so no extra XY bias is introduced.

**4. Custom Scenario & Verification**
My custom scenario is `candidate/experiments/custom_two_walls.json`: shifted stations, the 0.42 m central partition, and a second 0.60 m guard wall. My first placement of that guard wall, close to the straight line toward Station B, made the planner time out, so a tall obstacle right next to the destination approach can still break my solution. Other layouts that could break it are a narrow corridor between two obstacles (the grid may be too coarse), an obstacle over a station, and anything taller or more cluttered than the grid heights cover. Details I checked myself: I ran `baseline` twice and compared `simTime`, `pathLen`, `jointMove` and `cmds` to confirm determinism, and I found from the report that the real timeout was 60 s rather than the 120 s in the config.