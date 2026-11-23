Robot and frame:
- The arm's frame has its origin at the robot's base: +x points forward, +y to the robot's left, +z up.
- The arm's position is the point midway between the gripper's finger pads.

Table and reach:
- The table's top is at z = 0; pointing straight down, the fingertips touch it when z is about 2.
- Pointing straight down, the gripper reaches x from about 35 to 70 near y = 0, and from about 25 to 65 where y is 20 to 30 to either side; closer to the base or farther out, a move stops short of its target.

Gripper:
- Pointing straight down is roll 3.14 (or -3.14) and pitch 0; pointing down, yaw turns the gripper about the vertical, and at yaw 0 its fingers pinch along y.
- Open, the fingers are about 8 cm apart; a close shuts them until they meet or an object stops them.

Cameras:
{cameras}

Time and ending:
- clock.time is the time since the episode started, in seconds; the task has a time limit of {time_limit} seconds, and every action spends some of it.
- A positive change of clock.time makes the action last at least that long, at most {max_wait} seconds: once its moves are done, the robot holds still until then. 0 waits for nothing.
- The episode ends by itself as soon as the task is done.

Answer format:
- Every action lists all three parts with every quantity; write 0 for whatever should not change. For example, this action only lowers the gripper by 5 and closes it:
```json
{"arm": {"x": 0, "y": 0, "z": -5, "roll": 0, "pitch": 0, "yaw": 0}, "gripper": {"width": -1}, "clock": {"time": 0}}
```
