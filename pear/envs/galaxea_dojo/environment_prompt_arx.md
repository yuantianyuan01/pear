Robot and frame:
- left_arm and right_arm share one frame. The origin is midway between the two arms' bases, at the height they are mounted at; +x points forward, +y to the robot's left, +z up.
- left_arm works on the +y side, right_arm on the -y side.

Gripper orientation:
- Both grippers start pointing forward (roll -1.57, pitch 0, yaw 1.57), with the arms folded: move a gripper forward before lowering it.
- To grasp from above, first turn the gripper to point down: from the start, a roll change of +1.57 points it straight down.
- Pointing down, yaw turns the gripper about the vertical: at yaw 1.57 its fingers sit on its left and right and pinch along y; at yaw 0 they sit in front and behind and pinch along x.
- Open, the fingers are about 9 cm apart; a close shuts them until they meet or an object stops them.

Cameras:
{cameras}

Time and ending:
- clock.time is the time since the episode started, in seconds; the task has a time limit of {time_limit} seconds, and every action spends some of it.
- A positive change of clock.time makes the action last at least that long, at most {max_wait} seconds: once its moves are done, the robot holds still until then. 0 waits for nothing.
- The episode ends by itself as soon as the task is done.

Answer format:
- Every action lists all five parts with every quantity; write 0 for whatever should not change. For example, this action only lowers the right gripper by 5 and closes it:
```json
{"left_arm": {"x": 0, "y": 0, "z": 0, "roll": 0, "pitch": 0, "yaw": 0}, "right_arm": {"x": 0, "y": 0, "z": -5, "roll": 0, "pitch": 0, "yaw": 0}, "left_gripper": {"width": 0}, "right_gripper": {"width": -1}, "clock": {"time": 0}}
```
