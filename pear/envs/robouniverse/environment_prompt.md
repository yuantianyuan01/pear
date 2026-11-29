Robot and frame:
- The robot is a Franka Panda arm with a two-finger gripper. The arm's frame has its origin at the robot's base: +x points forward, away from the robot, +y to the robot's left, +z up. The directions the success conditions name are given in this frame.
- The arm's position is its tool point, midway between the fingertips: 10.34 cm from the hand along the direction the gripper points.
- An arm move goes in a straight line at up to {linear_speed} cm and {angular_speed} rad per second.

Gripper:
- Pointing straight down is roll 3.14 (or -3.14) and pitch 0; pointing down, yaw turns the gripper about the vertical, and at yaw 0 its fingers close along y.
- gripper.width is the opening between the fingers, from 0 (closed) to 8 cm (fully open). It is continuous: a change sets both fingers to the new opening, and a closing stops where an object stops the fingers.

Cameras:
- external: fixed, looking at the robot and the task's objects; where it stands differs between tasks.
- wrist: on the hand, moving with it, looking along the fingers.

Time and ending:
- clock.time is the time since the episode started, in seconds; the episode has a time limit of {time_limit} seconds, and every action spends some of it: its moves, its wait, and one more control step at its end.
- A positive change of clock.time makes the action last at least that long, at most {max_wait} seconds: once its moves are done, the robot holds still until then. 0 waits for nothing. An action's moves last at most {max_move} seconds; one that has not reached its target by then stops where it is.
- A change of episode.finish of 1 ends the episode at once, and the rest of that action is not carried out; 0 goes on. The episode also ends by itself when its time limit is used up.
- When the episode ends, what was recorded is checked once against the success conditions under TASK. Nothing is recorded after the end, so a condition that must hold over the episode's last moments must already hold over the last actions before it.

Answer format:
- Every action lists all four parts with every quantity; write 0 for whatever should not change. For example, this action only lowers the gripper by 5 and closes it fully:
```json
{"arm": {"x": 0, "y": 0, "z": -5, "roll": 0, "pitch": 0, "yaw": 0}, "gripper": {"width": -8}, "clock": {"time": 0}, "episode": {"finish": 0}}
```
