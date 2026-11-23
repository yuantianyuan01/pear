# Adding a simulator suite

A simulator suite (a benchmark with its own simulator, tasks and success checks) enters PEAR as a **family**: env
classes under `pear/envs/<family>/` that `pear.envs.tool.EnvironmentTool` plays. The model reads the family's facts in
its system prompt, answers each turn with a JSON block that changes named quantities, and the family's controller turns
the answer into the suite's native actions in a simulator process.

The code is the small part. In the last integration (galaxea_dojo) almost every costly problem came after the unit tests
passed, and each was a fact about the suite nobody had written down: a lost camera, an instruction that contradicted its
success check, a time limit too short for the suite's own scripted policy, a renderer that needed a pinned library. So
the work is organised around one **suite sheet** that records what defines the suite, every cell with evidence, and a
sequence of **gates** that each fill part of it. A new session picks up from the sheet: what is filled is known, what is
empty is the next step.

## Contents

- [Rules](#rules)
- [The suite sheet](#the-suite-sheet)
- [Gates](#gates)
- [The family's code](#the-familys-code)
- [Pitfalls by sheet entry](#pitfalls-by-sheet-entry)

## Rules

- **Pin, then stop following.** Pin the suite's commit, its assets and its environment. Move the pin only when asked,
  or to take an upstream fix for a bug you hit; a move re-runs the gates for what it changed.
- **Evidence for every cell.** A file:line of the suite, a log line, a measured number or a frame. A cell copied from
  the suite's documentation is unverified; mark it so.
- **Compare with the previous pin.** Every changed cell (a camera fewer, another action space, other time limits) is a
  regression until shown otherwise: report it, do not absorb it.
- **Look at what you deliver.** Watch the episodes you record; open every page or video you hand over in a browser
  first.
- **Work in a worktree.** A job runs the code of its checkout, and its fault-tolerance restarts run whatever is on disk;
  never edit a checkout a job runs from. Hand over one patch on the main checkout's current tree, checked with
  `git apply --check`. Shared code (`pear/sim/`, `pear/envs/tool.py`, `pear/agent_loop/`, `pear/trainer/`,
  `pear/monitor/`, `scripts/start_ray_node.sh`) changes only when no job runs from the checkout.
- **Keep shared code generic.** `tests/test_layering_on_cpu.py` rejects a family's name in shared modules; a need the
  shared code does not meet becomes a hook of the env class with a default (see `cameras` in `pear/sim/env.py`).

## The suite sheet

What defines a simulator suite for PEAR. Suite-wide entries are written once; task entries once per task variant (a
task with its overrides: a mode, a subtask, a profile).

### Suite-wide

| Entry | What to record |
| --- | --- |
| Pin | commit; asset revisions and where they are stored; the path every machine of a job reads them from; the Python environment; GPU and driver; the native libraries a renderer or the physics loads |
| Robot and action | robot; the action modes the tasks accept; policy rate; native limits; the gripper (open/closed or continuous, its convention); the frame of every quantity and its signs; how a native rotation relates to the model's quantities |
| Physics | engine and step; whether a seed replays the same episode on one machine and across machines |
| Rendering | the renderer options; per option the step time, the GPU memory per process, and what it needs installed |
| Resources | per process: memory, open time, step time; processes per GPU; warm-up and kernel caches |

### Per task variant

| Entry | What to record |
| --- | --- |
| Identity | the task's ID, its overrides, its reset points, the seeds the pool takes |
| Variation | what a start randomizes (objects and their catalog's size, layout, goal, subtask) |
| Cameras | the cameras the task renders and the ones the model receives (by key), from a frame of each through our env class; resolution and pose; switches and their defaults |
| Instruction | its source and language, a sample; whether it states what the success check tests; whether doing exactly what it says can pass (rounding, omitted components, against the tolerances) |
| Ends | the success predicate with its tolerances; every immediate-failure rule; each start's time limit; how the suite rejects a start or flags a diverged simulation |
| Feasibility | the suite's scripted policy within the time limit: successes, failures, timeouts, give-ups; a scripted success through our controller |
| Verdict | in the pool; out, and why; or waiting, on what and on whom |

## Gates

Each gate fills part of the sheet. Do them in order; a task that fails a gate stays out of the pool until it passes.

1. **Pin and reach.** Fill *Pin*. Read the assets from a job's machine through the path it sees (a share mounted
   elsewhere there needs a link), and check that the asset revisions the suite locks exist where you pull them from.
2. **Read the contract.** Fill *Identity*, *Variation*, *Ends* and *Robot and action* from the suite's code with
   file:line references, and diff them against the previous pin. List everything the model needs to know that the
   instruction does not say.
3. **Run the suite's scripted policy.** Every variant, on the pinned checkout, about 16 worlds: count successes,
   failures, timeouts and give-ups. Where timeouts dominate, raise the limit and run again: steady progress through the
   task's stages means the limit is short; a policy that gives up or stalls in one stage means the policy, or the task,
   is broken. A variant nothing completes stays out.
4. **Watch.** Record a few scripted episodes per variant with every camera the task renders, and watch them: objects
   flung or sinking, contacts that should not happen, cameras that show nothing useful.
5. **Audit the instructions.** Set sampled instructions of every variant beside the success check: what is asked, what
   is tested, and whether doing exactly what is asked passes (compute it when rounding or rotations are involved).
   Check the direction words against the frame of our quantities.
6. **Write the family.** See [The family's code](#the-familys-code). Exit: the CPU tests and pre-commit pass, and the
   prompt-rendering fixture reads as intended.
7. **Through our interface.** For every variant, open an episode through the env class and record the cameras the
   model receives, the instruction, the time limit and one action's outcome (*Cameras* comes from this, not from the
   suite). Then: a scripted success in the model's action format through our controller; the negative checks (closing
   on nothing, passing over the object, pushing it off) reporting no success; every number of the prompt measured in
   the simulator; an invalid start, a diverged simulation and a timeout each ending as the ends table says.
8. **Through the servers.** The family's simulator processes end to end (warm-up, MPS, several processes, an episode
   through a process's pipe), once per renderer option. Fill *Rendering* and *Resources*, and set the timeouts and the
   processes per GPU from them.
9. **Screen with a model.** About 16 starts per task on a cluster through `pear.eval.embodied` (a copy of an eval script
   such as `examples/eval/eval_libero.sh`, `EPISODES` naming the screening's episodes): success, end reasons, lost
   episodes, turns and tokens per task. For a task near zero, replay a sample and classify the failures: would any
   model fail there (a wrong prompt fact, a missing failure rule, a controller that drops what it holds, a misfiring
   check)?
10. **Choose the pool and hand over.** Fix, screen again, and keep the tasks whose groups get both outcomes (GRPO with
    the DAPO filter learns nothing from a group of eight failures). Hand over the patch, the filled sheet, the
    regressions against the previous pin, and what the suite's maintainers should fix.

## The family's code

### Layout

```text
pear/envs/<family>/env.py                    # the env class(es)
pear/envs/<family>/controller.py             # the model's action -> native actions
pear/envs/<family>/environment_prompt.md     # the ENVIRONMENT facts
pear/envs/<family>/configs/tool_config.yaml  # the tool, naming the env class by its dotted path
pear/envs/<family>/configs/<episodes>.json   # the starts
tests/envs/test_<family>_env_on_cpu.py       # and _controller_on_cpu, _runtime_on_cpu, _in_sim
examples/eval/eval_<family>.sh
```

The tool config and the episode files name the env class by its dotted path; there is no registry. Keep the modules'
top-level imports to the standard library and numpy, and import the simulator inside methods: the trainer's driver, the
agent loop and the servers import them in the training's Python (`tests/test_first_imports_on_cpu.py`).

### The env class

Subclass `pear.sim.env.StatelessEnv` (every call rebuilds the scene and replays the episode's native actions: only a
fast, deterministic CPU simulator such as LIBERO) or `pear.sim.env.StatefulEnv` (one process holds the episode from
`open()` through `step(action)` to `close()`: a GPU simulator or a slow reset; a lost process is a lost episode).

| Name | What it is |
| --- | --- |
| `SCHEMA` | the parts and the quantities an action sets |
| `OUTCOMES` | how an action can end (reached, stopped, done, ...); any other outcome ends the run |
| `CAMERAS` | the frames' names in the order of a result's images (or override `cameras(result)`) |
| `ENVIRONMENT_PROMPT` | the ENVIRONMENT facts (or override `environment_prompt(result)`) |
| `LOG_KEYS` | extra result keys the call log records; every result carries them, the open's too |
| `SERVER_RESOURCES` | the Ray resources a server asks for, which place it on the family's machines |
| `START_TIMEOUT_S`, `ROLLOUT_TIMEOUT_S`, `OPEN_TIMEOUT_S`, `STEP_TIMEOUT_S` | a process's start; a stateless call; a stateful open and step |
| `setup_env(context)` | the simulator processes of a server, and how many may start at once |
| `task_name(env_args)` | the name metrics and the progress panel group by |

A result (`pear/sim/schemas.py`) carries `images`, `state`, `actions`, `rewards`, `done`, `executed`, `outcome` and
`instruction`. An episode succeeds when it is done and its rewards sum above zero (`pear/agent_loop/episode.py`): report
success as a positive reward on the call that ends it, and nothing else as one.

### Ends

Map every end the sheet's *Ends* lists to one row; the wrong row trains on the simulator's bugs.

| What happened | What the env does | What the framework does |
| --- | --- | --- |
| the task succeeded | `done` with a positive reward | a success |
| its time limit, or one of its failure rules | `done` with reward 0 | a failure, trained on |
| the suite rejected its own start or world | raise `InvalidStart` | the group is dropped, no retry |
| the simulation crashed or diverged | raise `EpisodeLost` | the trajectory runs again |
| a bug | let the exception propagate | the trajectory and its group fail, no retry |

`EpisodeLost` runs a stateful trajectory again in a new episode, up to `MAX_RESTARTS` times (a `TRAJECTORY_RESTART`
line each). `InvalidStart` fails it at once, since the same seed gives the same refusal: an `INVALID_START` line, and in
training `rollout/invalid_starts` counts the group. A failed trajectory fails its group: the replay buffer drops and
refills it (`training/rollout_failure/evicted_samples`), and validation counts it in `val-success/lost_episodes`. A
stateless server retries a call `ROLLOUT_ATTEMPT_N` times (`pear/sim/server.py`). Never report a rejected start or a
diverged simulation as a timeout or a failure.

### The prompt

`pear/envs/system_prompt.md` (filled by `pear.agent_loop.protocol.JsonBlockProtocol`) explains observations and
actions; everything specific to the family goes in its ENVIRONMENT facts, built after the open so they can depend on
the episode. State facts, never a strategy, and measure every number (gate 7):

- the frame of every quantity with its signs, and what each rotation does to the gripper
- the tool point the positions refer to; the fingers' closing axis, full opening and the hand's size; whether the width
  is continuous or open/closed only
- every camera the model receives: its axes in the image and where it sits relative to the tool point
- the workspace and the table's height
- the episode's limit and what spends it, and each turn how much is left
- the success and immediate-failure conditions the instruction does not state, and that the episode ends by itself

`tests/agent_loop/test_prompt_renderings_on_cpu.py` renders every family's first turn into
`tests/agent_loop/prompt_renderings/`; write yours with `PEAR_UPDATE_PROMPT_RENDERINGS=1` and read it.

### The controller

It turns one answer (target = current value + change) into native actions until the targets are reached, the robot is
blocked, a per-action cap runs out, or the episode ends, and says which. Start from `pear/envs/libero/controller.py`
and `pear/envs/galaxea_dojo/controller.py`, and match the suite's scripted policy where it has one. The episode's limit
is the suite's or the family's (LIBERO's `MAX_STEP_N_BY_SUITE`); the model is told it either way.

### Processes, machines, configs

- A server (`pear/sim/server.py`) starts the processes `setup_env` returns, each running the env class in the
  interpreter the family names (`pear/sim/process.py`, from a variable such as `LIBERO_PYTHON` or
  `GALAXEA_DOJO_PYTHON`). Pin every library whose kernels depend on the host, as the process pins
  `OPENBLAS_CORETYPE`.
- A GPU simulator gets machines of its own: a role in `scripts/start_ray_node.sh` that checks the family's paths and
  offers a Ray resource named after the family, which `SERVER_RESOURCES` names. For a stateless family,
  `python -m pear.sim.checker` runs one call outside the training.
- The tool config names `pear.envs.tool.EnvironmentTool` with the env class and the family's keys, and may cap the
  family's episodes (`response_budget`) and the thinking of each turn (`turn_think_cap` with `turn_answer_allowance`:
  `PearAgentLoop.THINK_CLOSE`); an episode file names the env class, the `data_source` key its metrics are split by,
  and the env arguments as lists or ranges (`pear/envs/libero/configs/libero_goal_val.json`). A task out of the pool is
  left out of the episode files, not deleted from the code.
- Metrics follow from the tool config's env classes; a one-arm family (an `arm` and a `gripper` part, as
  `ONE_ARM_PARTS` in `pear/monitor/behavior.py`) also gets the move outcomes. Decision frames are saved under the run's
  `frames/`, and a frame must be RGB or grayscale.
- A run may mix families: one tool per env class and the episode files of every family
  (`examples/models/qwen3_8_27b_pear/train/run_stage3.sh` with
  `examples/models/qwen3_8_27b_pear/train/libero_robodojo_tool_config.yaml`); `pear/trainer/config.py` refuses an
  episode file no tool plays.

### Tests

| Test | What a family adds or meets |
| --- | --- |
| `tests/envs/test_<family>_*_on_cpu.py` | the env with the simulator faked: ends, results, prompt, controller, runtime variables |
| `tests/envs/test_<family>_*_in_sim.py` | the same against the real simulator, skipped without its variables |
| `tests/agent_loop/test_prompt_renderings_on_cpu.py` | the rendering fixture |
| `tests/examples/test_recipe_dry_run_on_cpu.py`, `tests/recipe_dry_run.py` | the recipe's variables (`RECIPE_VARIABLES`) |
| `tests/monitor/test_behavior_on_cpu.py` | the family's outcomes |
| `tests/test_shipped_configs_on_cpu.py` | a `tool_config.yaml` and an episode file whose env args bind |
| `tests/test_layering_on_cpu.py`, `tests/test_first_imports_on_cpu.py` | no family name in shared code; modules import alone |
| `tests/docs/test_documents_on_cpu.py` | every path, variable and module a document names exists |

Run the CPU suite as `.github/workflows/ci.yml` does, and pre-commit. Add the family to the README's environment table
and to `examples/eval/README.md`.

## Pitfalls by sheet entry

What went wrong before, filed under the entry that would have caught it.

- **Pin.** The asset revisions galaxea_dojo locked were never pushed to its hub, and the hub's newer copy lacked fields
  the pinned code required. The assets lived on a share the cluster's machines mount under another path.
- **Rendering.** galaxea_dojo's RTX path tracing failed at every frame on the cluster's driver until its DLSS ray
  reconstruction library was pinned to an older release; RTX also takes 3.5-4.5 GB more GPU memory per process than
  Warp.
- **Cameras.** The galaxea_dojo upgrade left its Franka tasks one camera instead of two, and nobody compared. A
  wrist-camera switch built and posed the camera but never put its frame into the observation. Some tasks rendered
  close-up cameras the robot class did not map, so the model never got them.
- **Instruction.** galaxea_dojo's grip tasks told the model to move a held object while the gripper was empty and the
  check tested the gripper's pose. They dropped components under 2 cm against a 1 cm tolerance (14% of starts
  unsolvable when followed exactly), and stated a rotation's axis-angle components as if they were three rotations in
  turn (34% within tolerance read that way). Another instruction named a part fixed to the table as the one to move.
- **Ends.** An invalid world was reported as a timeout and trained on as a failure. Time limits differed per reset
  point (8 s against 32 s) while the prompt stated one, and one task rejected the reset point the others used. A
  success check counted an object 10 cm up as lifted and fired while the open gripper descended.
- **Feasibility.** galaxea_dojo's RoboDojo tasks flung objects off the table under the suite's own scripted policy, and
  its four cooking appliances were completed in 1 of 64 scripted episodes within their 180 s. Gate 3 finds such tasks
  before any training.
- **Robot and action.** 62 of 66 galaxea_dojo lifts dropped the object, and replaying the logged actions at the suite's
  own speed dropped them too: the cause was the grasp, not the controller. Replay before changing the controller. A
  gripper was open/closed only while the prompt implied a width. A staged start holding a 7 cm wide object read as
  open by its width, and the controller's first action opened it, dropping the object onto its goal for a success:
  take a start's gripper command from the suite's reset.
- **Prompt facts.** The galaxea_dojo prompt left out that most ARX tasks require both arms back at their origin, the
  failure rules, the camera geometry and the table's height; the model spent thousands of tokens a turn fitting pixels
  to coordinates. LIBERO's wrist camera sits 5.5 cm from the tool point, and without that fact the policy closed 4 to
  5 cm short. A drawer needed a side grasp the prompt gave no means to plan (finger axis, rotations). The step cap was
  never stated, and the model believed it had unlimited turns.
- **Resources.** Under a full engine queue a turn took about 4 minutes, so galaxea_dojo's 140-180 s starts (one turn
  a simulated second) ran for hours, held a third of the suite's sessions, and could outlast the sampler's staleness
  window. Tasks with no success from their first reset point got starts from the suite's staged reset points, with the
  same check and shorter limits. The response tokens bound an episode too: the model thought about 16,000 characters a
  turn, so a 160k-token budget ended a galaxea_dojo episode after 12 to 39 turns, 15 to 25 simulated seconds; every
  Toaster episode from its first reset point (140 s) ran out of tokens by 36 simulated seconds, and the pool dropped
  that start. A time limit is only a ceiling: the pool dropped the appliances' pre_serve starts (50-70 s) on the same
  grounds after 16 episodes, and Toaster's then finished in 9 and 20 turns and went back in.
- **Physics.** LIBERO's physics loaded two OpenBLAS copies whose kernels depended on the host, so replays diverged
  across machines until the processes pinned `OPENBLAS_CORETYPE`. galaxea_dojo's physics differs between two runs on
  one machine, so its replays cannot be checked exactly.
- **Delivery.** A progress page's videos were cropped, then squeezed three cameras into one strip, because nobody
  opened the page before sending the link.
