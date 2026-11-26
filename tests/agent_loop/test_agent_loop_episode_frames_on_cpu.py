import asyncio
import datetime
import io
import json
import logging
import pathlib
import types
import zipfile

import numpy as np
import pytest
from omegaconf import OmegaConf
from PIL import Image

from pear.agent_loop.agent_loop import PearAgentLoop
from pear.agent_loop.episode import Episode
from pear.envs.libero.env import LiberoEnv
from pear.envs.tool import EnvironmentTool
from pear.monitor.progress_tracker import ProgressTracker
from pear.sim.env import EpisodeLost
from verl.experimental.agent_loop.tool_agent_loop import AgentState, ToolAgentLoop

ENV_CLASS = "tests.FramedEnv"  # the env class of the row's tool, which its row selects
ENV_ARGS = {"suite": "libero_goal", "task_id": 3, "trial_id": 45}
ROW = {"uid": "the row's prompt group", "global_steps": 7, "session_id": 5}  # what verl passes with the row
STATE = {"arm": {"z": 25.9}}  # the robot's state in every observation
STILL_ARM = {"x": 0.0, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}
REACH = {"arm": {**STILL_ARM, "z": -15.9}, "gripper": {"width": 0.0}}  # the first turn's action
GRASP = {"arm": STILL_ARM, "gripper": {"width": -1.0}}  # the second's, which ends the episode
TEXTS = [
    "The bowl is below.</think>\n```json\n" + json.dumps(REACH) + "\n```",
    "Close the gripper.</think>\n```json\n" + json.dumps(GRASP) + "\n```",
]
# a one-arm family of LIBERO's two square cameras, and a two-arm one of three other cameras, frames 4:3
LIBERO_LIKE = types.SimpleNamespace(
    __name__="FramedEnv",
    task_name=lambda env_args: f"{env_args['suite']}/task_{env_args['task_id']}",
    SCHEMA=LiberoEnv.SCHEMA,
    OUTCOMES=("reached", "done"),
    CAMERAS=("agentview", "wrist"),
    FRAME_SIZE=(64, 64),
)
LIBERO_LIKE.cameras = lambda result: LIBERO_LIKE.CAMERAS  # (BaseEnv.cameras: every result's frames are CAMERAS)
# a frame of smooth gradients, as a camera's view of surfaces is
SMOOTH = Image.fromarray(
    np.stack([*np.meshgrid(np.arange(64), np.arange(64)), np.full((64, 64), 32)], axis=-1).astype(np.uint8) * 3
)
TWO_ARM = types.SimpleNamespace(
    __name__="GalaxeaDojoArxEnv",
    task_name=lambda env_args: env_args["task"],
    SCHEMA={"left_arm": ("x",), "right_arm": ("x",)},
    OUTCOMES=("reached", "done"),
    CAMERAS=("head", "left_wrist", "right_wrist"),
    FRAME_SIZE=(80, 60),
)
TWO_ARM.cameras = lambda result: TWO_ARM.CAMERAS


class FramedTool(EnvironmentTool):
    """An environment tool with EnvironmentTool's own observations (the state, then "[camera]" and the frame per camera
    of the env class's CAMERAS) of random frames, in an episode the model's first action moves and its second ends;
    with ``lost_steps``, that many first steps lose the episode (its trajectory starts over)."""

    def __init__(self, env_class: types.SimpleNamespace, lost_steps: int = 0) -> None:  # no client, no call log
        self.env_class, self.config, self.tool_schema = env_class, {}, None
        self.lost_steps = lost_steps
        self.frames: list[Image.Image] = []  # every frame it returned, in order
        self.draws = np.random.default_rng(0)

    def result(self, done: bool) -> dict:
        width, height = self.env_class.FRAME_SIZE
        images = [
            Image.fromarray(self.draws.integers(0, 256, (height, width, 3), dtype=np.uint8))
            for _ in self.env_class.CAMERAS
        ]
        self.frames.extend([] if done else images)
        return {
            "images": None if done else images,
            "state": None if done else STATE,
            "actions": [[0.0] * 7],
            "rewards": [float(done)],
            "done": done,
            "executed": 1,
            "outcome": "done" if done else "reached",
            "instruction": "pick up the bowl",
        }

    def system_prompt(self, result: dict) -> str:
        return f"Your task: {result['instruction']}"

    async def open(self, episode: Episode) -> tuple[list[dict], dict]:
        result = {**self.result(False), "actions": [], "rewards": [], "executed": 0, "outcome": None}
        return self._observation(result), result

    async def step(self, episode: Episode, action: dict) -> tuple[list[dict] | None, dict]:
        if self.lost_steps:
            self.lost_steps -= 1
            raise EpisodeLost("the process crashed")
        result = self.result(done=action == GRASP)
        return self._observation(result), result

    async def close(self, episode: Episode) -> None:
        return


class UnlabelledTool(FramedTool):
    """A tool whose observation puts its first frame before any camera's label."""

    async def open(self, episode: Episode) -> tuple[list[dict], dict]:
        content, result = await super().open(episode)
        return [content[2], *content[:2], *content[3:]], result


class RgbaTool(FramedTool):
    """A tool whose frames have an alpha channel, which JPEG cannot store."""

    def result(self, done: bool) -> dict:
        result = super().result(done)
        if result["images"] is not None:
            result["images"] = [image.convert("RGBA") for image in result["images"]]
        return result


class FramesHarness:
    """PearAgentLoop.run on verl's state machine without tokenizer or server: each generated turn the next of TEXTS, one
    token per character, its tool call the turn's json block; the observations enter the conversation as
    _resume_generating adds them, through _add_messages."""

    def __init__(self, monkeypatch, run_dir, tool: FramedTool, save: bool = True) -> None:
        monkeypatch.setenv("PEAR_LOG_TURNS", "0")  # the turn log of PEAR_LOG_DIR is not under test
        self.reports = []  # what the loop reported to the progress tracker of its launch
        monkeypatch.setattr(
            ProgressTracker, "report_trajectory", staticmethod(lambda run_dir, record: self.reports.append(record))
        )
        self.faults = []  # the faults that end the run, which the loop reported to the tracker of its launch
        monkeypatch.setattr(
            ProgressTracker, "report_fault", staticmethod(lambda run_dir, message: self.faults.append(message))
        )
        monkeypatch.setattr(ToolAgentLoop, "run", self.base_run)
        monkeypatch.setattr(ToolAgentLoop, "_handle_pending_state", self.build_prompt)
        monkeypatch.setattr(ToolAgentLoop, "_handle_generating_state", self.generate)
        self.texts = []

        self.loop = object.__new__(PearAgentLoop)
        self.loop.config = OmegaConf.create(
            {
                "run_dir": str(run_dir),
                "trajectory_dump": {"group_fraction": 0.0},
                "episode_frames": {"save": save},
                "loop_stop": False,
            }
        )
        self.loop.tools = {ENV_CLASS: tool}
        self.loop.response_length = 100_000
        self.loop.tokenizer = types.SimpleNamespace(decode=lambda token_ids: "".join(map(chr, token_ids)))
        self.loop.think_end_id = None
        self.loop.tool_parser = types.SimpleNamespace(THINK_END=None)  # a family that does not think
        self.loop._resume_generating = self.resume

    @staticmethod
    async def base_run(loop, sampling_params, **kwargs):
        """verl's state machine (ToolAgentLoop.run) over the loop's own states."""
        agent_data = types.SimpleNamespace(
            messages=[], metrics={}, extra_fields={}, response_mask=[], response_ids=[], tool_calls=[]
        )
        state = AgentState.PENDING
        while state != AgentState.TERMINATED:
            if state == AgentState.PENDING:
                state = await loop._handle_pending_state(agent_data, sampling_params)
            elif state == AgentState.GENERATING:
                state = await loop._handle_generating_state(agent_data, sampling_params)
            else:
                state = await loop._handle_processing_tools_state(agent_data)

        return types.SimpleNamespace(reward_score=None, extra_fields=agent_data.extra_fields, agent_data=agent_data)

    @staticmethod
    async def build_prompt(loop, agent_data, sampling_params) -> AgentState:
        agent_data.prompt_ids = []
        return AgentState.GENERATING

    async def generate(self, agent_data, sampling_params, ignore_termination=False) -> AgentState:
        text = self.texts.pop(0)
        # the replicas' weights at the turn's last token: a step's sync between the turns moves them on
        version = 6 + len(self.loop.turns)
        agent_data.extra_fields.setdefault("min_global_steps", version)
        agent_data.extra_fields["max_global_steps"] = version
        agent_data.response_ids = list(map(ord, text))
        agent_data.response_mask = agent_data.response_mask + [1] * len(agent_data.response_ids)
        block = text.partition("```json\n")[2].partition("\n```")[0]
        agent_data.tool_calls = [types.SimpleNamespace(arguments=block)]
        return AgentState.PROCESSING_TOOLS

    async def resume(self, agent_data, message: dict) -> AgentState:
        self.loop._add_messages(agent_data, message)
        return AgentState.GENERATING

    def run(self, validation: bool = False, env_args: dict = ENV_ARGS):
        """The row's trajectory (its first run's turns lost with its episode, when its tool loses one)."""
        self.texts = [TEXTS[0]] * self.loop.tools[ENV_CLASS].lost_steps + TEXTS

        async def run():
            self.loop.loop = asyncio.get_running_loop()  # verl's constructor takes the loop it runs on
            extra_info = {"tool_selection": [ENV_CLASS], "env": json.dumps(env_args)}
            return await self.loop.run({}, extra_info=extra_info, validation=validation, **ROW)

        return asyncio.run(run())


def frames_files(run_dir) -> list:
    return sorted(path for path in (run_dir / PearAgentLoop.FRAMES_DIR_NAME).rglob("*") if path.is_file())


def encoded(frame: Image.Image) -> bytes:
    """A frame as a frames file stores it."""
    buffer = io.BytesIO()
    frame.save(buffer, format=PearAgentLoop.FRAME_FORMAT, **PearAgentLoop.FRAME_OPTIONS)
    return buffer.getvalue()


@pytest.mark.parametrize(
    ("env_class", "env_args"),
    [(LIBERO_LIKE, ENV_ARGS), (TWO_ARM, {"task": "Robodojo-StackBowls-v0", "reset_point": "eval_layout", "seed": 3})],
    ids=["libero-like", "three cameras"],
)
@pytest.mark.parametrize("validation", [False, True])
def test_an_episode_s_frames_are_one_file_turn_by_turn_with_their_cameras_as_the_model_saw_them(
    monkeypatch, tmp_path, caplog, env_class, env_args, validation
):
    tool = FramedTool(env_class)
    harness = FramesHarness(monkeypatch, tmp_path, tool)

    with caplog.at_level(logging.WARNING):
        output = harness.run(validation, env_args)

    # one file, named by the episode's uid, in the directory of the UTC hour it ended in
    [path] = frames_files(tmp_path)
    with zipfile.ZipFile(path) as archive:
        episode = json.loads(archive.read("episode.json"))
        frames = {name: archive.read(name) for name in archive.namelist() if name != "episode.json"}
    ended = datetime.datetime.fromisoformat(episode.pop("ended_at"))
    assert path.relative_to(tmp_path).parts == (
        "frames",
        ended.astimezone(datetime.timezone.utc).strftime("%Y%m%dT%HZ"),
        f"{output.extra_fields['episode']['uid']}.zip",
    )
    cameras = list(env_class.CAMERAS)
    assert episode == {
        "episode_uid": output.extra_fields["episode"]["uid"],
        "uid": ROW["uid"],
        "session_id": ROW["session_id"],
        "step": ROW["global_steps"],
        # the replicas' weights at the episode's first and last token
        "min_policy_version": 6,
        "max_policy_version": 7,
        "validation": validation,
        "env_class": env_class.__name__,
        "task": env_class.task_name(env_args),
        "env": env_args,
        "success": True,
        "end_reason": "env",
        # the initial observation, then the one after the first action: the second ended the episode
        "turns": [
            {"turn": turn, "cameras": cameras, "files": [f"{turn:03d}_{camera}.jpg" for camera in cameras]}
            for turn in range(2)
        ],
    }
    # every frame the model read, in the order it read them, at its size and close to it (JPEG q90, 4:4:4)
    names = [name for turn in episode["turns"] for name in turn["files"]]
    assert sorted(frames) == sorted(names)
    assert [frames[name] for name in names] == [encoded(frame) for frame in tool.frames]
    decoded = [np.asarray(Image.open(io.BytesIO(frames[name])), dtype=np.int16) for name in names]
    originals = [np.asarray(frame, dtype=np.int16) for frame in tool.frames]
    assert [frame.shape for frame in decoded] == [frame.shape for frame in originals]
    smooth = np.asarray(Image.open(io.BytesIO(encoded(SMOOTH))), dtype=np.int16)
    assert np.abs(smooth - np.asarray(SMOOTH, dtype=np.int16)).mean() < 1.0  # a camera frame's smooth surfaces
    # no copy: the frames the file was written from are the conversation's own
    assert [
        block["image"] for blocks in harness.loop.observations for block in blocks if block["type"] == "image"
    ] == output.agent_data.image_data
    assert all(kept is returned for kept, returned in zip(output.agent_data.image_data, tool.frames, strict=True))
    # a training episode's record counts it among the step's saved ones
    assert [report["frames"] for report in harness.reports] == ([] if validation else ["saved"])
    # the episode's record pairs it with its frames file, a resumed run's re-run of the session included: the same
    # session and episode uid, the policy versions and the end
    # (logging keeps a lone dict argument as the record's args)
    [end] = [record.args for record in caplog.records if record.getMessage().startswith("EPISODE_END")]
    paired = ("session_id", "episode_uid", "min_policy_version", "max_policy_version")
    assert [end[key] for key in paired] == [episode[key] for key in paired]
    assert datetime.datetime.fromisoformat(end["ended_at"]) == ended
    assert harness.faults == []


def test_an_episode_s_turn_log_names_its_env_class_and_task(monkeypatch, tmp_path):
    # by which a reader of a run of several families (the dashboard) lists the episode and finds its replay
    harness = FramesHarness(monkeypatch, tmp_path, FramedTool(TWO_ARM), save=False)
    monkeypatch.setenv("PEAR_LOG_TURNS", "1")
    monkeypatch.setenv("PEAR_LOG_DIR", str(tmp_path))
    env_args = {"task": "Robodojo-StackBowls-v0", "reset_point": "eval_layout", "seed": 3}

    harness.run(env_args=env_args)

    [log] = tmp_path.glob("turns_*.jsonl")
    lines = [json.loads(line) for line in log.read_text().splitlines()]
    assert [(line["env_class"], line["task"], line["env"], line["turn"]) for line in lines] == [
        ("GalaxeaDojoArxEnv", "Robodojo-StackBowls-v0", env_args, turn) for turn in range(2)
    ]


def test_without_the_frames_files_nothing_is_written(monkeypatch, tmp_path):
    harness = FramesHarness(monkeypatch, tmp_path, FramedTool(LIBERO_LIKE), save=False)

    harness.run()

    assert list(tmp_path.iterdir()) == []
    assert [report["frames"] for report in harness.reports] == ["off"]


def test_a_frames_file_the_storage_refuses_is_logged_and_counted_and_the_episode_goes_on(monkeypatch, tmp_path, caplog):
    (tmp_path / PearAgentLoop.FRAMES_DIR_NAME).write_text("a file where the frames' directory goes")
    harness = FramesHarness(monkeypatch, tmp_path, FramedTool(LIBERO_LIKE))

    with caplog.at_level(logging.ERROR):
        output = harness.run()

    assert output.reward_score == 1.0  # the episode's outcome stands
    [report] = harness.reports
    assert report["frames"] == "failed"  # rollout/frames_write_failures of its step
    [failure] = [record for record in caplog.records if "FRAMES_WRITE_FAILED" in record.getMessage()]
    assert failure.levelno == logging.ERROR
    assert f"episode_uid={output.extra_fields['episode']['uid']}" in failure.getMessage()


def test_a_frame_without_its_camera_s_label_is_the_code_s_error_and_ends_the_run(monkeypatch, tmp_path):
    harness = FramesHarness(monkeypatch, tmp_path, UnlabelledTool(LIBERO_LIKE))

    with pytest.raises(ValueError, match=r"turn 0's frame 0 follows no \[camera\] label"):
        harness.run()

    assert not (tmp_path / PearAgentLoop.FRAMES_DIR_NAME).exists()
    assert harness.reports == []
    [fault] = harness.faults  # every episode would hit it: the trainer raises it at its next sample
    assert "the frames file of episode" in fault and "follows no [camera] label" in fault


def test_a_frame_the_encoder_refuses_is_the_code_s_error_not_the_storage_s_and_ends_the_run(monkeypatch, tmp_path):
    harness = FramesHarness(monkeypatch, tmp_path, RgbaTool(LIBERO_LIKE))

    # PIL's OSError, which is no storage's refusal: not logged and counted as a write that failed
    with pytest.raises(OSError, match="cannot write mode RGBA as JPEG"):
        harness.run()

    assert not (tmp_path / PearAgentLoop.FRAMES_DIR_NAME).exists()
    assert harness.reports == []
    [fault] = harness.faults
    assert "cannot write mode RGBA as JPEG" in fault


def test_observations_that_are_not_the_turns_one_each_end_the_run(monkeypatch, tmp_path):
    harness = FramesHarness(monkeypatch, tmp_path, FramedTool(LIBERO_LIKE))

    async def resume_twice(agent_data, message: dict) -> AgentState:  # an observation added twice for one turn
        harness.loop._add_messages(agent_data, message, message)
        return AgentState.GENERATING

    harness.loop._resume_generating = resume_twice

    with pytest.raises(AssertionError, match="3 observations for 2 turns"):
        harness.run()

    assert not (tmp_path / PearAgentLoop.FRAMES_DIR_NAME).exists()
    [fault] = harness.faults
    assert "3 observations for 2 turns" in fault


def test_a_trajectory_restarted_mid_way_keeps_the_frames_of_its_last_episode_alone(monkeypatch, tmp_path):
    tool = FramedTool(LIBERO_LIKE, lost_steps=1)  # the first episode is lost at its first action
    harness = FramesHarness(monkeypatch, tmp_path, tool)

    output = harness.run()

    [path] = frames_files(tmp_path)
    assert path.stem == output.extra_fields["episode"]["uid"]
    with zipfile.ZipFile(path) as archive:
        names = [name for turn in json.loads(archive.read("episode.json"))["turns"] for name in turn["files"]]
        frames = [archive.read(name) for name in names]
    # the lost episode's first observation came first; the file holds the last episode's two
    assert len(tool.frames) == 3 * len(LIBERO_LIKE.CAMERAS)
    assert frames == [encoded(frame) for frame in tool.frames[len(LIBERO_LIKE.CAMERAS) :]]


class NoVideoTool(FramedTool):
    """A tool whose steps' results carry the video key without a video (None)."""

    async def step(self, episode: Episode, action: dict) -> tuple[list[dict] | None, dict]:
        content, result = await super().step(episode, action)
        return content, {**result, "video": None}


class VideoTool(FramedTool):
    """A tool of a family whose steps record their control steps' frames: each step's result carries its call's video
    (mp4 bytes, here a distinct stand-in per call), its open's none."""

    def __init__(self, env_class: types.SimpleNamespace, video=None) -> None:
        super().__init__(env_class)
        self.videos: list[bytes] = []  # every step's video, in order
        self.video = video  # a step's video in place of the stand-ins

    async def step(self, episode: Episode, action: dict) -> tuple[list[dict] | None, dict]:
        content, result = await super().step(episode, action)
        video = self.video if self.video is not None else b"\x00\x00\x00\x18ftypmp42" + bytes([len(self.videos)]) * 64
        self.videos.append(video)
        return content, {**result, "video": video}


def test_a_step_s_video_goes_into_the_frames_file_under_the_turn_whose_action_made_it(monkeypatch, tmp_path):
    tool = VideoTool(TWO_ARM)
    harness = FramesHarness(monkeypatch, tmp_path, tool)

    harness.run(env_args={"task": "Manipulate-v0", "reset_point": "pre_grasp", "seed": 3})

    [path] = frames_files(tmp_path)
    with zipfile.ZipFile(path) as archive:
        episode = json.loads(archive.read("episode.json"))
        names = archive.namelist()
        videos = [archive.read(f"{turn:03d}_video.mp4") for turn in range(2)]
    # turn k's video is the call its action made: the first action's, then the second's (which ended the episode)
    assert [turn["video"] for turn in episode["turns"]] == ["000_video.mp4", "001_video.mp4"]
    assert videos == tool.videos
    assert sorted(names) == sorted(
        ["episode.json", "000_video.mp4", "001_video.mp4"]
        + [name for turn in episode["turns"] for name in turn["files"]]
    )
    # the videos are the frames file's alone: no observation carries them (the conversation's), no turn record (the
    # dump's, the turn log's)
    assert all(block["type"] in ("text", "image") for blocks in harness.loop.observations for block in blocks)
    assert all("video" not in turn for turn in harness.loop.turns)
    assert harness.faults == []


def test_a_turn_whose_action_made_no_call_has_no_video(monkeypatch, tmp_path):
    tool = VideoTool(LIBERO_LIKE)
    harness = FramesHarness(monkeypatch, tmp_path, tool)

    harness.run()
    harness.loop.turn_videos.pop(1)  # as a turn ended by a loop or a parse failure: its action made no call
    harness.loop._write_frames(str(tmp_path / "again.zip"), {"episode_uid": "again", "env_class": "FramedEnv"})

    with zipfile.ZipFile(tmp_path / "again.zip") as archive:
        episode = json.loads(archive.read("episode.json"))
        names = archive.namelist()
    assert [("video" in turn) for turn in episode["turns"]] == [True, False]
    assert "001_video.mp4" not in names


def test_a_step_video_that_is_not_mp4_bytes_is_the_family_s_error(monkeypatch, tmp_path):
    harness = FramesHarness(monkeypatch, tmp_path, VideoTool(LIBERO_LIKE, video="not bytes"))

    with pytest.raises(TypeError, match="not mp4 bytes"):
        harness.run()


def test_a_step_whose_video_is_none_has_none_in_the_frames_file(monkeypatch, tmp_path):
    # galaxea_dojo's call whose first control step ended the episode: no frame of its own scene to record
    harness = FramesHarness(monkeypatch, tmp_path, NoVideoTool(LIBERO_LIKE))

    harness.run()

    [path] = frames_files(tmp_path)
    with zipfile.ZipFile(path) as archive:
        episode = json.loads(archive.read("episode.json"))
        names = archive.namelist()
    assert [("video" in turn) for turn in episode["turns"]] == [False, False]
    assert not [name for name in names if name.endswith(".mp4")]
    assert harness.faults == []


def test_a_real_step_video_is_stored_byte_for_byte(monkeypatch, tmp_path):
    # an H.264 MP4 as galaxea_dojo's CallVideo encodes it (a real call's, 38 KB, kept beside this test)
    video = (pathlib.Path(__file__).parent / "data" / "galaxea_call_video.mp4").read_bytes()
    tool = VideoTool(TWO_ARM, video=video)
    harness = FramesHarness(monkeypatch, tmp_path, tool)

    harness.run(env_args={"task": "Manipulate-v0", "reset_point": "pre_grasp", "seed": 3})

    [path] = frames_files(tmp_path)
    with zipfile.ZipFile(path) as archive:
        assert archive.read("000_video.mp4") == video
        assert archive.read("001_video.mp4") == video
