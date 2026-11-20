from types import SimpleNamespace

import numpy as np
import pytest

from pear.envs.libero import env as libero_env
from pear.envs.libero.env import LiberoEnv, StatefulLiberoEnv

STEP_BUDGET = 10  # the native actions of an episode of the suite here
UNIT_ACTION = np.eye(LiberoEnv.ACTION_DIM)[0]  # the native action a controller's step takes
INSTRUCTION = "put the left bowl on the plate"
# an episode's actions, in native steps: the last one runs into the step budget
ACTIONS = [{"steps": 3}, {"steps": 4}, {"steps": 6}]
SAMPLE_EVERY = 2  # the steps between two samples of the arm's sensor


class FakeObservable:
    """A robosuite observable: the arm's sensor, sampled every SAMPLE_EVERY steps of the scene, or at once when an
    observation is forced; the observation reads its last sample."""

    def __init__(self) -> None:
        # robosuite's sampling state, which a forced observation changes
        self._time_since_last_sample = 0
        self._sampled = False
        self._current_delay = 0.0
        self._current_observed_value = 0.0

    def update(self, value: float, force: bool) -> None:
        self._time_since_last_sample += 1
        if force or self._time_since_last_sample >= SAMPLE_EVERY:
            self._current_observed_value, self._time_since_last_sample, self._sampled = value, 0, True


class FakeScene:
    """A LIBERO scene: its arm's position the sum of the native actions it stepped, read through a sampled sensor; its
    frames rendered from it when an observation is forced (robosuite's force_update) and stale after a step, as under
    LiberoEnv._no_render."""

    def __init__(self) -> None:
        self.position = np.zeros(LiberoEnv.ACTION_DIM)
        self.frames = self.render()
        self.sensor = FakeObservable()
        self.sim = SimpleNamespace(render=None)  # what _no_render swaps
        self.env = SimpleNamespace(
            _observables={"arm": self.sensor}, _obs_cache={}, _get_observations=self.forced_observation
        )

    def render(self) -> dict[str, np.ndarray]:
        value = int(10 * self.position.sum()) % 256
        return {key: np.full((4, 4, 3), value, np.uint8) for key in LiberoEnv.OBSERVATION_KEY_BY_CAMERA.values()}

    def observation(self) -> dict[str, np.ndarray]:
        return {"proprio": np.array([self.sensor._current_observed_value]), **self.frames}

    def step(self, native_action: np.ndarray) -> tuple:
        self.position = self.position + native_action
        self.sensor.update(float(self.position.sum()), force=False)
        return self.observation(), 0.0, False, {}

    def forced_observation(self, force_update: bool) -> dict[str, np.ndarray]:
        assert force_update
        self.sensor.update(float(self.position.sum()), force=True)
        self.env._obs_cache["arm"] = self.sensor._current_observed_value
        self.frames = self.render()
        return self.observation()

    def close(self) -> None:
        return


class FakeController:
    """The motion controller of an action ``{"steps": n}``: n unit native steps within the budget left."""

    def __init__(self, scene: FakeScene, observation: dict, action: dict) -> None:
        self.scene, self.observation, self.action = scene, observation, action

    def move(self, budget: int) -> tuple:
        observation, actions = self.observation, []
        for _ in range(min(self.action["steps"], budget)):
            observation, _, _, _ = self.scene.step(UNIT_ACTION)
            actions.append(UNIT_ACTION.tolist())
        done = len(actions) == budget
        return observation, actions, [0.0] * len(actions), done, "budget" if done else "reached"

    @staticmethod
    def state(scene: FakeScene, observation: dict) -> dict:
        return {"arm": {"x": float(observation["proprio"][0])}}


@pytest.fixture
def fake_libero(monkeypatch):
    """LIBERO's simulator, scene and controller as fakes: the env classes' own code on them."""
    monkeypatch.setattr(libero_env, "MotionController", FakeController)
    monkeypatch.setattr(LiberoEnv, "MAX_STEP_N_BY_SUITE", {"libero_spatial": STEP_BUDGET})

    def built(env_class: type[LiberoEnv]) -> LiberoEnv:
        env = object.__new__(env_class)  # no rendering bound: the scene is the fake's
        env.suite, env.task_id, env.trial_id, env.scene, env._render_cache = "libero_spatial", 3, 7, None, {}

        def open_scene() -> dict[str, np.ndarray]:
            env.scene = FakeScene()
            return env.scene.forced_observation(force_update=True)  # the last stabilization step, rendered

        env._open_scene = open_scene
        env._benchmark = lambda: SimpleNamespace(get_task=lambda task_id: SimpleNamespace(language=INSTRUCTION))
        return env

    return built


def comparable(result: dict) -> dict:
    """A result with its frames as arrays."""
    images = None if result["images"] is None else [np.asarray(image) for image in result["images"]]
    return {**result, "images": images}


def test_a_live_episode_s_results_are_those_of_rebuilt_and_replayed_calls(fake_libero):
    stateless, stateful = fake_libero(LiberoEnv), fake_libero(StatefulLiberoEnv)
    history = []
    replayed = [stateless.rollout(history, None)]
    for action in ACTIONS:
        replayed.append(stateless.rollout(history, action))
        history += replayed[-1]["actions"]

    live = [stateful.open(), *(stateful.step(action) for action in ACTIONS)]

    assert len(live) == len(replayed) == 4
    for live_result, replayed_result in zip(live, replayed, strict=True):
        live_result, replayed_result = comparable(live_result), comparable(replayed_result)
        images = live_result.pop("images"), replayed_result.pop("images")
        assert live_result == replayed_result
        assert (images[0] is None) == (images[1] is None)
        if images[0] is not None:
            assert all(np.array_equal(live, replayed) for live, replayed in zip(*images, strict=True))
    # the open, two actions carried out, the last one cut by the budget: no frames once the episode is done
    assert [result["executed"] for result in replayed] == [0, 3, 4, 3]
    assert [result["outcome"] for result in replayed] == [None, "reached", "reached", "budget"]
    assert replayed[-1]["done"] and replayed[-1]["images"] is None
    # the frames are rotated 180 degrees: the instruction's left and right swapped to match them
    assert replayed[0]["instruction"] == "put the right bowl on the plate"
