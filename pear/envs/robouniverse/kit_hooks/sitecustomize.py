"""The render gate of a RoboUniverse simulator process, and its record of the robot's base pose.

On the path (PYTHONPATH) of the simulator process alone, so every interpreter of a task loads it at its start, the
Kit process a task spawns too, without touching the task's code. While the file RU_RENDER_GATE holds b"0", Kit's
renders (SimulationContext.render, Replicator's orchestrator.step) return at once and a camera keeps its last frame;
b"1" lets them run, and the first orchestrator step after skipped ones first renders RU_RENDER_FLUSH more times, which
clears RTX's temporal history of the frames it skipped. Counts land in RU_RENDER_GATE + ".counts" as "executed skipped".

Every render that runs writes the world pose of the robot's base, the prim named panda_link0 (a 4 x 4 matrix as USD
gives it: row vectors, its translation in the last row), to base_pose.json next to the gate file, once the stage holds
the robot: {"prims": [{"path": ..., "matrix": ...}, ...]} with every such prim not inside another, or {"error": ...}
when it could not be read.

Kit puts its own finder (OmniFinder) first on sys.meta_path when SimulationApp starts, and loads the extensions' modules
through it, so the gate wraps SimulationApp.__init__: once Kit is up it patches the targets already loaded and puts its
import hook back in front for the rest. functools.wraps keeps every wrapped function's signature: tasks inspect what
they call."""

import os

GATE = os.environ.get("RU_RENDER_GATE")
if GATE:
    import functools
    import importlib.abc
    import importlib.util
    import json
    import sys
    import traceback

    FLUSH = int(os.environ["RU_RENDER_FLUSH"])  # extra captures after skipped renders
    KIT_THREADS = int(os.environ.get("RU_KIT_THREADS", "4"))  # cap Kit/TBB/USD threads per proc
    BASE_POSE = os.path.join(os.path.dirname(GATE), "base_pose.json")
    BASE_LINK = "panda_link0"
    counts = [0, 0]
    skipped = [False]
    base_paths = []  # the base links' prim paths, once found

    def write_base_pose():
        """base_pose.json from the stage as it is now; nothing while no stage holds the robot."""
        try:
            import omni.usd
            from pxr import Usd, UsdGeom

            stage = omni.usd.get_context().get_stage()
            if stage is None:
                return
            if not base_paths:
                found = [str(prim.GetPath()) for prim in stage.Traverse() if prim.GetName() == BASE_LINK]
                base_paths.extend(p for p in found if not any(p.startswith(f"{q}/") for q in found))
                if not base_paths:
                    return
            prims = []
            for path in base_paths:
                transform = UsdGeom.Xformable(stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(
                    Usd.TimeCode.Default()
                )
                prims.append({"path": path, "matrix": [[float(transform[i][j]) for j in range(4)] for i in range(4)]})
            record = {"prims": prims}
        except Exception:  # the env raises it with the record
            record = {"error": traceback.format_exc()}
        with open(f"{BASE_POSE}.tmp", "w") as f:
            json.dump(record, f)
        os.replace(f"{BASE_POSE}.tmp", BASE_POSE)

    def gated(fn, flush):
        @functools.wraps(fn)  # keep the signature: generated tasks inspect what they call
        def wrapper(*args, **kwargs):
            with open(GATE, "rb") as f:
                state = f.read(1)
            run = state != b"0"
            counts[0 if run else 1] += 1
            with open(GATE + ".counts", "w") as f:
                f.write(f"{counts[0]} {counts[1]}\n")
            if not run:
                skipped[0] = True
                return None
            if flush and (skipped[0] or state == b"2"):
                if state == b"2":
                    with open(GATE, "wb") as f:
                        f.write(b"1")
                for _ in range(FLUSH):
                    fn(*args, **kwargs)
                skipped[0] = False
            result = fn(*args, **kwargs)
            write_base_pose()
            return result

        wrapper.ru_gated = True
        return wrapper

    def patch_simulation_context(module):
        module.SimulationContext.render = gated(module.SimulationContext.render, flush=False)

    def patch_orchestrator(module):
        module.step = gated(module.step, flush=True)

    LATE = {
        "isaacsim.core.api.simulation_context.simulation_context": patch_simulation_context,
        "omni.replicator.core.scripts.orchestrator": patch_orchestrator,
    }

    def patch_simulation_app(module):
        cls = module.SimulationApp
        if getattr(cls.__init__, "ru_gated", False):
            return
        init = cls.__init__

        @functools.wraps(init)
        def __init__(self, *args, **kwargs):
            # SimulationApp defaults limit_cpu_threads=32, which oversubscribes cores and worsens driver init latency
            # when dozens of Kit processes coexist on one node; cap it via RU_KIT_THREADS.
            if args:
                launch_config = dict(args[0]) if args[0] is not None else {}
                launch_config["limit_cpu_threads"] = min(
                    int(launch_config.get("limit_cpu_threads", KIT_THREADS)), KIT_THREADS
                )
                args = (launch_config, *args[1:])
            else:
                launch_config = dict(kwargs.get("launch_config") or {})
                launch_config["limit_cpu_threads"] = min(
                    int(launch_config.get("limit_cpu_threads", KIT_THREADS)), KIT_THREADS
                )
                kwargs["launch_config"] = launch_config
            init(self, *args, **kwargs)
            for name, patch in LATE.items():
                if name in sys.modules:
                    patch(sys.modules[name])
            sys.meta_path.remove(hook)
            sys.meta_path.insert(0, hook)

        __init__.ru_gated = True
        cls.__init__ = __init__

    TARGETS = {"simulation_app": patch_simulation_app, "isaacsim.simulation_app": patch_simulation_app, **LATE}

    class Hook(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name not in TARGETS:
                return None
            sys.meta_path.remove(self)
            try:
                spec = importlib.util.find_spec(name)
            finally:
                sys.meta_path.insert(0, self)
            if spec is None:
                return None
            exec_module = spec.loader.exec_module

            def exec_and_patch(module):
                exec_module(module)
                TARGETS[name](module)

            spec.loader.exec_module = exec_and_patch
            return spec

    hook = Hook()
    sys.meta_path.insert(0, hook)
