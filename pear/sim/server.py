from __future__ import annotations

import asyncio
import contextlib
import os
import queue
import socket
import threading
import time
import traceback
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from enum import Enum
from pathlib import Path
from typing import Any

import ray
from ray.actor import ActorHandle
from ray.exceptions import GetTimeoutError

from pear.sim.env import BaseEnv, EpisodeLost, StatefulEnv
from pear.sim.schemas import ServerContext
from pear.utils.ray_utils import ON_RAY_HEAD
from pear.utils.system_utils import host_pid


class ProcessState(Enum):
    """What a server's simulator process is to the server's calls."""

    UNAVAILABLE = "unavailable"  # starting, or ended (or ending) and to be started again
    IDLE = "idle"  # past its start, for a call or an episode to acquire
    IN_USE = "in use"  # a stateless call's or a stateful episode's


class Server:
    """A Ray actor that runs the simulator processes its env class sets up and lends them out: a stateless env's for one
    call at a time (rollout), a stateful env's for one episode each, from its open to its close."""

    ROLLOUT_ATTEMPT_N = 2  # a stateless call whose process ended or hung is made once more, in another process
    FIRST_START_ATTEMPT_N = 3  # a process that ends in its first start this many times in a row means a broken setup
    FAILED_EXIT_STATUS = 1  # the exit status of a server when a process's daemon failed: Ray starts it again
    LOG_FILE_NAME = "server.log"  # the server's own log, next to its processes'

    def __init__(self, env_class: type[BaseEnv], config: dict, gpu_ids: list[int] | None = None) -> None:
        self.env_class = env_class  # Ray passes it by its module and name: the family's packages are present here
        self.name = host_pid()  # the run's servers share a log_dir: host and pid name it
        self.log_dir = Path(str(config["log_dir"])) / self.name  # its own log and its processes'
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # the processes, their states and the episode of each stateful one in use: each process's daemon (a thread)
        # keeps it running (starts it, releases it once past its start and, once it ended and nothing uses it, starts it
        # again); the calls acquire idle ones and release them, or restart them; every change under state_condition
        resolved_gpus = list(gpu_ids) if gpu_ids is not None else [int(gpu) for gpu in ray.get_gpu_ids()]
        context = ServerContext(config, self.log_dir, resolved_gpus, self.log)
        self.processes, max_concurrent_start_n = env_class.setup_env(context)
        self.states = [ProcessState.UNAVAILABLE] * len(self.processes)
        self.episode_uids: list[str | None] = [None] * len(self.processes)
        # the affinity key currently loaded in each process (None: fresh/cold), and warm idle processes by key
        self.process_keys: list[str | None] = [None] * len(self.processes)
        self.warm_indices: dict[str, deque[int]] = {}
        # the episodes each process opened since its start, and how many one start hosts before it is started anew
        self.episode_ns = [0] * len(self.processes)
        self.episodes_per_process = env_class.episodes_per_process(config)
        self.idle_indices: queue.Queue[int] = queue.Queue()  # the processes found idle, for the calls to acquire
        self.state_condition = threading.Condition()  # a process's daemon waits on it until nothing uses the process
        self.start_permits = threading.Semaphore(max_concurrent_start_n)  # each held from a start to its ready message
        # each held through an open's request, when the family caps its opens (an open waiting for one has not started
        # its timeout)
        open_n = env_class.max_concurrent_open_n(config)
        self.open_permits = asyncio.Semaphore(open_n) if open_n is not None else contextlib.nullcontext()
        self.call_threads = ThreadPoolExecutor(max_workers=len(self.processes))  # the calls' blocking waits

        # a process dies with the thread that started it (die_with_parent): its daemon, which lives as long as the
        # server and resolves the process's first start
        first_starts = [Future() for _ in self.processes]
        for index, first_start in enumerate(first_starts):
            threading.Thread(target=self._daemon, args=(index, first_start), daemon=True).start()

        # the server is up once every process got past its first start (Ray answers no call before): one that ended in
        # it FIRST_START_ATTEMPT_N times in a row means a broken setup, with which the server's creation fails at once
        for first_start in as_completed(first_starts):
            first_start.result()
        self.log(f"started {len(self.processes)} processes on {socket.gethostname()}")

    def log(self, message: str) -> None:
        """Appends ``message`` to the server's log."""
        with (self.log_dir / self.LOG_FILE_NAME).open("a") as log_file:
            print(f"[{time.strftime('%H:%M:%S')}] {message}", file=log_file)

    def process_n(self) -> int:
        """Returns how many processes the server has: it takes one call or one episode at a time on each."""
        return len(self.processes)

    def node_id(self) -> str:
        """Returns the Ray node id hosting this server, so ServerPool can balance keys across machines and GPUs."""
        return ray.get_runtime_context().get_node_id()

    async def rollout(self, request: dict[str, Any]) -> bytes:
        """Returns an idle process's reply to a stateless env's ``request`` (a replay and one action) as the process
        pickled it."""
        # a replay needs nothing of a process that ended or hung: the call is made again in another
        for _ in range(self.ROLLOUT_ATTEMPT_N):
            index = await self._acquire(None)
            try:
                reply = await self._call(index, request, self.env_class.ROLLOUT_TIMEOUT_S)
            except EpisodeLost as exc:  # its process ended or hung: its daemon starts it again
                last_error = exc
                continue
            self._release(index)
            return reply

        raise RuntimeError(f"the simulator process failed {self.ROLLOUT_ATTEMPT_N} times in a row: {last_error}")

    async def open(self, uid: str, env_args: dict[str, Any]) -> bytes:
        """Returns an idle process's reply to the open of the episode ``uid`` of ``env_args`` as the process pickled it;
        the process keeps the episode until its close. When ``env_args`` has an affinity key and a warm idle process of
        that key is already loaded on this server, reuses it directly without waiting on ``open_permits``."""
        key = self.env_class.process_affinity_key(env_args)
        index = self._acquire_warm(uid, key) if key is not None else None
        if index is not None:
            self.episode_ns[index] += 1
            return await self._call(
                index, {"op": StatefulEnv.OPEN_OP, "env_args": env_args}, self.env_class.OPEN_TIMEOUT_S
            )

        index = await self._acquire(uid)
        with self.state_condition:
            self.process_keys[index] = key
        self.episode_ns[index] += 1
        async with self.open_permits:
            return await self._call(
                index, {"op": StatefulEnv.OPEN_OP, "env_args": env_args}, self.env_class.OPEN_TIMEOUT_S
            )

    async def step(self, uid: str, action: Any) -> bytes:
        """Returns the reply of the episode ``uid``'s process to ``action`` as the process pickled it."""
        index = self._index(uid)
        if index is None:  # its process ended, or the server started again since the open
            raise EpisodeLost(f"{self.name}: the episode {uid} is gone")

        return await self._call(index, {"op": StatefulEnv.STEP_OP, "action": action}, self.env_class.STEP_TIMEOUT_S)

    async def close(self, uid: str) -> bool:
        """Ends the episode ``uid``: its process closes it and takes the next episode while it hosted fewer than the
        family's episodes per process; else (or when a request of its episodes raised) it exits, and its daemon starts
        it again. Returns True if the process stayed warm under its affinity key."""
        index = self._index(uid)
        if index is None:  # (the episode was lost with its process)
            return False
        if self.episode_ns[index] >= self.episodes_per_process:
            self._restart(index)
            return False
        key = self.process_keys[index]
        keep_env = key is not None
        try:
            await self._call(
                index, {"op": StatefulEnv.CLOSE_OP, "keep_env": keep_env}, self.env_class.CLOSE_TIMEOUT_S
            )
        except EpisodeLost:  # it ended instead (after a failed request) or hung: its daemon starts it again
            return False
        with self.state_condition:
            self.episode_uids[index] = None
        if keep_env:
            self._release_warm(index, key)
            return True
        self._release(index)
        return False

    def evict_warm(self, key: str) -> None:
        """Restarts one idle warm process of ``key`` so its slot returns cold to ``idle_indices``."""
        with self.state_condition:
            bucket = self.warm_indices.get(key)
            while bucket:
                index = bucket.popleft()
                if self.states[index] == ProcessState.IDLE and self.process_keys[index] == key:
                    if not bucket:
                        del self.warm_indices[key]
                    break
            else:
                if bucket is not None:
                    del self.warm_indices[key]
                return
        self._restart(index)

    def _daemon(self, index: int, first_start: Future) -> None:
        """Keeps process ``index`` running for the server's life and resolves ``first_start`` with the outcome of its
        first start."""
        process = self.processes[index]
        try:
            # a start, then the wait for its end, again and again: a process is started anew each time it ended
            while True:
                with self.start_permits:
                    self.episode_ns[index] = 0
                    process.start()
                    try:
                        is_ready = process.wait_ready(self.env_class.START_TIMEOUT_S)
                    except TimeoutError:  # hung in its start: the process and this start permit would never come back
                        self.log(f"{process.name} hung in start {process.start_n}, killed")
                        process.wait_or_kill(0)
                        is_ready = False
                if is_ready:  # past its start: idle, for a call to acquire
                    self._release(index)
                if is_ready and not first_start.done():
                    first_start.set_result(None)

                # until it ended (in its start, at its episode's close, in a crash or killed) and nothing uses it
                process.wait_or_kill(None)
                with self.state_condition:
                    self.state_condition.wait_for(lambda: self.states[index] != ProcessState.IN_USE)
                    self.states[index] = ProcessState.UNAVAILABLE
                    self.process_keys[index] = None
                process.close()
                if process.poll() != 0:  # 0: its episode ended
                    self.log(f"{process.name} exited with {process.poll()} after start {process.start_n}")

                if not first_start.done() and process.start_n == self.FIRST_START_ATTEMPT_N:  # a broken setup
                    first_start.set_exception(
                        RuntimeError(
                            f"{self.name}: {process.name} ended in its start "
                            f"{self.FIRST_START_ATTEMPT_N} times in a row; see "
                            f"{process.log_path}"
                        )
                    )
                    return
        except BaseException:  # a failure of the daemon itself: the server ends, visibly, and Ray starts it again
            self.log(f"failed\n{traceback.format_exc()}")
            os._exit(self.FAILED_EXIT_STATUS)

    async def _acquire(self, uid: str | None) -> int:
        """Acquires an idle process (waiting for one past its start) for a stateless call, or for the episode ``uid``
        if one is given, and returns its index."""
        while True:
            index = await asyncio.get_running_loop().run_in_executor(self.call_threads, self.idle_indices.get)
            with self.state_condition:  # (a process may have ended since it was found idle)
                if self.states[index] == ProcessState.IDLE:
                    self.states[index], self.episode_uids[index] = ProcessState.IN_USE, uid
                    return index

    async def _call(self, index: int, request: dict[str, Any], timeout: float) -> bytes:
        """Returns process ``index``'s reply to ``request``; if the process ended or did not reply within ``timeout``
        (it is then killed), restarts it and raises EpisodeLost."""
        process, loop = self.processes[index], asyncio.get_running_loop()
        try:
            return await loop.run_in_executor(self.call_threads, process.call, request, timeout)
        except TimeoutError as exc:  # hung: killed at once
            error = exc
            await loop.run_in_executor(self.call_threads, process.wait_or_kill, 0)
        except (EOFError, OSError) as exc:  # it crashed, or it ended because its env could not go on (EpisodeLost)
            error = exc

        self._restart(index)
        raise EpisodeLost(f"{self.name} {process.name} after start {process.start_n}: {type(error).__name__}: {error}")

    def _acquire_warm(self, uid: str, key: str) -> int | None:
        """Acquires an idle warm process of ``key`` on this server, or None if none is live."""
        with self.state_condition:
            bucket = self.warm_indices.get(key)
            while bucket:
                index = bucket.popleft()
                if self.states[index] == ProcessState.IDLE and self.process_keys[index] == key:
                    if not bucket:
                        del self.warm_indices[key]
                    self.states[index], self.episode_uids[index] = ProcessState.IN_USE, uid
                    return index
            if bucket is not None:
                del self.warm_indices[key]
            return None

    def _release_warm(self, index: int, key: str) -> None:
        """Releases process ``index`` as idle while keeping it warm under affinity ``key``."""
        with self.state_condition:
            self.states[index] = ProcessState.IDLE
            self.warm_indices.setdefault(key, deque()).append(index)
            self.state_condition.notify_all()

    def _release(self, index: int) -> None:
        """Releases process ``index`` as idle (past its start, or after a stateless call) for the next call to
        acquire."""
        with self.state_condition:
            self.states[index] = ProcessState.IDLE
            self.state_condition.notify_all()  # its daemon, if it ended meanwhile
        self.idle_indices.put(index)

    def _restart(self, index: int) -> None:
        """Restarts process ``index``: closes its pipe, which ends it (one that crashed or was killed ended already),
        and leaves it unavailable until its daemon started it again."""
        self.processes[index].close()
        with self.state_condition:
            self.states[index], self.episode_uids[index], self.process_keys[index] = (
                ProcessState.UNAVAILABLE,
                None,
                None,
            )
            self.state_condition.notify_all()

    def _index(self, uid: str) -> int | None:
        """Returns the index of the process that has the episode ``uid``, None if none has it."""
        with self.state_condition:
            return self.episode_uids.index(uid) if uid in self.episode_uids else None


class ServerPool:
    """A Ray actor on the cluster's head machine that starts the run's servers of one env class and lends them to the
    agent loops: the driver creates it (start) and holds it for the run, and each agent-loop process's client finds it
    by its name (name_of)."""

    NAMESPACE = "pear"  # the Ray namespace of the pools' names
    # the pool's calls in progress at once: each acquire that waits for a free server is one, and Ray's default of 1000
    # could leave no room for the releases that end those waits
    MAX_CONCURRENCY = 100_000
    SERVER_MAX_RESTARTS = -1  # of a server by Ray: without a limit

    def __init__(self, env_class: type[BaseEnv], config: dict, server_n: int) -> None:
        # Ray starts a server that went away again, wherever it finds the resources
        server_base = ray.remote(Server)
        self.servers = [
            server_base.options(
                max_restarts=self.SERVER_MAX_RESTARTS, **env_class.server_resources(config, idx)
            ).remote(env_class, config, env_class.server_gpu_ids(config, idx))
            for idx in range(server_n)
        ]
        self.free_servers: asyncio.Queue[ActorHandle] = asyncio.Queue()
        # Affinity-keyed scheduling (used by acquire_for / release_for when the env sets process_affinity_key)
        self.max_per_key = env_class.max_processes_per_key(config)
        self.pool_cond = asyncio.Condition()
        self.server_order: dict[ActorHandle, int] = {server: idx for idx, server in enumerate(self.servers)}
        self.server_nodes: dict[ActorHandle, str] = {}
        self.cold_slots: dict[ActorHandle, int] = {server: 0 for server in self.servers}
        self.in_use_count: dict[ActorHandle, int] = {server: 0 for server in self.servers}
        self.key_counts: dict[str, dict[ActorHandle, int]] = {}
        self.warm_by_key: dict[str, deque[ActorHandle]] = {}
        self.warm_lru: deque[tuple[ActorHandle, str]] = deque()
        self.in_use_by_key: dict[str, int] = {}

    @classmethod
    def start(cls, env_class: type[BaseEnv], config: dict) -> ActorHandle:
        """Starts the pool of env_class's servers, as many as the env class counts on this cluster, and returns it once
        every server started."""
        # counted before any actor exists: a cluster that cannot hold the servers ends the start here, with the
        # family's reason
        server_n = env_class.server_n(config, ray.cluster_resources())

        pool_class = ray.remote(cls).options(
            name=cls.name_of(env_class),
            namespace=cls.NAMESPACE,
            num_cpus=0,
            resources=ON_RAY_HEAD,
            max_concurrency=cls.MAX_CONCURRENCY,
        )
        pool = pool_class.remote(env_class, config, server_n)

        try:
            ray.get(pool.fill.remote(), timeout=env_class.START_TIMEOUT_S)
        except GetTimeoutError as exc:  # a server never started: no machine offers its resources, or its processes hang
            raise RuntimeError(
                f"{env_class.__qualname__}'s servers did not start within "
                f"{env_class.START_TIMEOUT_S:.0f}s (SERVER_RESOURCES "
                f"{env_class.SERVER_RESOURCES})"
            ) from exc

        return pool  # for the caller to hold through the run: Ray ends an actor nobody holds a handle of

    async def fill(self) -> None:
        """Puts each server in the free list once per process it has, which the server answers once it is up, the
        servers in turn."""
        process_ns, node_ids = await asyncio.gather(
            asyncio.gather(*(server.process_n.remote() for server in self.servers)),
            asyncio.gather(*(server.node_id.remote() for server in self.servers)),
        )
        for server, process_n, node_id in zip(self.servers, process_ns, node_ids):
            self.server_nodes[server] = node_id
            self.cold_slots[server] = process_n
        # in turn, so that the calls spread over every server's GPU and machine: one server's processes first would
        # crowd a run that uses fewer than all of them onto a few GPUs, and one lost machine would take all its episodes
        for index in range(max(process_ns)):
            for server, process_n in zip(self.servers, process_ns):
                if index < process_n:
                    self.free_servers.put_nowait(server)

    async def acquire(self) -> ActorHandle:
        """Takes a free server off the free list (waiting for one) and returns it."""
        return await self.free_servers.get()

    async def release(self, server: ActorHandle) -> None:
        """Puts ``server`` back in the free list (on the pool's event loop, like every change of the list)."""
        self.free_servers.put_nowait(server)

    def _add_key_host(self, key: str, server: ActorHandle) -> None:
        hosts = self.key_counts.setdefault(key, {})
        hosts[server] = hosts.get(server, 0) + 1

    def _remove_key_host(self, key: str, server: ActorHandle) -> None:
        hosts = self.key_counts.get(key)
        if not hosts or server not in hosts:
            return
        remaining = hosts[server] - 1
        if remaining > 0:
            hosts[server] = remaining
        else:
            del hosts[server]
            if not hosts:
                del self.key_counts[key]

    def _pick_cold_server(self, key: str) -> ActorHandle | None:
        """Picks a server with a cold slot using spread-first + least-loaded placement across GPUs and machines."""
        candidates = [s for s, slots in self.cold_slots.items() if slots > 0]
        if not candidates:
            return None
        key_hosts = self.key_counts.get(key, {})
        node_key_load: dict[str, int] = {}
        for host, count in key_hosts.items():
            node = self.server_nodes[host]
            node_key_load[node] = node_key_load.get(node, 0) + count
        node_active_load: dict[str, int] = {}
        for host, count in self.in_use_count.items():
            node = self.server_nodes[host]
            node_active_load[node] = node_active_load.get(node, 0) + count
        return min(
            candidates,
            key=lambda s: (
                key_hosts.get(s, 0),
                node_key_load.get(self.server_nodes[s], 0),
                self.in_use_count[s],
                node_active_load.get(self.server_nodes[s], 0),
                -self.cold_slots[s],
                self.server_order[s],
            ),
        )

    async def acquire_for(self, key: str) -> ActorHandle:
        """Acquires a server for affinity ``key``, preferring a server already holding a warm idle process of ``key``
        (least active GPU first), then a cold slot placed spread-first across GPUs and machines, then LRU-evicting an
        idle warm process of another key (preferring a server not already holding ``key``); caps concurrent in-use
        episodes per key at ``max_per_key`` when set."""
        while True:
            evict: tuple[ActorHandle, str] | None = None
            async with self.pool_cond:
                while True:
                    under_cap = self.max_per_key is None or self.in_use_by_key.get(key, 0) < self.max_per_key
                    has_cold = any(slots > 0 for slots in self.cold_slots.values())
                    has_slot = bool(self.warm_by_key.get(key) or has_cold or self.warm_lru)
                    if under_cap and has_slot:
                        break
                    await self.pool_cond.wait()

                bucket = self.warm_by_key.get(key)
                if bucket:
                    server = min(bucket, key=lambda s: (self.in_use_count[s], self.server_order[s]))
                    bucket.remove(server)
                    if not bucket:
                        del self.warm_by_key[key]
                    self.warm_lru.remove((server, key))
                    self.in_use_count[server] += 1
                    self.in_use_by_key[key] = self.in_use_by_key.get(key, 0) + 1
                    return server

                server = self._pick_cold_server(key)
                if server is not None:
                    self.cold_slots[server] -= 1
                    self.in_use_count[server] += 1
                    self._add_key_host(key, server)
                    self.in_use_by_key[key] = self.in_use_by_key.get(key, 0) + 1
                    return server

                # LRU eviction: prefer the oldest idle warm process on a server that does not already hold ``key``
                key_hosts = self.key_counts.get(key, {})
                chosen = next((item for item in self.warm_lru if key_hosts.get(item[0], 0) == 0), self.warm_lru[0])
                self.warm_lru.remove(chosen)
                server, old_key = chosen
                old_bucket = self.warm_by_key[old_key]
                old_bucket.remove(server)
                if not old_bucket:
                    del self.warm_by_key[old_key]
                self._remove_key_host(old_key, server)
                self._add_key_host(key, server)
                self.in_use_count[server] += 1
                self.in_use_by_key[key] = self.in_use_by_key.get(key, 0) + 1
                evict = (server, old_key)

            # Evict outside the pool lock so other keys do not block on RPC
            server, old_key = evict
            try:
                await server.evict_warm.remote(old_key)
                return server
            except Exception:  # server died or restarting: drop slot and retry
                await self.release_for(server, key, kept_warm=False, alive=False)

    async def release_for(
        self, server: ActorHandle | None, key: str, kept_warm: bool = False, alive: bool = True
    ) -> None:
        """Releases an episode of affinity ``key``; puts ``server`` back into ``warm_by_key[key]`` if ``kept_warm``,
        into ``cold_slots`` if ``alive`` and cold, or drops the slot if ``not alive`` / ``server`` is None (dead)."""
        async with self.pool_cond:
            remaining = self.in_use_by_key[key] - 1
            if remaining > 0:
                self.in_use_by_key[key] = remaining
            else:
                del self.in_use_by_key[key]
            if server is not None:
                self.in_use_count[server] -= 1
                if alive and kept_warm:
                    self.warm_by_key.setdefault(key, deque()).append(server)
                    self.warm_lru.append((server, key))
                else:
                    self._remove_key_host(key, server)
                    if alive:
                        self.cold_slots[server] += 1
            self.pool_cond.notify_all()

    @staticmethod
    def name_of(env_class: type[BaseEnv]) -> str:
        return f"servers of {env_class.__qualname__}"
