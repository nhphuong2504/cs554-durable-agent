"""Launch and control a local cluster of OS processes (demo, tests, experiments).

Coordinator, tool service and every worker run as separate processes, so a
worker can be crashed with SIGKILL or frozen with SIGSTOP exactly like a
machine that loses power or stalls.
"""

from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import time

import httpx


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Cluster:
    def __init__(self, workdir: str, *, n_workers: int = 3, heartbeat_timeout: float = 2.0,
                 heartbeat_interval: float = 0.5, tool_latency: float = 0.0, llm_latency: float = 0.0,
                 mode: str = "durable", fencing: bool = True, checkpoint_every: int = 5,
                 capacity: int = 2, synchronous: str = "FULL", fullfsync: bool = False):
        self.workdir = workdir
        self.n_workers = n_workers
        self.heartbeat_timeout = heartbeat_timeout
        self.heartbeat_interval = heartbeat_interval
        self.tool_latency = tool_latency
        self.llm_latency = llm_latency
        self.mode = mode
        self.fencing = fencing
        self.checkpoint_every = checkpoint_every
        self.capacity = capacity
        self.synchronous = synchronous
        self.fullfsync = fullfsync
        self.procs: dict[str, subprocess.Popen] = {}
        self._logs: list = []
        os.makedirs(workdir, exist_ok=True)

    # -- processes ------------------------------------------------------------
    def _spawn(self, name: str, *args: str) -> subprocess.Popen:
        out = open(os.path.join(self.workdir, f"{name}.log"), "ab")
        self._logs.append(out)
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1")
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env["PYTHONPATH"] = root + os.pathsep + env.get("PYTHONPATH", "")
        p = subprocess.Popen([sys.executable, "-m", "durable_agent", *args],
                             stdout=out, stderr=subprocess.STDOUT, env=env)
        self.procs[name] = p
        return p

    def start(self) -> "Cluster":
        cport, tport = free_port(), free_port()
        self.coordinator_url = f"http://127.0.0.1:{cport}"
        self.tools_url = f"http://127.0.0.1:{tport}"
        coord_args = ["coordinator", "--db", os.path.join(self.workdir, "log.db"), "--port", str(cport),
                      "--heartbeat-timeout", str(self.heartbeat_timeout), "--synchronous", self.synchronous]
        if not self.fencing:
            coord_args.append("--no-fencing")
        if self.fullfsync:
            coord_args.append("--fullfsync")
        self._spawn("coordinator", *coord_args)
        self._spawn("tools", "tools", "--db", os.path.join(self.workdir, "tools.db"), "--port", str(tport),
                    "--latency", str(self.tool_latency))
        self.api = httpx.Client(base_url=self.coordinator_url, timeout=10.0)
        self.tools_api = httpx.Client(base_url=self.tools_url, timeout=10.0)
        for c in (self.api, self.tools_api):
            self._wait_health(c)
        for i in range(1, self.n_workers + 1):
            self.start_worker(f"w{i}")
        if not self.wait_until(lambda: sum(w["alive"] for w in self.api.get("/workers").json()) == self.n_workers,
                               timeout=15):
            raise RuntimeError("workers did not register")
        return self

    @staticmethod
    def _wait_health(client: httpx.Client, timeout: float = 15.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                if client.get("/health").status_code == 200:
                    return
            except httpx.TransportError:
                pass
            time.sleep(0.05)
        raise RuntimeError(f"{client.base_url} did not start")

    def start_worker(self, worker_id: str, crash_at: str | None = None) -> None:
        args = ["worker", "--id", worker_id, "--coordinator", self.coordinator_url, "--tools", self.tools_url,
                "--capacity", str(self.capacity), "--heartbeat-interval", str(self.heartbeat_interval),
                "--mode", self.mode, "--checkpoint-every", str(self.checkpoint_every),
                "--llm-latency", str(self.llm_latency)]
        if crash_at:
            args += ["--crash-at", crash_at]
        self._spawn(worker_id, *args)

    def kill(self, worker_id: str) -> float:
        """SIGKILL: the process dies instantly, no cleanup. Returns the kill time."""
        t = time.time()
        self.procs[worker_id].send_signal(signal.SIGKILL)
        self.procs[worker_id].wait()
        return t

    def pause(self, worker_id: str) -> float:
        t = time.time()
        self.procs[worker_id].send_signal(signal.SIGSTOP)
        return t

    def resume(self, worker_id: str) -> None:
        self.procs[worker_id].send_signal(signal.SIGCONT)

    def alive_workers(self) -> list[str]:
        return [n for n, p in self.procs.items() if n.startswith("w") and p.poll() is None]

    def stop(self) -> None:
        for p in self.procs.values():
            if p.poll() is None:
                try:
                    p.send_signal(signal.SIGCONT)
                    p.terminate()
                    p.wait(timeout=5)
                except Exception:
                    p.kill()
        for f in self._logs:
            f.close()

    def __enter__(self) -> "Cluster":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()

    # -- API helpers ----------------------------------------------------------
    def submit(self, agent: str, input: dict, workflow_id: str | None = None) -> str:
        r = self.api.post("/workflows", json={"agent": agent, "input": input, "workflow_id": workflow_id})
        r.raise_for_status()
        return r.json()["workflow_id"]

    def workflow(self, wf: str) -> dict:
        return self.api.get(f"/workflows/{wf}").json()

    def log(self, wf: str) -> list[dict]:
        return self.api.get(f"/workflows/{wf}/log").json()

    def effects(self, wf: str | None = None) -> list[dict]:
        return self.tools_api.get("/effects", params={"workflow_id": wf} if wf else {}).json()

    def events(self, since: float = 0.0) -> list[dict]:
        return self.api.get("/events", params={"since": since}).json()

    def wait_until(self, pred, timeout: float = 60.0, interval: float = 0.02) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if pred():
                return True
            time.sleep(interval)
        return False

    def wait_done(self, wfs: list[str], timeout: float = 120.0) -> bool:
        return self.wait_until(lambda: all(self.workflow(w)["status"] in ("done", "failed") for w in wfs),
                               timeout, interval=0.1)
