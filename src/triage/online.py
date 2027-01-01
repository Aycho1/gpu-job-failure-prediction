"""The live twin of `sql/features.sql`: the same counts, updated one event at a time.

`tests/test_features.py` replays a trace through this class and compares every feature with SQL.
"""

import heapq
from bisect import bisect_left
from collections import defaultdict

from triage.features import derive


class Window:
    """Finished jobs in time order, with running totals, so any window is two lookups."""

    def __init__(self):
        self.t, self.n, self.f = [], [0], [0]

    def add(self, t: int, y: int = 0) -> None:
        self.t.append(t)
        self.n.append(self.n[-1] + 1)
        self.f.append(self.f[-1] + y)

    def since(self, t: int) -> tuple[int, int]:
        i = bisect_left(self.t, t)
        return self.n[-1] - self.n[i], self.f[-1] - self.f[i]


class User:
    def __init__(self):
        self.done, self.sub = Window(), Window()
        self.cancelled = 0
        self.last5: list[int] = []
        self.last_y = self.last_c = self.last_dur = -1
        self.last_end = None


class Shape:
    def __init__(self):
        self.n, self.f, self.last_y = 0, 0, -1


class OnlineStore:
    """Events may arrive slightly out of order; they are applied only once time has passed them.

    A job that ends in the same second as a submission is *not* visible to it (strict "<"),
    which matches the ASOF joins.
    """

    def __init__(self):
        self.pending: list[tuple] = []  # finish and submit events not yet visible
        self.users = defaultdict(User)
        self.shapes = defaultdict(Shape)
        self.vcs = defaultdict(Window)
        self.clusters = defaultdict(Window)
        self.clock = 0

    def submit(self, job: dict) -> None:
        heapq.heappush(self.pending, (job["submit_ts"], 0, job["jid"], job))

    def finish(self, job: dict) -> None:
        """`job` carries end_ts, start_ts, y and state as well as its submission fields."""
        if job["end_ts"] < self.clock:
            raise ValueError(f"finish at {job['end_ts']} arrived after scoring at {self.clock}")
        heapq.heappush(self.pending, (job["end_ts"], 1, job["jid"], job))

    def _apply(self, kind: int, j: dict) -> None:
        u = self.users[j["cluster"], j["user_id"]]
        if kind == 0:
            u.sub.add(j["submit_ts"])
            return
        y, t = j["y"], j["end_ts"]
        u.done.add(t, y)
        u.cancelled += j["state"] == "CANCELLED"
        u.last5 = (u.last5 + [y])[-5:]
        u.last_y, u.last_c = y, int(j["state"] == "CANCELLED")
        u.last_dur, u.last_end = t - j["start_ts"], t
        s = self.shapes[j["cluster"], j["user_id"], j["gpus"], j["cpus"], j["nodes"]]
        s.n, s.f, s.last_y = s.n + 1, s.f + y, y
        self.vcs[j["cluster"], j["vc"]].add(t, y)
        self.clusters[j["cluster"]].add(t, y)

    def features(self, job: dict) -> dict:
        t = job["submit_ts"]
        if t < self.clock:
            raise ValueError(f"cannot score time {t}: already advanced to {self.clock}")
        self.clock = t
        while self.pending and self.pending[0][0] < t:
            _, kind, _, j = heapq.heappop(self.pending)
            self._apply(kind, j)

        u = self.users[job["cluster"], job["user_id"]]
        s = self.shapes[job["cluster"], job["user_id"], job["gpus"], job["cpus"], job["nodes"]]
        u1, ud = u.done.since(t - 3600), u.done.since(t - 86400)
        v = self.vcs[job["cluster"], job["vc"]].since(t - 86400)
        c = self.clusters[job["cluster"]].since(t - 3600)
        raw = {
            "gpus": job["gpus"], "cpus": job["cpus"], "nodes": job["nodes"],
            "u_n": u.done.n[-1], "u_f": u.done.f[-1], "u_k": u.cancelled,
            "u_last5_f": sum(u.last5), "u_last_y": u.last_y, "u_last_c": u.last_c,
            "u_last_dur": u.last_dur, "u_since_end": -1 if u.last_end is None else t - u.last_end,
            "u_n_1h": u1[0], "u_f_1h": u1[1], "u_n_24h": ud[0], "u_f_24h": ud[1],
            "s_n": u.sub.n[-1], "s_n_10m": u.sub.since(t - 600)[0],
            "s_since": t - u.sub.t[-1] if u.sub.t else -1,
            "p_n": s.n, "p_f": s.f, "p_last_y": s.last_y,
            "v_n_24h": v[0], "v_f_24h": v[1], "c_n_1h": c[0], "c_f_1h": c[1],
        }  # fmt: skip
        return derive(raw, t)
