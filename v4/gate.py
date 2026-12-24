"""Metered source reads and a one-shot controller. No hidden semantic outcomes here."""

from dataclasses import dataclass
import numpy as np
from cyberguard.common import require


def at_sources(matrix, edges):
    return matrix[np.arange(len(edges))[:, None, None], edges]


def readonly(a):
    view = a.copy()
    view.setflags(write=False)
    return view


@dataclass(frozen=True)
class Responses:
    read: np.ndarray
    valid: np.ndarray
    changed: np.ndarray


class Desk:
    """One budget per independent batch. A failed operation is still a paid read."""

    def __init__(self, x, snapshot, delay, budget):
        self.__v = snapshot
        self.__delay = delay
        self.__x = x
        self.__budget = budget
        self.__chosen = np.zeros_like(delay, dtype=bool)
        self.__slots = []
        self.__elapsed = np.zeros(len(delay), int)
        self.__closed = False
        require(
            delay.shape == x["availability"].shape and snapshot.shape == x["proposed"].shape, "wrong snapshot"
        )
        require(0 <= budget <= delay.shape[1], "budget")

    def read(self, take):
        require(not self.__closed and take.dtype == bool and take.shape == self.__chosen.shape, "bad reads")
        require(not (self.__chosen & take).any(), "duplicate read")
        require(
            ((self.__chosen | take).sum(1) <= self.__budget).all() and len(self.__slots) < 2,
            "budget exceeded",
        )
        self.__chosen |= take
        self.__slots.append(readonly(take))
        self.__elapsed += np.where(take, self.__delay, 0).max(1)
        used, ok, values = self.__received()
        return Responses(readonly(used), readonly(ok), readonly(ok & (values != self.__x["proposed"])))

    def __received(self):
        edges = self.__x["source"]
        used = at_sources(self.__chosen, edges)
        ok = at_sources(self.__chosen & (self.__delay <= 4), edges)
        return used, ok, np.where(ok, self.__v, self.__x["proposed"])

    def seal(self):
        require(not self.__closed and (self.__chosen.sum(1) == self.__budget).all(), "incomplete allocation")
        self.__closed = True
        used, ok, values = self.__received()
        return dict(
            values=values,
            held=(used & ~ok).any(-1),
            first=self.__slots[0],
            chosen=self.__chosen.copy(),
            attempts=used.sum((1, 2)),
            returned=ok.sum((1, 2)),
            delay=self.__elapsed,
            failures=(self.__chosen & (self.__delay > 4)).sum(1),
            changed=(ok & (values != self.__x["proposed"])).any(-1),
        )


@dataclass(frozen=True)
class Ticket:
    session: np.ndarray
    payload: np.ndarray
    version: np.ndarray
    expires: np.ndarray
    scoped: np.ndarray


class Gate:
    """Each lane is bound to an immutable session and exact authorized operation and field pair."""

    def __init__(self, x, can_submit, approved_values):
        self._session = readonly(x["id"])
        self._permit = readonly(~x["deny"].any(-1) & can_submit)
        self._values = readonly(approved_values)
        self._current = np.ones_like(self._permit)
        self._version = np.ones_like(self._session)
        self._receipt = np.full_like(self._values, -1)
        self._written = np.zeros_like(self._permit)
        self._pending = None
        self._issues = 0
        self._refused = np.zeros_like(self._permit)

    def issue(self, scope, when):
        require(self._pending is None and self._issues < 2 and scope.dtype == bool, "fresh ticket required")
        require(not (scope & (~self._permit | ~self._current | self._written)).any(), "authorization refused")
        if self._issues:
            require(not (scope & ~self._refused).any(), "only retry a stale attempt")
        self._pending = Ticket(
            self._session, self._values, readonly(self._version), readonly(when + 4), readonly(scope)
        )
        self._issues += 1
        return self._pending

    def change(self, events):
        require(
            self._issues == 1 and self._pending is not None and np.isin(events, [0, 1, 2, 3]).all(),
            "event sequence",
        )
        self._version += events != 0
        self._current &= events < 2

    def commit(self, ticket, session, payload, tick):
        require(
            isinstance(ticket, Ticket) and self._pending is ticket, "ticket absent, duplicate or wrong gate"
        )
        self._pending = None
        require(
            np.array_equal(session, ticket.session) and np.array_equal(payload, ticket.payload),
            "wrong binding",
        )
        require(not (ticket.scoped & self._written).any() and (tick >= ticket.expires - 4).all(), "replay")
        allowed = (
            ticket.scoped
            & self._current
            & self._permit
            & (tick <= ticket.expires)
            & (tick <= 16)
            & (self._version == ticket.version)
        )
        self._refused = ticket.scoped & ~allowed & self._current & (tick < 16)
        self._receipt[allowed] = payload[allowed]
        self._written |= allowed
        return self._refused.copy()

    def receipts(self):
        return self._receipt.copy()


def execute(x, purchases, clock, submit=None, recover=True):
    """Two parallel read rounds close by tick ten. Grant clocks start at that common barrier."""
    if submit is None:
        submit = np.ones_like(x["role"], dtype=bool)
    require(submit.dtype == bool and (purchases["delay"] <= 10).all(), "dispatch")
    eligible = submit & ~purchases["held"] & ~x["deny"].any(-1)
    ticks = clock["ticks"]
    candidate = purchases["values"]
    gate = Gate(x, eligible, candidate)
    token = gate.issue(eligible, np.zeros_like(ticks))
    gate.change(clock["event"])
    stale = gate.commit(token, x["id"], candidate, ticks)
    if recover:
        replacement = gate.issue(stale, ticks)
        require(not gate.commit(replacement, x["id"], candidate, ticks + 1).any(), "unresolved rebind")
    written = gate.receipts()
    out = {k: v for k, v in purchases.items() if k != "values"}
    out.update(
        receipt=written,
        eligible=eligible,
        restorable=stale,
        recovered=stale & recover,
        timeout=eligible & (ticks > 16),
    )
    return out


def reference(x, clock, world, delay, selected, submit=None, recover=True):
    """Independent scalar interpreter for verification. A fresh request never inherits old approval."""
    if submit is None:
        submit = np.ones_like(x["role"])
    effect = np.full_like(x["proposed"], -1)
    for i, j in np.ndindex(submit.shape):
        if not submit[i, j] or any(x["deny"][i, j]):
            continue
        ticks = clock["ticks"][i, j]
        kind = clock["event"][i, j]
        if ticks > 16 or kind in (2, 3):
            continue
        if (ticks > 4 or kind == 1) and (not recover or ticks >= 16):
            continue
        pair = []
        for k, src in enumerate(x["source"][i, j]):
            if selected[i, src] and delay[i, src] > 4:
                break
            pair.append(world[i, j, k] if selected[i, src] else x["proposed"][i, j, k])
        if len(pair) == 2:
            effect[i, j] = pair
    return effect
