"""Warm-standby switching manager.

Slot state machine (per (rung, placement) key):
    COLD --begin_load--> LOADING --poll true--> WARM --activate--> ACTIVE --replaced--> DRAINING --empty--> WARM|COLD
At most `k_warm` slots are resident (LOADING/WARM/ACTIVE/DRAINING); the least recently used WARM slot is evicted
(unloaded, back to COLD) when a new one is needed.

Switch protocol  request(target, now):
  1. target ACTIVE (or already the pending target): no-op.
  2. target WARM: handoff only; t_active = now + handoff_ms.
  3. target COLD: begin_load (after evicting if needed); t_ready = load completion (measured via poll), then handoff.
Service while a switch is pending is set by `gap_policy`:
  continue_old : old model keeps serving until t_active (needs both resident: k_warm >= 2). No service gap.
  hold         : no inference from the moment the old model stops until t_active; the caller holds its last
                 command (counted as frames_held). Old model is unloaded at request time if the load needs the
                 memory (`free_old_on_load`).
  drop         : like hold but frames are discarded and counted as frames_dropped.
  With a WARM target the old model stops only for the handoff window.
In-flight frames on the old model at activation (`inflight_policy`): drain (let them finish; DRAINING) or drop
(counted inflight_dropped; their late replies are discarded).
Every switch yields a SwitchEvent with its accounting (see fields); `events` is the log.
"""
import enum
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional


class State(enum.Enum):
    COLD = "cold"
    LOADING = "loading"
    WARM = "warm"
    ACTIVE = "active"
    DRAINING = "draining"


@dataclass
class SwitchPolicy:
    k_warm: int = 2
    gap_policy: str = "continue_old"      # continue_old | hold | drop
    inflight_policy: str = "drain"        # drain | drop
    handoff_ms: float = 2.0
    free_old_on_load: bool = False        # unload the old model before loading the new one (memory bound)

    def __post_init__(self):
        assert self.gap_policy in ("continue_old", "hold", "drop")
        assert self.inflight_policy in ("drain", "drop")


@dataclass
class SwitchEvent:
    t_request: float
    from_key: str
    to_key: str
    was_warm: bool
    t_ready: Optional[float] = None
    t_active: Optional[float] = None
    load_ms: float = 0.0
    handoff_ms: float = 0.0
    frames_held: int = 0
    frames_dropped: int = 0
    inflight_dropped: int = 0
    service_gap_ms: float = 0.0
    t_gap_start: Optional[float] = None
    reason: str = ""

    @property
    def duration_ms(self):
        return None if self.t_active is None else (self.t_active - self.t_request) * 1000.0

    def as_row(self):
        d = asdict(self)
        d["duration_ms"] = self.duration_ms
        d.pop("t_gap_start")
        return d


@dataclass
class Slot:
    key: str
    backend: object
    state: State = State.COLD
    t_load0: Optional[float] = None
    last_used: float = 0.0
    inflight: set = field(default_factory=set)


@dataclass
class Route:
    action: str                 # infer | hold | drop
    key: Optional[str] = None


@dataclass
class FrameResult:
    action: str
    key: Optional[str] = None
    ok: bool = False
    latency_ms: float = 0.0
    reply: dict = field(default_factory=dict)
    stale: bool = False         # reply arrived after its slot was dropped by a switch


def key_of(rung, placement):
    return "%s@%s" % (rung, placement)


class SwitchManager:
    def __init__(self, factory: Callable[[str], object], policy: SwitchPolicy = None):
        self.factory = factory
        self.policy = policy or SwitchPolicy()
        self.slots: Dict[str, Slot] = {}
        self.active: Optional[str] = None
        self.pending: Optional[SwitchEvent] = None
        self._stale = set()     # frame ids whose replies must be discarded
        self.events: List[SwitchEvent] = []

    # ---- helpers ------------------------------------------------------------------------------
    def _slot(self, key):
        if key not in self.slots:
            self.slots[key] = Slot(key, self.factory(key))
        return self.slots[key]

    def resident(self):
        return [s for s in self.slots.values() if s.state != State.COLD]

    def state_of(self, key):
        return self.slots[key].state if key in self.slots else State.COLD

    def _evict_for(self, keep, now):
        """Make room for one more resident slot; never evicts `keep`, ACTIVE or LOADING/DRAINING ones."""
        while len(self.resident()) >= self.policy.k_warm:
            cand = [s for s in self.slots.values()
                    if s.state == State.WARM and s.key not in keep]
            if not cand:
                return False
            v = min(cand, key=lambda s: s.last_used)
            v.backend.unload()
            v.state = State.COLD
        return True

    def _begin_load(self, slot, now):
        slot.state = State.LOADING
        slot.t_load0 = now
        slot.backend.begin_load(now)

    # ---- public API ---------------------------------------------------------------------------
    def prewarm(self, key, now):
        """Load `key` as a standby (no switch). Returns False if no room."""
        s = self._slot(key)
        if s.state != State.COLD:
            return True
        keep = {key, self.active} | ({self.pending.to_key} if self.pending else set())
        if not self._evict_for(keep, now):
            return False
        self._begin_load(s, now)
        return True

    def request(self, key, now, reason=""):
        """Ask for `key` to become the active model. Returns the pending SwitchEvent (or None if no-op)."""
        if key == self.active and self.pending is None:
            return None
        if self.pending and self.pending.to_key == key:
            return None
        if self.pending:       # retarget: finish accounting of the superseded one as abandoned
            self.pending.reason += "|superseded"
            self.pending.t_active = now
            self.events.append(self.pending)
            self.pending = None
        s = self._slot(key)
        if key == self.active:
            return None
        ev = SwitchEvent(t_request=now, from_key=self.active or "", to_key=key,
                         was_warm=s.state == State.WARM, reason=reason)
        if s.state == State.COLD:
            keep = {key, self.active}
            if self.policy.free_old_on_load and self.active:
                old = self.slots[self.active]
                self._stop_serving(old, ev, now, unload=True)
            if not self._evict_for(keep, now):
                # memory bound and nothing evictable: fall back to freeing the active model
                if self.active:
                    self._stop_serving(self.slots[self.active], ev, now, unload=True)
                self._evict_for({key}, now)
            self._begin_load(s, now)
        else:
            ev.t_ready = now
            if s.state == State.LOADING:
                ev.t_ready = None
        if self.active is None or self.policy.gap_policy != "continue_old":
            ev.t_gap_start = now if ev.t_gap_start is None else ev.t_gap_start
        self.pending = ev
        self.tick(now)
        return ev

    def _stop_serving(self, slot, ev, now, unload=False):
        ev.t_gap_start = now
        if unload:
            slot.backend.unload()
            ev.inflight_dropped += len(slot.inflight)
            self._stale |= slot.inflight
            slot.inflight = set()
            slot.state = State.COLD
            self.active = None
            ev.from_key = ev.from_key or slot.key

    def tick(self, now):
        """Advance LOADING slots and complete the pending switch if due."""
        for s in self.slots.values():
            if s.state == State.LOADING and s.backend.poll(now):
                s.state = State.WARM
                s.last_used = now
                if self.pending and self.pending.to_key == s.key:
                    # the backend became ready at t_load0 + load_ms (poll may be noticed later)
                    lm = getattr(s.backend, "load_ms", 0.0) or 0.0
                    t_rdy = min(now, s.t_load0 + lm / 1000.0) if s.t_load0 is not None else now
                    self.pending.t_ready = max(t_rdy, self.pending.t_request)
                    self.pending.load_ms = (self.pending.t_ready - s.t_load0) * 1000.0 if s.t_load0 is not None else 0.0
                    self.pending.load_ms = max(self.pending.load_ms, lm)    # blocking backends: measured wall load
        p = self.pending
        if p and p.t_ready is not None:
            if now >= p.t_ready + self.policy.handoff_ms / 1000.0:
                self._complete(p, now)

    def _complete(self, ev, now):
        t_act = ev.t_ready + self.policy.handoff_ms / 1000.0
        ev.handoff_ms = self.policy.handoff_ms
        old = self.slots.get(self.active) if self.active else None
        if old is not None:
            if old.inflight:
                if self.policy.inflight_policy == "drop":
                    ev.inflight_dropped += len(old.inflight)
                    self._stale |= old.inflight
                    old.inflight = set()
                    old.state = State.WARM
                else:
                    old.state = State.DRAINING
            else:
                old.state = State.WARM
            old.last_used = now
        new = self.slots[ev.to_key]
        new.state = State.ACTIVE
        new.last_used = now
        self.active = ev.to_key
        ev.t_active = t_act
        if ev.t_gap_start is not None:
            ev.service_gap_ms = max(t_act - ev.t_gap_start, 0.0) * 1000.0
        self.events.append(ev)
        self.pending = None

    def route(self, frame_id, now):
        """Decide what to do with a frame arriving at `now`."""
        self.tick(now)
        p = self.pending
        if p is not None and p.t_gap_start is not None:
            if self.policy.gap_policy == "drop":
                p.frames_dropped += 1
                return Route("drop")
            p.frames_held += 1
            return Route("hold")
        if self.active is None:
            return Route("hold")
        return Route("infer", self.active)

    def begin_frame(self, frame_id, now):
        r = self.route(frame_id, now)
        if r.action == "infer":
            self.slots[r.key].inflight.add(frame_id)
            self.slots[r.key].last_used = now
        return r

    def end_frame(self, frame_id, key, now, latency_ms, reply=None, ok=True):
        self.tick(now)
        stale = frame_id in self._stale
        self._stale.discard(frame_id)
        s = self.slots.get(key)
        if s is not None:
            s.inflight.discard(frame_id)
            if s.state == State.DRAINING and not s.inflight:
                s.state = State.WARM
        return FrameResult("infer", key, ok and not stale, latency_ms, reply or {}, stale)

    def infer(self, frame, frame_id, now):
        """Synchronous convenience: route, call the backend, account."""
        r = self.begin_frame(frame_id, now)
        if r.action != "infer":
            return FrameResult(r.action)
        res = self.slots[r.key].backend.infer(frame, frame_id, now)
        return self.end_frame(frame_id, r.key, now + res.latency_ms / 1000.0, res.latency_ms, res.reply, res.ok)

    def close(self):
        for s in self.slots.values():
            s.backend.unload()
