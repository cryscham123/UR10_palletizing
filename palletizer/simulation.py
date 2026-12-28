"""Online decisions on a virtual clock. Wall time and animation speed never affect the score."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import heapq
from itertools import count

from .planning import PLANNERS, Placement
from .scenario import Box, Scenario, Truck


@dataclass(frozen=True)
class Action:
    kind: str
    box_id: str | None = None
    pallet: str | None = None
    truck_id: str | None = None
    placement: Placement | None = None


@dataclass(frozen=True)
class Observation:
    time_s: float
    trucks: tuple[Truck, ...]
    remaining: dict[str, int]
    visible: tuple[Box, ...]
    buffer: tuple[Box, ...]
    pickable: tuple[str, ...]
    available_at: dict[str, float]
    placements: dict[str, tuple[Placement, ...]]
    actions: tuple[Action, ...]


class Simulation:
    """Each decision sees the schedule and current observations, never the arrival queue."""

    def __init__(self, scenario: Scenario, planner: str = "greedy"):
        self._scenario = scenario
        self.env = scenario.environment
        self._planner = PLANNERS[planner](self.env.pallet)
        self._remaining = {t.truck_id: t.pallet_capacity for t in scenario.trucks}
        self._available = {"A": 0.0, "B": 0.0}
        self._visible: dict[str, Box] = {}
        self._buffer: dict[int, Box] = {}
        self._carried: str | None = None
        self.completed: set[str] = set()
        self._missed: set[str] = set()
        self.time_s = 0.0
        self.events: list[dict] = []
        self._queue: list[tuple] = []
        self._seq = count()
        for box in scenario.boxes:
            self._schedule(self._at(box, self.env.visible_start_mm), "visible", box)
            self._schedule(self._at(box, self.env.pick_start_mm), "eligible", box)
            self._schedule(self._at(box, self.env.pick_end_mm), "exit", box)
        for truck in scenario.trucks:
            self._schedule(truck.arrival_time_s, "arrival", truck.truck_id)
            self._schedule(truck.departure_time_s, "departure", truck.truck_id)
        self._advance(0)

    @property
    def done(self):
        return self.time_s >= self.env.duration_s

    def _at(self, box, x_mm):
        return box.arrival_time_s + x_mm / self.env.belt_speed_mm_s

    def _schedule(self, at, kind, value):
        heapq.heappush(self._queue, (at, next(self._seq), kind, value))

    def _record(self, event, **data):
        self.events.append(dict(time_s=self.time_s, event=event, **data))

    def _advance(self, target):
        """Process conveyor exits even during a single long robot action."""
        end = min(self.env.duration_s, target)
        while self._queue and self._queue[0][0] <= end:
            self.time_s, _, kind, value = heapq.heappop(self._queue)
            if kind == "visible":
                self._visible[value.box_id] = value
                self._record(kind, box_id=value.box_id)
            elif kind == "exit":
                if self._visible.pop(value.box_id, None) is not None:
                    self._missed.add(value.box_id)
                    self._record("miss", box_id=value.box_id)
            elif kind in ("arrival", "departure"):
                self._record(kind, truck_id=value)
            elif kind == "ready":
                self._record(kind, pallet=value)
            # An 'eligible' event only wakes up a waiting policy.
        self.time_s = end

    def _legal(self, placements, pickable):
        yield Action("wait")
        for box in (*self._visible.values(), *self._buffer.values()):
            on_belt = box.box_id in self._visible
            if on_belt and box.box_id not in pickable:
                continue
            for pose in self._planner.candidates(box.box_id, box.size_mm):
                if self._available[pose.destination] <= self.time_s:
                    yield Action("place", box.box_id, pose.destination, placement=pose)
            if on_belt and len(self._buffer) < self.env.buffer_capacity:
                yield Action("buffer", box.box_id)
        for truck in self._scenario.trucks:
            if (truck.arrival_time_s <= self.time_s < truck.departure_time_s
                    and self._remaining[truck.truck_id] > 0):
                for pallet, stack in placements.items():
                    if stack and self._available[pallet] <= self.time_s:
                        yield Action("release", pallet=pallet, truck_id=truck.truck_id)

    def observe(self) -> Observation:
        placements = self._planner.snapshot()
        pickable = tuple(b.box_id for b in self._visible.values()
                         if self.time_s >= self._at(b, self.env.pick_start_mm)
                         and self.time_s + self.env.pick_time_s < self._at(b, self.env.pick_end_mm))
        return Observation(self.time_s, self._scenario.trucks, self._remaining.copy(),
                           tuple(self._visible.values()), tuple(self._buffer.values()), pickable,
                           self._available.copy(), placements,
                           () if self.done else tuple(self._legal(placements, pickable)))

    def step(self, action: Action) -> None:
        if action not in self.observe().actions:
            raise ValueError("현재 시점에 실행할 수 없는 행동입니다")
        if action.kind == "wait":
            self._advance(self._queue[0][0] if self._queue else self.env.duration_s)
        elif action.kind == "release":
            pallet, truck = action.pallet, action.truck_id
            assert pallet is not None and truck is not None
            self._remaining[truck] -= 1
            stack = self._planner.snapshot()[pallet]
            self._planner.release(pallet)
            ready = self.time_s + self.env.replacement_time_s
            self._available[pallet] = ready
            self._record("release", pallet=pallet, truck_id=truck, available_at_s=ready,
                         box_ids=[p.box_id for p in stack])
            self._schedule(ready, "ready", pallet)
            self._advance(self.time_s)
        else:
            self._transfer(action)

    def _transfer(self, action):
        pickup = self.time_s + self.env.pick_time_s
        self._advance(pickup)
        if pickup > self.env.duration_s:
            return
        box_id = action.box_id
        assert box_id is not None
        slot = None
        if box_id in self._visible:
            source = "belt"
            box = self._visible.pop(box_id)
            if action.kind == "buffer":
                slot = next(i for i in range(self.env.buffer_capacity) if i not in self._buffer)
        else:
            source = "buffer"
            slot = next(i for i, b in self._buffer.items() if b.box_id == box_id)
            box = self._buffer.pop(slot)
        self._carried = box_id
        data = dict(box_id=box_id, source=source, destination=action.pallet or "buffer",
                    buffer_slot=slot, placement=asdict(action.placement) if action.placement else None)
        self._record("pick", **data)
        finish = pickup + self.env.place_time_s
        self._advance(finish)
        if finish > self.env.duration_s:
            return
        if action.placement is not None:
            self._planner.confirm(action.placement)
            self.completed.add(box.box_id)
        else:
            assert slot is not None
            self._buffer[slot] = box
        self._carried = None
        self._record("place", **data)

    def report(self):
        arrived = {b.box_id for b in self._scenario.boxes if b.arrival_time_s <= self.time_s}
        buffered = {b.box_id for b in self._buffer.values()}
        carrying = {self._carried} if self._carried else set()
        belt = arrived - self.completed - self._missed - buffered - carrying
        return {
            "time_s": self.time_s,
            "completed": sorted(self.completed), "missed": sorted(self._missed),
            "on_belt": sorted(belt), "in_buffer": sorted(buffered), "carrying": sorted(carrying),
            "unknown": [], "remaining_capacity": self._remaining.copy(),
            "throughput_per_hour": 3600 * len(self.completed) / self.time_s if self.time_s else 0,
            "events": self.events.copy(),
        }


def greedy_action(state: Observation) -> Action:
    """Prefer the oldest pickable box. Request space when neither pallet can fit."""
    for action in state.actions:
        if action.kind == "place":
            return action
    if state.pickable or state.buffer:
        releases = [a for a in state.actions if a.kind == "release"]
        if releases and max(state.available_at.values()) <= state.time_s:
            return max(releases, key=lambda a: len(state.placements[a.pallet or ""]))
        for action in state.actions:
            if action.kind == "buffer":
                return action
    return Action("wait")


def run_scenario(scenario, planner="greedy", policy=greedy_action):
    sim = Simulation(scenario, planner)
    while not sim.done:
        sim.step(policy(sim.observe()))
    return {"mode": "simulation", "planner": planner, **sim.report()}
