"""Gymnasium interface for learning from the palletizing simulation."""

from __future__ import annotations

import math

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from .planning import Placement
from .scenario import Box, Scenario
from .simulation import Action, Observation, Simulation


class PalletizingEnv(gym.Env):
    """Expose feasible work choices in a fixed-size padded observation."""
    action_space: spaces.Discrete
    observation_space: spaces.Dict

    def __init__(
        self,
        scenario: Scenario,
        *,
        max_visible: int = 16,
        max_buffer: int = 8,
        max_trucks: int = 16,
        max_pallet_boxes: int = 32,
        max_actions: int = 128,
    ) -> None:
        limits = (max_visible, max_buffer, max_trucks, max_pallet_boxes, max_actions)
        if any(type(limit) is not int or limit <= 0 for limit in limits):
            raise ValueError("Gymnasium space limits must be positive integers")
        if len(scenario.trucks) > max_trucks:
            raise ValueError("Truck schedule exceeds max_trucks")
        if scenario.environment.buffer_capacity > max_buffer:
            raise ValueError("Configured buffer capacity exceeds max_buffer")
        self._scenario = scenario
        self._sim: Simulation | None = None
        self._actions: tuple[Action, ...] = ()
        self._max_visible = max_visible
        self._max_buffer = max_buffer
        self._max_pallet_boxes = max_pallet_boxes
        self._max_actions = max_actions
        self.action_space = spaces.Discrete(max_actions)
        self._shapes = {
            "time": (1,),
            "belt": (max_visible, 8),
            "buffer": (max_buffer, 8),
            "trucks": (max_trucks, 5),
            "pallets": (2, 1),
            "placements": (2, max_pallet_boxes, 8),
            "actions": (max_actions, 16),
        }
        self.observation_space = spaces.Dict({
            name: spaces.Box(-np.inf, np.inf, shape=shape, dtype=np.float32)
            for name, shape in self._shapes.items()
        })

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._sim = Simulation(self._scenario)
        return self._observe(), {"completed_boxes": 0}

    def action_masks(self) -> np.ndarray:
        """Return the valid rows of the most recent action table."""
        return np.arange(self._max_actions) < len(self._actions)

    def step(self, action):
        if self._sim is None or self._sim.done:
            raise gym.error.ResetNeeded("Call reset() before step()")
        if not self.action_space.contains(action):
            raise ValueError(f"Action {action} is outside the discrete action space")
        index = int(action)
        invalid = index >= len(self._actions)
        selected = self._actions[0 if invalid else index]
        before = len(self._sim.completed)
        self._sim.step(selected)
        completed = len(self._sim.completed)
        info = {"completed_boxes": completed, "invalid_action": invalid}
        return self._observe(), float(completed - before), self._sim.done, False, info

    def _observe(self) -> dict[str, np.ndarray]:
        assert self._sim is not None
        observation = self._sim.observe()
        self._actions = () if self._sim.done else observation.actions
        self._validate_observation(observation)

        state = {
            name: np.zeros(shape, dtype=np.float32)
            for name, shape in self._shapes.items()
        }
        environment = self._scenario.environment
        duration = environment.duration_s
        state["time"][0] = observation.time_s / duration
        box_rows: dict[str, float] = {}
        box_row_base = self._max_visible + self._max_buffer
        for name, boxes, offset in (
            ("belt", observation.visible, 0),
            ("buffer", observation.buffer, self._max_visible),
        ):
            for index, box in enumerate(boxes):
                x_mm = 0.0
                if name == "belt":
                    x_mm = (observation.time_s - box.arrival_time_s) * environment.belt_speed_mm_s
                state[name][index] = self._box_features(box, x_mm)
                box_rows[box.box_id] = (index + offset + 1) / box_row_base

        truck_rows: dict[str, float] = {}
        for index, truck in enumerate(observation.trucks):
            state["trucks"][index] = (
                1, truck.arrival_time_s / duration, truck.departure_time_s / duration,
                truck.pallet_capacity, observation.remaining[truck.truck_id],
            )
            truck_rows[truck.truck_id] = (index + 1) / state["trucks"].shape[0]

        for index, pallet in enumerate(("A", "B")):
            remaining_s = max(0, observation.available_at[pallet] - observation.time_s)
            state["pallets"][index, 0] = remaining_s / duration
            for position, placement in enumerate(observation.placements[pallet]):
                state["placements"][index, position] = (1, *self._placement_features(placement))

        for index, action in enumerate(self._actions):
            state["actions"][index, :9] = (
                1, action.kind == "wait", action.kind == "release",
                action.kind == "place", action.kind == "buffer",
                box_rows[action.box_id] if action.box_id is not None else 0,
                truck_rows[action.truck_id] if action.truck_id is not None else 0,
                action.pallet == "A", action.pallet == "B",
            )
            if action.placement is not None:
                state["actions"][index, 9:] = self._placement_features(action.placement)

        if any(not np.isfinite(values).all() for values in state.values()):
            raise ValueError("Observation contains values outside the finite float32 range")
        return state

    def _validate_observation(self, observation: Observation) -> None:
        if len(observation.visible) > self._max_visible:
            raise ValueError("Visible boxes exceed max_visible")
        if len(observation.buffer) > self._max_buffer:
            raise ValueError("Buffered boxes exceed max_buffer")
        if any(len(items) > self._max_pallet_boxes for items in observation.placements.values()):
            raise ValueError("Pallet occupancy exceeds max_pallet_boxes")
        if len(self._actions) > self._max_actions:
            raise ValueError("Available decisions exceed max_actions")

    def _box_features(self, box: Box, x_mm: float) -> tuple[float, ...]:
        environment = self._scenario.environment
        yaw = math.radians(box.yaw_deg)
        pallet = environment.pallet
        return (
            1, x_mm / environment.pick_end_mm, box.lateral_mm / environment.belt_width_mm,
            box.length_mm / pallet.width_mm, box.width_mm / pallet.depth_mm,
            box.height_mm / pallet.max_height_mm, math.sin(yaw), math.cos(yaw),
        )

    def _placement_features(self, placement: Placement) -> tuple[float, ...]:
        pallet = self._scenario.environment.pallet
        return (
            placement.x_mm / pallet.width_mm, placement.y_mm / pallet.depth_mm,
            placement.z_mm / pallet.max_height_mm, placement.length_mm / pallet.width_mm,
            placement.width_mm / pallet.depth_mm, placement.height_mm / pallet.max_height_mm,
            placement.rotation_deg / 90,
        )
