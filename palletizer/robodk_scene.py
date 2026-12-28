"""Replay simulation events in an isolated RoboDK station."""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
import math
from pathlib import Path, PureWindowsPath
import os
import shutil
import socket
import struct
import tempfile
import sys
import time
from typing import NamedTuple, TYPE_CHECKING

if TYPE_CHECKING:
    from .scenario import Scenario


class Pose(NamedTuple):
    x: float
    y: float
    z: float
    yaw: float = 0.0


PALLET_Z = 420.0
BELT_Z = 520.0
DECK_HEIGHT = 50.0
PALLET_COLORS = {"A": [0.12, 0.44, 0.67], "B": [0.14, 0.55, 0.40]}
BOX_COLOR = [0.82, 0.61, 0.35]


class Layout:
    """Illustrative positions in millimetres, with the belt outside the pallets."""

    def __init__(self, scenario: Scenario):
        env = scenario.environment
        spec = env.pallet
        self.belt_start = -env.pick_end_mm / 2
        self.belt_y = 230 + spec.depth_mm + 120
        self.pallets = {
            "A": Pose(-spec.width_mm - 45, 230, PALLET_Z),
            "B": Pose(45, 230, PALLET_Z),
        }
        self.pick_end = env.pick_end_mm
        self.belt_width = env.belt_width_mm
        self.speed = env.belt_speed_mm_s
        self.deck_width = spec.width_mm
        self.deck_depth = spec.depth_mm
        self.buffer_side = max(180.0, max((math.hypot(b.length_mm, b.width_mm)
                                           for b in scenario.boxes), default=0) + 30)
        self.truck_length = 3 * (self.deck_width + 40) + 90
        max_capacity = max((t.pallet_capacity for t in scenario.trucks), default=0)
        self.truck_depth = max(2, math.ceil(max_capacity / 3)) * (self.deck_depth + 30) + 60

    def belt_box(self, box, t):
        return Pose(self.belt_start + (t - box.arrival_time_s) * self.speed,
                    self.belt_y + box.lateral_mm, BELT_Z, box.yaw_deg)

    def buffer_slot(self, index):
        return Pose(self.pallets["A"].x - 80 - (index // 3 + 0.5) * self.buffer_side,
                    110 + (index % 3 + 0.5) * self.buffer_side, PALLET_Z)

    def placement(self, parent, placement):
        return Pose(parent.x + placement["x_mm"] + placement["length_mm"] / 2,
                    parent.y + placement["y_mm"] + placement["width_mm"] / 2,
                    parent.z + placement["z_mm"], placement["rotation_deg"])

    def truck_origin(self, lane):
        return Pose(self.pick_end / 2 + 190 + lane * (self.truck_length + 210),
                    210, PALLET_Z)

    def cargo_slot(self, lane, slot):
        origin = self.truck_origin(lane)
        return Pose(origin.x + 30 + slot % 3 * (self.deck_width + 40),
                    origin.y + 30 + slot // 3 * (self.deck_depth + 30), origin.z)


@dataclass(frozen=True)
class PlacementView:
    pallet: str
    placement: dict
    truck_id: str | None = None
    cargo_slot: int = 0


@dataclass(frozen=True)
class Transfer:
    box_id: str
    start_s: float
    end_s: float
    source: Pose
    target: Pose

    def pose(self, t):
        ratio = min(1.0, max(0.0, (t - self.start_s) / (self.end_s - self.start_s)))
        lift = 95 * math.sin(math.pi * ratio)
        rotation = (self.target.yaw - self.source.yaw + 180) % 360 - 180
        return Pose(
            self.source.x + (self.target.x - self.source.x) * ratio,
            self.source.y + (self.target.y - self.source.y) * ratio,
            self.source.z + (self.target.z - self.source.z) * ratio + lift,
            self.source.yaw + rotation * ratio,
        )


@dataclass
class Frame:
    boxes: dict[str, Pose]
    blocked_pallets: set[str]
    trucks: dict[str, int]
    cargo_decks: dict[tuple[str, int], Pose]
    tool: Pose | None


class Playback:
    """Apply recorded events in timestamp order and interpolate display poses."""

    def __init__(self, scenario: Scenario, events):
        self.scenario = scenario
        self.layout = Layout(scenario)
        self.boxes = {box.box_id: box for box in scenario.boxes}
        self.events = sorted(events, key=lambda event: event["time_s"])
        self.future_picks = [event for event in self.events if event["event"] == "pick"]
        self.pick_times = [event["time_s"] for event in self.future_picks]
        self.index = 0
        self.current_time = -math.inf
        self.removed: set[str] = set()
        self.buffered: dict[str, int] = {}
        self.placed: dict[str, PlacementView] = {}
        self.blocked: dict[str, float] = {}
        self.cargo_counts: dict[str, int] = {}
        self.transfer: Transfer | None = None
        self.rest_tool = Pose(0, 440, 825)
        self.last_place_s = 0.0

    def _source_pose(self, event):
        box = self.boxes[event["box_id"]]
        if event["source"] == "buffer":
            return self.layout.buffer_slot(self.buffered[box.box_id])
        return self.layout.belt_box(box, event["time_s"])

    def _apply(self, event):
        t = event["time_s"]
        kind = event["event"]
        if kind == "pick":
            box_id = event["box_id"]
            origin = self._source_pose(event)
            destination = event["destination"]
            if destination == "buffer":
                target = self.layout.buffer_slot(event["buffer_slot"])
            else:
                target = self.layout.placement(self.layout.pallets[destination], event["placement"])
            self.transfer = Transfer(box_id, t, t + self.scenario.environment.place_time_s, origin, target)
            self.buffered.pop(box_id, None)
            self.removed.add(box_id)
        elif kind == "place":
            box_id = event["box_id"]
            destination = event["destination"]
            if destination == "buffer":
                self.buffered[box_id] = event["buffer_slot"]
            else:
                self.placed[box_id] = PlacementView(destination, event["placement"])
            if self.transfer:
                target = self.transfer.target
                self.rest_tool = target._replace(z=target.z + self.boxes[box_id].height_mm)
                self.last_place_s = t
            self.transfer = None
        elif kind == "release":
            truck_id = event["truck_id"]
            pallet = event["pallet"]
            slot = self.cargo_counts.get(truck_id, 0)
            self.cargo_counts[truck_id] = slot + 1
            self.blocked[pallet] = event["available_at_s"]
            for box_id, view in self.placed.items():
                if view.pallet == pallet and view.truck_id is None:
                    self.placed[box_id] = PlacementView(pallet, view.placement, truck_id, slot)
        elif kind == "miss":
            self.removed.add(event["box_id"])

    def frame(self, t):
        if t < self.current_time:
            raise ValueError("replay time cannot go backwards")
        self.current_time = t
        while self.index < len(self.events) and self.events[self.index]["time_s"] <= t:
            self._apply(self.events[self.index])
            self.index += 1

        env = self.scenario.environment
        trucks = {truck.truck_id: lane for lane, truck in enumerate(
            truck for truck in self.scenario.trucks if truck.arrival_time_s <= t < truck.departure_time_s
        )}
        cargo = {(truck, slot): self.layout.cargo_slot(lane, slot)
                 for truck, lane in trucks.items() for slot in range(self.cargo_counts.get(truck, 0))}
        boxes = {box.box_id: self.layout.belt_box(box, t) for box in self.scenario.boxes
                 if box.box_id not in self.removed
                 and 0 <= (t - box.arrival_time_s) * env.belt_speed_mm_s < env.pick_end_mm}
        boxes.update((box_id, self.layout.buffer_slot(slot)) for box_id, slot in self.buffered.items())
        for box_id, view in self.placed.items():
            parent = (self.layout.pallets[view.pallet] if view.truck_id is None
                      else cargo.get((view.truck_id, view.cargo_slot)))
            if parent is not None:
                boxes[box_id] = self.layout.placement(parent, view.placement)

        tool = self.rest_tool
        if self.transfer is not None:
            box_id = self.transfer.box_id
            pose = self.transfer.pose(t)
            boxes[box_id] = pose
            tool = pose._replace(z=pose.z + self.boxes[box_id].height_mm)
        else:
            next_pick = bisect_left(self.pick_times, t)
            if next_pick < len(self.future_picks):
                pick = self.future_picks[next_pick]
                origin = self._source_pose(pick)
                target = origin._replace(z=origin.z + self.boxes[pick["box_id"]].height_mm)
                approach = max(self.last_place_s, pick["time_s"] - env.pick_time_s)
                if t >= approach:
                    tool = Transfer("", approach, pick["time_s"], self.rest_tool, target).pose(t)
        return Frame(boxes, {p for p, ready in self.blocked.items() if t < ready}, trucks, cargo, tool)


def _cuboid(length, width, height):
    """Return 36 vertices for a cuboid centred on XY with its bottom at zero."""
    x, y = length / 2, width / 2
    vertices = [(-x, -y, 0), (x, -y, 0), (x, y, 0), (-x, y, 0),
                (-x, -y, height), (x, -y, height), (x, y, height), (-x, y, height)]
    faces = ((3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5),
             (2, 3, 7, 6), (3, 0, 4, 7))
    return [list(vertices[i]) for a, b, c, d in faces for i in (a, b, c, a, c, d)]


def _library_robot(link, supplied):
    if supplied:
        return str(supplied)
    library = link.getParam("PATH_LIBRARY")
    if not library:
        return None
    root = Path(library)
    if not root.is_dir() and sys.platform == "linux":
        windows = PureWindowsPath(library)
        if windows.drive.endswith(":"):
            root = Path("/mnt") / windows.drive[0].lower() / Path(*windows.parts[1:])
    candidates = (root / "UR10.robot", root / "01-Robot painting" / "Parts" / "UR10.robot")
    for path in candidates:
        if path.is_file():
            return str(PureWindowsPath(library) / path.relative_to(root)) if root != Path(library) else str(path)
    return None


def station_path(value):
    """Resolve the requested local file. Never pick a same-named download."""
    if str(value) == "desktop":
        roots = [Path(os.environ["OneDrive"])] if os.environ.get("OneDrive") else []
        roots.extend([Path.home() / "OneDrive", Path.home()])
        matches = {path.resolve() for root in roots for name in ("Desktop", "바탕 화면")
                   if (path := root / name / "UR10_EPICK4_Defect_Sorting.rdk").is_file()}
        if len(matches) != 1:
            raise ValueError("바탕화면의 작업장을 특정할 수 없습니다. --station에 파일 경로를 지정하세요")
        return matches.pop()
    source = Path(value).expanduser().resolve()
    if source.suffix.lower() != ".rdk" or not source.is_file():
        raise ValueError("--station에는 로컬 .rdk 파일을 지정하세요")
    return source


def _load_cell(link, source):
    from robodk.robolink import (ITEM_TYPE_FRAME, ITEM_TYPE_OBJECT, ITEM_TYPE_ROBOT,
                                 ITEM_TYPE_TARGET, ITEM_TYPE_TOOL)

    # Work on a private copy so Save in the preview cannot overwrite the input.
    with tempfile.TemporaryDirectory() as folder:
        temporary = Path(folder) / "Palletizing-preview.rdk"
        shutil.copyfile(source, temporary)
        station = link.AddFile(str(temporary))
        if not station.Valid():
            raise RuntimeError("RoboDK 작업장을 열지 못했습니다")
        link.setActiveStation(station)
        station.setName("UR10 Palletizing Replay")

    def require(kind, name):
        found = [obj for obj in link.ItemList(kind) if obj.Name() == name]
        if len(found) != 1:
            raise ValueError(f"작업장에 {name} 항목이 하나 있어야 합니다")
        return found[0]

    robot = require(ITEM_TYPE_ROBOT, "UR10")
    tool = require(ITEM_TYPE_TOOL, "RobotiQ EPick Vacuum Gripper (4 Cups)")
    table = require(ITEM_TYPE_OBJECT, "Sorting table 1.5x")
    if tool.Parent() != robot:
        raise ValueError("EPick 그리퍼가 UR10에 연결되어 있지 않습니다")
    for kind in (ITEM_TYPE_OBJECT, ITEM_TYPE_FRAME, ITEM_TYPE_TARGET):
        for item in link.ItemList(kind):
            if item != table:
                item.setVisible(False)
    for item in (table, robot, tool):
        item.setVisible(True)
    robot.setPoseTool(tool)
    return station, robot, tool.PoseTool(), table.PoseAbs()


class RoboDKView:
    def __init__(self, link, math_api, scenario, robot_file=None, station_file=None):
        self.link = link
        self.math = math_api
        self.layout = Layout(scenario)
        self.items = {}
        self.visible = {"Pallet A", "Pallet B"}
        self.last_poses = {}
        self.boxes = {box.box_id: box for box in scenario.boxes}
        layout = self.layout
        self.robot = None
        self.tcp = None
        self.base = math_api.eye(4)
        self.offset = math_api.eye(4)
        self.unreachable = 0
        if station_file:
            self.station, self.robot, self.tcp, table = _load_cell(link, station_file)
            self.base = self.robot.PoseAbs()
            # Map the illustrative layout's +Y to the station's +X. The deck rests on the table.
            desk_z = (math_api.invH(self.base) * table).Pos()[2]
            self.offset = math_api.transl(0, 0, desk_z + DECK_HEIGHT - PALLET_Z) * math_api.rotz(-math.pi / 2)
        else:
            self.station = link.AddStation("UR10 Palletizing Replay | Illustrative")
        self._shape("Conveyor", (layout.pick_end + 100, layout.belt_width, DECK_HEIGHT),
                    Pose(0, layout.belt_y + layout.belt_width / 2, BELT_Z - DECK_HEIGHT),
                    [0.18, 0.22, 0.27])
        for name, pose in layout.pallets.items():
            size = (layout.deck_width, layout.deck_depth, DECK_HEIGHT)
            middle = self._deck_center(pose)
            self._shape(f"Pallet {name}", size, middle, PALLET_COLORS[name])
        for slot in range(scenario.environment.buffer_capacity):
            centre = layout.buffer_slot(slot)
            self._shape(f"Buffer {slot + 1}", (layout.buffer_side - 15, layout.buffer_side - 15, DECK_HEIGHT),
                        centre._replace(z=PALLET_Z - DECK_HEIGHT), [0.49, 0.33, 0.61])
        if station_file:
            return
        self._shape("Robot Base", (180, 180, 10), Pose(0, 0, -10), [0.29, 0.33, 0.39])
        model = _library_robot(link, robot_file)
        if model:
            if PureWindowsPath(model).suffix.lower() != ".robot":
                raise ValueError("UR10 model must be a RoboDK .robot file")
            item = link.AddFile(model, self.station)
            if item.Valid() and item.Type() == 2:
                self.robot = item
                item.setPoseAbs(math_api.transl(0, 0, 0))
                item.setJoints(item.JointsHome())
            elif robot_file:
                raise RuntimeError("UR10 model could not be loaded")
        if self.robot is None:
            link.ShowMessage("UR10 model unavailable. Using a tool-position marker.", False)

    def _shape(self, name, size, pose, color):
        mesh = self.math.Mat(_cuboid(*size)).tr()
        item = self.link.AddShape(mesh)
        if not item.Valid():
            raise RuntimeError(f"RoboDK could not create {name}")
        item.setName(name)
        item.setColor(color)
        item.setPoseAbs(self._matrix(pose))
        self.items[name] = item
        self.last_poses[name] = pose
        return item

    def _deck_center(self, corner):
        return Pose(corner.x + self.layout.deck_width / 2,
                    corner.y + self.layout.deck_depth / 2, corner.z - DECK_HEIGHT)

    def _matrix(self, pose):
        return (self.base * self.offset * self.math.transl(pose.x, pose.y, pose.z)
                * self.math.rotz(math.radians(pose.yaw)))

    def draw(self, frame: Frame):
        layout = self.layout
        poses = {}
        for box_id, pose in frame.boxes.items():
            key = f"Box {box_id}"
            if key not in self.items:
                box = self.boxes[box_id]
                self._shape(key, box.size_mm, pose, BOX_COLOR)
            poses[key] = pose
        for truck, lane in frame.trucks.items():
            origin = layout.truck_origin(lane)
            deck = Pose(origin.x + layout.truck_length / 2, origin.y + layout.truck_depth / 2,
                        origin.z - DECK_HEIGHT)
            cab = Pose(origin.x + layout.truck_length + 65, deck.y, deck.z - 140)
            for key, size, pose, color in (
                (f"Truck {truck} Bed", (layout.truck_length, layout.truck_depth, DECK_HEIGHT),
                 deck, [0.30, 0.35, 0.40]),
                (f"Truck {truck} Cab", (130, min(layout.truck_depth, 400), 330),
                 cab, [0.75, 0.28, 0.22]),
            ):
                if key not in self.items:
                    self._shape(key, size, pose, color)
                poses[key] = pose
        for (truck, slot), corner in frame.cargo_decks.items():
            key = f"Cargo Pallet {truck} {slot + 1}"
            pose = self._deck_center(corner)
            if key not in self.items:
                self._shape(key, (layout.deck_width, layout.deck_depth, DECK_HEIGHT), pose, [0.5, 0.4, 0.3])
            poses[key] = pose
        for pallet, corner in layout.pallets.items():
            if pallet not in frame.blocked_pallets:
                key = f"Pallet {pallet}"
                poses[key] = self._deck_center(corner)
                if key not in self.items:
                    self._shape(key, (layout.deck_width, layout.deck_depth, DECK_HEIGHT),
                                poses[key], PALLET_COLORS[pallet])
        if frame.tool is not None:
            if self.tcp is None:
                if "Tool Position" not in self.items:
                    self._shape("Tool Position", (30, 30, 90), frame.tool, [0.87, 0.28, 0.17])
                poses["Tool Position"] = frame.tool
            if self.robot is not None:
                tcp = frame.tool if self.tcp is not None else frame.tool._replace(z=frame.tool.z + 90)
                target = self.math.invH(self.base) * self._matrix(tcp) * self.math.rotx(math.pi)
                joints = self.robot.SolveIK(target, tool=self.tcp).list()
                if len(joints) >= 6 and all(math.isfinite(j) for j in joints[:6]):
                    self.robot.setJoints(joints[:6])
                else:
                    self.unreachable += 1

        visible = set(poses)
        for key, pose in poses.items():
            if self.last_poses.get(key) != pose:
                self.items[key].setPoseAbs(self._matrix(pose))
                self.last_poses[key] = pose
        for key in self.visible - visible:
            self.items.pop(key).Delete()
            self.last_poses.pop(key)
        self.visible = visible


def animate(scenario: Scenario, events, *, speed=1.0, station=None, robot_file=None, robodk_path=None, headless=False):
    """Replay saved state transitions. Speed changes the display clock only."""
    source = station_path(station) if station else None
    if not math.isfinite(speed) or speed <= 0:
        raise ValueError("RoboDK replay speed must be positive and finite")
    try:
        from robodk import robomath
        from robodk.robolink import RUNMODE_SIMULATE, Robolink
    except ImportError as exc:
        raise RuntimeError("Install the optional RoboDK Python API with 'python -m pip install robodk'.") from exc

    with socket.socket() as port_probe:
        port_probe.bind(("", 0))
        port = port_probe.getsockname()[1]
    args = ["-NEWINSTANCE", "-NOSPLASH", "-HIDDEN"]
    # Keep the API output reader alive. Closing RoboDK stdout can terminate Qt on Windows.
    link = Robolink(port=port, args=args, robodk_path=str(robodk_path) if robodk_path else None,
                    close_std_out=False, quit_on_close=False)
    if not link.isNewInstance():
        link.Disconnect()
        raise RuntimeError("RoboDK could not start an isolated instance. Check the RoboDK application path.")
    finished = False
    try:
        link.setRunMode(RUNMODE_SIMULATE)
        time.sleep(2)  # Let the new station finish loading before creating dynamic items.
        link.Render(False)
        view = RoboDKView(link, robomath, scenario, robot_file, source)
        playback = Playback(scenario, events)
        view.draw(playback.frame(0))
        if not headless:
            link.Render(True)
            link.ShowRoboDK()
            link.ShowMessage("Playback of illustrative UR10 palletizing events", False)
        duration = scenario.environment.duration_s
        if headless:
            for t in sorted({e["time_s"] for e in playback.events if 0 <= e["time_s"] <= duration} | {duration}):
                view.draw(playback.frame(t))
                link.Render(True)
                link.Render(False)
        else:
            start = time.monotonic()
            while True:
                t = min(duration, (time.monotonic() - start) * speed)
                link.Render(False)
                view.draw(playback.frame(t))
                link.Render(True)
                if t >= duration:
                    break
                time.sleep(1 / 30)
        if view.unreachable:
            print(f"역기구학 해를 찾지 못한 프레임 {view.unreachable}개에서 이전 로봇 자세를 유지했습니다.",
                  file=sys.stderr)
        finished = True
    except (OSError, struct.error) as exc:
        raise RuntimeError(f"RoboDK 재생을 완료하지 못했습니다 — {exc}") from exc
    finally:
        try:
            if headless or not finished:
                link.CloseRoboDK()
        except (OSError, struct.error):
            pass  # The user may have closed this instance during playback.
        finally:
            link.Disconnect()
