"""CLI for camera preview and timed simulation with optional RoboDK playback."""
import argparse
from contextlib import redirect_stdout
import json
import sys
from pathlib import Path

from .config import load_profile
from .planning import PLANNERS
from .scenario import load_scenario
from .simulation import run_scenario

ROOT = Path(__file__).resolve().parents[1]
MODES = ("preview", "simulation")


def arguments(argv):
    parser = argparse.ArgumentParser(prog="python -m palletizer", description="상자 인식 미리보기와 온라인 팔레타이징 실험")
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--dataset", type=Path, help="boxes.csv와 trucks.csv가 있는 폴더")
    parser.add_argument("--environment", type=Path, help="시뮬레이션 환경 JSON")
    parser.add_argument("--animate", action="store_true", help="RoboDK GUI로 시뮬레이션 재생")
    parser.add_argument("--station", help="RoboDK .rdk 파일 경로 또는 desktop")
    parser.add_argument("--speed", type=float, help="RoboDK 재생 배속")
    profile = parser.add_mutually_exclusive_group()
    profile.add_argument("--config", type=Path, help="실행 설정 JSON (기본값 configs/demo.json)")
    profile.add_argument("--smart-fac", type=Path, help="기존 smart_fac 작업 폴더에서 인식 설정 읽기")
    parser.add_argument("--menu", action="store_true", help="실행 시 세 모듈을 직접 선택")
    parser.add_argument("--camera", help="demo, image, usb, frame")
    parser.add_argument("--index", type=int, help="USB 카메라 번호")
    parser.add_argument("--image", type=Path, help="저장된 이미지 한 장")
    parser.add_argument("--frame-path", type=Path, help="게시 프로그램의 최신 프레임 경로")
    parser.add_argument("--vision", help="opencv, yolo_pose")
    parser.add_argument("--model", type=Path, help="로컬 YOLO Pose 가중치")
    parser.add_argument("--device", help="YOLO 장치 (cpu 또는 GPU 번호)")
    parser.add_argument("--planner", choices=PLANNERS)
    parser.add_argument("--frames", type=int, help="최대 입력 프레임 수")
    parser.add_argument("--json", action="store_true", help="결과와 사건 이력을 JSON으로 출력")
    return parser.parse_args(argv)


def ask(title, default=""):
    print(f"{title} [{default}] > ", end="", file=sys.stderr, flush=True)
    return input().strip() or default


def choose(title, choices, default):
    names = list(choices)
    options = "  ".join(f"{i}. {name}" for i, name in enumerate(names, 1))
    answer = ask(f"{title}  {options}", default)
    if answer.isdecimal() and 1 <= int(answer) <= len(names):
        return names[int(answer) - 1]
    if answer not in choices:
        raise ValueError(f"지원하지 않는 선택 — {answer}")
    return answer


def configure(args):
    from .cameras import CAMERAS
    from .perception import VISION_BACKENDS

    settings = load_profile(args.config, args.smart_fac)
    source = args.camera or settings["camera"]["source"]
    if args.menu:
        source = choose("카메라", CAMERAS, source)
        if source != "demo" and not settings.get("calibration_path"):
            path = ask("장면 설정 JSON 또는 기존 smart_fac 폴더")
            if not path:
                raise ValueError("보정과 빈 배경을 포함한 설정이 필요합니다")
            if Path(path).is_dir():
                settings = load_profile(smart_fac=path)
            else:
                settings = load_profile(config=path)
    camera = settings["camera"]
    vision = settings["perception"]
    camera["source"] = source
    if args.vision:
        vision["backend"] = args.vision
    if args.planner:
        settings["planner"] = args.planner
    if args.menu:
        vision["backend"] = choose("비전", VISION_BACKENDS, vision["backend"])
        settings["planner"] = choose("적재", PLANNERS, settings["planner"])
        if source == "usb" and args.index is None:
            args.index = int(ask("USB 번호", str(camera.get("index", 0))))
        if source == "image" and args.image is None:
            args.image = ask("이미지 경로", camera.get("image_path", ""))
        if source == "frame" and args.frame_path is None:
            args.frame_path = ask("게시 프레임 경로", camera.get("frame_path", ""))
        if vision["backend"] == "yolo_pose" and args.model is None:
            model = ask("YOLO Pose 가중치", vision.get("model_path", ""))
            if model:
                args.model = Path(model)
    for value, key, source in ((args.image, "image_path", "image"),
                               (args.frame_path, "frame_path", "frame"), (args.index, "index", "usb")):
        if value is not None:
            if camera["source"] != source:
                raise ValueError(f"{key} 옵션에는 --camera {source} 설정이 필요합니다")
            camera[key] = value
    if args.model:
        vision["model_path"] = str(args.model.resolve())
    if args.device:
        vision["device"] = args.device
    return settings


def show(report):
    print(f"[가상 배치 {report['frame']}] {report['camera']} / {report['vision']} / {report['planner']}")
    for box in report["boxes"]:
        placement = box.get("placement")
        if placement:
            coords = ", ".join(f"{placement[k]:g}" for k in ("x_mm", "y_mm", "z_mm"))
            print(f"  {box['box_id']} → {placement['destination']}  ({coords}) mm  {placement['rotation_deg']}°")
        else:
            print(f"  {box['box_id']} 제외 — {box['reason']}")
    if report["rejections"]:
        print(f"  검출 제외 기록 {len(report['rejections'])}건 (사유는 --json으로 확인)")
    if not report["boxes"]:
        print("  검출된 상자 없음")


def preview(args):
    import cv2
    from .runtime import previews

    try:
        settings = configure(args)
        if args.json:
            output = sys.stdout
            # Keep optional model initialization messages out of the JSON stream.
            with redirect_stdout(sys.stderr):
                for report in previews(settings, 1 if args.frames is None else args.frames):
                    print(json.dumps(report, ensure_ascii=False, allow_nan=False), file=output, flush=True)
        else:
            for report in previews(settings, 1 if args.frames is None else args.frames):
                show(report)
    except cv2.error as exc:
        raise RuntimeError(str(exc)) from exc


def simulate(args):
    dataset = args.dataset or ROOT / "datasets" / "scenario_001"
    environment = args.environment or ROOT / "environments" / "default.json"
    planner = args.planner or "greedy"
    replay = bool(args.animate or args.station)
    if args.menu:
        dataset = Path(ask("데이터셋 폴더", str(dataset)))
        environment = Path(ask("실험 환경 JSON", str(environment)))
        planner = choose("적재", PLANNERS, planner)
        replay = choose("재생", ("off", "robodk"), "robodk" if replay else "off") == "robodk"
        if replay and not args.station:
            path = ask("작업장 .rdk 경로 또는 desktop (Enter로 기본 예시)")
            args.station = path or None
    if args.speed is not None and not replay:
        raise ValueError("--speed는 --animate와 함께 사용하세요")
    scenario = load_scenario(dataset, environment)
    result = run_scenario(scenario, planner)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)
    else:
        print(f"[시뮬레이션] {dataset.name} / {environment.name} / {planner} / {result['time_s']:g}초")
        print(f"적재 {len(result['completed'])}개 · 이탈 {len(result['missed'])}개 · "
              f"버퍼 {len(result['in_buffer'])}개 · 벨트 {len(result['on_belt'])}개 · "
              f"운반 중 {len(result['carrying'])}개 · {result['throughput_per_hour']:.1f}개/h")
        for event in result["events"]:
            if event["event"] == "release":
                print(f"  {event['time_s']:g}초  {event['pallet']} → {event['truck_id']}  "
                      f"{len(event['box_ids'])}개 반출 · {event['available_at_s']:g}초 교체 완료 예정")
    if replay:
        from .robodk_scene import animate
        with redirect_stdout(sys.stderr):
            animate(scenario, result["events"], station=args.station, speed=1.0 if args.speed is None else args.speed)


def main(argv=None):
    args = arguments(argv)
    try:
        sim_options = args.dataset or args.environment or args.animate or args.station or args.speed is not None
        mode = args.mode or ("simulation" if sim_options else "preview")
        if args.menu and args.mode is None:
            mode = choose("실행 모드", MODES, mode)
        if mode == "simulation":
            if any(v is not None for v in (args.config, args.smart_fac, args.camera, args.index,
                                           args.image, args.frame_path, args.vision, args.model,
                                           args.device, args.frames)):
                raise ValueError("시뮬레이션에는 카메라·비전 설정을 사용할 수 없습니다")
            simulate(args)
        elif sim_options:
            raise ValueError("데이터셋과 재생 설정은 시뮬레이션 모드에서만 사용할 수 있습니다")
        else:
            preview(args)
    except KeyError as exc:
        sys.exit(f"필수 설정 누락 — {exc}")
    except (ValueError, OSError, TypeError, RuntimeError, EOFError, ImportError) as exc:
        sys.exit(f"실행 오류 — {exc}")


if __name__ == "__main__":
    main()
