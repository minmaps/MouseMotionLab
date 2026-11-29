from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from mousemotion.contracts import TrajectoryRequest
from mousemotion.evaluation import evaluate_artifact
from mousemotion.generation import TrajectoryGenerator
from mousemotion.preprocess import PreprocessConfig, prepare_database
from mousemotion.tasks import TASK_TYPES
from mousemotion.training import TrainConfig, train_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mousemotion", description="MouseMotionLab ML tools")
    subcommands = parser.add_subparsers(dest="command", required=True)

    prepare = subcommands.add_parser("prepare", help="Prepare a SQLite capture dataset")
    prepare.add_argument("--db", required=True, type=Path)
    prepare.add_argument("--output", required=True, type=Path)
    prepare.add_argument("--seed", type=int, default=42)
    prepare.add_argument("--max-length", type=int, default=1_024)
    prepare.add_argument("--min-duration-ms", type=float, default=20.0)
    prepare.add_argument("--max-duration-ms", type=float, default=1_000.0)
    prepare.add_argument("--min-distance-mm", type=float, default=0.5)
    prepare.add_argument(
        "--include-misses",
        action="store_true",
        help="Include missed exercise target clicks (excluded by default).",
    )

    train = subcommands.add_parser("train", help="Train duration and diffusion models")
    train.add_argument("--prepared", required=True, type=Path)
    train.add_argument("--artifact", required=True, type=Path)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--epochs", type=int, default=80)
    train.add_argument("--duration-epochs", type=int, default=120)
    train.add_argument("--batch-size", type=int, default=32)
    train.add_argument("--channels", default="64,128,256,256")
    train.add_argument("--no-attention", action="store_true")
    train.add_argument("--position-loss-weight", type=float, default=0.25)
    train.add_argument("--velocity-loss-weight", type=float, default=0.15)
    train.add_argument("--guidance-scale", type=float, default=1.5)
    train.add_argument("--device", default="auto")

    generate = subcommands.add_parser("generate", help="Generate one trajectory")
    generate.add_argument("--dx", required=True, type=int)
    generate.add_argument("--dy", required=True, type=int)
    generate.add_argument("--dpi", required=True, type=int)
    generate.add_argument("--output-hz", type=int, default=1_000)
    generate.add_argument("--seed", type=int, default=0)
    generate.add_argument("--mode", choices=("baseline", "diffusion"), default="diffusion")
    generate.add_argument("--task-type", choices=TASK_TYPES, default=None)
    generate.add_argument("--target-radius-mm", type=float, default=None)
    generate.add_argument("--target-vx", type=float, default=None)
    generate.add_argument("--target-vy", type=float, default=None)
    generate.add_argument("--init-vx", type=float, default=None)
    generate.add_argument("--init-vy", type=float, default=None)
    generate.add_argument("--start-pitch", type=float, default=None)
    generate.add_argument("--guidance-scale", type=float, default=None)
    generate.add_argument("--artifact", type=Path)
    generate.add_argument("--device", default="auto")
    generate.add_argument("--output", type=Path)
    generate.add_argument("--json-stdout", action="store_true")

    evaluate = subcommands.add_parser("evaluate", help="Evaluate an artifact on held-out data")
    evaluate.add_argument("--prepared", required=True, type=Path)
    evaluate.add_argument("--artifact", required=True, type=Path)
    evaluate.add_argument("--output", required=True, type=Path)
    evaluate.add_argument("--samples", type=int, default=128)
    evaluate.add_argument("--seed", type=int, default=42)
    evaluate.add_argument("--device", default="auto")
    return parser


def run(arguments: argparse.Namespace) -> int:
    if arguments.command == "prepare":
        metadata = prepare_database(
            arguments.db,
            arguments.output,
            config=PreprocessConfig(
                max_length=arguments.max_length,
                min_duration_ms=arguments.min_duration_ms,
                max_duration_ms=arguments.max_duration_ms,
                min_distance_mm=arguments.min_distance_mm,
                split_seed=arguments.seed,
                include_misses=arguments.include_misses,
            ),
        )
        print(json.dumps(metadata, indent=2, sort_keys=True))
        return 0
    if arguments.command == "train":
        channels = tuple(
            int(item.strip()) for item in arguments.channels.split(",") if item.strip()
        )
        metadata = train_pipeline(
            arguments.prepared,
            arguments.artifact,
            config=TrainConfig(
                seed=arguments.seed,
                epochs=arguments.epochs,
                duration_epochs=arguments.duration_epochs,
                batch_size=arguments.batch_size,
                channels=channels,
                use_attention=not arguments.no_attention,
                position_loss_weight=arguments.position_loss_weight,
                velocity_loss_weight=arguments.velocity_loss_weight,
                guidance_scale=arguments.guidance_scale,
                device=arguments.device,
            ),
        )
        print(json.dumps(metadata, indent=2, sort_keys=True, default=list))
        return 0
    if arguments.command == "generate":
        request = TrajectoryRequest(
            dx_counts=arguments.dx,
            dy_counts=arguments.dy,
            dpi=arguments.dpi,
            output_hz=arguments.output_hz,
            seed=arguments.seed,
            mode=arguments.mode,
            task_type=arguments.task_type,
            target_radius_mm=arguments.target_radius_mm,
            target_vel_x_mm_s=arguments.target_vx,
            target_vel_y_mm_s=arguments.target_vy,
            initial_vel_x_mm_s=arguments.init_vx,
            initial_vel_y_mm_s=arguments.init_vy,
            start_pitch_deg=arguments.start_pitch,
            guidance_scale=arguments.guidance_scale,
        )
        generator = TrajectoryGenerator(arguments.artifact, device=arguments.device)
        result = generator.generate(request)
        document = result.to_json(indent=None if arguments.json_stdout else 2)
        if arguments.output:
            arguments.output.parent.mkdir(parents=True, exist_ok=True)
            arguments.output.write_text(document + "\n", encoding="utf-8")
        if arguments.json_stdout or not arguments.output:
            print(document)
        return 0
    if arguments.command == "evaluate":
        report = evaluate_artifact(
            arguments.prepared,
            arguments.artifact,
            arguments.output,
            sample_count=arguments.samples,
            seed=arguments.seed,
            device=arguments.device,
        )
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    raise AssertionError(f"Unhandled command: {arguments.command}")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    arguments = parser.parse_args(argv)
    try:
        return run(arguments)
    except Exception as exception:  # noqa: BLE001 - CLI boundary
        print(f"mousemotion: {exception}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
