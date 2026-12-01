"""Experiment 25: reproduce the rating screen and compare its raters with gpt-6.1-sol."""
import argparse
import json
import sys
from pathlib import Path

if not __package__:  # Support both the repository's run.py convention and python -m.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "experiments." + Path(__file__).resolve().parent.name

from .agreement import compare
from .batch_judge import api_client, plan, poll, storage, submit
from .inputs import DEFAULT_BUNDLE, HERE, prepare


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "plan", "batch-submit", "batch-poll", "compare"):
        cmd = subs.add_parser(name)
        if name in ("prepare", "plan", "compare"):
            cmd.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE, help="rating-02 directory")
        if name != "prepare":
            cmd.add_argument("--condition", choices=("text_only", "screen", "paired"), help="default: text_only")
            cmd.add_argument("--run-dir", type=Path, help="override the condition's run directory")
        if name == "plan":
            cmd.add_argument("--trajectory-root", type=Path, help="strategy_instruction_scenario_v1 directory for paired inputs")
        if name == "batch-poll":
            cmd.add_argument("--interval", type=int, default=30, help="seconds between status checks")
            cmd.add_argument("--batch-id", help="recover an existing batch for this uploaded file")
        if name == "compare":
            cmd.add_argument("--workbook", type=Path, help="human ratings workbook containing 全回答")
            cmd.add_argument("--human-only", action="store_true", help="compute the offline human baseline")
    args = parser.parse_args(argv)
    if args.command == "prepare":
        with storage.run_lock(HERE / "results"):
            n = prepare(args.bundle.expanduser())
        print(f"Prepared configs/judge.yaml and data/translations.csv ({n} events).")
        return 0
    default_run = "round_002" if args.condition == "screen" else f"{args.condition or 'text_only'}/round_002"
    directory = (args.run_dir or HERE / "results" / default_run).expanduser()
    with storage.run_lock(directory):
        condition = args.condition or "text_only"
        manifest_path = directory / "manifest.json"
        if manifest_path.exists():
            saved_condition = storage.read_json(manifest_path).get("input_condition", "screen")
            if args.condition and args.condition != saved_condition:
                parser.error(f"The saved run uses {saved_condition}, not {args.condition}")
            condition = saved_condition
        if args.command == "plan":
            manifest = plan(args.bundle.expanduser(), directory, condition,
                            args.trajectory_root.expanduser() if args.trajectory_root else None)
            n = sum(len(r["choices"]) for r in manifest["requests"].values())
            print(f"{directory}: {condition}, {manifest['events']} events, {len(manifest['requests'])} requests, {n} judgements.")
        elif args.command == "batch-submit":
            api = api_client()
            print(json.dumps(submit(directory, api), ensure_ascii=False), flush=True)
            report = poll(directory, api, 30)
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0 if report["complete"] else 1
        elif args.command == "batch-poll":
            if args.interval < 1:
                parser.error("--interval must be at least 1 second")
            report = poll(directory, api_client(), args.interval, args.batch_id)
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0 if report["complete"] else 1
        else:
            workbook = args.workbook or (args.bundle / "20261127提出分_人手評価.xlsx")
            slots, raters = compare(directory, workbook.expanduser(), args.human_only)
            print(f"{directory}: {slots} event/criterion pairs × {raters} human raters.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
