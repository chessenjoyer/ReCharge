"""Run ReCharge experiments from the repository root."""

import argparse
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m recharge", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    reproduce = commands.add_parser("reproduce", help="recalculate and check the paper tables")
    reproduce.add_argument("--output", type=Path)
    reproduce.add_argument("--refit-xjtu", type=Path, metavar="ARTIFACTS",
                           help="retrain MLP, CatBoost and RBF on five seeds before scoring")
    commands.add_parser("check", help="verify the release, reports and documentation")
    online = commands.add_parser("online", help="compare known and unknown XJTU regimes")
    online.add_argument("--stage", choices=("all", "select", "score"), default="all")
    online.add_argument("--output", type=Path, default=Path("runs/xjtu_online"))
    args = parser.parse_args(argv)

    if args.command == "reproduce":
        from recharge.reproduction import reproduce as run

        folder = "reproduced_xjtu_refit" if args.refit_xjtu else "reproduced"
        run(args.output or Path("runs") / folder, args.refit_xjtu)
    elif args.command == "check":
        from recharge.verification import check_release

        check_release()
    elif args.command == "online":
        from experiments.xjtu_stream.evaluate import replay
        from experiments.xjtu_stream.matched import main as matched

        stages = ("select", "score") if args.stage == "all" else (args.stage,)
        for stage in stages:
            replay(stage, args.output)
            matched(stage, args.output)


if __name__ == "__main__":
    main()
