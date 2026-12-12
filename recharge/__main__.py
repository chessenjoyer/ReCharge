"""Run ReCharge experiments from the repository root."""

import argparse
from pathlib import Path

from recharge import online


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m recharge", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    reproduce = commands.add_parser("reproduce", help="recalculate and check the paper tables")
    reproduce.add_argument("--output", type=Path)
    reproduce.add_argument("--refit-xjtu", type=Path, metavar="ARTIFACTS",
                           help="retrain MLP, CatBoost and RBF on five seeds before scoring")
    commands.add_parser("check", help="verify the release, reports and documentation")
    frontier = commands.add_parser("frontier", help="verify validation weights and score the shared charge model")
    frontier.add_argument("--output", type=Path, default=Path("runs/frontier"))
    online.add_parser(commands)
    args = parser.parse_args(argv)

    if args.command == "reproduce":
        from recharge.reproduction import reproduce as run

        folder = "reproduced_xjtu_refit" if args.refit_xjtu else "reproduced"
        run(args.output or Path("runs") / folder, args.refit_xjtu)
    elif args.command == "check":
        from recharge.verification import check_release

        check_release()
    elif args.command == "frontier":
        from recharge.frontier import replay

        replay(args.output)
    elif args.command == "online":
        online.run(args.stage, args.output)


if __name__ == "__main__":
    main()
