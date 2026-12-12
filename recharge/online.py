"""Replay all XJTU validation plans before scoring any held-out predictions."""

from pathlib import Path


def add_parser(commands):
    parser = commands.add_parser("online", help="compare known and unknown XJTU regimes")
    parser.add_argument("--stage", choices=("all", "select", "score"), default="all")
    parser.add_argument("--output", type=Path, default=Path("runs/xjtu_online"))


def run(stage: str, output: Path):
    from experiments.xjtu_balance import compare
    from experiments.xjtu_local import blend
    from experiments.xjtu_stream import evaluate, matched
    from recharge.verification import verify_outputs

    if stage not in ("all", "select", "score"):
        raise ValueError(f"Unknown online stage: {stage}")
    stream = evaluate.ROOT / "results"
    plans = (
        (output, stream, ["postprocessing.json", "matched_plan.json"]),
        (output / "balance", compare.OUT, ["weights.json", "shape.json"]),
        (output / "local", blend.OUT, ["weights.json"]),
    )
    if stage in ("all", "select"):
        evaluate.replay("select", output)
        matched.main("select", output)
        compare.replay("select", output / "balance")
        blend.replay("select", output / "local")
        verify_outputs(output, stream, ["validation.csv"])
        verify_outputs(output / "balance", compare.OUT, ["validation_grid.csv"])
        verify_outputs(output / "local", blend.OUT, ["validation_metrics.csv"])
    for folder, published, files in plans:
        verify_outputs(folder, published, files)
    if stage == "select":
        return

    evaluate.replay("score", output)
    matched.main("score", output)
    verify_outputs(output, stream, ["comparison.csv", "matched.csv", "test_cells.csv", "uncertainty.csv"])
    for name, workflow in (("balance", compare), ("local", blend)):
        folder = output / name
        workflow.replay("score", folder)
        verify_outputs(folder, workflow.OUT, ["cells.csv", "comparison.csv", "intervals.csv"])
    verify_outputs(output / "balance", compare.OUT, ["charge_amount.csv"])
