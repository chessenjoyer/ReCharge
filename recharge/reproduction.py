"""Replay validation, score the locked ensembles and publish only verified results."""

from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory

from experiments.xjtu_capacity import evaluate, heldout
from soh.constants import PROCESSED_RESULTS
from soh.peng import online_selection
from recharge.comparisons import archive_averages, write_article_tables
from recharge.verification import check_release, verify_outputs


def replay_peng(output):
    output.mkdir()
    online_selection.select(PROCESSED_RESULTS, output)
    online_selection.score(PROCESSED_RESULTS, output)
    verify_outputs(output, PROCESSED_RESULTS / "peng_online_selection",
                   ["plans.json", "validation_candidates.csv", "validation_summary.csv", "test_cells.csv",
                    "test_by_seed.csv", "paired_intervals.csv", "comparison.csv"])


def replay_xjtu(output, refit_artifacts=None):
    output.mkdir()
    evaluate.evaluate(output, inputs=heldout.RESULTS)
    verify_outputs(output, heldout.RESULTS, ["selection.json", "comparison.csv", "by_group.csv",
                                            "selected_by_group.csv", "selected_by_cell.csv"])
    components = heldout.RESULTS / "selected_components_test.csv.gz"
    if refit_artifacts is not None:
        from experiments.xjtu_capacity.refit_selected import refit

        refit(refit_artifacts.resolve(), output)
        components = output / components.name
        verify_outputs(output, heldout.RESULTS, [components.name])
    heldout.score(components, output)
    verify_outputs(output, heldout.RESULTS, ["heldout_comparison.csv", "heldout_by_seed.csv",
                                            "heldout_by_cell.csv", "heldout_predictions.csv.gz"])


def reproduce(output, refit_xjtu=None):
    output = Path(output).resolve()
    if output.exists() and not output.is_dir():
        raise ValueError(f"Expected an output directory: {output}")
    if output.exists() and any(output.iterdir()) and not (output / "article_metrics.csv").is_file():
        raise ValueError(f"Choose an empty directory or a previous reproduction: {output}")
    if refit_xjtu is None and (output / "xjtu/selected_components_test.csv.gz").exists():
        raise ValueError("This output contains refitted XJTU components. Use --refit-xjtu or a separate --output.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp)
        replay_peng(stage / "peng")
        replay_xjtu(stage / "xjtu", refit_xjtu)
        archive_averages(stage)
        protocols, groups = write_article_tables(stage)
        check_release()
        if output.exists():
            copytree(stage, output, dirs_exist_ok=True)
        else:
            stage.rename(output)
    print(f"Verified {groups} article rows in {protocols} protocols. Results: {output}")
    if refit_xjtu is not None:
        print(f"Refitted MLP, CatBoost and RBF on five seeds: {output / 'xjtu/selected_components_test.csv.gz'}")
    print("Peng: validation selection and test from cell scores. Pooled XJTU: validation and test from cycle predictions.")
    print("Zhao: test from cell scores. Wang and Yohannes: archive run averages. Other article entries use saved metrics.")
