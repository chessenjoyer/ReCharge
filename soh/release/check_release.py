"""Check committed benchmark artifacts without model weights or raw data."""

from soh.constants import SUPERVISOR_REPORT_NAME

from soh.release.check_common import EPSILON, MODEL_LIMIT, REPO, ROOT, SCOPES, equal, read_rows, verify
from soh.release.check_documents import check_presentations, check_supervisor_report
from soh.release.check_liu import check_charge_alignment, check_comparison, check_liu_compact
from soh.release.check_ncm import check_ncm, validate_regime_comparison
from soh.release.check_peng import check_peng_online, check_peng_physics
from soh.release.check_runs import check_final_replay, check_full_run
from soh.release.summary import ncm_regime_lines, read_best_observed, read_final, read_replay_recipes, table71_lines
from soh.release.xjtu_readme import format_number, heldout_rows, update_xjtu_readmes

__all__ = [
    "EPSILON", "MODEL_LIMIT", "REPO", "ROOT", "SCOPES", "SUPERVISOR_REPORT_NAME",
    "check_comparison", "check_final_replay", "check_full_run", "check_liu_compact",
    "check_ncm", "check_peng_online", "check_peng_physics", "check_presentations",
    "check_supervisor_report", "validate_regime_comparison", "main",
    "equal", "read_rows", "verify", "format_number", "heldout_rows", "update_xjtu_readmes",
    "ncm_regime_lines", "read_best_observed", "read_final", "read_replay_recipes", "table71_lines",
]


def main():
    check_charge_alignment()
    final = read_final()
    dev, test = check_comparison(final)
    check_liu_compact()
    check_ncm()
    check_final_replay(final)
    check_peng_online()
    check_peng_physics()
    check_full_run()
    update_xjtu_readmes(REPO, check=True)
    links = check_presentations(final)
    print(f"Checked {len(final)} cohorts, {dev} development and {test} test batteries, {links} local Markdown links.")
    print("Final replays, Liu and NCM scores, Peng physics and filter results, README tables and the notebook snapshot match their sources.")
