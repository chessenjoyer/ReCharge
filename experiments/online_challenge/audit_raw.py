"""Audit charge boundaries and measured reference agreement. No model selection."""
import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid

from experiments.xjtu_frontier import run_charge as trial
from experiments.xjtu_partial_charge.read_mat import read_cell
from soh.online.charge import measurements


def inspect_cycle(record):
    t = np.atleast_1d(record["relative_time_min"])*60.
    i = np.atleast_1d(record["current_A"])
    active = np.flatnonzero(abs(i) > .04)
    if not len(active) or i[active[0]] <= 0:
        return None
    start = active[0]
    cuts = np.flatnonzero((t[start+1:] < t[start:-1]) | (i[start+1:] < -.04))
    stop = start + 1 + cuts[0] if len(cuts) else len(i)
    if stop-start < 3:
        return None
    # Compare full-record extraction against the prefix with the later discharge deleted.
    prefix = {k: np.atleast_1d(record[k])[:stop]
              for k in ("relative_time_min","voltage_V","current_A","temperature_C")}
    first, full = measurements(prefix), measurements(record)
    if not first:
        if full:
            raise ValueError("Missing prefix is not missing in the full record")
        return None
    np.testing.assert_array_equal(list(first.values()), list(full.values()))
    q = trapezoid(np.maximum(i[start:stop],0.), x=t[start:stop])/3600
    if abs(q-2*first["q"]) > 1e-10:
        raise ValueError("Integrated current differs")
    return int(np.count_nonzero(i[start:stop] < -.04))


def audit(archive, output):
    mapping = trial.load_table(trial.RESULTS/"alignment.csv.gz")
    references = pd.concat([trial.load_table(trial.REFERENCE/"validation.csv.gz").target,
                            trial.load_table(trial.TEST_LABELS).target], verify_integrity=True)
    records = []
    with ZipFile(archive) as source:
        for i, (cell, rows) in enumerate(mapping.groupby(level="cell")):
            name, = [f for f in source.namelist() if Path(f).name == cell+".mat"]
            cycles, summary = read_cell(source.read(name), include_temperature=True)
            indices = rows.raw.to_numpy()
            y = references.loc[rows.index].to_numpy()*2.
            discharge = np.asarray(summary["discharge_capacity_Ah"])[indices]
            diff = np.abs(discharge-y)
            valid, negatives = 0, 0
            keep = set(indices)
            for j, cycle in enumerate(cycles):
                if j not in keep:
                    continue
                negative = inspect_cycle(cycle)
                if negative is not None:
                    valid += 1
                    negatives += negative
            records.append(dict(cell=cell, role="test" if cell in trial.TEST else "train",
                                rows=len(rows), prefix_matches=valid, missing=len(rows)-valid,
                                discharge_samples=negatives, max_label_difference_ah=diff.max(),
                                median_label_difference_ah=np.median(diff)))
            print(i+1, cell, valid, negatives, flush=True)
    data = pd.DataFrame(records)
    if data.discharge_samples.sum() or data.rows.sum()!=23146:
        raise ValueError("Charge or row audit failed")
    output.parent.mkdir(exist_ok=True, parents=True)
    data.to_csv(output,index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",required=True,type=Path)
    parser.add_argument("--out",type=Path,default=Path("runs/online_challenge/charge_audit.csv"))
    args=parser.parse_args()
    audit(args.archive,args.out)
