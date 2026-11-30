"""Author PIKAN core vs CatBoost, under the chat's battery-disjoint protocol.

Uses the unmodified PIKAN_opt constructor/forward/train_one_epoch and scheduler.
Replaces only outer selection/evaluation: validation-only, deepcopy checkpoint,
correct MAPE denominator, all test rows. This is NOT the published benchmark.
"""
import argparse
import copy
import hashlib
import importlib
import json
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import torch
from catboost import CatBoostRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset

from .pikan_sources import ROOT, COMMIT
from .soh_prototype import load_split, assert_splits
from .soh_metrics import metrics


def author_module(root=None):
    root = (ROOT if root is None else Path(root)).resolve()
    manifest = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
    if manifest['commit'] != COMMIT:
        raise ValueError('Unexpected author version')
    for record in manifest['files']:
        if hashlib.sha256((root / record['path']).read_bytes()).hexdigest() != record['sha256']:
            raise ValueError('Author snapshot changed')
    sys.path.insert(0, str(root))
    module = importlib.import_module('Model.PIKAN_opt')
    if Path(module.__file__).resolve() != root / 'Model/PIKAN_opt.py':
        raise ValueError('Wrong author module resolved')
    module.device = 'cpu'  # Same hardware as CatBoost; do not change installed Torch.
    return module


def pair_indices(frame):
    """Pairs never cross battery boundaries or gaps in known cycle index."""
    left, right = [], []
    for _, group in frame.groupby('battery_id', sort=False):
        cycles = group.cycle_index.to_numpy()
        if np.any(np.diff(cycles) <= 0):
            raise ValueError('Cycle indices must increase per battery')
        valid = np.diff(cycles) == 1
        ids = group.index.to_numpy()
        left.extend(ids[:-1][valid]); right.extend(ids[1:][valid])
    if not left:
        raise ValueError('No adjacent cycle pairs')
    return np.asarray(left), np.asarray(right)


def evaluate(frame, pred):
    truth = frame.capacity.to_numpy() / 2 * 100
    result = metrics(truth, pred * 100)
    per_battery = {bid: metrics(truth[g.index], pred[g.index] * 100)
                   for bid, g in frame.groupby('battery_id')}
    return dict(pooled=result, per_battery=per_battery,
                macro_battery={k: float(np.mean([v[k] for v in per_battery.values()]))
                               for k in ('mae_pp', 'mape_pct', 'rmse_pp')})


def latency(fn):
    for _ in range(10): fn()
    elapsed = []
    for _ in range(100):
        start = time.perf_counter(); fn(); elapsed.append((time.perf_counter()-start)*1000)
    return dict(median_ms=float(np.median(elapsed)), p95_ms=float(np.percentile(elapsed,95)),
                scope='one row, model only, CPU, 100 warm calls; excludes preprocessing and API')


def run(config_path):
    cfg = json.loads(config_path.read_text())
    split = json.loads(Path(cfg['split_config']).read_text()); assert_splits(split)
    if split['nominal_capacity_ah'] != 2:
        raise ValueError('This pilot is explicitly XJTU 2Ah')
    out = Path(cfg['output']); out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(cfg['threads'])
    module = author_module()
    frames = [load_split(Path(cfg['data']),split[f'soh_{s}'],2).reset_index(drop=True)
              for s in ('train','validation','test')]
    features = [c for c in frames[0] if c not in ('battery_id','capacity','cycle_index')] + ['cycle_index']
    if len(features) != 17:
        raise ValueError('Author PIKAN expects 17 inputs')
    raw = [f[features].to_numpy(float) for f in frames]
    transform = make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),
                              MinMaxScaler(feature_range=(-1,1),clip=False)).fit(raw[0])
    x, xv, xt = [transform.transform(a).astype('float32') for a in raw]
    y, yv, yt = [(f.capacity.to_numpy()/2).astype('float32') for f in frames]
    left,right = pair_indices(frames[0])
    # Pair endpoints have twice the interior weight in author's supervised loss.
    # Match this weighting in CatBoost, including boundary cycles.
    weights = np.bincount(np.r_[left,right],minlength=len(x)).astype(float)
    joblib.dump(transform,out/'trusted_preprocessing.joblib')
    provenance = dict(config=cfg, split=split, features=features, author_commit=COMMIT,
                      source_manifest=json.loads((ROOT/'manifest.json').read_text()),
                      runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      data_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                                   for p in sorted(Path(cfg['data']).glob('*.csv'))},
                      rows=[len(f) for f in frames], train_pairs=len(left), device='cpu',
                      versions=dict(torch=torch.__version__,numpy=np.__version__,pandas=pd.__version__),
                      notes=['test batteries previously inspected in earlier experiments; exploratory only',
                             'processed CSV row position is cycle surrogate, not verified raw cycle number',
                             'train-only median + minmax; no target outlier filtering',
                             'one fixed configuration per method; no hyperparameter search',
                             'author architecture and per-batch losses; own outer train/validation/test protocol'])
    (out/'protocol.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')
    runs, predictions = [], []
    for seed in cfg['seeds']:
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        target = out/f'seed{seed}'; target.mkdir()
        cat = CatBoostRegressor(iterations=cfg['catboost_iterations'], depth=cfg['catboost_depth'],
              learning_rate=cfg['catboost_learning_rate'], loss_function='RMSE', random_seed=seed,
              thread_count=cfg['threads'], verbose=False, allow_writing_files=False)
        start = time.perf_counter()
        cat.fit(x,y,sample_weight=weights,eval_set=(xv,yv),early_stopping_rounds=100,use_best_model=True)
        cat_seconds = time.perf_counter()-start
        cat.save_model(str(target/'catboost.cbm'))
        cat_pred = cat.predict(xt)
        runs.append(dict(seed=seed,model='catboost',train_seconds=cat_seconds,
                         best_iteration=cat.get_best_iteration(),tree_count=cat.tree_count_,
                         validation_mse=float(np.mean((cat.predict(xv)-yv)**2)),
                         inference=latency(lambda:cat.predict(xt[:1])),**evaluate(frames[2],cat_pred)))
        print(f'seed={seed} CatBoost completed; training PIKAN',flush=True)
        args = SimpleNamespace(**cfg,save_folder=None,log_dir=None)
        model = module.PIKAN_opt(args)
        dataset = TensorDataset(torch.from_numpy(x[left]),torch.from_numpy(x[right]),
                                torch.from_numpy(y[left,None]),torch.from_numpy(y[right,None]))
        loader = DataLoader(dataset,batch_size=cfg['batch_size'],shuffle=True,
                            generator=torch.Generator().manual_seed(seed),num_workers=0)
        vx = torch.from_numpy(xv)
        best, best_mse, best_epoch, history = None,float('inf'),0,[]
        start = time.perf_counter()
        for epoch in range(1,cfg['epochs']+1):
            losses = model.train_one_epoch(epoch,loader)
            lr = model.scheduler.step()
            model.eval()
            with torch.no_grad(): val = float(np.mean((model.predict(vx).numpy().ravel()-yv)**2))
            if not np.isfinite(val) or not np.isfinite(losses).all():
                raise ValueError('Nonfinite training; do not report a successful comparison')
            history.append(dict(epoch=epoch,data_loss=losses[0],pde_loss=losses[1],
                                trend_loss=losses[2],validation_mse=val,lr=lr))
            if val < best_mse:
                best_mse,best_epoch,best = val,epoch,copy.deepcopy(model.state_dict())
            if epoch % 10 == 0:
                print(f'seed={seed} epoch={epoch} val_mse={val:.7f} best_epoch={best_epoch}',flush=True)
            if epoch-best_epoch >= cfg['patience']: break
        seconds = time.perf_counter()-start
        model.load_state_dict(best); model.eval()
        torch.save(best,target/'pikan_state.pt')
        (target/'history.json').write_text(json.dumps(history,indent=2),encoding='utf-8')
        tx = torch.from_numpy(xt)
        with torch.no_grad():
            pred = model.predict(tx).numpy().ravel()
            infer = latency(lambda:model.predict(tx[:1]))
        runs.append(dict(seed=seed,model='pikan_author_core',train_seconds=seconds,best_epoch=best_epoch,
                         epochs_run=epoch,validation_mse=best_mse,
                         solution_parameters=sum(p.numel() for p in model.solution_u.parameters()),
                         dynamics_parameters=sum(p.numel() for p in model.dynamical_F.parameters()),
                         inference=infer,**evaluate(frames[2],pred)))
        for name,values in [('catboost',cat_pred),('pikan_author_core',pred)]:
            predictions.extend(dict(seed=seed,model=name,battery_id=bid,cycle_index=int(cycle),
                  target_soh_pct=float(truth*100),predicted_soh_pct=float(value*100))
                  for bid,cycle,truth,value in zip(frames[2].battery_id,frames[2].cycle_index,yt,values))
        for handler in list(model.logger.handlers):
            handler.close(); model.logger.removeHandler(handler)
        (out/'runs.json').write_text(json.dumps(runs,indent=2),encoding='utf-8')
        pd.DataFrame(predictions).to_csv(out/'test_predictions.csv',index=False)
    summary = {}
    for name in ('catboost','pikan_author_core'):
        selected = [r for r in runs if r['model']==name]
        summary[name] = {key:dict(mean=float(np.mean([r['pooled'][key] for r in selected])),
                                 seed_std=float(np.std([r['pooled'][key] for r in selected],ddof=1)))
                         for key in ('mae_pp','mape_pct','rmse_pp')}
        summary[name]['mean_train_seconds'] = float(np.mean([r['train_seconds'] for r in selected]))
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config',type=Path,default=Path('configs/pikan_catboost.json'))
    run(parser.parse_args().config)
