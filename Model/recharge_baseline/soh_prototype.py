"""A04-inspired comparison: ridge, MLP, monotone-rate PINN on 8 XJTU cells.

Not PINN4SOH replication: fixed battery-disjoint split; train-only scaling;
no target-based row filtering; simplified dynamics loss; no RUL prediction.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error

def load_split(directory, ids, nominal):
    frames = []
    if nominal <= 0:
        raise ValueError('Positive nominal capacity required')
    for name in ids:
        frame = pd.read_csv(directory / f'{name}.csv')
        if 'capacity' not in frame:
            raise ValueError('Expected capacity column in Ah')
        if not np.isfinite(frame.capacity.to_numpy(float)).all():
            raise ValueError(f'Nonfinite target in {name}')
        frame = frame.replace([np.inf, -np.inf], np.nan)
        frame['cycle_index'] = np.arange(len(frame), dtype=float)
        frame['battery_id'] = name
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)

def assert_splits(config):
    groups = [config[f'soh_{s}'] for s in ('train', 'validation', 'test')]
    if any(not g or len(g) != len(set(g)) for g in groups):
        raise ValueError('Empty/duplicate split')
    if any(set(groups[i]) & set(groups[j]) for i in range(3) for j in range(i+1,3)):
        raise ValueError('Battery leakage between splits')

def neural_fit(x, y, xv, yv, config, physics):
    import torch
    from torch import nn
    torch.manual_seed(config['seed'])
    torch.set_num_threads(2)
    model = nn.Sequential(nn.Linear(x.shape[1],32), nn.Tanh(), nn.Linear(32,16), nn.Tanh(), nn.Linear(16,1))
    rate = nn.Sequential(nn.Linear(x.shape[1]-1,16), nn.Tanh(), nn.Linear(16,1), nn.Softplus())
    opt = torch.optim.Adam(list(model.parameters()) + (list(rate.parameters()) if physics else []), lr=config['learning_rate'])
    tx = torch.tensor(x, dtype=torch.float32); ty = torch.tensor(y[:,None],dtype=torch.float32)
    vx = torch.tensor(xv,dtype=torch.float32); vy = torch.tensor(yv[:,None],dtype=torch.float32)
    best, best_loss, history = None, float('inf'), []
    for epoch in range(config['epochs']):
        opt.zero_grad(); inputs = tx.detach().clone().requires_grad_(physics)
        pred = model(inputs); data_loss = ((pred-ty)**2).mean()
        physics_loss = torch.tensor(0.)
        if physics:
            # Partial derivative in STANDARDIZED cycle coordinate, not a calendar prognosis.
            du = torch.autograd.grad(pred.sum(),inputs,create_graph=True)[0][:,-1:]
            physics_loss = ((du + rate(inputs[:,:-1]))**2).mean()
        loss = data_loss + config['physics_weight']*physics_loss
        loss.backward(); opt.step()
        with torch.no_grad(): val = float(((model(vx)-vy)**2).mean())
        history.append({'epoch':epoch+1,'train_mse':float(data_loss.detach()),'physics_loss':float(physics_loss.detach()),'validation_mse':val})
        if val < best_loss:
            best_loss = val; best = copy.deepcopy(model.state_dict())
    model.load_state_dict(best); model.eval()
    return model, history

def run(config_path, directory, output):
    config = json.loads(config_path.read_text()); assert_splits(config)
    frames = [load_split(directory,config[f'soh_{s}'],config['nominal_capacity_ah']) for s in ('train','validation','test')]
    features = [c for c in frames[0] if c not in ('capacity','battery_id','cycle_index')] + ['cycle_index']
    if any(set(f.columns)!=set(frames[0].columns) for f in frames):
        raise ValueError('Feature schemas differ')
    x, xv, xt = [f[features].to_numpy(float) for f in frames]
    y, yv, yt = [f.capacity.to_numpy(float)/config['nominal_capacity_ah'] for f in frames]
    scaler = make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),StandardScaler()).fit(x)
    sx, sv, st = [scaler.transform(a) for a in (x,xv,xt)]
    ridge = make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),StandardScaler(),Ridge(alpha=1.0)).fit(x,y)
    predictions = {'train_mean':np.full(len(yt),y.mean()),'ridge':ridge.predict(xt)}
    output.mkdir(parents=True,exist_ok=True)
    import torch
    for name, physics in [('mlp',False),('pinn_monotone_rate',True)]:
        model, history = neural_fit(sx,y,sv,yv,config,physics)
        with torch.no_grad(): predictions[name] = model(torch.tensor(st,dtype=torch.float32)).numpy().ravel()
        torch.save(model.state_dict(),output/f'{name}.pt')
        (output/f'{name}_history.json').write_text(json.dumps(history),encoding='utf-8')
    import joblib
    joblib.dump({'ridge':ridge,'scaler':scaler,'features':features,'config':config},output/'trusted_local_bundle.joblib')
    rows, metrics = [], {}
    for name,pred in predictions.items():
        battery_mae = {bid:float(mean_absolute_error(yt[frames[2].battery_id==bid],pred[frames[2].battery_id==bid])*100) for bid in config['soh_test']}
        metrics[name] = {'mae_pp':float(mean_absolute_error(yt,pred)*100),'macro_battery_mae_pp':float(np.mean(list(battery_mae.values()))),'per_battery_mae_pp':battery_mae}
        rows += [dict(model=name,battery_id=b,cycle_index=int(c),target_soh_pct=float(t*100),predicted_soh_pct=float(p*100)) for b,c,t,p in zip(frames[2].battery_id,frames[2].cycle_index,yt,pred)]
    pd.DataFrame(rows).to_csv(output/'test_predictions.csv',index=False)
    report = dict(mode='public_processed_xjtu_not_customer',article='A04',replication=False,
                  target='capacity / 2Ah * 100; current SoH, not 30-day prognosis',
                  config=config,features=features,metrics=metrics,rows=[len(f) for f in frames],
                  qc={'policy':'nonfinite features -> train median; targets never imputed; no rows removed',
                      'missing_features_by_split':[f[features].isna().sum().to_dict() for f in frames]},
                  files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(directory.glob('2C_battery-*.csv'))},
                  limitations=['8 batteries in one 2C group; only 2 test batteries','single seed; no population confidence interval','upstream feature extraction not independently audited','physics assumption excludes recovery; not author PDE','processed laboratory input, no BMS transfer established'])
    (output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(metrics,indent=2))
    return report

if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,default=Path('configs/article_prototypes.json'));p.add_argument('--data',type=Path,default=Path('data/article_xjtu'));p.add_argument('--output',type=Path,default=Path('artifacts/article_prototypes/soh'))
    a=p.parse_args();run(a.config,a.data,a.output)
