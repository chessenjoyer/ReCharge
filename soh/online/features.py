"""Extract features from one cell in acquisition order, before looking up evaluation rows."""
import numpy as np
import pandas as pd

SIGNALS = [
    "q", "available", "initial_I", "initial_V", "average_V", "seconds",
    "temperature_start", "temperature_peak", "temperature_end", "temperature_mean",
    "temp_early", "heating", "cooling", "v2", "v10", "v60", "v180", "v600",
    "above3.8", "above4.1", "above4.19", "tail0.2", "tail0.5",
]
CHANGES = ["q", "initial_V", "v60", "average_V", "temperature_start", "temperature_peak",
           "temperature_end", "heating", "above4.19"]


def _since_peak(q, span):
    peak = q.rolling(span, min_periods=1).max()
    since = q.groupby(q.ge(peak).cumsum()).cumcount()
    return peak, since


def charge_history(frame):
    """Features are available when the current charge phase ends. No cell or batch ID."""
    x = frame.loc[:, SIGNALS].copy().reset_index(drop=True)
    if not np.isfinite(x.to_numpy()).all():
        raise ValueError("Invalid input charge measurements")
    q = x.q
    x["age"] = np.arange(len(x)) / 500
    x["polarization"] = x.v10 - x.initial_V
    x["voltage_rise"] = x.v60 - x.v10
    x["temp_delta"] = x.temperature_end - x.temperature_start
    x["cv_share"] = x["above4.19"] / q.clip(lower=.05)
    delta = x[CHANGES].diff().fillna(0.)
    variation = delta.q.abs().ewm(span=13, adjust=False).mean()
    x["variation"] = variation
    changes = [delta.add_prefix("diff_")]
    for span in (5, 25):
        dev = x[CHANGES] - x[CHANGES].ewm(span=span, adjust=False).mean()
        changes.append(dev.add_prefix(f"dev{span}_"))

    # Repeated loads: project the change at the same point of the previous pattern.
    for lag in (1, 2, 3, 4, 5, 6, 11):
        x[f"dq{lag}"] = delta.q.shift(lag, fill_value=0.)
    for lag in (5, 6, 11):
        gap = q.diff(lag)
        x[f"drift{lag}"] = gap.fillna(0.)
        x[f"err{lag}"] = gap.abs().ewm(span=19, adjust=False).mean().fillna(.05)
    periodic = (1 - x.err5 / (variation + .0002)).clip(0, 1)
    x["repeat5"] = periodic
    x["phase_step"] = x.dq4.clip(-.06, .06)
    x["cyclic"] = q + periodic * x.phase_step

    # Variable depth of discharge: charge from a recent deep cycle is more informative.
    for span in (6, 11, 21):
        peak, since = _since_peak(q, span)
        x[f"peak{span}"] = peak
        x[f"since{span}"] = since.clip(upper=span)
        x[f"distance{span}"] = peak - q
        x[f"spread{span}"] = q.rolling(span, min_periods=1).std(ddof=0)
    x["peak_drift"] = x.peak6.diff(6).fillna(0.)
    x["trend"] = x.peak11.diff(11).fillna(0.)
    x["irregular"] = ((variation - .0025) / .008).clip(0, 1)
    x["slow"] = (x.initial_I.round().ne(4)).expanding().mean()
    x["envelope"] = x.peak6.where(x.slow < .5, x.peak11)
    ramp = ((x.err6 - x.err5) / (variation + .0005)).clip(0, 1)
    repeat = (1.7 * periodic + .45 * ramp).clip(0, 1)
    use_peak = x.irregular * (1 - repeat)
    x["anchor"] = x.cyclic + use_peak * (x.envelope - x.cyclic)
    x["anchor"] = x.anchor.where(q.cummax() >= .75, .96 - .10*x.age)
    x["offset"] = x.anchor - q
    x["jump"] = x.anchor.diff().fillna(0.)
    return pd.concat([x, *changes], axis=1)
