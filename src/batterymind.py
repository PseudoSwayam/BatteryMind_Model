"""BatteryMind current-data pipeline. Raw data is only read, never modified."""
from __future__ import annotations

import json
import logging
import math
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.io
from sklearn.ensemble import ExtraTreesRegressor, IsolationForest, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import (confusion_matrix, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, recall_score,
                             r2_score, average_precision_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "dataset" / "raw"
OUT = ROOT / "results"
MODELS = ROOT / "models"
LOG = logging.getLogger("batterymind")
NOMINAL_AH = 2.0  # NASA primary README: rated capacity is 2 Ah; EOL 1.4 Ah (70%).
NASA_FILES = [RAW / "NASA_Battery_Dataset" / "1. BatteryAgingARC-FY08Q4" / f"B{i:04}.mat" for i in (5, 6, 7, 18)]

def matlab_scalar(value):
    if isinstance(value, np.ndarray) and value.size == 1:
        return value.item()
    return value

def array_or_empty(value):
    if value is None:
        return np.array([], dtype=float)
    try:
        raw = np.asarray(value).reshape(-1)
        # Complex impedance values are preserved as magnitudes for scalar features;
        # raw MAT files remain untouched.
        if np.iscomplexobj(raw):
            raw = np.abs(raw)
        return raw.astype(float, copy=False)
    except (TypeError, ValueError):
        return np.array([], dtype=float)

def iter_records(mat):
    """Yield the struct object(s) in old-style NASA MAT files."""
    if isinstance(mat, np.ndarray):
        yield from mat.reshape(-1)
    elif mat is not None:
        yield mat

def load_nasa_file(path: Path, source="NASA Ames PCoE Battery Aging, FY08Q4"):
    d = scipy.io.loadmat(path, squeeze_me=True, struct_as_record=False)
    key = path.stem
    if key not in d:
        raise ValueError(f"Expected MATLAB variable {key!r}; found {list(d)}")
    cycle_records = list(iter_records(getattr(d[key], "cycle", None)))
    rows, ts = [], []
    for op_index, c in enumerate(cycle_records):
        kind = str(matlab_scalar(c.type)).lower()
        dat = c.data
        cyc = sum(1 for prev in cycle_records[:op_index] if str(matlab_scalar(prev.type)).lower() == "discharge") + 1
        names = set(getattr(dat, "_fieldnames", []) or [])
        vals = {name: array_or_empty(getattr(dat, name, None)) for name in
                ("Voltage_measured", "Current_measured", "Temperature_measured", "Time")}
        n = max((len(v) for v in vals.values()), default=0)
        if n:
            frame = pd.DataFrame({k: pd.Series(v) for k, v in vals.items()})
            frame["battery_id"] = key
            frame["cycle_index"] = cyc
            frame["operation_type"] = kind
            frame["source"] = source
            frame["chemistry"] = "Li-ion (NASA dataset; exact cathode chemistry not specified in README)"
            frame["ambient_temperature_c"] = float(matlab_scalar(c.ambient_temperature))
            ts.append(frame)
        if kind not in ("charge", "discharge", "impedance"):
            continue
        row = {"battery_id": key, "cycle_index": cyc, "operation_type": kind,
               "source": source, "chemistry": "Li-ion (exact cathode chemistry unspecified)",
               "ambient_temperature_c": float(matlab_scalar(c.ambient_temperature)),
               "discharge_capacity_ah": np.nan, "charge_capacity_ah": np.nan,
               "internal_resistance": np.nan, "charge_transfer_resistance": np.nan,
               "impedance": np.nan}
        for name, prefix in (("Voltage_measured", "voltage"), ("Current_measured", "current"),
                             ("Temperature_measured", "temperature")):
            a = vals[name]
            row.update({f"{prefix}_{stat}": getattr(np, stat)(a) if len(a) else np.nan
                        for stat in ("min", "max", "mean", "std")})
        t = vals["Time"]
        row["elapsed_time_s"] = float(t[-1] - t[0]) if len(t) > 1 else np.nan
        row["charge_duration_s"] = row["elapsed_time_s"] if kind == "charge" else np.nan
        row["discharge_duration_s"] = row["elapsed_time_s"] if kind == "discharge" else np.nan
        if kind == "discharge" and "Capacity" in names:
            row["discharge_capacity_ah"] = float(array_or_empty(dat.Capacity)[0])
        if kind == "impedance":
            for matname, col in (("Re", "internal_resistance"), ("Rct", "charge_transfer_resistance"),
                                 ("Battery_impedance", "impedance")):
                if matname in names:
                    a = array_or_empty(getattr(dat, matname))
                    if len(a): row[col] = float(np.nanmedian(a))
        rows.append(row)
    return pd.DataFrame(rows), pd.concat(ts, ignore_index=True) if ts else pd.DataFrame()

def nasa_data():
    cycles, times = [], []
    for p in NASA_FILES:
        try:
            c, t = load_nasa_file(p)
            cycles.append(c); times.append(t)
            LOG.info("Loaded %s: %d operation records", p.name, len(c))
        except Exception:
            LOG.exception("Failed NASA file %s", p)
    return pd.concat(cycles, ignore_index=True), pd.concat(times, ignore_index=True)

def make_features(cycles, timeseries=None):
    # One cycle-level row per discharge, with nearest-cycle charge and impedance records.
    dis = cycles[cycles.operation_type.eq("discharge")].copy().sort_values(["battery_id", "cycle_index"])
    if dis.empty: return dis
    aux = cycles[cycles.operation_type.isin(["charge", "impedance"])].sort_values("cycle_index")
    for bid, idx in dis.groupby("battery_id").groups.items():
        sub = cycles[cycles.battery_id.eq(bid)]
        for typ, cols in (("charge", ["charge_duration_s"]),
                          ("impedance", ["internal_resistance", "charge_transfer_resistance", "impedance"])):
            a = sub[sub.operation_type.eq(typ)].set_index("cycle_index")
            for col in cols:
                if col in a:
                    # Multiple operations may map to one discharge-cycle index.
                    # Keep the latest available operation, then carry it forward.
                    series = a[col].groupby(level=0).last()
                    if len(series):
                        query = dis.loc[idx, "cycle_index"].astype(int).to_numpy()
                        span = range(int(series.index.min()), int(max(query)) + 1)
                        dis.loc[idx, col] = series.reindex(span).ffill().reindex(query).to_numpy()
    dis["capacity_fade_percent"] = (1 - dis.discharge_capacity_ah / NOMINAL_AH) * 100
    dis["soh_percent"] = dis.discharge_capacity_ah / NOMINAL_AH * 100
    grp = dis.groupby("battery_id", sort=False)
    dis["capacity_fade_rate"] = grp.discharge_capacity_ah.diff().mul(-1)
    # Strictly past/current rolling slope; shift before fitting so current target is not included.
    dis["rolling_capacity_slope"] = np.nan
    for _, ids in grp.groups.items():
        ix = list(ids)
        y = dis.loc[ix, "discharge_capacity_ah"].to_numpy()
        x = dis.loc[ix, "cycle_index"].to_numpy()
        slope = [np.nan]
        for i in range(1, len(ix)):
            start = max(0, i - 5)
            slope.append(float(np.polyfit(x[start:i+1], y[start:i+1], 1)[0]) if i > start else np.nan)
        dis.loc[ix, "rolling_capacity_slope"] = slope
    dis["capacity_lag_1"] = grp.discharge_capacity_ah.shift(1)
    dis["capacity_lag_2"] = grp.discharge_capacity_ah.shift(2)
    dis["voltage_slope"] = np.nan
    if timeseries is not None and not timeseries.empty:
        slopes=[]
        for (bid, cyc), sample in timeseries[timeseries.operation_type.eq("discharge")].groupby(["battery_id","cycle_index"],sort=False):
            sample=sample[["Time","Voltage_measured"]].dropna()
            slope=float(np.polyfit(sample.Time.to_numpy(),sample.Voltage_measured.to_numpy(),1)[0]) if len(sample)>1 else np.nan
            slopes.append((bid,cyc,slope))
        slope_map={(b,c):v for b,c,v in slopes}
        dis["voltage_slope"]=[slope_map.get((b,c),np.nan) for b,c in zip(dis.battery_id,dis.cycle_index)]
    dis["temperature_rise"] = dis.temperature_max - dis.ambient_temperature_c
    # NASA README specifies a 1.4 Ah/70% nominal capacity EOL.
    dis["eol_cycle"] = np.nan
    for bid, ids in grp.groups.items():
        sub = dis.loc[ids]
        eol = sub.loc[sub.discharge_capacity_ah.le(0.70 * NOMINAL_AH), "cycle_index"]
        if len(eol): dis.loc[ids, "eol_cycle"] = int(eol.iloc[0])
    dis["rul_cycles"] = dis.eol_cycle - dis.cycle_index
    dis["rul_censored"] = dis.eol_cycle.isna()
    return dis

def metrics(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    # Exclude near-zero labels (below 5% of the task's maximum magnitude) from
    # MAPE so late-life RUL does not dominate the percentage error.
    mape_floor=max(1e-8,.05*float(np.nanmax(np.abs(y)))) if len(y) else 1e-8
    valid=np.abs(y)>=mape_floor
    return {"mae": mean_absolute_error(y, pred), "rmse": mean_squared_error(y, pred) ** .5,
            "r2": r2_score(y, pred) if len(y) > 1 else np.nan,
            "mape_percent": float(np.mean(np.abs((y-pred)[valid]/y[valid]))*100)
            if np.any(valid) else np.nan}

def grouped_regression(frame, target, feats, task, metrics_rows, pred_rows, model_dir):
    from sklearn.model_selection import LeaveOneGroupOut
    data = frame.dropna(subset=[target]).copy()
    groups = data.battery_id.to_numpy()
    if len(np.unique(groups)) < 2:
        LOG.warning("Skipping %s: fewer than two batteries", task); return
    model_builders = {"Ridge": lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge()),
                      "RandomForest": lambda: make_pipeline(SimpleImputer(strategy="median"), RandomForestRegressor(n_estimators=300,min_samples_leaf=2,random_state=42,n_jobs=-1)),
                      "ExtraTrees": lambda: make_pipeline(SimpleImputer(strategy="median"), ExtraTreesRegressor(n_estimators=300,min_samples_leaf=2,random_state=42,n_jobs=-1))}
    if task == "rul":
        model_builders["LinearRegression"] = lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LinearRegression())
    try:
        from catboost import CatBoostRegressor
        model_builders["CatBoost"] = lambda: make_pipeline(SimpleImputer(strategy="median"), CatBoostRegressor(verbose=False,random_seed=42,iterations=300))
    except ImportError: metrics_rows.append({"task":task,"model":"CatBoost","status":"skipped","reason":"catboost is not installed"})
    try:
        from xgboost import XGBRegressor
        if task == "soh": model_builders["XGBoost"] = lambda: make_pipeline(SimpleImputer(strategy="median"), XGBRegressor(n_estimators=300,random_state=42,n_jobs=-1))
    except ImportError:
        if task == "soh": metrics_rows.append({"task":task,"model":"XGBoost","status":"skipped","reason":"xgboost is not installed"})
    logo = LeaveOneGroupOut()
    permodel = {}
    for name, build in model_builders.items():
        try:
            all_true, all_pred = [], []
            for train, test in logo.split(data[feats], data[target], groups):
                model = build(); model.fit(data.iloc[train][feats], data.iloc[train][target])
                pred = model.predict(data.iloc[test][feats])
                all_true.extend(data.iloc[test][target]); all_pred.extend(pred)
                pred_rows.extend({"task":task,"model":name,"battery_id":b,"cycle_index":c,"actual":a,"predicted":float(p)}
                                 for b,c,a,p in zip(data.iloc[test].battery_id,data.iloc[test].cycle_index,data.iloc[test][target],pred))
            m = metrics(all_true,all_pred); permodel[name] = (all_true,all_pred)
            metrics_rows.append({"task":task,"model":name,"status":"trained","validation":"LeaveOneBatteryOut","n_batteries":len(np.unique(groups),),"n_records":len(data),**m})
            final = build(); final.fit(data[feats], data[target]); model_dir.mkdir(parents=True,exist_ok=True); joblib.dump(final,model_dir/f"{task}_{name.lower()}.joblib")
            estimator = final.steps[-1][1] if hasattr(final, "steps") else final
            importance = getattr(estimator, "feature_importances_", None)
            if importance is None and hasattr(estimator, "coef_"):
                importance = np.abs(np.asarray(estimator.coef_)).reshape(-1)
            if importance is not None and len(importance) == len(feats):
                table = pd.DataFrame({"task":task,"model":name,"feature":feats,"importance":importance}).sort_values("importance",ascending=False)
                table.to_csv(OUT/"reports"/f"{task}_{name.lower()}_feature_importance.csv",index=False)
                if name in ("ExtraTrees", "RandomForest"):
                    fig, ax = plt.subplots(figsize=(8,5)); top=table.head(12).sort_values("importance")
                    ax.barh(top.feature,top.importance); ax.set(title=f"{task.upper()} feature importance ({name})",xlabel="Importance")
                    fig.tight_layout(); fig.savefig(OUT/"plots"/f"{task}_{name.lower()}_feature_importance.png",dpi=140); plt.close(fig)
        except Exception as e:
            LOG.exception("Model failed: %s %s",task,name); metrics_rows.append({"task":task,"model":name,"status":"failed","reason":repr(e)})
    if permodel:
        fig, ax = plt.subplots(figsize=(6,5))
        first = next(iter(permodel.values())); ax.scatter(first[0],first[1],alpha=.6)
        lo=min(min(first[0]),min(first[1])); hi=max(max(first[0]),max(first[1])); ax.plot([lo,hi],[lo,hi],'k--')
        ax.set(xlabel="Observed",ylabel="Out-of-fold prediction",title=f"{task.upper()} leave-one-battery-out")
        fig.tight_layout(); fig.savefig(OUT/"plots"/f"{task}_predictions.png",dpi=150); plt.close(fig)

def train_rul(frame, metrics_rows, pred_rows):
    # RUL predictors may use current capacity, cycle, lags, historical rolling slope only.
    features=["cycle_index","discharge_capacity_ah","capacity_lag_1","capacity_lag_2","rolling_capacity_slope","capacity_fade_rate","voltage_mean","voltage_std","current_mean","temperature_mean","internal_resistance"]
    use=frame[frame.rul_cycles.ge(0)].copy()
    grouped_regression(use,"rul_cycles",features,"rul",metrics_rows,pred_rows,MODELS/"nasa")
    # Per-row linear trend baseline: fit only on prefix observations, extrapolate to 70% threshold.
    out=[]
    for bid,sub in use.groupby("battery_id"):
        sub=sub.sort_values("cycle_index")
        for i in range(3,len(sub)):
            hist=sub.iloc[:i+1]; x=hist.cycle_index.to_numpy(); y=hist.discharge_capacity_ah.to_numpy()
            slope=np.polyfit(x,y,1)[0]
            pred=(0.70*NOMINAL_AH-y[-1])/slope if slope<0 else np.nan
            if np.isfinite(pred): out.append((bid,sub.iloc[i].rul_cycles,pred,sub.iloc[i].cycle_index))
    if out:
        y=[r[1] for r in out]; p=[r[2] for r in out]; metrics_rows.append({"task":"rul","model":"CapacityTrendExtrapolation","status":"trained","validation":"within-battery prefix extrapolation (descriptive; not independent battery generalization)","n_batteries":len(set(r[0] for r in out)),"n_records":len(out),**metrics(y,p)})
        pred_rows.extend({"task":"rul","model":"CapacityTrendExtrapolation","battery_id":b,"cycle_index":c,"actual":a,"predicted":float(p)} for b,a,p,c in out)

def mad_score(x):
    med=np.nanmedian(x); mad=np.nanmedian(np.abs(x-med)); return np.abs(x-med)/(1.4826*mad+1e-9)

def anomaly_experiment(ts, metrics_rows):
    # Discharge measurement windows are grouped by cell; synthetic corruption is explicit.
    cols=[c for c in ["Voltage_measured","Current_measured","Temperature_measured"] if c in ts]
    if not cols or ts.empty: return
    ts=ts[ts.operation_type.eq("discharge")].copy().dropna(subset=cols,how="all")
    if ts.empty: return
    window=ts.groupby(["battery_id","cycle_index"],sort=False)[cols].agg(["mean","std","min","max"])
    window.columns=[f"{a}_{b}" for a,b in window.columns]
    win=window.replace([np.inf,-np.inf],np.nan).reset_index()
    features=[c for c in win.columns if c not in ("battery_id","cycle_index")]
    train=win.battery_id.ne("B0018")
    if train.sum()<5: train=win.battery_id.ne(win.battery_id.iloc[-1])
    clean=win.loc[~train,features].copy().reset_index(drop=True)
    if clean.empty: return
    # Inject faults into copies of held-out original sensor samples, then
    # re-aggregate by cycle. Raw MAT files and original rows stay untouched.
    hold_ids=win.loc[~train,["battery_id","cycle_index"]]
    raw=ts.merge(hold_ids,on=["battery_id","cycle_index"],how="inner").copy()
    raw["synthetic_fault_label"]=0
    rng=np.random.default_rng(42)
    groups=list(raw.groupby(["battery_id","cycle_index"],sort=False).groups.values())
    fault_names=["random_noise","gradual_drift","stuck_reading","missing_values","spike","physically_inconsistent"]
    chosen=rng.choice(len(groups),size=max(1,int(len(groups)*.5)),replace=False)
    for j, group_no in enumerate(chosen):
        ridx=np.asarray(list(groups[int(group_no)])); col=cols[j%len(cols)]; kind=fault_names[j%len(fault_names)]
        original=raw.loc[ridx,col].to_numpy(dtype=float); scale=float(np.nanstd(original)) or 1.0
        if kind=="random_noise": raw.loc[ridx,col]=original+rng.normal(0,3*scale,len(ridx))
        elif kind=="gradual_drift": raw.loc[ridx,col]=original+np.linspace(0,4*scale,len(ridx))
        elif kind=="stuck_reading": raw.loc[ridx,col]=original[0] if len(original) else np.nan
        elif kind=="missing_values": raw.loc[ridx,col]=np.nan
        elif kind=="spike" and len(ridx):
            raw.loc[ridx,col]=original; point=len(ridx)//2; raw.loc[ridx[point],col]=original[point]+10*scale
        elif kind=="physically_inconsistent" and "Voltage_measured" in cols and len(ridx):
            point=len(ridx)//2; raw.loc[ridx[point],"Voltage_measured"]=12.0
        raw.loc[ridx,"synthetic_fault_label"]=1
    agg=raw.groupby(["battery_id","cycle_index"],sort=False)[cols].agg(["mean","std","min","max"])
    agg.columns=[f"{a}_{b}" for a,b in agg.columns]
    X=agg.reindex(columns=features).reset_index(drop=True).replace([np.inf,-np.inf],np.nan)
    y=raw.groupby(["battery_id","cycle_index"],sort=False).synthetic_fault_label.max().to_numpy(dtype=int)
    trainX=win.loc[train,features].replace([np.inf,-np.inf],np.nan)
    imp=SimpleImputer(strategy="median"); A=imp.fit_transform(trainX)
    model=IsolationForest(n_estimators=250,contamination="auto",random_state=42).fit(A)
    pred=(model.predict(imp.transform(X.replace([np.inf,-np.inf],np.nan)))==-1).astype(int)
    # Threshold selected from clean training scores at 99th percentile; synthetic evaluation only.
    scores=-model.score_samples(A); threshold=np.quantile(scores,.99)
    pred=(-model.score_samples(imp.transform(X.replace([np.inf,-np.inf],np.nan)))>=threshold).astype(int)
    cm=confusion_matrix(y,pred,labels=[0,1]).tolist()
    metrics_rows.append({"task":"synthetic_sensor_anomaly","model":"IsolationForest + train-clean 99th percentile threshold","status":"trained","validation":"held-out battery windows; synthetic corruption only","n_batteries":1,"n_records":len(y),"precision":precision_score(y,pred,zero_division=0),"recall":recall_score(y,pred,zero_division=0),"f1":f1_score(y,pred,zero_division=0),"pr_auc":average_precision_score(y,pred) if len(np.unique(y))>1 else np.nan,"confusion_matrix_tn_fp_fn_tp":json.dumps(cm)})
    test_x=X.replace([np.inf,-np.inf],np.nan)
    med=trainX.median(); scale=(trainX.sub(med).abs().median()*1.4826).replace(0,np.nan).fillna(1e-9)
    z=test_x.sub(med).div(scale).abs()
    mad_pred=(z.max(axis=1)>3.5).astype(int).to_numpy()
    cm_mad=confusion_matrix(y,mad_pred,labels=[0,1]).tolist()
    metrics_rows.append({"task":"synthetic_sensor_anomaly","model":"MAD robust-z > 3.5","status":"trained","validation":"held-out battery windows; synthetic corruption only","n_batteries":1,"n_records":len(y),"precision":precision_score(y,mad_pred,zero_division=0),"recall":recall_score(y,mad_pred,zero_division=0),"f1":f1_score(y,mad_pred,zero_division=0),"pr_auc":average_precision_score(y,z.max(axis=1).fillna(0)) if len(np.unique(y))>1 else np.nan,"confusion_matrix_tn_fp_fn_tp":json.dumps(cm_mad)})
    ewma=pd.DataFrame({c:test_x[c].fillna(med[c]).ewm(alpha=.15,adjust=False).mean() for c in features})
    ewma_z=ewma.sub(med).div(scale).abs()
    ewma_pred=(ewma_z.max(axis=1)>3.5).astype(int).to_numpy()
    cm_ewma=confusion_matrix(y,ewma_pred,labels=[0,1]).tolist()
    metrics_rows.append({"task":"synthetic_sensor_anomaly","model":"EWMA drift score > robust-z 3.5 (alpha=0.15)","status":"trained","validation":"held-out battery windows; synthetic corruption only","n_batteries":1,"n_records":len(y),"precision":precision_score(y,ewma_pred,zero_division=0),"recall":recall_score(y,ewma_pred,zero_division=0),"f1":f1_score(y,ewma_pred,zero_division=0),"pr_auc":average_precision_score(y,ewma_z.max(axis=1)) if len(np.unique(y))>1 else np.nan,"confusion_matrix_tn_fp_fn_tp":json.dumps(cm_ewma)})
    MODELS.joinpath("nasa").mkdir(parents=True,exist_ok=True); joblib.dump({"imputer":imp,"model":model,"threshold":threshold,"features":features},MODELS/"nasa"/"isolation_forest.joblib")
    (MODELS/"nasa"/"anomaly_statistical_config.json").write_text(json.dumps({"mad_robust_z_threshold":3.5,"ewma_alpha":0.15,"ewma_robust_z_threshold":3.5,"selection":"heuristic thresholds; synthetic evaluation only"},indent=2),encoding="utf-8")
    pd.DataFrame({"label_synthetic_fault":y,"predicted_anomaly":pred,"anomaly_score":-model.score_samples(imp.transform(X.replace([np.inf,-np.inf],np.nan)))}).to_csv(OUT/"predictions"/"synthetic_anomaly_predictions.csv",index=False)
    fig,axes=plt.subplots(1,3,figsize=(12,4))
    for ax,mat,title in zip(axes,[cm,cm_mad,cm_ewma],["Isolation Forest","MAD robust z","EWMA drift"]):
        ax.imshow(mat,cmap="Blues"); ax.set(title=title,xlabel="Predicted",ylabel="Actual",xticks=[0,1],yticks=[0,1])
        for (r,c),val in np.ndenumerate(mat): ax.text(c,r,str(val),ha="center",va="center")
    fig.suptitle("Synthetic sensor corruption evaluation only"); fig.tight_layout(); fig.savefig(OUT/"plots"/"anomaly_confusion_matrix.png",dpi=150); plt.close(fig)
    # Persist robust z/MAD and EWMA diagnostics for held-out clean windows.
    diagnostic=[]
    for f in features:
        vals=clean[f].to_numpy(dtype=float)
        if len(vals)>1:
            diagnostic.append({"feature":f,"robust_z_mad_max":float(np.nanmax(mad_score(vals))),
                               "ewma_last":float(pd.Series(vals).ewm(alpha=.15,adjust=False).mean().iloc[-1])})
    pd.DataFrame(diagnostic).to_csv(OUT/"reports"/"robust_anomaly_diagnostics.csv",index=False)

def mendeley_experiment(metrics_rows, pred_rows):
    p=RAW/"Mendeley_Industrial_LFP_40Ah"/"GMP_LFP_40Ah_3000Cycle.csv"
    if not p.exists(): return
    df=pd.read_csv(p)
    cell=[f"Cell{i}_V" for i in range(1,9)]
    df["voltage_imbalance_v"]=df[cell].max(axis=1)-df[cell].min(axis=1)
    # Preserve as separate time-series and only descriptive RUL due to cycle-derived label.
    df.to_csv(ROOT/"dataset"/"processed"/"mendeley_cycle_features.csv",index=False)
    n=len(df); split=int(n*.7); val=int(n*.85)
    feats=["CycleNumber","Voltage(V)","Current(A)","DoD(%)","Temperature(C)","voltage_imbalance_v",*cell]
    for name,model in [("Ridge",make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),Ridge())),
                       ("ExtraTrees",make_pipeline(SimpleImputer(strategy="median"),ExtraTreesRegressor(n_estimators=300,min_samples_leaf=3,random_state=42,n_jobs=-1)))]:
        try:
            model.fit(df.iloc[:split][feats],df.iloc[:split]["SOH(%)"])
            (MODELS/"mendeley").mkdir(parents=True,exist_ok=True)
            joblib.dump(model,MODELS/"mendeley"/f"soh_{name.lower()}.joblib")
            pred=model.predict(df.iloc[val:][feats]); y=df.iloc[val:]["SOH(%)"]
            metrics_rows.append({"task":"mendeley_supplementary_soh","model":name,"status":"trained","validation":"chronological 70/15/15; one experiment-informed sequential pack","n_batteries":df.PackID.nunique(),"n_records":len(y),**metrics(y,pred),"note":"SOH source label is calculated from capacity; capacity feature excluded. Experiment-informed data, not independent real-world sensor validation."})
        except Exception as e: metrics_rows.append({"task":"mendeley_supplementary_soh","model":name,"status":"failed","reason":repr(e)})
    metrics_rows.append({"task":"mendeley_supplementary_rul","model":"descriptive only","status":"skipped","reason":"RUL label is cycle-count-derived; cycle number exposes it directly, so no supervised RUL score is reported."})
    metrics_rows.append({"task":"mendeley_supplementary_anomaly","model":"descriptive only","status":"skipped","reason":"One experiment-informed sequence; no independent real sensor fault labels."})
    for pack,sub in df.groupby("PackID"):
        fig,ax=plt.subplots(figsize=(8,4)); ax.plot(sub.CycleNumber,sub["SOH(%)"]); ax.set(title=f"Mendeley pack {pack}: source-provided SoH",xlabel="Cycle",ylabel="SoH (%)"); fig.tight_layout(); fig.savefig(OUT/"plots"/f"mendeley_pack_{pack}_soh.png",dpi=130); plt.close(fig)

def inventory():
    rows=[]
    # Inventory all source files, classify the planned scope separately from excluded duplicates/batches.
    primary={p.resolve() for p in NASA_FILES}
    for p in sorted(RAW.rglob("*")):
        if not p.is_file(): continue
        source="NASA Ames" if "NASA_Battery" in str(p) else "MATR 2018/diagnostics" if "MATR_" in str(p) else "Mendeley Industrial LFP"
        nobs=nvars=np.nan; ids=""; measurements=""; missing=np.nan; dtypes=""; cycles=""; target=""; state="experimental/derived as documented"; supervised="inspect schema"
        if p.suffix.lower()==".mat" and "NASA_Battery" in str(p):
            try:
                cyc,ts=load_nasa_file(p)
                nobs=len(ts); nvars=len(ts.columns); ids=p.stem; measurements=", ".join(ts.columns); missing=int(ts.isna().sum().sum()); dtypes="mixed numeric/string"; cycles=f"{cyc.cycle_index.min()}-{cyc.cycle_index.max()}"; target="discharge_capacity_ah"; supervised="yes for discharge capacity/derived SoH; battery-wise only"
            except Exception as e: supervised=f"failed to inspect: {e}"
            if p.resolve() not in primary: supervised="inventory only; excluded from first training experiment (protocol/population control)"
        elif p.suffix.lower()==".csv":
            df=pd.read_csv(p); nobs=len(df); nvars=len(df.columns); ids=", ".join(map(str,df.PackID.unique())) if "PackID" in df else ""; measurements=", ".join(df.columns); missing=int(df.isna().sum().sum()); dtypes="; ".join(f"{a}:{b}" for a,b in df.dtypes.items()); cycles=f"{df.CycleNumber.min()}-{df.CycleNumber.max()}" if "CycleNumber" in df else ""; target="SOH(%) (capacity-derived); RUL(cycles) (cycle-derived)"; state="experiment-informed / structured data; measurements cannot be assumed independent field sensors"; supervised="SOH supplementary with chrono split; RUL leakage; anomaly descriptive only"
        elif p.suffix.lower()==".mat" and "MATR_" in str(p):
            nobs="MAT struct (2018 diagnostic/varcharge; schema-specific)"; nvars="variable"; measurements="charging summary/cycle records; inspect file-specific schema"; target="diagnostic labels where present; not NASA compatible"; supervised="separate exploratory only; not mixed into NASA"
        rows.append({"file_name":p.name,"path":str(p.relative_to(ROOT)),"source_and_batch":source,"observations":nobs,"variables":nvars,"battery_cell_ids":ids,"available_measurements":measurements,"missing_values":missing,"data_types":dtypes,"cycle_range":cycles,"available_target_labels":target,"measurement_provenance":state,"supervised_training_appropriateness":supervised})
    for name in ("2017-05-12_batchdata_updated_struct_errorcorrect.mat", "2017-06-30_batchdata_updated_struct_errorcorrect.mat", "2018-04-12_batchdata_updated_struct_errorcorrect.mat"):
        p=ROOT/name
        if p.exists():
            rows.append({"file_name":name,"path":name,"source_and_batch":"MATR Severson 2019 named batch (outside raw directory; excluded from current run)","observations":"not inspected/used","variables":"not inspected/used","battery_cell_ids":"not inspected/used","available_measurements":"pending phase 2 integrity/schema review","missing_values":"not assessed","data_types":"MAT file; not assessed","cycle_range":"not assessed","available_target_labels":"not assessed","measurement_provenance":"dataset file present at project root; completion/integrity not verified","supervised_training_appropriateness":"excluded by phase boundary; do not use until integrity and scope review"})
    return pd.DataFrame(rows)

def run():
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s")
    for d in (OUT/"metrics",OUT/"plots",OUT/"predictions",OUT/"reports",MODELS/"nasa",ROOT/"dataset"/"processed"): d.mkdir(parents=True,exist_ok=True)
    inv=inventory(); inv.to_csv(OUT/"reports"/"data_inventory.csv",index=False)
    cycles,ts=nasa_data()
    if cycles.empty: raise RuntimeError("No primary NASA operation records could be extracted")
    cycles.to_csv(ROOT/"dataset"/"processed"/"battery_operation_features.csv",index=False)
    ts.to_csv(ROOT/"dataset"/"processed"/"battery_timeseries.csv",index=False)
    features=make_features(cycles,ts)
    target_cols=["battery_id","cycle_index","discharge_capacity_ah","soh_percent","eol_cycle","rul_cycles","rul_censored"]
    features[[c for c in features.columns if c not in target_cols]].to_csv(ROOT/"dataset"/"processed"/"battery_cycle_features.csv",index=False)
    features[target_cols].to_csv(ROOT/"dataset"/"processed"/"battery_targets.csv",index=False)
    availability=pd.DataFrame({"feature":features.columns,"non_null_count":[features[c].notna().sum() for c in features],"availability_percent":[features[c].notna().mean()*100 for c in features]})
    availability.to_csv(OUT/"reports"/"feature_availability.csv",index=False)
    metrics_rows=[]; pred_rows=[]
    soh_feats=["cycle_index","voltage_min","voltage_max","voltage_mean","voltage_std","current_min","current_max","current_mean","current_std","temperature_min","temperature_max","temperature_mean","temperature_std","ambient_temperature_c","charge_duration_s","internal_resistance","charge_transfer_resistance","impedance"]
    grouped_regression(features,"soh_percent",soh_feats,"soh",metrics_rows,pred_rows,MODELS/"nasa")
    train_rul(features,metrics_rows,pred_rows)
    # Capacity degradation plot with 70% EOL threshold.
    fig,ax=plt.subplots(figsize=(8,5))
    for bid,sub in features.groupby("battery_id"): ax.plot(sub.cycle_index,sub.discharge_capacity_ah,label=bid)
    ax.axhline(.7*NOMINAL_AH,color="red",linestyle="--",label="NASA documented 70% EOL"); ax.set(xlabel="Cycle",ylabel="Discharge capacity (Ah)",title="NASA capacity degradation"); ax.legend(); fig.tight_layout(); fig.savefig(OUT/"plots"/"nasa_capacity_degradation.png",dpi=150); plt.close(fig)
    anomaly_experiment(ts,metrics_rows)
    # SensorTrust score and decision layer: transparent configurable heuristics.
    from sensortrust import quality_report
    from decision_engine import decide
    trust=[]
    for (bid,cycle), sample in ts[ts.operation_type.eq("discharge")].groupby(["battery_id","cycle_index"],sort=False):
        q=quality_report(sample,["Voltage_measured","Current_measured","Temperature_measured"],
                         {"Voltage_measured":(0,6),"Current_measured":(-10,10),"Temperature_measured":(-20,100)})
        med=np.nanmedian(sample.Voltage_measured); mad=np.nanmedian(np.abs(sample.Voltage_measured-med))+1e-9
        observed_anomaly=bool(np.nanmax(np.abs(sample.Voltage_measured-med)/(1.4826*mad))>6)
        # Prediction uncertainty is unavailable at this sensor-only stage, so
        # the gate asks for verification instead of assuming certainty.
        action=decide(q["sensor_quality_score"],uncertainty=None,shifted=False,anomaly=observed_anomaly)
        trust.append({"battery_id":bid,"cycle_index":cycle,**q,"observed_voltage_statistical_flag":observed_anomaly,"decision":action,
                      "threshold_note":"heuristic: score>=65, voltage robust-z>6; not experimentally validated"})
    pd.DataFrame(trust).to_csv(OUT/"reports"/"sensortrust_decisions.csv",index=False)
    mendeley_experiment(metrics_rows,pred_rows)
    pd.DataFrame(metrics_rows).to_csv(OUT/"metrics"/"metrics.csv",index=False)
    pd.DataFrame(metrics_rows).to_csv(OUT/"metrics"/"model_comparison.csv",index=False)
    pd.DataFrame(pred_rows).to_csv(OUT/"predictions"/"model_predictions.csv",index=False)
    metrics_table=pd.DataFrame(metrics_rows).fillna("").to_markdown(index=False)
    summary=f"""# BatteryMind current-data run summary

## Scope and data

This run processed the primary NASA batteries B0005, B0006, B0007, and B0018. Cycle-level discharge capacity is directly measured in the source. NASA documentation states 2 Ah rated capacity and a 30% capacity fade EOL, so SoH = capacity / 2 Ah and EOL = 1.4 Ah. No pending MATR Severson batch experiment or cross-chemistry transfer study was run.

NASA operation records extracted: {len(cycles)}. Time-series rows extracted: {len(ts)}. Discharge cycle feature/target records: {len(features)}. Batteries: {features.battery_id.nunique()}. Uncensored batteries reaching 1.4 Ah: {features.loc[features.eol_cycle.notna(),'battery_id'].nunique()}.

MAPE excludes labels below 5% of the maximum absolute target in each evaluation set to avoid unstable near-zero percentages.

Mendeley was inspected from its CSV, codebook, specifications, and README. It provides 3000 cycle-level records, 17 columns, 40 Ah nominal LFP pack capacity, 8 cell voltages, source-derived SOH and cycle-derived RUL labels (README formula: RUL = 3000 - CycleNumber). It remains separate and is reported only as supplementary chronological evaluation. RUL was not scored because the target is directly determined by cycle count. Results do not demonstrate external real-world BMS generalization.

The currently available MATR folder contains the 2018-04-03 variable-charge MAT v7.3 file plus finaldata_4 and finaldata_6and8 diagnostic files. They are inventoried separately and are not mixed with NASA. The three named 2017/2018 Severson batch files exist at the project root but are excluded from this phase per the requested stopping boundary.

## Models and validation

See `../metrics/metrics.csv` for each trained, skipped, or failed model and `../predictions/model_predictions.csv` for out-of-fold/chronological predictions. NASA regression uses Leave-One-Battery-Out evaluation; final refit artifacts are saved for demonstration. With four cells, metrics are exploratory and uncertainty is high. Three batteries reached 1.4 Ah and have uncensored RUL labels; B0007 is right-censored. RUL outputs are limited to uncensored rows. Capacity-trend extrapolation is an within-battery baseline and is labeled separately.

### Recorded results

{metrics_table}

The synthetic anomaly evaluation injects controlled noise, drift, stuck readings, missingness, spikes, and a physically inconsistent voltage into copies of held-out original sensor samples, then derives window features. These are synthetic sensor faults, not observed battery failures. Operating anomaly and sensor anomaly labels are not conflated. MAD/robust score and EWMA calculations are saved as diagnostics; thresholds are heuristic/configurable, not experimentally validated. SensorTrust scores and decisions are saved separately. Since prediction uncertainty is unavailable for those sensor-only records, reliable records route to VERIFY, low-quality records to ABSTAIN, and statistically flagged records to FLAG where applicable. Thresholds remain heuristic.

CatBoost and XGBoost availability is recorded in metrics. SHAP was not installed; the fallback global feature importance tables and plots were generated for compatible linear and tree models. Individual SHAP explanations are not available.

## Artifacts

- `../reports/data_inventory.csv`, `../reports/feature_availability.csv`
- `../../dataset/processed/battery_timeseries.csv`, `battery_operation_features.csv`, `battery_cycle_features.csv`, `battery_targets.csv`
- `../reports/sensortrust_decisions.csv`, `../reports/robust_anomaly_diagnostics.csv`, global feature importance CSV/plots
- `../metrics/metrics.csv`, `../metrics/model_comparison.csv`
- `../predictions/model_predictions.csv`
- Plots in `../plots/`
- Models in `../../models/`

## Limitations

NASA cells B0005-B0018 are a very small sample, and held-out battery performance has large uncertainty. NASA lithium-ion chemistry is not further specified in the README. Other NASA MAT data is inventoried but intentionally excluded from initial training to avoid mixing protocols. Mendeley is experiment-informed and likely structured; its source label definitions imply target leakage risks as documented above. Data cleaning, imputation, and scaling are fitted within each NASA training fold. Rolling capacity trend uses historical/current observations only.

## Stop point

Current-data extraction, training, evaluation, and reporting are complete. Resume phase 2 only after the following files have completed download and integrity checks: `2017-05-12_batchdata_updated_struct_errorcorrect.mat`, `2017-06-30_batchdata_updated_struct_errorcorrect.mat`, and `2018-04-12_batchdata_updated_struct_errorcorrect.mat`. Their existence at project root was observed during this run; they were not used. After availability is confirmed, planned work is cross-chemistry evaluation, early-cycle cycle-life prediction, external LFP validation, and degradation-pattern comparison. None was implemented or run in this phase.
"""
    (OUT/"reports"/"run_summary.md").write_text(summary,encoding="utf-8")
    (ROOT/"PHASE2_MATR_PENDING.md").write_text("""# Phase 2: MATR Severson batches pending\n\nRequired files:\n\n```text\n2017-05-12_batchdata_updated_struct_errorcorrect.mat\n2017-06-30_batchdata_updated_struct_errorcorrect.mat\n2018-04-12_batchdata_updated_struct_errorcorrect.mat\n```\n\nThese files were present at the project root during the current-data run but are not used in this phase. Once complete and integrity-checked, planned experiments are cross-chemistry evaluation, early-cycle battery cycle-life prediction, external LFP validation, and comparison of degradation patterns across datasets. Do not treat the 2018 diagnostic files as the Severson 2019 batches.\n""",encoding="utf-8")
    LOG.info("Pipeline complete; see %s",OUT/"reports"/"run_summary.md")

if __name__=="__main__": run()
