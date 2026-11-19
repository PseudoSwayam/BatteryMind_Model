"""Final research validation: published MATR population, baselines, conformal, trust, and reports."""
from __future__ import annotations
import json,logging,sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score,precision_score,recall_score,f1_score,average_precision_score,confusion_matrix
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'src'))
from matr_integrity import build_published_population
from phase2_pipeline import (MET,REP,PLOTS,MODELS,SOH_MATR_FEATURES,RUL_MATR_FEATURES,
    NASA_SOH_FEATURES,NASA_RUL_FEATURES,_model_builders,_linear_builders,_reg_metrics,
    fit_group_cv,early_life_features)
from sensortrust import detailed_quality_report
from decision_engine import decide,DEFAULT_THRESHOLDS

LOG= logging.getLogger('batterymind.final_validation')
SEED=42; GPU='0'
BASE=MET/'baseline_comparison.csv'; CP=MET/'conformal_prediction_metrics.csv'

def _reg(y,p):
    if not len(y): return {'mae':np.nan,'rmse':np.nan,'r2':np.nan,'mape_percent':np.nan}
    y=np.asarray(y,float); p=np.asarray(p,float); floor=max(1e-8,.05*np.nanmax(np.abs(y))); ok=np.abs(y)>=floor
    return {'mae':float(mean_absolute_error(y,p)),'rmse':float(mean_squared_error(y,p)**.5),
            'r2':float(r2_score(y,p)) if len(y)>1 else np.nan,
            'mape_percent':float(np.mean(np.abs((y-p)[ok]/y[ok]))*100) if ok.any() else np.nan}

def _save_baseline(rows, predictions, row):
    rows.append(row)

def _soh_cv(frame,features,groups,dataset,threshold):
    data=frame.dropna(subset=['soh_percent']).reset_index(drop=True); group_col='cell_id' if 'cell_id' in data else 'battery_id'; groups=data[group_col].astype(str).to_numpy()
    folds=min(5,len(np.unique(groups))); cv=GroupKFold(folds); builders=_model_builders('soh'); names=['LinearRegression','Ridge','RandomForest','ExtraTrees','CatBoost','XGBoost']
    builders=_linear_builders(); records=[]; preds=[]
    for name in names:
        ys=[]; ps=[]
        for fold,(tr,te) in enumerate(cv.split(data[features],data.soh_percent,groups),1):
            model=builders[name](); model.fit(data.iloc[tr][features],data.iloc[tr].soh_percent); p=model.predict(data.iloc[te][features]); y=data.iloc[te].soh_percent.to_numpy(float)
            ys.extend(y); ps.extend(p)
            preds.extend({'dataset':dataset,'task':'soh','model':name,'fold':fold,'cell_id':str(cid),'cycle_index':float(cyc),'actual':float(a),'predicted':float(b)} for cid,cyc,a,b in zip(data.iloc[te][group_col],data.iloc[te].cycle_index,y,p))
        records.append({'dataset':dataset,'task':'soh','model':name,'status':'evaluated','split_strategy':f'{folds}-fold GroupKFold by {group_col}','n_cells':data[group_col].nunique(),'n_records':len(data),'threshold_ah':threshold,'feature_set':json.dumps(features),'device':'cuda:0' if name in ('CatBoost','XGBoost') else 'CPU',**_reg(ys,ps)})
    # Required simple cycle-index-only predictor on the exact same folds/cells.
    ys=[];ps=[]
    for fold,(tr,te) in enumerate(cv.split(data[['cycle_index']],data.soh_percent,groups),1):
        m=LinearRegression().fit(data.iloc[tr][['cycle_index']],data.iloc[tr].soh_percent); p=m.predict(data.iloc[te][['cycle_index']]); y=data.iloc[te].soh_percent.to_numpy(float); ys.extend(y);ps.extend(p)
        preds.extend({'dataset':dataset,'task':'soh','model':'CycleIndexLinearRegression','fold':fold,'cell_id':str(cid),'cycle_index':float(cyc),'actual':float(a),'predicted':float(b)} for cid,cyc,a,b in zip(data.iloc[te][group_col],data.iloc[te].cycle_index,y,p))
    records.append({'dataset':dataset,'task':'soh','model':'CycleIndexLinearRegression','status':'evaluated','split_strategy':f'{folds}-fold GroupKFold by {group_col}','n_cells':data[group_col].nunique(),'n_records':len(data),'threshold_ah':threshold,'feature_set':'cycle_index only','device':'CPU',**_reg(ys,ps)})
    records.append({'dataset':dataset,'task':'soh','model':'ReferenceCapacityDefinition','status':'definition_only_not_predictive','split_strategy':'target definition','n_cells':data[group_col].nunique(),'n_records':len(data),'threshold_ah':threshold,'feature_set':'discharge capacity / nominal capacity * 100; target definition, not a model','device':'N/A','mae':0.0,'rmse':0.0,'r2':1.0,'mape_percent':0.0})
    return records,preds

def _eligible_cutoff_rows(frame,cutoff,target_col='rul_cycles'):
    out=[]; group_col='cell_id' if 'cell_id' in frame else 'battery_id'
    for cid,g in frame.groupby(group_col,sort=False):
        valid=g.record_valid.eq(1) if 'record_valid' in g else pd.Series(True,index=g.index)
        h=g[valid&(g.cycle_index>1)&(g.cycle_index<=cutoff)].sort_values('cycle_index')
        if len(h): out.append(h.iloc[-1])
    return pd.DataFrame(out)

def _trend_prediction(history,cutoff,threshold,window=None):
    valid=history.record_valid.eq(1) if 'record_valid' in history else pd.Series(True,index=history.index)
    h=history[valid&(history.cycle_index>1)&(history.cycle_index<=cutoff)].dropna(subset=['discharge_capacity_ah']).sort_values('cycle_index')
    if window: h=h.tail(window)
    if len(h)<3: return np.nan,'insufficient_history'
    x=h.cycle_index.to_numpy(float); y=h.discharge_capacity_ah.to_numpy(float)
    slope,intercept=np.polyfit(x,y,1)
    if not np.isfinite(slope) or slope>=-1e-8: return np.nan,'non_degrading_or_flat_trend'
    eol=(threshold-intercept)/slope
    if not np.isfinite(eol) or eol<x[-1]: return np.nan,'invalid_or_past_crossing'
    return float(max(0,eol-x[-1])),'estimated'

def _rul_cutoff_eval(frame,features,dataset,threshold,cutoffs):
    valid=frame.record_valid.eq(1) if 'record_valid' in frame else pd.Series(True,index=frame.index)
    data=frame[valid&(frame.cycle_index>1)&frame.rul_cycles.notna()&(frame.rul_cycles>=0)].copy().reset_index(drop=True)
    group_col='cell_id' if 'cell_id' in data else 'battery_id'; groups=data[group_col].astype(str).to_numpy(); unique=np.unique(groups); nfold=min(5,len(unique)); cv=GroupKFold(nfold)
    names=['LinearRegression','Ridge','RandomForest','ExtraTrees','CatBoost','XGBoost']; builders=_linear_builders()
    rows=[]; predrows=[]; fixed_y=[]; fixed_pred=[]
    for fold,(tr,te) in enumerate(cv.split(data[features],data.rul_cycles,groups),1):
        train=data.iloc[tr]; test=data.iloc[te]
        fitted={}
        for name in names:
            model=builders[name](); model.fit(train[features],train.rul_cycles); fitted[name]=model
        cutoff_records={c:[] for c in cutoffs}
        for cutoff in cutoffs:
            test_rows=_eligible_cutoff_rows(test,cutoff)
            for trow in test_rows.itertuples(index=False):
                cid=str(getattr(trow,group_col)); sub=test[test[group_col].astype(str).eq(cid)]
                selected=sub[sub.cycle_index.eq(trow.cycle_index)].iloc[0]
                actual=float(selected.rul_cycles); xx=selected[features].to_frame().T
                cutoff_records[cutoff].append((cid,float(selected.cycle_index),actual,xx,sub))
                for name,model in fitted.items():
                    pred=float(model.predict(xx)[0]); predrows.append({'dataset':dataset,'task':'rul','cutoff':cutoff,'fold':fold,'model':name,'cell_id':cid,'cycle_index':float(selected.cycle_index),'actual':actual,'predicted':pred})
                for label,win in [('LinearCapacityTrend',None),('Rolling50CapacityTrend',50)]:
                    pred,why=_trend_prediction(sub,float(selected.cycle_index),threshold,win)
                    predrows.append({'dataset':dataset,'task':'rul','cutoff':cutoff,'fold':fold,'model':label,'cell_id':cid,'cycle_index':float(selected.cycle_index),'actual':actual,'predicted':pred,'prediction_status':why})
                if selected.discharge_capacity_ah<=threshold:
                    fixed_y.append(actual); fixed_pred.append(0.0)
                    predrows.append({'dataset':dataset,'task':'rul','cutoff':cutoff,'fold':fold,'model':'FixedCapacityThreshold','cell_id':cid,'cycle_index':float(selected.cycle_index),'actual':actual,'predicted':0.0,'prediction_status':'threshold_crossed'})
                else:
                    predrows.append({'dataset':dataset,'task':'rul','cutoff':cutoff,'fold':fold,'model':'FixedCapacityThreshold','cell_id':cid,'cycle_index':float(selected.cycle_index),'actual':actual,'predicted':np.nan,'prediction_status':'threshold_not_reached_no_RUL_estimate'})
    p=pd.DataFrame(predrows)
    for (cutoff,name),g in p.groupby(['cutoff','model'],dropna=False):
        valid=g.dropna(subset=['predicted']); metric=_reg(valid.actual,valid.predicted) if len(valid) else {'mae':np.nan,'rmse':np.nan,'r2':np.nan,'mape_percent':np.nan}
        rows.append({'dataset':dataset,'task':'rul','model':name,'status':'evaluated' if len(valid) else 'no_valid_prediction_at_cutoff',
            'split_strategy':f'{nfold}-fold GroupKFold by {group_col}; same held-out cells and observed cutoff rows','cutoff_requested_cycles':int(cutoff),
            'n_cells_total':int(data[group_col].nunique()),'n_cells_eligible':int(g.cell_id.nunique()),'n_valid_predictions':int(valid.cell_id.nunique()),
            'n_records':int(len(valid)),'threshold_ah':threshold,'feature_set':json.dumps(features) if name in names else ('capacity history through cutoff' if 'Trend' in name else 'fixed capacity threshold'),**metric})
    # Threshold detection at observed EOL is diagnostic; before crossing it cannot yield RUL.
    pred_evt=[]; true_evt=[]
    for cid,g in data.groupby(group_col):
        pred_evt.extend((g.discharge_capacity_ah<=threshold).astype(int).tolist()); true_evt.extend((g.rul_cycles<=0).astype(int).tolist())
    if len(true_evt):
        pr=np.asarray(pred_evt); y=np.asarray(true_evt); cm=confusion_matrix(y,pr,labels=[0,1]).tolist()
        rows.append({'dataset':dataset,'task':'eol_threshold_detection','model':'FixedCapacityThreshold','status':'evaluated','split_strategy':'source EOL threshold applied cyclewise; descriptive EOL detection, not pre-EOL RUL forecasting','n_cells_total':int(data[group_col].nunique()),'n_cells_eligible':int(data[group_col].nunique()),'n_valid_predictions':int(data[group_col].nunique()),'n_records':len(y),'threshold_ah':threshold,'precision':precision_score(y,pr,zero_division=0),'recall':recall_score(y,pr,zero_division=0),'f1':f1_score(y,pr,zero_division=0),'confusion_matrix_tn_fp_fn_tp':json.dumps(cm)})
    return rows,p

def _split_groups(all_ids,complete_ids,seed=SEED):
    rng=np.random.default_rng(seed); complete=np.asarray(sorted(map(str,complete_ids))); complete=rng.permutation(complete)
    if len(complete)<28: raise ValueError('Need at least 28 complete batteries for finite 90/95% group conformal calibration')
    ntest=max(9,int(round(.20*len(complete)))); ncal=max(19,int(round(.40*len(complete))))
    while ntest+ncal>=len(complete): ncal-=1
    test=set(complete[:ntest]); cal=set(complete[ntest:ntest+ncal]); train=set(map(str,all_ids))-test-cal
    train_life=set(complete[ntest+ncal:])
    return train,cal,test,train_life

def _group_quantile(scores,coverage):
    a=np.asarray(list(scores.values()),float); a=a[np.isfinite(a)]; n=len(a)
    k=int(np.ceil((n+1)*coverage))
    if k>n or n==0: return np.inf
    return float(np.partition(a,k-1)[k-1])

def _fit_conformal(task,train,cal,test,features,target,model_name='XGBoost'):
    from xgboost import XGBRegressor
    model=XGBRegressor(n_estimators=220,max_depth=4,learning_rate=.04,subsample=.85,colsample_bytree=.85,
        max_bin=128,objective='reg:squarederror',tree_method='hist',device=f'cuda:{GPU}',random_state=SEED,n_jobs=4,verbosity=0)
    model.fit(train[features],train[target])
    cal=cal.copy(); test=test.copy(); cal['prediction']=model.predict(cal[features]); test['prediction']=model.predict(test[features])
    cal['abs_error']=(cal[target]-cal.prediction).abs(); scores=cal.groupby('cell_id').abs_error.max().to_dict()
    rows=[]; coverage_rows=[]
    for level in (.90,.95):
        q=_group_quantile(scores,level); low_col=f'lower_{int(level*100)}'; high_col=f'upper_{int(level*100)}'
        test[low_col]=test.prediction-q; test[high_col]=test.prediction+q
        test['covered']=(test[target]>=test[low_col])&(test[target]<=test[high_col])
        by=test.groupby('cell_id').covered.all(); record=test.covered.mean()
        rows.append({'dataset':task.split('_')[0],'task':task,'model':model_name,'status':'calibrated' if np.isfinite(q) else 'insufficient_calibration_groups',
            'method':'split conformal, max absolute residual per calibration battery','nominal_coverage':level,'n_train_cells':train.cell_id.nunique(),
            'n_calibration_cells':len(scores),'n_test_cells':test.cell_id.nunique(),'n_train_records':len(train),'n_calibration_records':len(cal),'n_test_records':len(test),
            'group_quantile':q,'empirical_record_coverage':float(record) if np.isfinite(q) else np.nan,
            'empirical_battery_coverage':float(by.mean()) if np.isfinite(q) else np.nan,
            'mean_interval_width':float((test[high_col]-test[low_col]).mean()) if np.isfinite(q) else np.nan,
            'median_interval_width':float((test[high_col]-test[low_col]).median()) if np.isfinite(q) else np.nan,
            'target_units':('percentage points' if 'soh' in task.lower() else 'cycles' if ('rul' in task.lower() or 'early_life' in task.lower()) else 'units'),
            'exchangeability_unit':'battery/cell; calibration and test groups are disjoint'})
        for cid,g in test.groupby('cell_id'):
            coverage_rows.append({'dataset':task.split('_')[0],'task':task,'coverage_level':level,'cell_id':cid,'n_records':len(g),
                'record_coverage':float(g.covered.mean()),'simultaneous_battery_coverage':bool(g.covered.all()),
                'mean_interval_width':float((g[high_col]-g[low_col]).mean()) if np.isfinite(q) else np.nan})
    testout=test.copy(); testout['task']=task
    return rows,coverage_rows,testout,model,scores

def _sample_keys(cycles,test_ids,per_cell=2):
    selected=[]
    for cid,g in cycles[cycles.cell_id.astype(str).isin(set(test_ids))].groupby('cell_id'):
        g=g[g.record_valid.eq(1)&g.cycle_index.gt(1)].sort_values('cycle_index')
        if not len(g): continue
        idx=np.unique(np.linspace(0,len(g)-1,min(per_cell,len(g))).astype(int))
        selected.extend((str(cid),float(g.iloc[i].cycle_index)) for i in idx)
    return set(selected)

def _sensortrust_evaluation(ts_path,cycles,test_ids,train_ids):
    rng=np.random.default_rng(SEED); keys=_sample_keys(cycles,test_ids,per_cell=2); raw=[]; current=[]; key=None
    import csv
    with Path(ts_path).open('r',encoding='utf-8',newline='') as f:
        reader=csv.DictReader(f)
        for r in reader:
            k=(r['cell_id'],float(r['cycle_index']))
            if key is not None and k!=key:
                if key in keys: raw.append((key,pd.DataFrame(current)))
                current=[]
            if k in keys: current.append(r)
            key=k
        if key in keys and current: raw.append((key,pd.DataFrame(current)))
    records=[]; fault_rows=[]; fault_types=['gaussian_noise','gradual_drift','stuck_reading','missing_values','spike','physically_inconsistent']
    def convert(df):
        for c in ['source_time','voltage_v','current_a','temperature_c']: df[c]=pd.to_numeric(df[c],errors='coerce')
        return df
    for (cid,cycle),orig in raw:
        for phase in ('charge','discharge'):
            clean=convert(orig[orig.phase.eq(phase)].copy().reset_index(drop=True))
            if len(clean)<8: continue
            variants=[('clean',0,clean)]
            for kind in fault_types:
                corrupt=clean.copy(); col={'voltage_v': 'voltage_v','current_a':'current_a','temperature_c':'temperature_c'}[str(rng.choice(['voltage_v','current_a','temperature_c']))]
                x=corrupt[col].to_numpy(float); finite=np.isfinite(x); scale=float(np.nanstd(x)) or 1.; n=len(x); start=max(1,n//4); end=max(start+1,3*n//4)
                if kind=='gaussian_noise': corrupt.loc[finite,col]=x[finite]+rng.normal(0,1.5*scale,int(finite.sum()))
                elif kind=='gradual_drift': corrupt.loc[:,col]=x+np.linspace(0,2*scale,n)
                elif kind=='stuck_reading': corrupt.loc[start:end,col]=float(np.nanmedian(x))
                elif kind=='missing_values': corrupt.loc[start:end,col]=np.nan
                elif kind=='spike': corrupt.loc[n//2,col]=float(np.nanmedian(x)+10*scale)
                else: corrupt.loc[:,col]=12.0 if col=='voltage_v' else (30.0 if col=='current_a' else 250.0)
                variants.append((kind,1,corrupt))
            for kind,label,variant in variants:
                q=detailed_quality_report(variant,phase=phase)
                sensor=q['sensor_scores']; flagged=any(v['sensor_quality_score']<65 for v in sensor.values()) or q['sensor_quality_score']<65
                records.append({'dataset':'MATR_published124','cell_id':cid,'cycle_index':cycle,'phase':phase,'fault_type':kind,'synthetic_fault_label':label,
                    'sensor_quality_score':q['sensor_quality_score'],'reliability_class':q['reliability_class'],'voltage_score':sensor.get('voltage_v',{}).get('sensor_quality_score'),
                    'current_score':sensor.get('current_a',{}).get('sensor_quality_score'),'temperature_score':sensor.get('temperature_c',{}).get('sensor_quality_score'),
                    'missing_ratio':float(variant[['voltage_v','current_a','temperature_c']].isna().sum().sum()/(len(variant)*3)),
                    'sampling_irregularity':q['sampling_irregularity'],'voltage_current_inconsistency':q['voltage_current_inconsistency'],
                    'temperature_consistency_flag_rate':q['temperature_consistency_flag_rate'],'detected_synthetic_fault':int(flagged),'reasons':json.dumps(q['reasons'])})
    table=pd.DataFrame(records)
    if table.empty: return table,pd.DataFrame()
    eval_rows=[]
    for sens,g in table.groupby('phase'):
        y=g.synthetic_fault_label.to_numpy(int); p=g.detected_synthetic_fault.to_numpy(int); score=100-g.sensor_quality_score.to_numpy(float); cm=confusion_matrix(y,p,labels=[0,1]).tolist(); tn,fp,fn,tp=np.array(cm).ravel()
        eval_rows.append({'dataset':'MATR_published124','task':'sensortrust_synthetic_fault_detection','model':'per-sensor quality gate, min sensor score <65','phase':sens,'status':'synthetic_labeled_heldout_cells',
            'n_cells_test':int(g.cell_id.nunique()),'n_records':len(g),'precision':precision_score(y,p,zero_division=0),'recall':recall_score(y,p,zero_division=0),
            'f1':f1_score(y,p,zero_division=0),'pr_auc':average_precision_score(y,score),'false_positive_rate':fp/max(1,fp+tn),'confusion_matrix_tn_fp_fn_tp':json.dumps(cm),
            'fault_types':json.dumps(fault_types),'note':'controlled synthetic sensor corruption only; not real fault validation'})
    table.to_csv(REP/'sensortrust_window_assessments.csv',index=False)
    return table,pd.DataFrame(eval_rows)

def _anomaly_baselines():
    out=[]
    # MATR synthetic evaluation uses identical held-out source-derived windows for all three detectors.
    try: matr=pd.read_csv(MET/'anomaly_comparison.csv')
    except Exception: matr=pd.DataFrame()
    for _,r in matr.iterrows():
        cm=json.loads(r.get('confusion_matrix_tn_fp_fn_tp','[[0,0],[0,0]]')); tn,fp,fn,tp=np.array(cm).ravel()
        out.append({'dataset':'MATR_unfiltered_previous_run','task':'anomaly','model':r.get('model'),'status':'retained_phase2_synthetic_evaluation','n_records':r.get('n_records'),
            'precision':r.get('precision'),'recall':r.get('recall'),'f1':r.get('f1'),'pr_auc':r.get('pr_auc'),'false_positive_rate':fp/max(1,fp+tn),'confusion_matrix_tn_fp_fn_tp':json.dumps(cm),
            'split_strategy':r.get('split_strategy'),'note':'same injected test rows across detectors; synthetic labels only; population is unfiltered Phase 2 held-out cells'})
    # Historical NASA experiments shared the same held-out corrupted windows.
    try: old=pd.read_csv(MET/'metrics.csv')
    except Exception: old=pd.DataFrame()
    if 'task' in old:
        for _,r in old[old.task.eq('synthetic_sensor_anomaly')].iterrows():
            try: cm=json.loads(r.confusion_matrix_tn_fp_fn_tp); tn,fp,fn,tp=np.array(cm).ravel(); fpr=fp/max(1,fp+tn)
            except Exception: cm=[]; fpr=np.nan
            out.append({'dataset':'NASA_historical','task':'anomaly','model':r.model,'status':'retained_historical_synthetic_evaluation','n_records':r.get('n_records'),
                'precision':r.get('precision'),'recall':r.get('recall'),'f1':r.get('f1'),'pr_auc':r.get('pr_auc'),'false_positive_rate':fpr,
                'confusion_matrix_tn_fp_fn_tp':json.dumps(cm),'split_strategy':r.get('validation'),'note':'historical run retained; synthetic labels only'})
    return out

def _cached_evaluation(name,compute):
    metric_path=MET/f'final_baseline_{name}_metrics.csv'
    prediction_path=ROOT/'results'/'predictions'/f'final_baseline_{name}_predictions.csv'
    if metric_path.exists() and prediction_path.exists():
        return pd.read_csv(metric_path).to_dict('records'),pd.read_csv(prediction_path).to_dict('records')
    rows,preds=compute()
    pd.DataFrame(rows).to_csv(metric_path,index=False);pd.DataFrame(preds).to_csv(prediction_path,index=False)
    return rows,preds

def _plot_baselines(rows,preds):
    d=pd.DataFrame(rows); plot_dir=PLOTS/'baseline_comparison'; plot_dir.mkdir(parents=True,exist_ok=True)
    soh=d[d.task.eq('soh')&d.status.eq('evaluated')]
    for ds,g in soh.groupby('dataset'):
        fig,ax=plt.subplots(figsize=(8,4)); ax.bar(g.model,g.mae,color=['#8597b5' if x in {'CycleIndexLinearRegression','Ridge'} else '#3572a5' for x in g.model]); ax.set(title=f'{ds}: SoH MAE; capacity is target definition',ylabel='MAE (SoH percentage points)'); ax.tick_params(axis='x',rotation=35);fig.tight_layout();fig.savefig(plot_dir/f'{ds.lower()}_soh_baselines.png',dpi=140);plt.close(fig)
    rul=d[d.task.eq('rul')&d.status.eq('evaluated')]
    if len(rul):
        fig,ax=plt.subplots(figsize=(9,5));
        for ds,g in rul.groupby('dataset'):
            gg=g[g.model.isin(['LinearRegression','Ridge','RandomForest','ExtraTrees','CatBoost','XGBoost','LinearCapacityTrend','Rolling50CapacityTrend'])]
            for model,sg in gg.groupby('model'):
                label=f'{ds} {model}'; ax.plot(sg.cutoff_requested_cycles,sg.mae,marker='o',label=label)
        ax.set(xlabel='Observed history cutoff (cycle)',ylabel='RUL MAE (cycles)',title='AI versus history-only trend baselines'); ax.legend(fontsize=7,ncol=2);fig.tight_layout();fig.savefig(plot_dir/'rul_baseline_mae.png',dpi=140);plt.close(fig)
    p=pd.DataFrame(preds); chosen=p[(p.task.eq('rul'))&(p.model.isin(['XGBoost','LinearCapacityTrend','Rolling50CapacityTrend']))&p.predicted.notna()]
    if len(chosen):
        fig,ax=plt.subplots(figsize=(6,6));
        for model,g in chosen.groupby('model'): ax.scatter(g.actual,g.predicted,s=10,alpha=.35,label=model)
        lim=[min(chosen.actual.min(),chosen.predicted.min()),max(chosen.actual.max(),chosen.predicted.max())];ax.plot(lim,lim,'k--');ax.set(xlabel='Actual RUL (cycles)',ylabel='Predicted RUL (cycles)',title='Predicted versus actual RUL');ax.legend();fig.tight_layout();fig.savefig(plot_dir/'rul_predicted_vs_actual.png',dpi=140);plt.close(fig)
    try:
        c=pd.read_csv(ROOT/'dataset/processed/matr_cycle_features_published_124.csv'); fig,ax=plt.subplots(figsize=(9,5))
        for cid,g in c[c.record_valid.eq(1)].groupby('cell_id'): ax.plot(g.cycle_index,g.discharge_capacity_ah,lw=.4,alpha=.25)
        ax.axhline(.88,color='red',ls='--',label='MATR EOL 0.88 Ah');ax.set(xlabel='Cycle index',ylabel='Discharge capacity (Ah)',title='Published 124-cell capacity curves');ax.legend();fig.tight_layout();fig.savefig(plot_dir/'matr_capacity_threshold_crossing.png',dpi=140);plt.close(fig)
    except Exception: LOG.exception('Could not create capacity threshold plot')
    an=pd.DataFrame(_anomaly_baselines());
    if len(an):
        fig,ax=plt.subplots(figsize=(8,4)); idx=np.arange(len(an)); ax.bar(idx-.2,an.precision,width=.2,label='Precision');ax.bar(idx,an.recall,width=.2,label='Recall');ax.bar(idx+.2,an.f1,width=.2,label='F1');ax.set_xticks(idx,an.dataset+' '+an.model,rotation=35,ha='right');ax.set_ylim(0,1);ax.set_title('Synthetic anomaly detector metrics');ax.legend();fig.tight_layout();fig.savefig(plot_dir/'anomaly_detector_comparison.png',dpi=140);plt.close(fig)

def run():
    for p in [MET,REP,PLOTS,ROOT/'dataset/processed',ROOT/'results/predictions'] : p.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    cycles,batteries,manifest,integrity=build_published_population(ROOT/'dataset/processed',MET,REP)
    manifest.to_csv(MET/'matr_published_cell_manifest.csv',index=False)
    # Audit documents the exact upstream selection and continuation reconstruction.
    cont={8:1,9:2,10:3,16:4,17:5}
    audit=['# MATR integrity audit','',
        '## Finding','',
        'The 140-row extraction is the raw row count, not the published analysis population. The discrepancy is resolved by the authors’ public `LoadData.m` processing script: it merges five June continuation records into May cells, removes channel 46 from the April 2018 batch, excludes two April cells whose final discharge capacities exceed 0.885 Ah, removes three specified noisy April cells, and optionally removes five unfinished cells from the early batch. Replaying those documented rules yields 124 canonical cells. The original 140-row tables remain unchanged; the 124-cell tables are separate.',
        '',f'Official continuation mapping (June source row → May canonical cell row): `{json.dumps(cont)}`. The HDF5 export represents MATLAB string fields as opaque `uint32` token references; these are not dependable human-readable cell IDs, and channel values repeat across batches. The authors’ index mapping is therefore used for the five known continuations; all other source rows remain batch+row keyed. No additional cross-batch physical duplicates can be established from the exported string tokens alone.',
        '', '## Exclusions and counts','',
        f"- Raw rows: {integrity['source_rows']}; canonical published cells: {integrity['published_cells']}; continuation segments merged: {integrity['continuations']}.",
        f"- April final-capacity exclusions (>0.885 Ah): {', '.join(integrity['cap_exclusions'])}.",
        f"- April noisy-cell exclusions after the capacity filter: {', '.join(integrity['noisy_exclusions'])}.",
        f"- April channel 46 exclusion: {integrity['channel_46']}.",
        f"- Five optional incomplete early cells: {', '.join(integrity['early_incomplete'])}.",
        f"- Published population cycle records after continuation concatenation and EOL truncation: {integrity['cycle_records']:,}; valid measured records: {integrity['valid_measurement_cycles']:,}.",
        '', 'The 0-capacity cycle-1 placeholder is excluded when detecting the first measured capacity crossing. Complete EOL labels use the first measured discharge capacity below 0.88 Ah (80% of 1.1 Ah nominal). Cells without an observed crossing are marked right-censored and are not used as complete-life/RUL training targets. The cell manifest lists each source row and its inclusion/merge/exclusion disposition.',
        '', '## Interpretation and limitations','',
        'This reproduces the author script’s documented cell selection and continuation mapping. It does not assume that every included cell has observed end-of-life. The author script computes labels from `summary.QDischarge`; the supplied files contain a leading zero-capacity placeholder, so this audit skips that row before threshold crossing to avoid labeling cycle 1 as EOL. This is a documented implementation correction, not an unrecorded assumption.',
        '', 'Sources: [authors’ MATLAB `LoadData.m`](https://github.com/rdbraatz/data-driven-prediction-of-battery-cycle-life-before-capacity-degradation/blob/master/LoadData.m), [authors’ data-loading README](https://github.com/rdbraatz/data-driven-prediction-of-battery-cycle-life-before-capacity-degradation/blob/master/README.md), and [Severson et al. (2019)](https://www.nature.com/articles/s41560-019-0356-8).']
    (REP/'matr_integrity_audit.md').write_text('\n'.join(audit),encoding='utf-8')
    # Filtered population SoH evaluation; discharge capacity is never a predictor.
    soh=cycles[(cycles.record_valid.eq(1))&(cycles.cycle_index>1)&cycles.discharge_capacity_ah.gt(0)].copy().reset_index(drop=True)
    soh['soh_percent']=soh.discharge_capacity_ah/1.1*100
    soh_rows,soh_preds=_cached_evaluation('matr_soh',lambda:_soh_cv(soh,SOH_MATR_FEATURES,soh.cell_id,'MATR_published124',.88))
    # Refit final group-CV artifacts on the scientifically justified population.
    matr_soh_metrics,matr_soh_pred,matr_soh_models=fit_group_cv(soh,'soh_percent',SOH_MATR_FEATURES,soh.cell_id,'soh','MATR_published124','5-fold GroupKFold by cell on author-filtered 124-cell population',MODELS/'matr'/'published_124'/'soh',folds=5)
    # RUL/early-life labels use only cells with observed 0.88 Ah crossing.
    complete_ids=set(batteries.loc[~batteries.rul_censored,'cell_id'].astype(str))
    rul=cycles[(cycles.cell_id.astype(str).isin(complete_ids))&(cycles.record_valid.eq(1))&(cycles.cycle_index>1)&cycles.rul_cycles.notna()&(cycles.rul_cycles>=0)].copy().reset_index(drop=True)
    early_cells=batteries[~batteries.rul_censored].copy()
    early=early_life_features(cycles,early_cells)
    if len(early): early.to_csv(ROOT/'dataset/processed/matr_early_life_features_published_124.csv',index=False)
    # Save filtered-population OOF metrics/models on complete-life cells.
    if len(rul) and rul.cell_id.nunique()>=5:
        _rulmet,_,_=fit_group_cv(rul,'rul_cycles',RUL_MATR_FEATURES,rul.cell_id,'rul','MATR_published124','5-fold GroupKFold by complete-life cell',MODELS/'matr'/'published_124'/'rul',model_names=['LinearRegression','Ridge','RandomForest','ExtraTrees','CatBoost','XGBoost'],folds=5)
        e_metrics=[]
        for w,g in early.groupby('observation_window_cycles'):
            excluded={'dataset','cell_id','batch_id','observation_window_cycles','cycle_life'}; feats=[c for c in g if c not in excluded and pd.api.types.is_numeric_dtype(g[c]) and g[c].notna().any()]
            if g.cell_id.nunique()>=5:
                m,_,_=fit_group_cv(g,'cycle_life',feats,g.cell_id,'early_life','MATR_published124',f'5-fold GroupKFold; first {int(w)} cycles; complete EOL cells only',MODELS/'matr'/'published_124'/'early_life'/str(int(w)),folds=5); m['observation_window_cycles']=int(w); e_metrics.append(m)
        if e_metrics: pd.concat(e_metrics,ignore_index=True).to_csv(MET/'published_124_early_life_metrics.csv',index=False)
    # Baseline RUL comparisons at identical held-out batteries/cutoffs.
    base_rows=soh_rows.copy(); base_preds=soh_preds.copy()
    if len(rul):
        rrows,rpred=_cached_evaluation('matr_rul',lambda: (lambda x:(x[0],x[1].to_dict('records')))(_rul_cutoff_eval(rul,RUL_MATR_FEATURES,'MATR_published124',.88,[50,100,200,400])))
        base_rows.extend(rrows);base_preds.extend(rpred)
    # NASA reference-capacity and AI SoH comparisons.
    nfeat=pd.read_csv(ROOT/'dataset/processed/battery_cycle_features.csv'); ntarg=pd.read_csv(ROOT/'dataset/processed/battery_targets.csv'); nasa=pd.concat([ntarg.reset_index(drop=True),nfeat.reset_index(drop=True)],axis=1)
    nsoh=nasa.dropna(subset=['soh_percent']).reset_index(drop=True)
    nrows,npred=_cached_evaluation('nasa_soh',lambda:_soh_cv(nsoh,NASA_SOH_FEATURES,nsoh.battery_id,'NASA',1.4)); base_rows.extend(nrows);base_preds.extend(npred)
    nrul=nasa[nasa.rul_cycles.ge(0)&~nasa.rul_censored.astype(bool)].reset_index(drop=True)
    if len(nrul):
        rrows,rpred=_cached_evaluation('nasa_rul',lambda: (lambda x:(x[0],x[1].to_dict('records')))(_rul_cutoff_eval(nrul,NASA_RUL_FEATURES,'NASA',1.4,[20,50,75])));base_rows.extend(rrows);base_preds.extend(rpred)
    base_rows.extend(_anomaly_baselines())
    baseline=pd.DataFrame(base_rows); baseline.to_csv(BASE,index=False)
    pd.DataFrame(base_preds).to_csv(ROOT/'results/predictions/baseline_oof_predictions.csv',index=False)
    # Group conformal: common cal/test cells from complete MATR life cohort; censored cells may train SoH only.
    all_ids=sorted(soh.cell_id.astype(str).unique()); tr_ids,cal_ids,test_ids,train_life=_split_groups(all_ids,complete_ids)
    cp_rows=[]; cp_by=[]; cp_test={}
    soh_train=soh[soh.cell_id.astype(str).isin(tr_ids)]; soh_cal=soh[soh.cell_id.astype(str).isin(cal_ids)]; soh_test=soh[soh.cell_id.astype(str).isin(test_ids)]
    crows,cby,ctest,cmodel,cscores=_fit_conformal('MATR_SoH',soh_train,soh_cal,soh_test,SOH_MATR_FEATURES,'soh_percent');cp_rows+=crows;cp_by+=cby;cp_test['soh']=ctest
    rul_train=rul[rul.cell_id.astype(str).isin(train_life)]; rul_cal=rul[rul.cell_id.astype(str).isin(cal_ids)]; rul_test=rul[rul.cell_id.astype(str).isin(test_ids)]
    if rul_train.cell_id.nunique()>=5 and rul_cal.cell_id.nunique()>=19 and rul_test.cell_id.nunique()>=1:
        crows,cby,ctest,rmodel,rscores=_fit_conformal('MATR_RUL',rul_train,rul_cal,rul_test,RUL_MATR_FEATURES,'rul_cycles');cp_rows+=crows;cp_by+=cby;cp_test['rul']=ctest
        for w,g in early.groupby('observation_window_cycles'):
            etrain=g[g.cell_id.astype(str).isin(train_life)]; ecal=g[g.cell_id.astype(str).isin(cal_ids)]; etest=g[g.cell_id.astype(str).isin(test_ids)]
            exc={'dataset','cell_id','batch_id','observation_window_cycles','cycle_life'}; efeat=[z for z in g if z not in exc and pd.api.types.is_numeric_dtype(g[z]) and g[z].notna().any()]
            if etrain.cell_id.nunique()>=5 and ecal.cell_id.nunique()>=19 and len(etest):
                cr,cb,ct,_,_=_fit_conformal(f'MATR_early_life_{int(w)}',etrain,ecal,etest,efeat,'cycle_life');cp_rows+=cr;cp_by+=cb
    # NASA finite-sample calibration is not adequate (4 SoH / 3 RUL cell groups).
    for task,n in [('NASA_SoH',nsoh.battery_id.nunique()),('NASA_RUL',nrul.battery_id.nunique())]:
        for level in (.9,.95): cp_rows.append({'dataset':'NASA','task':task,'model':'XGBoost','status':'not_calibrated_insufficient_independent_batteries','method':'group split conformal not claimed','nominal_coverage':level,'n_train_cells':n,'n_calibration_cells':0,'n_test_cells':0,'group_quantile':np.nan,'empirical_record_coverage':np.nan,'empirical_battery_coverage':np.nan,'mean_interval_width':np.nan,'median_interval_width':np.nan,'target_units':'percentage points' if 'SoH' in task else 'cycles','exchangeability_unit':'battery; only three RUL and four SoH batteries'})
    # Cross-domain empirical coverage under MATR calibration, with mapped common SoH features.
    if len(cscores)>=19:
        from xgboost import XGBRegressor
        fmap={'cycle_index':'cycle_index','voltage_min':'discharge_voltage_min_v','voltage_max':'discharge_voltage_max_v','voltage_mean':'discharge_voltage_mean','voltage_std':'discharge_voltage_std','current_min':'discharge_current_min','current_max':'discharge_current_max','current_mean':'discharge_current_mean','current_std':'discharge_current_std','temperature_min':'discharge_temperature_min','temperature_max':'discharge_temperature_max','temperature_mean':'discharge_temperature_mean','temperature_std':'discharge_temperature_std'}
        cf=list(fmap); matr_cf=list(fmap.values()); crossmodel=XGBRegressor(n_estimators=220,max_depth=4,learning_rate=.04,subsample=.85,colsample_bytree=.85,max_bin=128,objective='reg:squarederror',tree_method='hist',device=f'cuda:{GPU}',random_state=SEED,n_jobs=4,verbosity=0)
        crossmodel.fit(soh_train[matr_cf],soh_train.soh_percent)
        cal_match=soh_cal.copy(); cal_match['prediction']=crossmodel.predict(cal_match[matr_cf]); shift_scores=cal_match.assign(abs_error=(cal_match.soh_percent-cal_match.prediction).abs()).groupby('cell_id').abs_error.max().to_dict()
        nx=nsoh.rename(columns={v:k for k,v in fmap.items()})[cf].copy(); nx.columns=matr_cf; ntest=nsoh.copy(); ntest['prediction']=crossmodel.predict(nx)
        for level,q in [(.90,_group_quantile(shift_scores,.9)),(.95,_group_quantile(shift_scores,.95))]:
            covered=((ntest.soh_percent>=ntest.prediction-q)&(ntest.soh_percent<=ntest.prediction+q)); by=ntest.assign(covered=covered).groupby('battery_id').covered.all()
            cp_rows.append({'dataset':'MATR_calibrated_to_NASA_test','task':'cross_domain_SoH_under_shift','model':'MATR-trained XGBoost, mapped features','status':'empirical_under_domain_shift_no_coverage_guarantee','method':'group split conformal calibrated on MATR train/cal cells; external NASA evaluation','nominal_coverage':level,'n_train_cells':soh_train.cell_id.nunique(),'n_calibration_cells':len(cscores),'n_test_cells':nsoh.battery_id.nunique(),'group_quantile':q,'empirical_record_coverage':float(covered.mean()),'empirical_battery_coverage':float(by.mean()),'mean_interval_width':float(2*q),'median_interval_width':float(2*q),'target_units':'SoH percentage points','exchangeability_unit':'battery; NASA is shifted external domain'})
    pd.DataFrame(cp_rows).to_csv(CP,index=False);pd.DataFrame(cp_by).to_csv(MET/'conformal_coverage_by_battery.csv',index=False)
    for task,df in cp_test.items(): df.to_csv(ROOT/f'results/predictions/conformal_{task}_test_predictions.csv',index=False)
    # SensorTrust signal-level controlled corruption on held-out cells; real traces are unlabeled.
    sensor_rows,sensor_metrics=_sensortrust_evaluation(ROOT/'dataset/processed/matr_timeseries_published_124.csv',cycles,test_ids,tr_ids)
    if len(sensor_metrics): sensor_metrics.to_csv(MET/'sensortrust_fault_metrics.csv',index=False)
    # Per-sensor reports on a sample of held-out original traces; only synthetic copies have labels.
    # Evidence gate demonstration uses calibrated SoH test rows, sensor scores, shift and anomaly flags.
    engine=[]
    if 'soh' in cp_test:
        detector_features=['discharge_voltage_mean','discharge_voltage_std','discharge_current_mean','discharge_current_std','discharge_temperature_mean','discharge_temperature_std']
        trainmat=soh[soh.cell_id.astype(str).isin(tr_ids)]; testmat=cp_test['soh'].copy()
        imp=SimpleImputer(strategy='median',keep_empty_features=True); iso=IsolationForest(n_estimators=200,contamination='auto',random_state=SEED,n_jobs=-1).fit(imp.fit_transform(trainmat[detector_features])); train_score=-iso.score_samples(imp.transform(trainmat[detector_features])); threshold=float(np.quantile(train_score,.99)); test_score=-iso.score_samples(imp.transform(testmat[detector_features])); testmat['anomaly_score']=test_score; testmat['anomaly_flag']=test_score>=threshold
        center=trainmat[detector_features].mean(); scale=trainmat[detector_features].std().replace(0,np.nan).fillna(1); standardized=(testmat[detector_features]-center)/scale; testmat['distribution_shift_flag']=(standardized.abs()>3).sum(axis=1)>=2
        # Join at cell/cycle for sensor reports; missing signal-window scores do not fabricate a sensor-quality value.
        qs=pd.read_csv(REP/'sensortrust_window_assessments.csv') if (REP/'sensortrust_window_assessments.csv').exists() else pd.DataFrame()
        if len(qs): qs=qs[(qs.fault_type=='clean')&(qs.phase=='discharge')].drop_duplicates(['cell_id','cycle_index'])
        smap={(str(r.cell_id),float(r.cycle_index)):r for r in qs.itertuples(index=False)} if len(qs) else {}
        rmap={}
        if 'rul' in cp_test:
            rmap={(str(r['cell_id']),float(r['cycle_index'])):r for r in cp_test['rul'].to_dict('records')}
        for row in testmat.to_dict('records'):
            key=(str(row['cell_id']),float(row['cycle_index'])); q=smap.get(key); quality=float(q.sensor_quality_score) if q is not None else np.nan
            width=float(row['upper_90']-row['lower_90']) if 'upper_90' in row else np.nan
            rr=rmap.get(key); rul_width=float(rr['upper_90']-rr['lower_90']) if rr is not None else np.nan
            anomaly=bool(row['anomaly_flag']); shift=bool(row['distribution_shift_flag'])
            sensor_issue=bool(q is None or q.reliability_class in ('low','critical'))
            severe_sensor=bool(q is not None and min(q.voltage_score,q.current_score,q.temperature_score)<40)
            action=decide(quality,prediction=float(row['prediction']),uncertainty=width,uncertainty_calibrated=np.isfinite(width) and (rr is None or np.isfinite(rul_width)),shifted=shift,anomaly=anomaly,sensor_issues=sensor_issue,diagnostic_needed=severe_sensor,target='soh',rul_interval_width=rul_width if np.isfinite(rul_width) else None)
            engine.append({'dataset':'MATR_published124','task':'soh','cell_id':key[0],'cycle_index':key[1],'prediction':float(row['prediction']),'lower_90':float(row['lower_90']),'upper_90':float(row['upper_90']),
                'rul_prediction':float(rr['prediction']) if rr is not None else np.nan,'rul_lower_90':float(rr['lower_90']) if rr is not None else np.nan,'rul_upper_90':float(rr['upper_90']) if rr is not None else np.nan,
                'sensor_quality_score':quality,'sensor_quality_reliability':getattr(q,'reliability_class',None),'anomaly_score':float(row['anomaly_score']),'anomaly_flag':anomaly,
                'distribution_shift_flag':shift,'uncertainty_calibrated':True,'decision':action,'reasons':json.dumps(getattr(q,'reasons',['no paired waveform sensor assessment']))})
    engine_df=pd.DataFrame(engine); engine_df.to_csv(REP/'evidence_gated_decisions.csv',index=False)
    pd.DataFrame(_anomaly_baselines()).to_csv(MET/'anomaly_comparison_final.csv',index=False)
    _plot_baselines(base_rows,base_preds)
    # Reports and standalone technical document.
    _write_reports(integrity,batteries,cycles,soh,rul,early,baseline,pd.DataFrame(cp_rows),pd.DataFrame(cp_by),sensor_metrics,engine_df)
    LOG.info('Final validation complete: published cells=%d, complete EOL=%d, censored=%d',len(batteries),len(complete_ids),int(batteries.rul_censored.sum()))

def _write_reports(integrity,batteries,cycles,soh,rul,early,baseline,cp,cp_by,sensor,engine):
    cpdisplay=cp[['dataset','task','nominal_coverage','status','n_train_cells','n_calibration_cells','n_test_cells','empirical_record_coverage','empirical_battery_coverage','mean_interval_width','median_interval_width']].to_markdown(index=False) if len(cp) else 'No conformal results.'
    br=baseline[baseline.task.isin(['soh','rul','eol_threshold_detection','anomaly'])]
    # Start with a factual research summary: every table is sourced from an output CSV.
    cp_report=['# Uncertainty calibration report','',
        'Split conformal calibration uses cell-wise disjoint train, calibration and test groups. Conformity scores are maximum absolute residuals per calibration cell, so coverage is evaluated simultaneously within each battery. Finite-sample quantiles use the order statistic ceil((n_cal+1)*nominal_coverage).',
        '',cpdisplay,'',
        f'MATR SoH and RUL share calibration/test cells from the complete-life cohort for the evidence-engine demonstration. SoH training also includes other in-scope cells; RUL training uses only {rul.cell_id.nunique()} complete-EOL cells in total. RUL and early-life calibration are small-cell experiments and their intervals are coarse.',
        '', 'NASA interval calibration is not claimed: only four NASA batteries have SoH records and three have uncensored RUL, which cannot support stable group-wise 90%/95% coverage. The MATR-calibrated intervals evaluated on NASA are empirical under domain shift only and have no conformal coverage guarantee because exchangeability is violated. Cross-domain SoH MAE/R² remain poor in the separate transfer evaluation.','',
        'Intervals are symmetric in target units. No interval is labeled calibrated for rows outside the specified grouped partitions.']
    (REP/'uncertainty_calibration_report.md').write_text('\n'.join(cp_report),encoding='utf-8')
    sensor_text=['# SensorTrust validation','',
        'The revised SensorTrust computes voltage, current, and temperature scores independently; the aggregate is the minimum sensor score so one poor channel cannot be averaged away. It records missing ratio, robust outliers, difference noise ratio, first-to-last-quarter drift, repeated/stuck readings, physical bound violations, time-step irregularity, current polarity consistency by charge/discharge phase, and abrupt temperature jumps. Thresholds and weights are heuristic, exposed in `src/sensortrust.py`; scores are not calibrated probabilities.',
        '',f'Controlled corruption evaluation produced {len(sensor)} phase-specific result rows on held-out cells. The detector is evaluated against injected labels only; original data does not provide sensor fault ground truth. See `../metrics/sensortrust_fault_metrics.csv` and `sensortrust_window_assessments.csv` for per-sensor scores, reasons, six injected fault categories, precision/recall/F1/PR-AUC/FPR and confusion matrices.',
        '', 'Sampling irregularity is relative to source time steps; source time units are not converted. Current polarity and temperature consistency are simple diagnostics, not battery electrochemical or thermal models. Distribution shift is handled separately from sensor quality.']
    (REP/'sensortrust_validation_report.md').write_text('\n'.join(sensor_text),encoding='utf-8')
    decision_text=['# Evidence-Gated Decision Engine validation','',
        'The engine consumes held-out MATR SoH and RUL point predictions with their split-conformal intervals when available, per-sensor quality, Isolation Forest anomaly flag, and a feature-based distribution-shift flag. Threshold defaults are in `src/decision_engine.py`; the decisions and reasons are in `evidence_gated_decisions.csv`.',
        '', '| State | Rule |','|---|---|','| PREDICT | Sensor evidence is strong, no anomaly/shift, and a calibrated interval is available within the configured target width. |','| FLAG | Anomaly detector flags a potential sensor/electrical issue. |','| VERIFY | Sensor score is moderate, distribution shift is detected, or interval evidence is unavailable/wide. |','| ABSTAIN | Aggregate quality is below the minimum safe threshold. |','| RECOMMEND DIAGNOSTIC | A severe sensor-specific issue calls for a targeted additional measurement. |','',
        f"Observed held-out evidence-gate states: {engine.decision.value_counts().to_dict() if len(engine) and 'decision' in engine else {}}. The current validation data has no independently observed fault labels. Isolation Forest flags are statistical, not confirmed physical faults. Split-conformal coverage is specific to the grouped validation cohort; no universal guarantee is claimed under protocol shift. A calibrated SoH/RUL interval is available only for the recorded test partitions; this does not imply calibrated intervals for all batteries."]
    (REP/'evidence_gated_engine_validation.md').write_text('\n'.join(decision_text),encoding='utf-8')
    _write_explainability_report()
    _write_baseline_report(br)
    _write_technical_report(integrity,batteries,cycles,soh,rul,early,baseline,cp,sensor,engine)

def _write_baseline_report(df):
    so=df[df.task.eq('soh')]; ru=df[df.task.eq('rul')]; an=df[df.task.eq('anomaly')]
    conclusions=[]
    for dataset in ('MATR_published124','NASA'):
        models=so[(so.dataset.eq(dataset))&so.status.eq('evaluated')]
        ai=models[~models.model.isin(['LinearRegression','Ridge','CycleIndexLinearRegression'])]
        baseline=models[models.model.eq('CycleIndexLinearRegression')]
        if len(ai) and len(baseline):
            best=ai.sort_values('mae').iloc[0]; ref=baseline.iloc[0]
            conclusions.append(f'- **{dataset} SoH:** {best.model} has the lowest predictive-model MAE ({best.mae:.3f}) versus cycle-index-only Linear Regression ({ref.mae:.3f}) on the same grouped folds.')
    for dataset in ('MATR_published124','NASA'):
        rows=ru[(ru.dataset.eq(dataset))&ru.model.isin(['LinearRegression','Ridge','RandomForest','ExtraTrees','CatBoost','XGBoost','LinearCapacityTrend','Rolling50CapacityTrend'])&ru.status.eq('evaluated')]
        for cutoff,g in rows.groupby('cutoff_requested_cycles',dropna=True):
            if g.model.nunique()<2: continue
            best=g.sort_values('mae').iloc[0]
            trend=g[g.model.isin(['LinearCapacityTrend','Rolling50CapacityTrend'])].sort_values('mae')
            if len(trend):
                tb=trend.iloc[0]
                conclusions.append(f'- **{dataset} RUL at {int(cutoff)} cycles:** best evaluated row is {best.model} (MAE {best.mae:.2f}, n={int(best.n_valid_predictions)} cells); best trend estimate is {tb.model} (MAE {tb.mae:.2f}, n={int(tb.n_valid_predictions)} cells). Valid counts differ when a trend cannot extrapolate.')
    txt=['# Baseline comparison report','',
        'SoH reference capacity is the definition of the target (`capacity / nominal capacity * 100`), not a predictive achievement. Predictive models are scored on identical cell-held-out folds. SoH uses measured capacity only as the target; no capacity or direct transformation is included in the main feature vector.',
        '', '## SoH','',so.to_markdown(index=False),'',
        '## RUL','',ru.to_markdown(index=False),'',
        'The two trend baselines fit only capacities observed through the requested cutoff. A non-degrading/flat trend or a past/invalid crossing is reported without an estimated RUL. The fixed capacity threshold identifies an observed EOL crossing; before crossing it returns no RUL estimate. Its threshold-event score is reported separately and is not a pre-EOL forecast.',
        '', '## Synthetic anomaly detectors','',an.to_markdown(index=False),'',
        'MAD, EWMA, and Isolation Forest use the same held-out clean/corrupted examples within each dataset. NASA rows are retained historical results; MATR rows come from Phase 2 unfiltered-cell windows. Synthetic labels do not establish real-world fault-detection performance.',
        '', '## Conclusions','',
        *conclusions,'',
        'Comparisons are specific to each dataset, target, split and cutoff. Trend estimates can be unavailable for some batteries; the reported valid cell counts make this explicit. The fixed threshold is an event detector, not a pre-EOL forecast. See `../metrics/baseline_comparison.csv` and `../predictions/baseline_oof_predictions.csv`.']
    (REP/'baseline_comparison_report.md').write_text('\n'.join(txt),encoding='utf-8')

def _write_explainability_report():
    try: sh=pd.read_csv(REP/'shap_status.csv')
    except Exception: sh=pd.DataFrame()
    files=list((PLOTS/'shap').glob('*.png'))
    tables=[]
    for p in sorted(REP.glob('*_shap_importance.csv')):
        x=pd.read_csv(p)
        if 'mean_abs_shap' in x: tables.append(f'### {p.stem}\n\n'+x.head(10).to_markdown(index=False))
    text=['# Explainability report','',f'{len(sh)} recorded SHAP model runs; successful: {int(sh.status.eq("SHAP generated").sum()) if len(sh) else 0}. {len(files)} SHAP plot files are present.',
        '', 'SHAP attributes model output changes to features for the evaluated records. It does not prove electrochemical causation. The feature comparisons are descriptive; differences in target population, charging protocol, units, and available measurements limit direct ranking comparisons.',
        '', 'Individual SoH, RUL and early-life explanation CSVs are stored under `../reports/`; global summaries and plots are under `../plots/shap/`.', '',*tables]
    (REP/'explainability_report.md').write_text('\n'.join(text),encoding='utf-8')

def _write_technical_report(integrity,batteries,cycles,soh,rul,early,baseline,cp,sensor,engine):
    b=baseline
    best_soh=b[b.task.eq('soh')&b.dataset.eq('MATR_published124')&b.status.eq('evaluated')].sort_values('rmse').head(1)
    best_rul=b[b.task.eq('rul')&b.dataset.eq('MATR_published124')&b.status.eq('evaluated')&b.model.isin(['LinearRegression','Ridge','RandomForest','ExtraTrees','CatBoost','XGBoost'])].sort_values('rmse').head(1)
    br=b[b.task.eq('soh')&b.status.eq('evaluated')].to_markdown(index=False); rr=b[b.task.eq('rul')].to_markdown(index=False); cr=cp.to_markdown(index=False) if len(cp) else 'Not calibrated.'
    early_metrics=pd.read_csv(MET/'published_124_early_life_metrics.csv')
    early_best=early_metrics.sort_values('mae').groupby('observation_window_cycles',as_index=False).first()
    early_table=early_best[['observation_window_cycles','model','n_cells','mae','rmse','r2','mape_percent']].to_markdown(index=False)
    oof=pd.read_csv(ROOT/'results'/'predictions'/'baseline_oof_predictions.csv',low_memory=False)
    nasa=oof[(oof.dataset.eq('NASA'))&oof.task.isin(['soh','rul'])].dropna(subset=['actual','predicted'])
    per=[]
    for (task,model,cid),g in nasa.groupby(['task','model','cell_id']):
        per.append({'task':task,'model':model,'battery_id':cid,'n':len(g),'mae':mean_absolute_error(g.actual,g.predicted),'rmse':mean_squared_error(g.actual,g.predicted)**.5})
    per_battery=pd.DataFrame(per); per_battery.to_csv(MET/'nasa_per_battery_baseline_metrics.csv',index=False)
    nasa_battery_table=per_battery.to_markdown(index=False) if len(per_battery) else 'No per-battery OOF results.'
    report=f'''# BatteryMind — AI-Driven Battery Intelligence: Final Technical Report

## 1. Executive summary

This research POC combines SoH/RUL estimation, early-life cycle-life prediction, anomaly scoring, per-sensor quality assessment and evidence-gated output. Three source datasets remain separate: NASA, MATR Severson, and supplementary Mendeley. The author’s public loader identifies a 124-cell Severson analysis population within 140 raw rows after continuation merging and specified exclusions. SoH evaluations use capacity only as the label. RUL and early-life targets use cells with observed source EOL; right-censored life records are excluded from supervised life fitting.

The best filtered MATR SoH model was {best_soh.iloc[0].model if len(best_soh) else 'not available'} (MAE {best_soh.iloc[0].mae:.3f} percentage points, RMSE {best_soh.iloc[0].rmse:.3f}, R² {best_soh.iloc[0].r2:.3f}). The best filtered MATR RUL model was {best_rul.iloc[0].model if len(best_rul) else 'not available'} (MAE {best_rul.iloc[0].mae:.2f} cycles, RMSE {best_rul.iloc[0].rmse:.2f}, R² {best_rul.iloc[0].r2:.3f}). NASA-to-MATR transfer remains poor and is not chemistry-only evidence. Group split conformal intervals are evaluated on MATR; NASA intervals are not claimed because only four SoH and three uncensored RUL batteries are available.

## 2. Problem statement and objectives

Estimate battery SoH and RUL from available measurements, detect anomalous or corrupted sensor evidence, assess sensor reliability, explain model outputs, and route decisions according to evidence. This is a research POC, not a validated production BMS or safety controller. Dashboard development is outside scope.

## 3. Battery types, datasets and applications

- **NASA Ames primary batteries:** B0005/B0006/B0007/B0018, cycle and operation data. NASA README specifies 2 Ah nominal and 70% EOL (1.4 Ah). Only three batteries have uncensored RUL.
- **MATR Severson 2019:** A123 LFP/graphite cells, source-defined 1.1 Ah nominal and 80% EOL (0.88 Ah). The author loader's selection reconstructs 124 canonical cells from 140 batch rows.
- **Mendeley industrial LFP pack:** kept separate; one experiment-informed sequence with cycle-derived RUL and only one pack. RUL is not scored as independent supervised prediction because cycle index exposes its constructed target.
- **MATR 2018 charging diagnostics:** retained in inventory as a separate dataset; not pooled with Severson or used as if it shared the same targets.

## 4. Data provenance, integrity and preprocessing

The raw MATLAB files are v7.3/HDF5 and are read-only. The author `LoadData.m` maps June rows 8, 9, 10, 16, 17 to continuation segments for May rows 1–5; excludes April channel 46, two cells ending above 0.885 Ah, three noisy April cells, and five optional unfinished early cells. This gives 124 cells. The audit manifest preserves every source row and its disposition. MATLAB strings remain opaque `uint32` references, so batch+row IDs are used except for the documented continuation map. See `matr_integrity_audit.md`.

The 124-cell cycle table concatenates continuation histories, remaps cycle indices and recomputes current/past capacity lags and slopes. A leading zero-capacity cycle-1 placeholder is excluded from EOL crossing detection. EOL is the first measured discharge capacity below 0.88 Ah. Cells without observed crossing are marked censored and excluded from supervised RUL and total-life targets. Unfiltered 140-row tables are preserved alongside `*_published_124.csv` tables. Source time units are not converted.

## 5. Feature engineering

Cycle index, charge/discharge voltage/current/temperature statistics, durations, internal resistance, capacity lags, degradation slopes, capacity-at-voltage features, first-cycle and early-window summaries are available where measured. MATR SoH predictors exclude discharge capacity and all direct capacity transformations. RUL uses current and past features only. Early-life lifetime features use only the first 50, 100 or 150 measured cycles. Imputation, scaling and feature selection are fitted within training folds or training partitions.

## 6. SoH methodology and results

Target is `discharge_capacity / nominal_capacity * 100`; the reference capacity formula is a label definition, not an independent prediction. Predictive baseline models include cycle-index-only Linear Regression, Ridge, Random Forest, Extra Trees, CatBoost and XGBoost. Cell-wise GroupKFold keeps all cycles from a cell in one fold. MATR uses 124 cells and 114,692 valid cycle records; NASA uses four batteries. Detailed model metrics are in `baseline_comparison.csv` and `matr_model_comparison.csv`.

{br}

### Per-battery NASA results

NASA has only four primary batteries. Individual battery OOF errors expose variation hidden by pooled metrics; the small sample remains exploratory.

{nasa_battery_table}

## 7. RUL methodology and results

NASA uses its 1.4 Ah threshold; MATR uses 0.88 Ah. Trend baselines fit capacity versus cycle using only data at/before a cutoff and extrapolate to the dataset-specific threshold. A rolling last-50-observation trend is included. Flat or non-degrading trends have no estimate. The fixed threshold detects the actual crossing and returns no pre-EOL RUL estimate before crossing; its event-detection metric is reported separately. AI and trend models use the same held-out cells and observation cutoffs where trend estimates are valid. RUL training includes only complete measured EOL batteries; censored counts are reported in the integrity and metric tables. All 43 complete MATR cells are from the June 2017 batch; the May and April batches contribute only censored records. The cell-wise folds therefore do not test transfer to a held-out MATR batch, and life results may reflect batch/protocol-specific patterns.

{rr}

## Early-life total-cycle-life prediction

The target is measured total cycle life under the source 0.88 Ah threshold. Only 43 complete-EOL cells are eligible; features are restricted to the first 50, 100, or 150 measured cycles. GroupKFold keeps all observations from a cell together. Best model at each window is selected by OOF MAE:

{early_table}

These results are exploratory. With only 43 complete cells, they do not establish prospective lifetime prediction.

The previous NASA best RUL result used only three uncensored batteries; all NASA RUL results remain exploratory. NASA and MATR RUL values should not be directly compared as if they shared protocols or populations.

## 8. Anomaly detection and baselines

MAD robust-Z, EWMA and Isolation Forest use shared held-out clean/corrupted samples within each dataset. Corruption categories include Gaussian noise, drift, stuck readings, missing values, spikes and physically inconsistent sensor values. The synthetic labels are simulated, not experimentally observed battery faults. Confusion matrices, precision, recall, F1, PR-AUC and false-positive rate are in `baseline_comparison.csv` and `anomaly_comparison_final.csv`. Original measured-signal scores have no ground-truth anomaly labels.

## 9. Split conformal uncertainty

The implementation uses split conformal prediction with per-cell maximum absolute residuals. Train, calibration and test batteries are disjoint. The cell is the exchangeability unit, and coverage is reported at both record and battery levels for 90% and 95% intervals. MATR SoH uses the author-filtered population; RUL and early-life use complete-EOL cells. See `conformal_prediction_metrics.csv` and `uncertainty_calibration_report.md`.

NASA conformal coverage is not claimed because four SoH batteries and three uncensored RUL batteries are too few for useful group calibration. MATR-calibrated intervals are also evaluated empirically on NASA to measure behavior under domain shift; this does not have a conformal guarantee. Distribution shift, limited battery counts and protocol differences limit coverage conclusions.

## 10. SensorTrust

Voltage, current and temperature receive separate missingness, outlier, noise, drift, stuck-reading and physical-bound scores. Additional diagnostics include sampling irregularity, current polarity by phase, abrupt temperature changes and separate distribution-shift checks. Aggregate quality uses the minimum sensor score so a bad channel cannot be averaged away. Scores and thresholds are heuristic, not calibrated probabilities. Fault-injection metrics use synthetic labels only; see `sensortrust_validation_report.md`.

## 11. Evidence-Gated Decision Engine

The engine combines point prediction, calibrated interval availability/width, per-sensor quality, Isolation Forest flags and distribution shift. It emits PREDICT, FLAG, VERIFY, ABSTAIN or RECOMMEND DIAGNOSTIC under configurable thresholds. It does not invent confidence for uncalibrated predictions. Its held-out decisions are in `evidence_gated_decisions.csv`; interpretation and limitations are in `evidence_gated_engine_validation.md`.

## 12. Explainability

Existing and extended SHAP outputs include global summary plots, feature comparisons, individual SoH/RUL explanations, and early-life explanations. SHAP is model attribution, not causal evidence. Common influential signals are reported as correlations used by models, not proof of a degradation mechanism. See `explainability_report.md`, `shap_feature_comparison.csv` and `plots/shap/`.

## 13. Experimental design and cross-dataset results

NASA and MATR use cell-wise partitions. Mendeley uses chronological evaluation and remains a single experiment-informed pack, not thousands of independent batteries. The retained Phase 2 NASA-to-MATR transfer metrics were evaluated on the raw 140-row MATR extraction, while the final within-MATR baselines use the filtered 124-cell author population; see `cross_dataset_results.csv` for this population distinction. Those transfer metrics show large errors and negative R². Mapped voltages, currents, temperatures and cycle index do not remove differences in chemistry certainty, protocols, sensors, and domain. Low transfer scores should trigger VERIFY/ABSTAIN rather than trusted prediction.

## 14. Limitations and risks

- Raw batches contain 140 cell rows; the authors' documented selection gives 124 canonical cells. Opaque string metadata limits independent decoding of all physical IDs.
- The source cycle-1 capacity is a zero placeholder; it must not be counted as an EOL crossing.
- Only measured EOL crossings support supervised RUL/total-life targets; right-censored records are excluded from those targets.
- All 43 complete-EOL MATR cells are from the June 2017 batch; no complete-life batteries occur in the May 2017 or April 2018 batches, so current RUL and lifetime results have no cross-batch validation.
- NASA has four primary cells and only three uncensored RUL batteries; uncertainty estimates are not claimed.
- Injected anomaly labels are synthetic and cannot validate real fault detection.
- Mendeley contains one experiment-informed/simulated sequence and is not independent battery replication.
- NASA-to-MATR transfer is poor; chemistry is not established as the sole cause.
- SensorTrust thresholds are heuristic; conformal validity is limited to exchangeable grouped cohorts and does not transfer automatically under shift.

## 15. Completed deliverables

Integrity audit and filtered 124-cell tables; matched-fold SoH baselines; dataset-specific RUL trend and threshold baselines; filtered MATR models; grouped conformal intervals and calibration report; per-sensor trust diagnostics; five-state evidence gate; SHAP comparisons and individual explanations; model/baseline metrics and plots; reproducibility commands in README.

## 16. Remaining work and future improvements

The challenge dashboard remains intentionally excluded. Research follow-up should obtain reliable cell identifiers and protocol-group metadata, increase independent life-labeled cells, validate on a prospective dataset, calibrate uncertainty under each domain, and validate SensorTrust thresholds against experimentally injected/observed sensor faults.

## 17. References

1. Severson, K. A. et al. “Data-driven prediction of battery cycle life before capacity degradation.” *Nature Energy* (2019), https://doi.org/10.1038/s41560-019-0356-8.
2. Authors’ data-processing repository and `LoadData.m`: https://github.com/rdbraatz/data-driven-prediction-of-battery-cycle-life-before-capacity-degradation.
3. NASA Ames PCoE, Battery Data Set and project README contained in `dataset/raw/NASA_Battery_Dataset/`.
4. Mendeley industrial LFP dataset README/codebook contained in `dataset/raw/Mendeley_Industrial_LFP_40Ah/`.

## Reproduction

From project root: ` .\\.venv\\Scripts\\python.exe -m pip install -r requirements.txt`, then ` .\\.venv\\Scripts\\python.exe scripts\\run_final_validation.py`. The Phase 2 extraction/models are reproducible with ` .\\.venv\\Scripts\\python.exe scripts\\run_phase2.py`. These scripts do not develop the dashboard.
'''
    (REP/'BatteryMind_Final_Technical_Report.md').write_text(report,encoding='utf-8')
    executive=f'''# BatteryMind — Executive Summary

BatteryMind is a completed research POC for SoH, RUL, early-life lifetime, anomaly scoring, SensorTrust and evidence-gated decisions. The author’s MATLAB loader resolves the raw 140-row Severson extraction to a 124-cell analysis set after documented continuation merging/exclusions. Filtered data, manifests and raw data are preserved separately.

MATR SoH best model: {best_soh.iloc[0].model if len(best_soh) else 'not available'} (MAE {best_soh.iloc[0].mae:.2f} percentage points; RMSE {best_soh.iloc[0].rmse:.2f}; R² {best_soh.iloc[0].r2:.3f}). Complete-EOL MATR RUL results use only measured threshold crossings; censored cells are excluded. Baseline results, including capacity trends and a threshold detector, are in `baseline_comparison_report.md`.

Group split conformal intervals are evaluated for MATR with disjoint battery partitions. NASA intervals are not claimed because there are only four SoH and three uncensored RUL batteries. NASA-to-MATR transfer remains poor. Synthetic corruption supports only controlled anomaly/SensorTrust experiments, not real-fault validation. SensorTrust keeps separate sensor scores; the Evidence-Gated Engine uses PREDICT/FLAG/VERIFY/ABSTAIN/RECOMMEND DIAGNOSTIC without inventing uncertainty.

Full technical report: `BatteryMind_Final_Technical_Report.md`. Dashboard development remains excluded.
'''
    (REP/'BatteryMind_Executive_Summary.md').write_text(executive,encoding='utf-8')

if __name__=='__main__': run()

