"""Cell-disjoint OOD stress suite on existing MATR features only.

All injected cases are synthetic perturbations of held-out rows and are not
evidence of real sensor-fault detection.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'scripts'))
from ood_detection import MahalanobisOOD
from train_cpdt_rul import LANDMARKS,build_samples,feature_columns_for

def run(seed:int=42)->pd.DataFrame:
    processed=ROOT/'dataset/processed'
    cycles=pd.read_csv(processed/'matr_cycle_features_published_124.csv',low_memory=False)
    targets=pd.read_csv(processed/'matr_targets_published_124.csv')
    survival=pd.read_csv(processed/'ssl_deepsurv/matr_survival_targets.csv')
    cycles=cycles[(cycles.record_valid.eq(1))&(cycles.cycle_index.gt(1))].copy()
    frame,*_=build_samples(cycles,targets,survival)
    cells=survival[['cell_id','event']].drop_duplicates('cell_id').reset_index(drop=True)
    rest_i,test_i=next(StratifiedShuffleSplit(n_splits=1,test_size=.15,random_state=seed).split(cells.cell_id,cells.event))
    rest=cells.iloc[rest_i].reset_index(drop=True)
    tr_i,cal_i=next(StratifiedShuffleSplit(n_splits=1,test_size=.1765,random_state=seed+1).split(rest.cell_id,rest.event))
    tr_ids=set(rest.iloc[tr_i].cell_id.astype(str));cal_ids=set(rest.iloc[cal_i].cell_id.astype(str));te_ids=set(cells.iloc[test_i].cell_id.astype(str))
    if tr_ids&cal_ids or tr_ids&te_ids or cal_ids&te_ids: raise AssertionError('cell overlap')
    rows=[];saved={}
    for landmark in LANDMARKS:
        p=frame[frame.landmark.eq(landmark)].copy();tr=p[p.cell_id.astype(str).isin(tr_ids)];cal=p[p.cell_id.astype(str).isin(cal_ids)];te=p[p.cell_id.astype(str).isin(te_ids)]
        if min(len(tr),len(cal),len(te))<3:continue
        cols=feature_columns_for(frame);imp=SimpleImputer(strategy='median',keep_empty_features=True);sc=StandardScaler()
        tx=sc.fit_transform(imp.fit_transform(tr[cols]));cx=sc.transform(imp.transform(cal[cols]));vx=sc.transform(imp.transform(te[cols]))
        maha=MahalanobisOOD.fit(tx,cx,.95);cal_max=np.max(np.abs(cx),axis=1);max_threshold=float(np.quantile(cal_max,.95,method='higher'))
        calibration_missing=cal[cols].isna().mean(axis=1).to_numpy(float)
        missing_threshold=float(np.quantile(calibration_missing,.95,method='higher'))
        cal_maha=maha.score(cx);maha_scale=max(float(np.quantile(cal_maha,.95,method='higher')),1e-8)
        max_scale=max(max_threshold,1e-8)
        scenarios={
          'gaussian_noise_0.5sd':lambda x: x+np.random.default_rng(seed+1).normal(0,.5,x.shape),
          'gradual_drift_1sd':lambda x: x+np.linspace(.2,1.,x.shape[1])[None,:],
          'stuck_reading_one_feature':lambda x: _stuck(x,tx),
          'protocol_shift_2sd':lambda x: _protocol_shift(x,cols),
          'combined_noise_drift_protocol':lambda x: _protocol_shift(x+np.random.default_rng(seed+2).normal(0,.5,x.shape)+.5,cols),
          'sudden_outlier_5sd':lambda x: _outlier(x),
        }
        def score(x):
            return np.maximum(maha.score(x)/maha_scale,np.max(np.abs(x),axis=1)/max_scale)
        base=score(vx); threshold=1.0
        for case,mutate in scenarios.items():
            corrupted=mutate(vx.copy());ss=score(corrupted)
            for label,values in [('in_cohort',base),('synthetic_'+case,ss)]:
                rows.append({'landmark':int(landmark),'scenario':label,'n_cells':len(values),'threshold_calibrated_on':'disjoint calibration cells; max normalized Mahalanobis/feature range',
                    'flag_rate':float(np.mean(values>threshold)),'mean_score':float(np.mean(values)),'synthetic_label':int(label!='in_cohort'),
                    'train_cells':len(tr),'calibration_cells':len(cal),'test_cells':len(te),'seed':seed,
                    'limitation':'Synthetic feature perturbation only; no observed fault labels.'})
        # Missingness is separately surfaced as an input-quality signal. The
        # median-imputed OOD model alone must not erase evidence of missing data.
        miss=vx.copy();nmiss=max(1,int(np.ceil(.2*miss.shape[1])));miss[:,:nmiss]=np.nan
        missing_rate=np.isnan(miss).mean(axis=1)
        rows.append({'landmark':int(landmark),'scenario':'synthetic_20pct_missingness','n_cells':len(te),'threshold_calibrated_on':'explicit missingness rule; missing values are not imputed away for decision status',
            'flag_rate':float(np.mean(missing_rate>0)),'mean_score':float(missing_rate.mean()),'synthetic_label':1,
            'train_cells':len(tr),'calibration_cells':len(cal),'test_cells':len(te),'seed':seed,
            'limitation':'Quality flag, not physical-fault diagnosis.'})
        saved[int(landmark)]={'feature_columns':cols,'imputer':imp,'scaler':sc,'detector':maha,
            'max_feature_threshold':max_threshold,'maha_threshold':maha.threshold,'combined_score_threshold':threshold,
            'missingness_threshold':missing_threshold}
    out=ROOT/'results/metrics/ojas_benchmark/v1/ood_stress_v2';out.mkdir(parents=True,exist_ok=False)
    result=pd.DataFrame(rows);result.to_csv(out/'ood_stress_results.csv',index=False)
    (out/'split_manifest.json').write_text(json.dumps({'seed':seed,'train_cells':sorted(tr_ids),'calibration_cells':sorted(cal_ids),'test_cells':sorted(te_ids),'synthetic_only':True},indent=2),encoding='utf-8')
    import joblib
    joblib.dump({'version':'ojas_ood_v2_1','seed':seed,'landmarks':saved,'threshold':'max normalized training/calibration-reference distance and calibrated missingness'},ROOT/'models/matr/cpdt_rul_uncertainty/ood_cell_disjoint_v2_1.joblib')
    print(result.groupby('scenario').flag_rate.agg(['mean','min','max']).round(3).to_string())
    return result
def _stuck(x,train):
    y=x.copy();j=0;y[:,j]=np.median(train[:,j]);return y
def _protocol_shift(x,cols):
    y=x.copy();ids=[i for i,c in enumerate(cols) if any(t in c.lower() for t in ('policy','charge','protocol','fast'))]
    if not ids: ids=list(range(min(3,y.shape[1])))
    y[:,ids]+=2.0;return y
def _outlier(x):
    y=x.copy();y[:,0]+=5.;return y
if __name__=='__main__':run()
