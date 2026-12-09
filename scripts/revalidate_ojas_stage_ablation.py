"""Matched-seed replication of the historical stage-feature ablation."""
from __future__ import annotations
import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'scripts'))
from degradation_stage import STAGE_FEATURES,historical_stage_features
from train_cpdt_rul import LANDMARKS,build_samples,feature_columns_for
SEEDS=(42,123,777)
def run()->pd.DataFrame:
    out=ROOT/'results/metrics/ojas_benchmark/v1/stage_replication';out.mkdir(parents=True,exist_ok=False)
    p=ROOT/'dataset/processed';cycles=pd.read_csv(p/'matr_cycle_features_published_124.csv',low_memory=False);targets=pd.read_csv(p/'matr_targets_published_124.csv');surv=pd.read_csv(p/'ssl_deepsurv/matr_survival_targets.csv')
    cycles=cycles[(cycles.record_valid.eq(1))&(cycles.cycle_index.gt(1))].copy();frame,*_=build_samples(cycles,targets,surv);frame=frame.reset_index(drop=True);features=feature_columns_for(frame)
    history={str(k):v for k,v in cycles.groupby('cell_id',sort=False)}
    stage=pd.DataFrame([historical_stage_features(history[str(r.cell_id)],int(r.landmark)) for r in frame[['cell_id','landmark']].itertuples(index=False)],index=frame.index)
    frame=pd.concat([frame,stage],axis=1);manifest=json.loads((ROOT/'results/metrics/cpdt_rul/split_manifest.json').read_text(encoding='utf-8'))
    predictions=[];fold_rows=[]
    for seed in SEEDS:
      for landmark in LANDMARKS:
        part=frame[frame.landmark.eq(landmark)].reset_index(drop=True);event=part[part.event.eq(1)].reset_index(drop=True);oof={name:np.full(len(event),np.nan) for name in ('base','base_plus_stage','stage_only')}
        for split in manifest:
          fold=int(split['fold']);train_ids=set(map(str,split['train_cells']));test_ids=set(map(str,split['test_cells']))
          tr=np.flatnonzero(event.cell_id.astype(str).isin(train_ids).to_numpy());te=np.flatnonzero(event.cell_id.astype(str).isin(test_ids).to_numpy())
          if not len(tr) or not len(te):continue
          matrices={'base':features,'base_plus_stage':features+STAGE_FEATURES,'stage_only':list(STAGE_FEATURES)}
          for name,cols in matrices.items():
            imp=SimpleImputer(strategy='median',keep_empty_features=True);xtr=imp.fit_transform(event.iloc[tr][cols]);xte=imp.transform(event.iloc[te][cols])
            model=ExtraTreesRegressor(n_estimators=300,min_samples_leaf=2,max_features=.8,random_state=seed,n_jobs=-1)
            model.fit(xtr,event.iloc[tr].remaining_observed.to_numpy(float));oof[name][te]=model.predict(xte)
        for name,pred in oof.items():
          if not np.isfinite(pred).all():raise ValueError(f'incomplete OOF seed={seed} landmark={landmark} model={name}')
          for i,row in enumerate(event.itertuples(index=False)):
            predictions.append({'seed':seed,'model':name,'landmark':int(landmark),'cell_id':str(row.cell_id),'batch_id':str(row.batch_id),'fold':next(int(m['fold']) for m in manifest if str(row.cell_id) in set(map(str,m['test_cells']))),'actual_rul':float(row.remaining_observed),'predicted_rul':float(pred[i]),'absolute_error':float(abs(row.remaining_observed-pred[i]))})
          for split in manifest:
            idx=event.cell_id.astype(str).isin(set(map(str,split['test_cells']))).to_numpy();a=event.remaining_observed.to_numpy(float)[idx];b=pred[idx]
            fold_rows.append({'seed':seed,'model':name,'landmark':int(landmark),'fold':int(split['fold']),'n_event_cells':int(len(a)),'mae':mean_absolute_error(a,b),'rmse':mean_squared_error(a,b)**.5,'r2':r2_score(a,b) if len(a)>1 else np.nan})
    pred_df=pd.DataFrame(predictions);fold_df=pd.DataFrame(fold_rows)
    pred_df.to_csv(out/'oof_predictions.csv',index=False);fold_df.to_csv(out/'fold_metrics.csv',index=False)
    pooled=pred_df.groupby(['seed','model','landmark'],as_index=False).apply(lambda g:pd.Series({'n_event_cells':len(g),'mae':mean_absolute_error(g.actual_rul,g.predicted_rul),'rmse':mean_squared_error(g.actual_rul,g.predicted_rul)**.5,'r2':r2_score(g.actual_rul,g.predicted_rul)}),include_groups=False).reset_index(drop=True)
    pooled.to_csv(out/'pooled_metrics_by_seed.csv',index=False)
    summary=pooled.groupby(['model','landmark'],as_index=False).agg(seed_runs=('seed','nunique'),mae_mean=('mae','mean'),mae_sd=('mae','std'),rmse_mean=('rmse','mean'),rmse_sd=('rmse','std'),r2_mean=('r2','mean'),r2_sd=('r2','std'))
    summary.to_csv(out/'seed_summary.csv',index=False);print(summary.round(3).to_string(index=False));return summary
if __name__=='__main__':run()
