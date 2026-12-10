"""Re-evaluate the highlighted 100-cycle hybrid claim on the registry split.

This narrow audit checks the exact baseline/hybrid pair and does not replace
the historical OOF result or the main benchmark registry.
"""
from __future__ import annotations
import hashlib,json,sys
from pathlib import Path
import numpy as np,pandas as pd
from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
import train_matr_physics_hybrid as hybrid

def run()->pd.DataFrame:
    out=ROOT/'results/metrics/ojas_benchmark/v1/claim_audit_v3';out.mkdir(parents=True,exist_ok=False)
    processed=ROOT/'dataset/processed';cycles=pd.read_csv(processed/'matr_cycle_features_published_124.csv');batteries=pd.read_csv(processed/'matr_battery_features_published_124.csv');targets=pd.read_csv(processed/'ssl_deepsurv/matr_survival_targets.csv')[['cell_id','time','event']]
    frame=hybrid._build_landmarks(cycles,batteries,targets)[100]
    event=frame[frame.event.eq(1)].reset_index(drop=True);exclude={'cell_id','target_time','event','remaining_lower','landmark_cycle'};features=[c for c in event.columns if c not in exclude]
    manifest_path=ROOT/'results/metrics/cpdt_rul/split_manifest.json';manifest_bytes=manifest_path.read_bytes();manifest=json.loads(manifest_bytes);manifest_id=hashlib.sha256(manifest_bytes).hexdigest()[:16]
    predictions={name:np.full(len(event),np.nan) for name in ('PhysicsProtocol_Ridge_PointHead_matched_v1','PhysicsProtocol_Catboost_PointHead_matched_v1')};fold_by=np.full(len(event),-1)
    for split in manifest:
        fold=int(split['fold']);train_ids=set(map(str,split['train_cells']));test_ids=set(map(str,split['test_cells']))
        tr=np.flatnonzero(event.cell_id.astype(str).isin(train_ids).to_numpy());te=np.flatnonzero(event.cell_id.astype(str).isin(test_ids).to_numpy())
        if len(tr)==0 or len(te)==0:continue
        ridge=hybrid._ridge_pipeline(len(features));ridge.fit(event.iloc[tr][features].astype(float),event.iloc[tr].remaining_lower.to_numpy(float));predictions['PhysicsProtocol_Ridge_PointHead_matched_v1'][te]=ridge.predict(event.iloc[te][features].astype(float))
        tree=CatBoostRegressor(iterations=220,depth=2,learning_rate=.03,loss_function='RMSE',l2_leaf_reg=12.0,random_seed=hybrid.SEED,task_type='GPU',devices='0',verbose=False,allow_writing_files=False,thread_count=4)
        tree.fit(event.iloc[tr][features].astype(float),event.iloc[tr].remaining_lower.to_numpy(float));predictions['PhysicsProtocol_Catboost_PointHead_matched_v1'][te]=tree.predict(event.iloc[te][features].astype(float));fold_by[te]=fold
    if any(not np.isfinite(v).all() for v in predictions.values()) or (fold_by<1).any():raise ValueError('Incomplete matched hybrid predictions')
    actual=event.remaining_lower.to_numpy(float)
    output=pd.concat([pd.DataFrame({'model':name,'landmark':100,'cell_id':event.cell_id.astype(str),'fold':fold_by,'actual_rul':actual,'predicted_rul':pred,'absolute_error':np.abs(pred-actual),'fold_manifest_id':manifest_id,'seed':hybrid.SEED}) for name,pred in predictions.items()],ignore_index=True)
    output.to_csv(out/'oof_predictions.csv',index=False)
    def metric(name,a,b):return {'model':name,'n_event_cells':len(a),'mae':mean_absolute_error(a,b),'rmse':mean_squared_error(a,b)**.5,'r2':r2_score(a,b)}
    rows=[metric(name,actual,pred) for name,pred in predictions.items()]
    base=pd.read_csv(ROOT/'results/metrics/ojas_benchmark/v1/baseline_oof_predictions.csv');base=base[(base.landmark.eq(100))&(base.event.eq(1))]
    for name,part in base.groupby('model'):
        matched=output[output.model.eq('PhysicsProtocol_Ridge_PointHead_matched_v1')]
        joined=matched[['cell_id','actual_rul']].merge(part[['cell_id','predicted_rul']],on='cell_id',validate='one_to_one')
        rows.append(metric(name,joined.actual_rul.to_numpy(),joined.predicted_rul.to_numpy()))
    result=pd.DataFrame(rows);result.insert(0,'evaluation','MATR canonical-124, same 5-fold cell manifest, event-only point RUL');result['fold_manifest_id']=manifest_id;result.to_csv(out/'paired_comparison.csv',index=False)
    print(result.round(4).to_string(index=False));return result
if __name__=='__main__':run()
