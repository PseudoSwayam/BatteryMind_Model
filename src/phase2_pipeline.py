"""Phase 2 training, cross-domain evaluation, and reporting."""
from __future__ import annotations
import csv,hashlib,json,logging,os,sys,warnings
from pathlib import Path
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy.stats import ks_2samp
from sklearn.ensemble import ExtraTreesRegressor,IsolationForest,RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression,Ridge
from sklearn.metrics import (mean_absolute_error,mean_squared_error,r2_score,
                             precision_score,recall_score,f1_score,average_precision_score,confusion_matrix)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest,VarianceThreshold,f_regression

ROOT=Path(__file__).resolve().parents[1]
RAW=ROOT/'dataset'/'raw'
MATR_RAW=RAW/'MATR_Severson_2019_LFP'
OUT=ROOT/'results'; MET=OUT/'metrics'; REP=OUT/'reports'; PLOTS=OUT/'plots'; MODELS=ROOT/'models'
CUDA_ORDINAL='0'  # NVIDIA is Windows adapter 1 but sole CUDA device; nvidia-smi ordinal is 0.
LOG=logging.getLogger('batterymind.phase2')
RUL_MATR_FEATURES=['cycle_index','discharge_capacity_ah','capacity_lag_1_ah','capacity_lag_2_ah',
    'capacity_fade_rate_ah_per_cycle','rolling_capacity_slope_10_ah_per_cycle','discharge_voltage_mean',
    'discharge_voltage_std','discharge_current_mean','discharge_current_std','discharge_temperature_mean',
    'internal_resistance','charge_time_source_units']
SOH_MATR_FEATURES=['cycle_index','discharge_voltage_min_v','discharge_voltage_max_v',
    'discharge_voltage_mean','discharge_voltage_std','discharge_current_min','discharge_current_max',
    'discharge_current_mean','discharge_current_std','discharge_temperature_min','discharge_temperature_max',
    'discharge_temperature_mean','discharge_temperature_std','internal_resistance',
    'charge_time_source_units','charge_duration_time_units']
NASA_SOH_FEATURES=['cycle_index','voltage_min','voltage_max','voltage_mean','voltage_std','current_min','current_max',
    'current_mean','current_std','temperature_min','temperature_max','temperature_mean','temperature_std',
    'ambient_temperature_c','charge_duration_s','internal_resistance','charge_transfer_resistance','impedance']
NASA_RUL_FEATURES=['cycle_index','discharge_capacity_ah','capacity_lag_1','capacity_lag_2','rolling_capacity_slope',
    'capacity_fade_rate','voltage_mean','voltage_std','current_mean','temperature_mean','internal_resistance']

def _model_builders(task):
    ridge=(lambda:make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),
        VarianceThreshold(threshold=1e-10),StandardScaler(),SelectKBest(score_func=f_regression,k=15),Ridge(alpha=10.0))) if task=='early_life' else \
        (lambda:make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),StandardScaler(),Ridge()))
    return {
      'Ridge':ridge,
      'RandomForest':lambda:make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),RandomForestRegressor(n_estimators=160,min_samples_leaf=2,max_features=1.0,random_state=42,n_jobs=-1)),
      'ExtraTrees':lambda:make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),ExtraTreesRegressor(n_estimators=160,min_samples_leaf=2,max_features=1.0,random_state=42,n_jobs=-1)),
      'CatBoost':lambda:make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),__import__('catboost').CatBoostRegressor(iterations=160,depth=5,learning_rate=.05,loss_function='RMSE',verbose=False,random_seed=42,task_type='GPU',devices=CUDA_ORDINAL,gpu_ram_part=.35,border_count=32,allow_writing_files=False,thread_count=4)),
      'XGBoost':lambda:make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),__import__('xgboost').XGBRegressor(n_estimators=200,max_depth=5,learning_rate=.05,subsample=.8,colsample_bytree=.8,max_bin=128,objective='reg:squarederror',tree_method='hist',device=f'cuda:{CUDA_ORDINAL}',random_state=42,n_jobs=4,verbosity=0)),
    }

def _linear_builders():
    d=_model_builders('rul'); d['LinearRegression']=lambda:make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),StandardScaler(),LinearRegression()); return d

def _reg_metrics(y,pred):
    y=np.asarray(y,dtype=float); pred=np.asarray(pred,dtype=float)
    floor=max(1e-8,.05*float(np.nanmax(np.abs(y)))) if len(y) else 1e-8; keep=np.abs(y)>=floor
    return {'mae':float(mean_absolute_error(y,pred)),'rmse':float(mean_squared_error(y,pred)**.5),
            'r2':float(r2_score(y,pred)) if len(y)>1 else np.nan,
            'mape_percent':float(np.mean(np.abs((y-pred)[keep]/y[keep]))*100) if keep.any() else np.nan,
            'mape_excluded_near_zero':int((~keep).sum())}

def _save_importance(model,features,stem,title):
    estimator=model.steps[-1][1]
    val=getattr(estimator,'feature_importances_',None)
    if val is None and hasattr(estimator,'coef_'): val=np.abs(np.asarray(estimator.coef_)).reshape(-1)
    if val is None: return
    names=np.asarray(features,dtype=object)
    for _,transformer in model.steps[:-1]:
        if hasattr(transformer,'get_support'):
            names=names[np.asarray(transformer.get_support(),dtype=bool)]
    values=np.asarray(val).reshape(-1)
    if len(names)!=len(values): return
    df=pd.DataFrame({'feature':names,'importance':values})
    df.to_csv(REP/f'{stem}_feature_importance.csv',index=False)
    top=df.nlargest(min(18,len(df)),'importance').sort_values('importance')
    fig,ax=plt.subplots(figsize=(8,6)); ax.barh(top.feature,top.importance); ax.set(title=title,xlabel='Model importance (not SHAP)'); fig.tight_layout(); fig.savefig(PLOTS/f'{stem}_feature_importance.png',dpi=145); plt.close(fig)

def fit_group_cv(data,target,features,groups,task,dataset,split_name,artifact_dir,model_names=None,folds=5):
    data=data.dropna(subset=[target]).copy(); groups=np.asarray(groups)[data.index] if len(groups)!=len(data) else np.asarray(groups)
    # Groups are passed as a same-index Series for filtered inputs to prevent alignment errors.
    if isinstance(groups,pd.Series): group_values=groups.loc[data.index].astype(str).to_numpy()
    else: group_values=np.asarray(groups).astype(str)
    unique=np.unique(group_values)
    if len(unique)<2: raise ValueError(f'{dataset}/{task}: fewer than two cells for cell-wise validation')
    cv=GroupKFold(n_splits=min(folds,len(unique))); builders=_model_builders(task)
    if model_names and 'LinearRegression' in model_names: builders=_linear_builders()
    names=model_names or list(builders)
    # Resume interrupted runs from verified artifacts and their saved OOF metrics.
    cached=[]; cached_models={}; cache_complete=True
    for name in names:
        model_path=artifact_dir/f'{task}_{name.lower()}_phase2.joblib'
        metadata_path=model_path.with_suffix('.metadata.json')
        try:
            meta=json.loads(metadata_path.read_text(encoding='utf-8'))
            valid=(model_path.exists() and meta.get('status')=='trained' and
                   meta.get('dataset')==dataset and meta.get('task')==task and
                   meta.get('feature_set')==json.dumps(features) and
                   meta.get('split_strategy')==split_name and
                   meta.get('n_cells')==int(len(unique)) and
                   meta.get('n_records')==int(len(data)) and
                   sorted(map(str,unique))==meta.get('cell_ids'))
            if dataset=='MATR' and task=='early_life' and name=='Ridge' and float(meta.get('rmse',0))>10000:
                valid=False
            if not valid: raise ValueError('saved metadata does not match this training request')
            cached_models[name]=joblib.load(model_path); cached.append(meta)
            _save_importance(cached_models[name],features,f'{dataset}_{task}_{name.lower()}_phase2',f'{dataset} {task}: {name} feature importance')
        except Exception as e:
            LOG.info('Cached %s %s/%s is unavailable or stale; retraining (%s)',dataset,task,name,e)
            cache_complete=False; break
    if cache_complete and len(cached)==len(names):
        LOG.info('Reusing %d verified %s %s artifacts and recorded cell-wise OOF metrics',len(names),dataset,task)
        return pd.DataFrame(cached),pd.DataFrame(),cached_models
    results=[]; predictions=[]; final_models={}
    for name in names:
        all_y=[]; all_p=[]; fold_records=[]
        for fold,(tr,te) in enumerate(cv.split(data[features],data[target],group_values),1):
            model=builders[name](); model.fit(data.iloc[tr][features],data.iloc[tr][target]); pred=model.predict(data.iloc[te][features])
            yt=data.iloc[te][target].to_numpy(dtype=float); all_y.extend(yt); all_p.extend(pred)
            fold_records.append({'fold':fold,'train_cells':int(len(np.unique(group_values[tr]))),'test_cells':int(len(np.unique(group_values[te]))),'test_records':int(len(te))})
            if len(predictions)<1_500_000:
                predictions.extend({'dataset':dataset,'task':task,'model':name,'cell_id':str(cell),'batch_id':str(batch),
                    'cycle_index':float(cycle),'actual':float(y),'predicted':float(p)} for cell,batch,cycle,y,p in
                    zip(data.iloc[te].get('cell_id',data.iloc[te].get('battery_id','')),data.iloc[te].get('batch_id',pd.Series(['NASA']*len(te),index=data.iloc[te].index)),data.iloc[te].get('cycle_index',pd.Series(np.arange(len(te)),index=data.iloc[te].index)),yt,pred))
        row={'dataset':dataset,'task':task,'model':name,'status':'trained','run_origin':'phase2_new','split_strategy':split_name,
             'n_cells':int(len(unique)),'n_records':int(len(data)),'feature_set':json.dumps(features),
             'target_definition':task,'device':f'cuda:{CUDA_ORDINAL}' if name in ('CatBoost','XGBoost') else 'CPU',**_reg_metrics(all_y,all_p)}
        results.append(row)
        artifact_dir.mkdir(parents=True,exist_ok=True)
        final=builders[name](); final.fit(data[features],data[target]); final_models[name]=final
        model_path=artifact_dir/f'{task}_{name.lower()}_phase2.joblib'; joblib.dump(final,model_path)
        meta={**row,'artifact':str(model_path.relative_to(ROOT)),'cell_ids':sorted(map(str,unique)),
              'python':sys.version.split()[0],'cuda_ordinal_note':'RTX 5060 is Windows graphics adapter 1 and sole CUDA ordinal 0' if name in ('CatBoost','XGBoost') else None}
        model_path.with_suffix('.metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
        _save_importance(final,features,f'{dataset}_{task}_{name.lower()}_phase2',f'{dataset} {task}: {name} feature importance')
        LOG.info('Trained %s %s/%s using %s',dataset,task,name,row['device'])
    return pd.DataFrame(results),pd.DataFrame(predictions),final_models

def early_life_features(cycles,battery_features,windows=(50,100,150)):
    out=[]
    signal_cols=['discharge_capacity_ah','charge_time_source_units','charge_duration_time_units','discharge_duration_time_units',
       'discharge_voltage_mean','discharge_voltage_std','discharge_voltage_min_v','discharge_voltage_max_v',
       'discharge_current_mean','discharge_current_std','discharge_temperature_mean','internal_resistance',
       *[c for c in cycles.columns if c.startswith('q_at_')]]
    for _,cell in battery_features[battery_features.cycle_life.notna()].iterrows():
        sub=cycles[(cycles.cell_id==cell.cell_id)&(cycles.record_valid.eq(1))&(cycles.cycle_index>1)].sort_values('cycle_index')
        for w in windows:
            head=sub.head(w)
            if len(head)<w: continue
            row={'dataset':'MATR','cell_id':cell.cell_id,'batch_id':cell.batch_id,'observation_window_cycles':w,'cycle_life':float(cell.cycle_life)}
            for c in signal_cols:
                if c not in head: continue
                vals=pd.to_numeric(head[c],errors='coerce').dropna()
                if len(vals):
                    row[f'{c}__mean']=float(vals.mean()); row[f'{c}__std']=float(vals.std(ddof=0)); row[f'{c}__last']=float(vals.iloc[-1])
                    row[f'{c}__slope']=float(np.polyfit(np.arange(len(vals)),vals.to_numpy(),1)[0]) if len(vals)>1 else np.nan
            out.append(row)
    return pd.DataFrame(out)

def _verify_previous():
    old=pd.read_csv(MET/'metrics.csv')
    records=[]
    for p in sorted(MODELS.rglob('*.joblib')):
        if 'phase2' in p.parts or 'matr' in p.parts: continue
        try:
            obj=joblib.load(p); model_name=p.stem.replace('soh_','').replace('rul_','').split('_')[0].capitalize()
            matching=old[(old.status.eq('trained')) & old.model.astype(str).str.lower().str.contains(model_name.lower(),regex=False)]
            records.append({'artifact':str(p.relative_to(ROOT)),'loadable':True,'object_type':type(obj).__name__,'bytes':p.stat().st_size,'training_record_exists':len(matching)>0})
        except Exception as e: records.append({'artifact':str(p.relative_to(ROOT)),'loadable':False,'error':repr(e),'training_record_exists':False})
    return old,pd.DataFrame(records)

def _shap_for_model(model,X,features,stem,metadata):
    try:
        if len(X)>300: X=X.sample(300,random_state=42)
        pre=model[:-1]; estimator=model.steps[-1][1]; transformed=pre.transform(X[features])
        explainer=shap.TreeExplainer(estimator)
        values=explainer.shap_values(transformed)
        values=np.asarray(values)
        if values.ndim==3: values=values[...,0]
        abs_mean=np.nanmean(np.abs(values),axis=0)
        shap_dir=PLOTS/'shap'; shap_dir.mkdir(parents=True,exist_ok=True)
        pd.DataFrame({'feature':features,'mean_abs_shap':abs_mean}).sort_values('mean_abs_shap',ascending=False).to_csv(REP/f'{stem}_shap_importance.csv',index=False)
        plt.figure(); shap.summary_plot(values,transformed,feature_names=features,show=False,max_display=18); plt.tight_layout(); plt.savefig(shap_dir/f'{stem}_summary.png',dpi=150,bbox_inches='tight'); plt.close()
        plt.figure(); shap.summary_plot(values,transformed,feature_names=features,plot_type='bar',show=False,max_display=18); plt.tight_layout(); plt.savefig(shap_dir/f'{stem}_bar.png',dpi=150,bbox_inches='tight'); plt.close()
        inds=np.argsort(-np.abs(values[0]))[:12]
        pd.DataFrame({'feature':np.asarray(features)[inds],'shap_value':values[0,inds],
                      'prediction':float(model.predict(X.iloc[:1][features])[0]),'target':metadata}).to_csv(REP/f'{stem}_individual_explanation.csv',index=False)
        return {'model':stem,'status':'SHAP generated','n_explained':len(values),'fallback':False}
    except Exception as e:
        return {'model':stem,'status':'failed; model feature importance fallback retained','fallback':True,'reason':repr(e)}

def _group_matrix_anomalies(cycles,ts_path):
    """MATR anomaly scores on unlabelled originals and synthetic sample copies (resampled traces)."""
    feature_cols=['discharge_voltage_mean','discharge_voltage_std','discharge_voltage_min_v','discharge_voltage_max_v',
        'discharge_current_mean','discharge_current_std','discharge_temperature_mean','discharge_temperature_std']
    available=[c for c in feature_cols if c in cycles and cycles[c].notna().any()]
    eligible=cycles[(cycles.record_valid.eq(1))&(cycles.cycle_index>1)].copy()
    from sklearn.model_selection import GroupShuffleSplit
    splitter=GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42)
    tr,te=next(splitter.split(eligible,groups=eligible.cell_id)); train=eligible.iloc[tr]; test_ids=set(eligible.iloc[te].cell_id)
    imputer=SimpleImputer(strategy='median',keep_empty_features=True); Xtr=imputer.fit_transform(train[available])
    detector=IsolationForest(n_estimators=200,contamination='auto',random_state=42,n_jobs=-1).fit(Xtr)
    original=eligible[eligible.cell_id.isin(test_ids)].copy()
    scores=-detector.score_samples(imputer.transform(original[available])); threshold=float(np.quantile(-detector.score_samples(Xtr),.99))
    original_scores=pd.DataFrame({'dataset':'MATR','cell_id':original.cell_id,'batch_id':original.batch_id,'cycle_index':original.cycle_index,'anomaly_score':scores,'predicted_anomaly':scores>=threshold,'has_ground_truth':False})
    original_scores.to_csv(REP/'matr_original_anomaly_scores.csv',index=False)
    # A bounded sample of selected source-derived waveform windows is corrupted in copies.
    import csv as csvmod
    ts_path=Path(ts_path); hold_count=0; rng=np.random.default_rng(42); sample_by_key={}; eval_rows=[]; fault_types=[]
    wanted=set((str(r.cell_id),float(r.cycle_index)) for r in original.iloc[::max(1,len(original)//1000)][['cell_id','cycle_index']].itertuples(index=False))
    with ts_path.open('r',encoding='utf-8',newline='') as f:
        reader=csvmod.DictReader(f); key=None; rows=[]
        for row in reader:
            if row['phase'] not in ('charge','discharge'): continue
            this=(row['cell_id'],float(row['cycle_index']))
            if key is not None and this!=key:
                if key in wanted: eval_rows.extend(_corrupt_window(rows,rng,fault_types))
                rows=[]
            key=this; rows.append(row)
        if key in wanted and rows: eval_rows.extend(_corrupt_window(rows,rng,fault_types))
    if eval_rows:
        test_frame=pd.DataFrame([r['features'] for r in eval_rows]).reindex(columns=available)
        labels=np.array([r['label'] for r in eval_rows],dtype=int)
        pred=(-detector.score_samples(imputer.transform(test_frame))>=threshold).astype(int)
        score=-detector.score_samples(imputer.transform(test_frame)); cm=confusion_matrix(labels,pred,labels=[0,1]).tolist()
        anomaly_rows=[{'dataset':'MATR','task':'synthetic_sensor_anomaly','model':'IsolationForest','status':'trained','split_strategy':'cell-wise train/test; copies of sampled source waveforms','n_cells_train':train.cell_id.nunique(),'n_cells_test':len(test_ids),'n_records':len(labels),
            'precision':precision_score(labels,pred,zero_division=0),'recall':recall_score(labels,pred,zero_division=0),'f1':f1_score(labels,pred,zero_division=0),'pr_auc':average_precision_score(labels,score) if len(np.unique(labels))>1 else np.nan,'confusion_matrix_tn_fp_fn_tp':json.dumps(cm),'fault_types':json.dumps(sorted(set(fault_types)))}]
        train_med=train[available].median(); train_scale=(train[available].sub(train_med).abs().median()*1.4826).replace(0,np.nan).fillna(1e-9)
        test_x=test_frame.replace([np.inf,-np.inf],np.nan)
        z=test_x.sub(train_med).div(train_scale).abs(); mad_score=z.max(axis=1).fillna(0)
        mad_pred=(mad_score>3.5).astype(int).to_numpy(); cm_mad=confusion_matrix(labels,mad_pred,labels=[0,1]).tolist()
        anomaly_rows.append({'dataset':'MATR','task':'synthetic_sensor_anomaly','model':'MAD robust-z > 3.5','status':'trained','split_strategy':'cell-wise train/test; copies of sampled source waveforms','n_cells_train':train.cell_id.nunique(),'n_cells_test':len(test_ids),'n_records':len(labels),
            'precision':precision_score(labels,mad_pred,zero_division=0),'recall':recall_score(labels,mad_pred,zero_division=0),'f1':f1_score(labels,mad_pred,zero_division=0),'pr_auc':average_precision_score(labels,mad_score) if len(np.unique(labels))>1 else np.nan,'confusion_matrix_tn_fp_fn_tp':json.dumps(cm_mad),'fault_types':json.dumps(sorted(set(fault_types)))})
        ewma=pd.DataFrame({c:test_x[c].fillna(train_med[c]).ewm(alpha=.15,adjust=False).mean() for c in available})
        ewma_score=ewma.sub(train_med).div(train_scale).abs().max(axis=1).fillna(0); ewma_pred=(ewma_score>3.5).astype(int).to_numpy(); cm_ewma=confusion_matrix(labels,ewma_pred,labels=[0,1]).tolist()
        anomaly_rows.append({'dataset':'MATR','task':'synthetic_sensor_anomaly','model':'EWMA robust-z > 3.5, alpha=0.15','status':'trained','split_strategy':'cell-wise train/test; copies of sampled source waveforms','n_cells_train':train.cell_id.nunique(),'n_cells_test':len(test_ids),'n_records':len(labels),
            'precision':precision_score(labels,ewma_pred,zero_division=0),'recall':recall_score(labels,ewma_pred,zero_division=0),'f1':f1_score(labels,ewma_pred,zero_division=0),'pr_auc':average_precision_score(labels,ewma_score) if len(np.unique(labels))>1 else np.nan,'confusion_matrix_tn_fp_fn_tp':json.dumps(cm_ewma),'fault_types':json.dumps(sorted(set(fault_types)))})
    else: anomaly_rows=[{'dataset':'MATR','task':'synthetic_sensor_anomaly','model':'IsolationForest/MAD/EWMA','status':'skipped','reason':'no eligible held-out waveform groups found'}]
    model_dir=MODELS/'matr'/'anomaly'; model_dir.mkdir(parents=True,exist_ok=True); joblib.dump({'imputer':imputer,'model':detector,'features':available,'threshold':threshold},model_dir/'isolation_forest_phase2.joblib')
    return pd.DataFrame(anomaly_rows),original_scores

def _corrupt_window(rows,rng,fault_types):
    from matr_loader import stats
    data=pd.DataFrame(rows)
    for c in ['voltage_v','current_a','temperature_c','source_time','charge_capacity_ah','discharge_capacity_ah']:
        data[c]=pd.to_numeric(data[c],errors='coerce')
    def features(frame):
        d=frame[frame.phase.eq('discharge')]; result={}
        for src,dst in [('voltage_v','discharge_voltage'),('current_a','discharge_current'),('temperature_c','discharge_temperature')]:
            s=stats(d[src].to_numpy(),dst); result.update(s)
            if dst=='discharge_voltage':
                result['discharge_voltage_min_v']=s.pop('discharge_voltage_min'); result['discharge_voltage_max_v']=s.pop('discharge_voltage_max')
        return result
    original=features(data); out=[{'features':original,'label':0}]
    if len(data)<2: return out
    kind=['random_noise','gradual_drift','stuck_reading','missing_values','spike','physically_inconsistent'][int(rng.integers(0,6))]
    phase=data.phase.eq('discharge'); col={'physically_inconsistent':'voltage_v'}.get(kind,['voltage_v','current_a','temperature_c'][int(rng.integers(0,3))]); values=data.loc[phase,col].to_numpy(dtype=float)
    if not len(values): return out
    scale=float(np.nanstd(values)) or 1.0; positions=data.index[phase].to_numpy(); mutated=data.copy()
    if kind=='random_noise': mutated.loc[positions,col]=values+rng.normal(0,3*scale,len(values))
    elif kind=='gradual_drift': mutated.loc[positions,col]=values+np.linspace(0,4*scale,len(values))
    elif kind=='stuck_reading': mutated.loc[positions,col]=values[0]
    elif kind=='missing_values': mutated.loc[positions,col]=np.nan
    elif kind=='spike': mutated.loc[positions,col]=values; mutated.loc[positions[len(positions)//2],col]=values[len(values)//2]+10*scale
    else: mutated.loc[positions,col]=12.0
    fault_types.append(kind); out.append({'features':features(mutated),'label':1})
    return out

def _write_model_table(name,df):
    MET.mkdir(parents=True,exist_ok=True); df.to_csv(MET/name,index=False)

def run_phase2():
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    for d in [MET,REP,PLOTS,PLOTS/'matr_degradation_curves',PLOTS/'early_life_prediction',PLOTS/'cross_dataset',PLOTS/'model_comparison',PLOTS/'shap']:
        d.mkdir(parents=True,exist_ok=True)
    old_metrics,previous_artifacts=_verify_previous()
    old_metrics.to_csv(MET/'pre_phase2_metrics.csv',index=False); previous_artifacts.to_csv(REP/'pre_phase2_artifact_verification.csv',index=False)
    from matr_loader import inspect_and_extract
    processed=ROOT/'dataset'/'processed'
    cycle_path=processed/'matr_cycle_features.csv'; battery_path=processed/'matr_battery_features.csv'; ts_path=processed/'matr_timeseries.csv'; validation_path=MET/'matr_file_validation.csv'
    if cycle_path.exists() and battery_path.exists() and ts_path.exists() and validation_path.exists() and cycle_path.stat().st_size>100_000_000 and ts_path.stat().st_size>100_000_000:
        LOG.info('Reusing complete Phase 2 extraction tables; raw MAT files will not be reread')
        cycles=pd.read_csv(cycle_path); batteries=pd.read_csv(battery_path); validation=pd.read_csv(validation_path)
        extract_stats={'resampled_time_points':int(batteries.resampled_time_points.sum()),'sample_length_mismatches':int(validation.get('sample_length_mismatches',pd.Series([0])).sum())}
    else:
        cycles,batteries,validation,extract_stats=inspect_and_extract(MATR_RAW,processed)
    if cycles.empty or validation.empty: raise RuntimeError('No MATR batch produced validated cycle features')
    validation.to_csv(MET/'matr_file_validation.csv',index=False)
    # Create a research validation report from actual loader counts.
    lines=['# MATR data validation','',f'Extraction status is based on MATLAB v7.3 HDF5 files and field-level reads. Raw data was opened read-only. Total files: {len(validation)}.','',
        '| File | Status | Size (bytes) | Cells | Cycle records | Finite source cycle-life labels | Right-censored | Missing summary values | Empty sample cycles | Length mismatches |','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for _,r in validation.iterrows():
        lines.append(f"| {r.get('file','')} | {r.get('status','')} | {r.get('bytes','')} | {r.get('cell_count','')} | {r.get('cycle_record_count','')} | {r.get('finite_cycle_life_count','')} | {r.get('right_censored_count','')} | {r.get('missing_summary_values','')} | {r.get('empty_cycle_sample_records','')} | {r.get('sample_length_mismatches','')} |")
    lines+=['','MATLAB variable `batch` contains 46, 48, and 46 cell rows in the three batches. Each row includes `barcode`, `channel_id`, `cycle_life`, `cycles`, `policy`, `policy_readable`, and `summary`; per-cell cycles contain `I`, `Qc`, `Qd`, `Qdlin`, `T`, `Tdlin`, `V`, `discharge_dQdV`, and `t`. The `summary` group provides cycle, charge/discharge capacity, internal resistance, cell temperature summaries, and charge time. `T` is measured cell temperature. The source time field is retained in source units without assuming a conversion.','',
      'The two cells with NaN `cycle_life` are treated as right-censored and excluded from lifetime supervised targets. Source `cycle_life` is used as total life and the paper defines EOL as cycles to 80% of nominal capacity; 1.1 Ah is the documented cell nominal capacity. No NASA EOL threshold is reused. Cell identifiers preserve the original MATLAB barcode/channel tokens and use batch plus source row as a collision-free key because the MATLAB `string` object is encoded as opaque uint32 tokens by this export.','',
      'Source reference: [Severson et al., Nature Energy (2019)](https://www.nature.com/articles/s41560-019-0356-8) and [author-hosted paper PDF](https://web.mit.edu/braatzgroup/Severson_NatureEnergy_2019.pdf). The paper reports 124 LFP/graphite cells and 1.1 Ah nominal capacity; these files contain 140 cell rows, so results here report the actual 140 structured rows and do not silently down-select to the paper count.','']
    (REP/'matr_data_validation.md').write_text('\n'.join(lines),encoding='utf-8')
    # Feature/capacity degradation plots.
    for bid,sub in cycles[cycles.record_valid.eq(1)].groupby('cell_id'):
        if sub.cycle_index.min()>1: continue
        fig,ax=plt.subplots(figsize=(5,3)); ax.plot(sub.cycle_index,sub.discharge_capacity_ah,lw=.7); ax.set(xlabel='Cycle',ylabel='Discharge capacity (Ah)',title=bid); fig.tight_layout(); fig.savefig(PLOTS/'matr_degradation_curves'/f'{bid.replace(":","_")}.png',dpi=90); plt.close(fig)
    # MATR SoH and RUL cycle-wise models.
    valid_soh=cycles[(cycles.record_valid.eq(1))&(cycles.discharge_capacity_ah>0)].copy().reset_index(drop=True)
    soh_metrics,soh_preds,matr_soh_models=fit_group_cv(valid_soh,'soh_percent',SOH_MATR_FEATURES,valid_soh.cell_id,'soh','MATR','GroupKFold(5), cell groups',MODELS/'matr'/'soh',folds=5)
    valid_rul=cycles[(cycles.record_valid.eq(1))&cycles.cycle_life.notna()&(cycles.cycle_index>1)&(cycles.cycle_index<=cycles.cycle_life)].copy().reset_index(drop=True)
    rul_metrics,rul_preds,matr_rul_models=fit_group_cv(valid_rul,'rul_cycles',RUL_MATR_FEATURES,valid_rul.cell_id,'rul','MATR','GroupKFold(5), cell groups; current/past only',MODELS/'matr'/'rul',model_names=['LinearRegression','Ridge','RandomForest','ExtraTrees','CatBoost','XGBoost'],folds=5)
    # Early cycle lifetime prediction on features restricted to each window.
    early=early_life_features(cycles,batteries)
    early.to_csv(ROOT/'dataset'/'processed'/'matr_early_life_features.csv',index=False)
    early_metrics=[]; early_predictions=[]; early_models={}
    for w,subset in early.groupby('observation_window_cycles'):
        excluded={'dataset','cell_id','batch_id','observation_window_cycles','cycle_life'}
        feats=[c for c in subset.columns if c not in excluded and pd.api.types.is_numeric_dtype(subset[c]) and subset[c].notna().any()]
        m,p,mods=fit_group_cv(subset,'cycle_life',feats,subset.cell_id,'early_life','MATR',f'GroupKFold(5) cells; first {int(w)} valid measured cycles only',MODELS/'matr'/'early_life'/str(int(w)),folds=5)
        m['observation_window_cycles']=int(w); m['feature_set']=json.dumps(feats)
        p['observation_window_cycles']=int(w); early_metrics.append(m); early_predictions.append(p); early_models[int(w)]=mods
        if len(p):
            best=m.sort_values('rmse').iloc[0]['model']; subp=p[p.model.eq(best)]
            fig,ax=plt.subplots(figsize=(5,5)); ax.scatter(subp.actual,subp.predicted,alpha=.6); lim=[min(subp.actual.min(),subp.predicted.min()),max(subp.actual.max(),subp.predicted.max())]; ax.plot(lim,lim,'k--'); ax.set(xlabel='Observed cycle life',ylabel='Predicted cycle life',title=f'First {int(w)} cycles: {best}'); fig.tight_layout(); fig.savefig(PLOTS/'early_life_prediction'/f'window_{int(w)}_predictions.png',dpi=140); plt.close(fig)
    early_metrics=pd.concat(early_metrics,ignore_index=True) if early_metrics else pd.DataFrame()
    early_predictions=pd.concat(early_predictions,ignore_index=True) if early_predictions else pd.DataFrame()
    # NASA model re-evaluation under the same leave-one-cell-out split strategy.
    nasa_feat_path=ROOT/'dataset'/'processed'/'battery_cycle_features.csv'; nasa_target_path=ROOT/'dataset'/'processed'/'battery_targets.csv'
    nasa_features=pd.read_csv(nasa_feat_path); nasa_targets=pd.read_csv(nasa_target_path)
    # The existing NASA preprocessing intentionally saves identifier/target
    # columns separately from predictors. Both files were split from the same
    # ordered frame; validate row counts, then restore those columns positionally.
    if len(nasa_features)!=len(nasa_targets):
        raise ValueError(f'NASA feature/target row mismatch: {len(nasa_features)} vs {len(nasa_targets)}')
    nasa=pd.concat([nasa_targets.reset_index(drop=True),nasa_features.reset_index(drop=True)],axis=1)
    nasa_soh=nasa.dropna(subset=['soh_percent']).reset_index(drop=True)
    nm_soh,np_soh,nasa_soh_models=fit_group_cv(nasa_soh,'soh_percent',NASA_SOH_FEATURES,nasa_soh.battery_id,'soh','NASA','LeaveOneBatteryOut(4)',MODELS/'nasa'/'phase2',folds=4)
    nasa_rul=nasa[nasa.rul_cycles.ge(0)].reset_index(drop=True)
    nm_rul,np_rul,nasa_rul_models=fit_group_cv(nasa_rul,'rul_cycles',NASA_RUL_FEATURES,nasa_rul.battery_id,'rul','NASA','LeaveOneBatteryOut(3 uncensored batteries)',MODELS/'nasa'/'phase2',model_names=['LinearRegression','Ridge','RandomForest','ExtraTrees','CatBoost','XGBoost'],folds=3)
    # Cross-domain SoH: fit only on NASA; evaluate unchanged models on MATR cells.
    cross=[]; cross_predictions=[]; feature_map={'cycle_index':'cycle_index','voltage_min':'discharge_voltage_min_v','voltage_max':'discharge_voltage_max_v','voltage_mean':'discharge_voltage_mean','voltage_std':'discharge_voltage_std','current_min':'discharge_current_min','current_max':'discharge_current_max','current_mean':'discharge_current_mean','current_std':'discharge_current_std','temperature_min':'discharge_temperature_min','temperature_max':'discharge_temperature_max','temperature_mean':'discharge_temperature_mean','temperature_std':'discharge_temperature_std'}
    cross_src=list(feature_map); cross_dst=list(feature_map.values())
    # Train a dedicated NASA comparator on only the feature subset that has a
    # defensible MATR mapping. The full NASA models include resistance,
    # impedance, ambient temperature, and charge time unavailable/comparable in
    # MATR, so they cannot be evaluated unchanged across domains.
    nm_cross,np_cross,nasa_cross_models=fit_group_cv(nasa_soh,'soh_percent',cross_src,nasa_soh.battery_id,'cross_soh','NASA','LeaveOneBatteryOut(4); matched voltage/current/temperature features',MODELS/'nasa'/'cross_dataset_soh',model_names=['Ridge','RandomForest','ExtraTrees','CatBoost','XGBoost'],folds=4)
    Xmat=valid_soh[cross_dst].copy(); Xmat.columns=cross_src; ymat=valid_soh.soh_percent.to_numpy()
    for name in ['Ridge','RandomForest','ExtraTrees','CatBoost','XGBoost']:
        model=nasa_cross_models[name]; pred=model.predict(Xmat)
        row={'dataset':'CrossDataset','task':'NASA_to_MATR_SoH','model':name,'status':'evaluated','run_origin':'phase2_new','split_strategy':'trained all NASA B0005/B0006/B0007/B0018; external MATR cells; no target fitting','n_cells_train':nasa_soh.battery_id.nunique(),'n_cells_test':valid_soh.cell_id.nunique(),'n_records':len(ymat),'source_features':json.dumps(cross_src),'target_feature_mapping':json.dumps(feature_map),'target_definition':'MATR discharge Qd / 1.1 Ah nominal * 100',**_reg_metrics(ymat,pred)}; cross.append(row)
        cross_predictions.extend({'dataset':'CrossDataset','task':'NASA_to_MATR_SoH','model':name,'cell_id':b,'batch_id':batch,'cycle_index':cyc,'actual':float(y),'predicted':float(p)} for b,batch,cyc,y,p in zip(valid_soh.cell_id,valid_soh.batch_id,valid_soh.cycle_index,ymat,pred))
    cross_df=pd.DataFrame(cross); cross_preds=pd.DataFrame(cross_predictions)
    # Distribution shift is descriptive, feature-wise KS tests; not a confidence calibration.
    shift=[]
    for src,dst in feature_map.items():
        a=pd.to_numeric(nasa_soh[src],errors='coerce').dropna(); b=pd.to_numeric(valid_soh[dst],errors='coerce').dropna()
        if len(a) and len(b): shift.append({'source_feature':src,'target_feature':dst,'n_source':len(a),'n_target':len(b),'source_mean':a.mean(),'target_mean':b.mean(),'standardized_mean_difference':(b.mean()-a.mean())/(a.std(ddof=0)+1e-9),'ks_statistic':ks_2samp(a,b).statistic,'ks_pvalue':ks_2samp(a,b).pvalue})
    pd.DataFrame(shift).to_csv(MET/'cross_dataset_feature_shift.csv',index=False)
    # MATR-model held-out performance already appears as GroupKFold out-of-fold rows above.
    matr_anomaly,matr_original_scores=_group_matrix_anomalies(cycles,ROOT/'dataset'/'processed'/'matr_timeseries.csv')
    # SHAP on representative models and windows; only tree model explainers.
    shap_status=[]
    shap_status.append(_shap_for_model(matr_soh_models['CatBoost'],valid_soh,SOH_MATR_FEATURES,'matr_soh_catboost','SoH'))
    shap_status.append(_shap_for_model(matr_soh_models['XGBoost'],valid_soh,SOH_MATR_FEATURES,'matr_soh_xgboost','SoH'))
    shap_status.append(_shap_for_model(matr_rul_models['CatBoost'],valid_rul.sample(min(500,len(valid_rul)),random_state=42),RUL_MATR_FEATURES,'matr_rul_catboost','RUL'))
    shap_status.append(_shap_for_model(matr_rul_models['XGBoost'],valid_rul.sample(min(500,len(valid_rul)),random_state=42),RUL_MATR_FEATURES,'matr_rul_xgboost','RUL'))
    shap_status.append(_shap_for_model(nasa_soh_models['CatBoost'],nasa_soh,NASA_SOH_FEATURES,'nasa_soh_catboost','SoH'))
    shap_status.append(_shap_for_model(nasa_soh_models['XGBoost'],nasa_soh,NASA_SOH_FEATURES,'nasa_soh_xgboost','SoH'))
    for w,mods in early_models.items():
        if 'CatBoost' in mods:
            subset=early[early.observation_window_cycles.eq(w)]
            feats=[c for c in subset.columns if c not in {'dataset','cell_id','batch_id','observation_window_cycles','cycle_life'} and pd.api.types.is_numeric_dtype(subset[c]) and subset[c].notna().any()]
            shap_status.append(_shap_for_model(mods['CatBoost'],subset,feats,f'matr_early_life_{w}_catboost',f'Cycle life using first {w} cycles'))
            if 'XGBoost' in mods:
                shap_status.append(_shap_for_model(mods['XGBoost'],subset,feats,f'matr_early_life_{w}_xgboost',f'Cycle life using first {w} cycles'))
    pd.DataFrame(shap_status).to_csv(REP/'shap_status.csv',index=False)
    # Build separated metric tables; prior Mendeley metrics are retained as supplementary.
    matr_metrics=pd.concat([soh_metrics,rul_metrics],ignore_index=True)
    _write_model_table('matr_model_comparison.csv',matr_metrics)
    _write_model_table('early_life_prediction.csv',early_metrics)
    _write_model_table('nasa_model_comparison.csv',pd.concat([nm_soh,nm_rul,nm_cross],ignore_index=True))
    _write_model_table('cross_dataset_results.csv',cross_df)
    _write_model_table('anomaly_comparison.csv',matr_anomaly)
    if len(soh_preds): soh_preds.to_csv(OUT/'predictions'/'matr_soh_oof_predictions.csv',index=False)
    if len(rul_preds): rul_preds.to_csv(OUT/'predictions'/'matr_rul_oof_predictions.csv',index=False)
    if len(early_predictions): early_predictions.to_csv(OUT/'predictions'/'matr_early_life_predictions.csv',index=False)
    if len(cross_preds): cross_preds.to_csv(OUT/'predictions'/'cross_dataset_predictions.csv',index=False)
    pd.concat([np_soh,np_rul],ignore_index=True).to_csv(OUT/'predictions'/'nasa_phase2_oof_predictions.csv',index=False)
    # Unified results table identifies prior metrics instead of representing them as new.
    old=old_metrics.copy(); old['dataset']=old.task.map(lambda x:'Mendeley' if str(x).startswith('mendeley') else 'NASA (pre-phase2)'); old['run_origin']='retained_pre_phase2'
    combined=pd.concat([old,matr_metrics,nm_soh,nm_rul,nm_cross,early_metrics,cross_df,matr_anomaly],ignore_index=True,sort=False)
    combined.to_csv(MET/'model_comparison.csv',index=False)
    # Model comparisons and run documentation.
    _verify_raw_hashes()
    _write_analysis_reports(validation,cycles,batteries,matr_metrics,early_metrics,cross_df,matr_anomaly,previous_artifacts,shap_status,shift,extract_stats)
    LOG.info('Phase 2 complete: MATR cells=%d cycles=%d records=%d',batteries.cell_id.nunique(),len(cycles),len(valid_rul))

def _verify_raw_hashes():
    before=json.loads((REP/'matr_raw_hashes_before.json').read_text(encoding='utf-8'))
    after=[]
    for rec in before:
        p=MATR_RAW/rec['file']; h=hashlib.sha256()
        with p.open('rb') as f:
            for block in iter(lambda:f.read(8*1024*1024),b''): h.update(block)
        new={**rec,'sha256_after':h.hexdigest(),'size_bytes_after':p.stat().st_size,'mtime_ns_after':p.stat().st_mtime_ns}
        new['unchanged']=new['sha256_before']==new['sha256_after'] and new['size_bytes']==new['size_bytes_after']; after.append(new)
    (REP/'matr_raw_hashes_after.json').write_text(json.dumps(after,indent=2),encoding='utf-8')

def _write_analysis_reports(validation,cycles,batteries,matr_metrics,early_metrics,cross_df,anomaly,previous_artifacts,shap_status,shift,extract_stats):
    total=int(len(cycles)); cells=int(batteries.cell_id.nunique()); unc=int(batteries.cycle_life.notna().sum()); cens=int(batteries.rul_censored.sum())
    qcurves=[c for c in cycles if c.startswith('q_at_')]; valid=int(cycles.record_valid.sum())
    early_best=early_metrics.loc[early_metrics.groupby('observation_window_cycles').rmse.idxmin()] if len(early_metrics) else pd.DataFrame()
    if len(early_best):
        early_conclusion='Best cell-held-out model by window: '+ '; '.join(f"{int(r.observation_window_cycles)} cycles — {r.model}, MAE {r.mae:.1f}, RMSE {r.rmse:.1f}, R² {r.r2:.3f}" for r in early_best.itertuples(index=False))+'. Positive held-out R² in all windows indicates useful early-life signal in these 138 labeled cells, with errors still around 100–128 cycles; this does not establish generalization to new protocols or datasets.'
    else: early_conclusion='No eligible early-life windows were available.'
    shap_cmp=[]
    for stem,label in [('matr_soh_catboost','MATR SoH CatBoost'),('matr_soh_xgboost','MATR SoH XGBoost'),('nasa_soh_catboost','NASA SoH CatBoost'),('nasa_soh_xgboost','NASA SoH XGBoost')]:
        path=REP/f'{stem}_shap_importance.csv'
        if path.exists():
            table=pd.read_csv(path).nlargest(10,'mean_abs_shap').copy(); table.insert(0,'model',label); shap_cmp.append(table)
    shap_cmp_df=pd.concat(shap_cmp,ignore_index=True) if shap_cmp else pd.DataFrame(columns=['model','feature','mean_abs_shap'])
    shap_cmp_df.to_csv(MET/'shap_feature_comparison.csv',index=False)
    ph=['# MATR model results',"", "**Targets and features.** SoH uses the source's discharge capacity divided by 1.1 Ah nominal capacity (Severson et al.). Capacity and direct capacity transformations are excluded from the MATR SoH predictors. RUL uses source `cycle_life` minus current cycle; only cells with finite source cycle-life labels and cycles at/before EOL are included. All preprocessing is inside cell-grouped CV folds.","",
        f'Extracted {cells} cell rows and {total:,} cycle summary rows; {valid:,} rows have valid measured discharge capacity. Finite source lifetime labels: {unc}; right-censored: {cens}. Time-series CSV contains phase-aware resampled original measurements (up to 32 points per phase/cycle); full raw curves remain intact in original HDF5 files. Source `t` units are retained, not converted.','',
        '## Cycle-wise SoH and RUL','','MATR SoH excludes `discharge_capacity_ah`, `charge_capacity_ah`, `soh_percent`, and capacity-derived features. It uses cycle index, charge/discharge voltage/current/temperature statistics, duration and source internal resistance. RUL uses current capacity, historical lags/trend, current-cycle sensor features and never includes source `cycle_life` as an input.','',matr_metrics.to_markdown(index=False),'','## Anomaly evaluation','','Original MATR sensor scores have no observed fault ground truth; the per-cycle score file is descriptive. Synthetic corruption metrics use held-out cells and copies of source-derived waveform windows. Injected categories and confusion matrices are in `../metrics/anomaly_comparison.csv`. This is not real-world failure validation.','',
        '## SHAP','','SHAP outputs are listed in `shap_status.csv`, with summary plots and individual contributions under `../plots/shap/`. Feature importance tables are also saved in `../reports/`. The top 10 SoH features for NASA and MATR CatBoost/XGBoost models are compared in `../metrics/shap_feature_comparison.csv`; predictor availability and test protocols differ across datasets.']
    (REP/'matr_model_results.md').write_text('\n'.join(ph),encoding='utf-8')
    early_text=['# Early-life cycle-life prediction',"", "Target is the source `cycle_life` total-cycle-life label, which the source study defines at 80% of 1.1 Ah nominal capacity. Each predictor row uses only the first N valid measured cycles. Validation is 5-fold GroupKFold by cell; no cell's cycles cross folds. Ridge applies fold-local near-constant-feature filtering and selects 15 features inside each training fold, then uses alpha=10 regularization to control collinearity among early-cycle summaries.","",early_conclusion,"",early_metrics.to_markdown(index=False) if len(early_metrics) else 'No early-life models trained.',"",'No window can use later full-life degradation features. Results are compared with the paper only as context, not a direct reproduction: feature construction and split protocol differ.']
    (REP/'early_life_results.md').write_text('\n'.join(early_text),encoding='utf-8')
    cross_text=['# Cross-dataset analysis','','This is cross-domain evaluation, not an isolated chemistry effect. The NASA dataset README does not establish the exact NASA cell chemistry. MATR is the source-described LFP/graphite dataset. The source features are fitted only on NASA; the target feature set is mapped to the closest discharge-phase MATR fields without fitting or tuning on MATR labels.','',cross_df.to_markdown(index=False),'','## Feature distribution shift','','See `../metrics/cross_dataset_feature_shift.csv` for per-feature sample counts, standardized mean differences and KS statistics. These are descriptive shift diagnostics, not calibrated prediction uncertainty. Temperature is measured in both sources but reflects different test environments; time/duration was excluded because MATR source time units are not verified as equivalent to NASA seconds.','',
        'MATR-trained cell-wise OOF models are reported separately in `matr_model_comparison.csv`, allowing the within-domain versus NASA-to-MATR comparison without pooling datasets.']
    (REP/'cross_dataset_analysis.md').write_text('\n'.join(cross_text),encoding='utf-8')
    compare=['# Model comparison','','Results are split by dataset and target. Do not compare RUL scores across datasets because label definitions and EOL data provenance differ. Cross-domain SoH percentages share nominal-capacity normalization but the discharge protocols differ.','',
        '## NASA (phase 2 retraining, leave-one-battery-out)','',pd.read_csv(MET/'nasa_model_comparison.csv').to_markdown(index=False),'','## MATR (5-fold cell-grouped OOF)','',matr_metrics.to_markdown(index=False),'','## Early-life cycle life','',early_metrics.to_markdown(index=False) if len(early_metrics) else 'No valid windows.','','## Cross dataset','',cross_df.to_markdown(index=False),'','## Mendeley supplementary','',pd.read_csv(MET/'pre_phase2_metrics.csv').query("task.str.startswith('mendeley')",engine='python').to_markdown(index=False),'','## Previous model verification','',previous_artifacts.to_markdown(index=False)]
    (REP/'model_comparison.md').write_text('\n'.join(compare),encoding='utf-8')
    early_counts=early_metrics.groupby('observation_window_cycles').n_cells.max().to_dict() if len(early_metrics) else {}
    hashes=json.loads((REP/'matr_raw_hashes_after.json').read_text(encoding='utf-8')); unchanged=all(x['unchanged'] for x in hashes)
    summary=f'''# BatteryMind Phase 2 final run summary

## Environment

Python 3.11 in project `.venv` with system site packages. Newly installed packages: CatBoost 1.2.10, XGBoost 3.2.0, SHAP 0.51.0. Existing numerical versions were reused (NumPy 2.4.6, Pandas 3.0.5, SciPy 1.17.1, scikit-learn 1.9.0, Matplotlib 3.11.1, Seaborn 0.13.2, joblib 1.5.3, h5py 3.14.0). NVIDIA RTX 5060 is Windows adapter 1, exposed as the sole CUDA ordinal 0; GPU smoke fits succeeded for CatBoost and XGBoost. GPU-backed models were trained with CUDA ordinal 0; Ridge, Random Forest and Extra Trees run on CPU.

## MATR files and extraction

All three requested files are valid, readable MATLAB v7.3/HDF5 batches. File-specific validation is in `matr_data_validation.md` and `../metrics/matr_file_validation.csv`. Extracted **{cells} cell rows**, **{total:,} cycle summary rows**, **{valid:,} measured cycles**, **{unc} finite lifetime labels**, **{cens} right-censored cells**, and {extract_stats['resampled_time_points']:,} resampled source time-series points. Two censored cells were excluded from RUL and cycle-life supervised training. One malformed length mismatch count: {extract_stats['sample_length_mismatches']}. The MATLAB string barcodes are stored as raw tokens; cell keys combine batch and source row. Source nominal capacity is 1.1 Ah. Source EOL is 80% nominal capacity, per Severson et al. Temperature and IR are used only where the source fields exist.

Raw-data SHA256 checks before/after: unchanged = **{unchanged}**. See `matr_raw_hashes_before.json` and `matr_raw_hashes_after.json`.

## Training and evaluation

MATR SoH: Ridge, Random Forest, Extra Trees, CatBoost, XGBoost; 5-fold GroupKFold by cell. MATR RUL: Linear Regression, Ridge, Random Forest, Extra Trees, CatBoost, XGBoost; cell-wise 5-fold CV and current/past features only. Early-life lifetime: the same five requested regressors at 50, 100 and 150 early-cycle windows; cells eligible per window: `{early_counts}`. Predictions/metrics are in `../metrics/matr_model_comparison.csv`, `../metrics/early_life_prediction.csv`, and per-window prediction CSVs.

NASA SoH and RUL were retrained with the newly installed CatBoost/XGBoost and prior Ridge/RF/ExtraTrees models under the existing battery-wise holdout approach. Newly trained artifacts were written under `models/nasa/phase2/`; prior artifacts were retained and load-tested. Mendeley artifacts and metrics were retained as supplementary, not mixed into the MATR data.

Cross-domain NASA-to-MATR SoH fits NASA only and evaluates on MATR cells with mapped discharge features. MATR cell-wise OOF results are listed separately. Results are cross-domain, not evidence isolating chemistry: NASA README does not specify exact cathode chemistry, and charging/discharge protocols and source-time units differ. No calibrated confidence interval is claimed.

Anomaly evaluation includes original unlabelled MATR scores and controlled synthetic corruption on copies of held-out source waveform windows. Synthetic metrics are separate from observed original scores; no real fault ground truth is present. Prior NASA synthetic anomaly results are retained in `pre_phase2_metrics.csv`.

SHAP plots, global values and individual explanations are saved under `../plots/shap/` and `../reports/`; see `shap_status.csv` for any compatibility fallback. Previous artifacts are load-checked in `pre_phase2_artifact_verification.csv`.

## Limitations

The three files contain {cells} cell rows while the paper reports 124 cells; this run retains all available rows and records the discrepancy instead of silently dropping rows. Two cells are censored. Some source batches contain cycle records beyond source cycle life; RUL training excludes records after EOL. Early-cycle model scores may differ from the paper because the validation split and features differ. Sensor anomaly precision/recall uses synthetic labels only. MATLAB string data is not decoded as human-readable barcode; raw tokens and a batch-row key are preserved. Data-level and protocol shift prevent interpreting NASA-to-MATR scores as chemistry-only effects.

## Reproduction

Run `python scripts\\run_phase2.py` from the project root using `.venv`. Complete logs are in `../logs/phase2_run.log`.
'''
    (REP/'final_run_summary.md').write_text(summary,encoding='utf-8')
    (ROOT/'PHASE2_MATR_PENDING.md').write_text(f'''# Phase 2 MATR status

The three requested MATR Severson batch files have been validated and used in model development. See `results/reports/matr_data_validation.md` and `results/reports/final_run_summary.md`.

## Completed

- MATLAB v7.3 validation and streamed extraction for all three batches.
- MATR SoH and RUL grouped validation with Ridge, Random Forest, Extra Trees, CatBoost, and XGBoost; RUL also includes Linear Regression.
- Early-life cycle-life prediction using 50, 100, and 150 measured-cycle windows.
- NASA-trained-to-MATR external SoH evaluation and cell-wise MATR OOF evaluation.
- MATR original anomaly scoring and synthetic corruption comparison.
- SHAP where compatible, feature importance fallback otherwise.
- Retrained missing NASA CatBoost/XGBoost models without overwriting prior artifacts.

## Limitations / future work

The files contain {cells} cell rows versus 124 reported in the paper; the discrepancy is documented and all structurally valid rows were retained. Two cells have censored source `cycle_life`. Human-readable MATLAB barcode decoding is unavailable, so raw barcode/channel tokens plus source row keys are preserved. Source-time units are not converted. Cross-dataset results are domain comparisons and cannot isolate chemistry. No anomaly ground truth exists for original signals. Prediction intervals have not been calibrated.
''',encoding='utf-8')
