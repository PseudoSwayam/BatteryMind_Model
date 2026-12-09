"""Paired cell bootstrap for the versioned 100-cycle hybrid claim audit."""
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
def run()->pd.DataFrame:
    d=ROOT/'results/metrics/ojas_benchmark/v1/claim_audit_v3'
    if not (d/'paired_bootstrap.csv').exists():
      hybrid=pd.read_csv(d/'oof_predictions.csv');hybrid=hybrid[hybrid.model.eq('PhysicsProtocol_Ridge_PointHead_matched_v1')]
      base=pd.read_csv(ROOT/'results/metrics/ojas_benchmark/v1/baseline_oof_predictions.csv');base=base[(base.landmark.eq(100))&base.event.eq(1)]
      rng=np.random.default_rng(2026);rows=[]
      for model in ('RandomForest','CatBoost'):
        p=hybrid.merge(base[base.model.eq(model)][['cell_id','predicted_rul']],on='cell_id',suffixes=('_hybrid','_base'),validate='one_to_one')
        y=p.actual_rul.to_numpy(float);h=np.abs(y-p.predicted_rul_hybrid.to_numpy(float));b=np.abs(y-p.predicted_rul_base.to_numpy(float));delta=b-h
        draw=rng.integers(0,len(y),(20_000,len(y)));reduction=delta[draw].mean(axis=1);base_mae=b[draw].mean(axis=1);percent=100*reduction/base_mae
        rows.append({'hybrid_model':'PhysicsProtocol_Ridge_PointHead_matched_v1','baseline_model':model,'paired_event_cells':len(y),
          'observed_mae_reduction_cycles':float(delta.mean()),'bootstrap_95pct_low_cycles':float(np.quantile(reduction,.025)),
          'bootstrap_95pct_high_cycles':float(np.quantile(reduction,.975)),
          'observed_relative_mae_reduction_percent':float(100*delta.mean()/b.mean()),
          'bootstrap_95pct_low_percent':float(np.quantile(percent,.025)),
          'bootstrap_95pct_high_percent':float(np.quantile(percent,.975)),
          'interpretation':'Cell-paired bootstrap over the fixed 43 canonical event cells; uncertainty interval crosses zero; small-cohort exploratory evidence.'})
      result=pd.DataFrame(rows);result.to_csv(d/'paired_bootstrap.csv',index=False)
    else:result=pd.read_csv(d/'paired_bootstrap.csv')
    print(result.round(3).to_string(index=False));return result
if __name__=='__main__':run()
