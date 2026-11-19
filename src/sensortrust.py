"""Transparent, per-sensor quality diagnostics with explicit heuristic thresholds."""
from __future__ import annotations
import numpy as np

def robust_z(values):
    x=np.asarray(values,dtype=float); med=np.nanmedian(x); mad=np.nanmedian(np.abs(x-med))
    return (x-med)/(1.4826*mad+1e-9)

def quality_report(frame, columns, physical_bounds=None):
    """Return simple sensor reliability factors for a window of readings."""
    physical_bounds=physical_bounds or {}
    n=max(1,len(frame)); miss=float(frame[columns].isna().sum().sum()/(n*max(1,len(columns))))
    outlier=[]; noise=[]; drift=[]; stuck=[]; physical=[]
    for col in columns:
        x=frame[col].to_numpy(dtype=float); z=np.abs(robust_z(x))
        outlier.append(float(np.nanmean(z>3.5)) if len(x) else 1.)
        dx=np.diff(x); noise.append(float(np.nanstd(dx)/(np.nanstd(x)+1e-9)) if len(dx) else 0.)
        drift.append(float(abs(np.nanmean(x[-max(1,len(x)//4):])-np.nanmean(x[:max(1,len(x)//4)]))/(np.nanstd(x)+1e-9)) if len(x)>2 else 0.)
        stuck.append(float(np.mean(np.diff(x)==0)) if len(dx) else 0.)
        lo,hi=physical_bounds.get(col,(-np.inf,np.inf)); physical.append(float(np.nanmean((x<lo)|(x>hi))) if len(x) else 1.)
    factors={"missing_ratio":miss,"outlier_score":float(np.mean(outlier)),"noise_score":float(np.mean(noise)),
             "drift_score":float(np.mean(drift)),"stuck_score":float(np.mean(stuck)),
             "physical_inconsistency":float(np.mean(physical))}
    # Heuristic 0..100 reliability score, not experimentally calibrated.
    factors["sensor_quality_score"]=float(100*np.clip(1-(.35*miss+.2*factors["outlier_score"]+.1*np.clip(factors["noise_score"],0,1)+.1*np.clip(factors["drift_score"],0,1)+.1*factors["stuck_score"]+.15*factors["physical_inconsistency"]),0,1))
    return factors

DEFAULT_SENSOR_CONFIG={
    'voltage_v':{'bounds':(2.0,4.3),'noise_weight':.15},
    'current_a':{'bounds':(-10.0,10.0),'noise_weight':.15},
    'temperature_c':{'bounds':(-20.0,100.0),'noise_weight':.15},
}

def detailed_quality_report(frame, phase=None, sensor_columns=None, config=None):
    """Assess voltage/current/temperature separately; output is heuristic, not calibrated."""
    config=config or DEFAULT_SENSOR_CONFIG
    sensor_columns=sensor_columns or {k:k for k in config if k in frame}
    n=max(1,len(frame)); per_sensor={}; reasons=[]
    for sensor,col in sensor_columns.items():
        if col not in frame:
            per_sensor[sensor]={'sensor_quality_score':0.0,'missing_ratio':1.0,'noise_ratio':np.nan,
                'drift_ratio':np.nan,'stuck_ratio':np.nan,'outlier_ratio':np.nan,'physical_violation_ratio':1.0}
            reasons.append(f'{sensor}: missing channel'); continue
        raw=frame[col].to_numpy(dtype=float); finite=np.isfinite(raw); x=raw[finite]
        missing=1-float(finite.mean()) if len(raw) else 1.0
        if not len(x):
            per_sensor[sensor]={'sensor_quality_score':0.0,'missing_ratio':1.0,'noise_ratio':np.nan,
                'drift_ratio':np.nan,'stuck_ratio':np.nan,'outlier_ratio':np.nan,'physical_violation_ratio':1.0}
            reasons.append(f'{sensor}: no finite readings'); continue
        med=np.median(x); mad=np.median(np.abs(x-med)); z=np.abs(x-med)/(1.4826*mad+1e-9)
        dx=np.diff(x); scale=max(float(np.std(x)),1e-9)
        noise=float(np.std(dx)/scale) if len(dx) else 0.0
        q=max(1,len(x)//4); drift=float(abs(np.mean(x[-q:])-np.mean(x[:q]))/scale) if len(x)>3 else 0.0
        stuck=float(np.mean(dx==0)) if len(dx) else 0.0
        lo,hi=config.get(sensor,{}).get('bounds',(-np.inf,np.inf))
        physical=float(np.mean((x<lo)|(x>hi)))
        outlier=float(np.mean(z>3.5))
        score=100*np.clip(1-(.35*missing+.20*outlier+.15*min(noise,1)+.10*min(drift,1)+.10*stuck+.10*physical),0,1)
        per_sensor[sensor]={'sensor_quality_score':float(score),'missing_ratio':missing,'noise_ratio':noise,
            'drift_ratio':drift,'stuck_ratio':stuck,'outlier_ratio':outlier,'physical_violation_ratio':physical}
        if missing>.05: reasons.append(f'{sensor}: missing readings {missing:.1%}')
        if outlier>.02: reasons.append(f'{sensor}: outliers {outlier:.1%}')
        if drift>.75: reasons.append(f'{sensor}: drift score {drift:.2f}')
        if stuck>.10: reasons.append(f'{sensor}: repeated/stuck readings {stuck:.1%}')
        if physical>0: reasons.append(f'{sensor}: physical bound violations {physical:.1%}')
    scores=[v['sensor_quality_score'] for v in per_sensor.values()]
    # Minimum sensor score prevents one poor sensor being hidden by two healthy sensors.
    overall=float(min(scores)) if scores else 0.0
    time_col='source_time' if 'source_time' in frame else ('Time' if 'Time' in frame else None)
    irregularity=np.nan
    if time_col and len(frame)>2:
        t=frame[time_col].to_numpy(dtype=float); dt=np.diff(t); dt=dt[np.isfinite(dt)]
        if len(dt):
            center=abs(float(np.median(dt)))+1e-9
            irregularity=float(np.std(dt)/(abs(np.mean(dt))+1e-9)+np.mean(dt<=0))
            if irregularity>.5: reasons.append(f'sampling irregularity score {irregularity:.2f}')
    sign_inconsistency=np.nan
    if 'current_a' in frame and phase in ('charge','discharge'):
        current=frame.current_a.to_numpy(dtype=float); current=current[np.isfinite(current)]
        if len(current):
            expected=1 if phase=='charge' else -1
            sign_inconsistency=float(np.mean(current*expected < -0.05))
            if sign_inconsistency>.1: reasons.append(f'{phase} current polarity inconsistent {sign_inconsistency:.1%}')
    temp_consistency=np.nan
    if 'temperature_c' in frame and 'current_a' in frame:
        temp=frame.temperature_c.to_numpy(dtype=float); cur=frame.current_a.to_numpy(dtype=float)
        valid=np.isfinite(temp)&np.isfinite(cur)
        if valid.sum()>2:
            # A simple physical sanity diagnostic: temperature should not jump sharply
            # between adjacent readings; this is a flag, not an electrothermal model.
            dtemp=np.abs(np.diff(temp[valid])); temp_consistency=float(np.mean(dtemp>5.0))
            if temp_consistency>.05: reasons.append(f'temperature jumps >5 C per sample {temp_consistency:.1%}')
    if not reasons: reasons=['no configured quality threshold exceeded']
    return {'sensor_quality_score':overall,'reliability_class':('critical' if overall<40 else 'low' if overall<65 else 'moderate' if overall<85 else 'high'),
        'sensor_scores':per_sensor,'sampling_irregularity':irregularity,'voltage_current_inconsistency':sign_inconsistency,
        'temperature_consistency_flag_rate':temp_consistency,'reasons':reasons}
