"""Streaming MATLAB v7.3 loader for the three MATR Severson batch files."""
from __future__ import annotations

import csv
import json
import logging
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

LOG=logging.getLogger("batterymind.matr")
BATCH_NAMES=(
    "2017-05-12_batchdata_updated_struct_errorcorrect.mat",
    "2017-06-30_batchdata_updated_struct_errorcorrect.mat",
    "2018-04-12_batchdata_updated_struct_errorcorrect.mat",
)
SUMMARY_FIELDS=("cycle","QCharge","QDischarge","IR","Tavg","Tmax","Tmin","chargetime")
SAMPLE_FIELDS=("V","I","T","t","Qc","Qd")
VOLTAGE_BINS=np.round(np.arange(2.0,3.61,.2),2)
TS_COLUMNS=("batch_id","cell_id","barcode_raw","channel_id_raw","cycle_index","phase",
             "phase_position","source_time","voltage_v","current_a","temperature_c",
             "charge_capacity_ah","discharge_capacity_ah")

def resolve_ref(file, ref):
    """Resolve MATLAB object references directly, avoiding slow #refs path lookups."""
    if not ref:
        return None
    oid=h5py.h5r.dereference(ref,file.id)
    if isinstance(oid,h5py.h5d.DatasetID): return h5py.Dataset(oid)
    if isinstance(oid,h5py.h5g.GroupID): return h5py.Group(oid)
    return None

def get_batch_obj(file,field,row):
    return resolve_ref(file,file["batch"][field][row,0])

def dataset_array(value):
    if not isinstance(value,h5py.Dataset) or value.attrs.get("MATLAB_empty",0):
        return np.array([],dtype=float)
    try: return np.asarray(value[...],dtype=float).reshape(-1)
    except (TypeError,ValueError): return np.array([],dtype=float)

def matlab_string(value):
    """Decode MATLAB char vectors. MATLAB string objects retain their raw token separately."""
    if not isinstance(value,h5py.Dataset): return ""
    a=np.asarray(value[...])
    if value.attrs.get("MATLAB_class",b"") in (b"char","char"):
        return "".join(chr(int(c)) for c in a.ravel() if int(c)>0).strip()
    return ""

def raw_matlab_string(value):
    if not isinstance(value,h5py.Dataset): return ""
    return json.dumps({"h5path":str(value.attrs.get("H5PATH",b"").decode("ascii","replace") if isinstance(value.attrs.get("H5PATH",b""),bytes) else value.attrs.get("H5PATH","")),
                       "uint32_tokens":np.asarray(value[...]).astype("uint32",copy=False).ravel().tolist()},separators=(",",":"))

def stats(a,prefix):
    a=np.asarray(a,dtype=float); a=a[np.isfinite(a)]
    if not len(a): return {f"{prefix}_{k}":np.nan for k in ("min","max","mean","std")}
    return {f"{prefix}_min":float(np.min(a)),f"{prefix}_max":float(np.max(a)),
            f"{prefix}_mean":float(np.mean(a)),f"{prefix}_std":float(np.std(a,ddof=0))}

def _resampled_indices(mask,maximum=32):
    ids=np.flatnonzero(mask)
    if not len(ids): return ids
    return ids[np.unique(np.linspace(0,len(ids)-1,min(maximum,len(ids))).round().astype(int))]

def inspect_and_extract(raw_dir:Path, processed_dir:Path):
    """Read raw batches sequentially; write cycle/time-series/target tables."""
    raw_dir=Path(raw_dir); processed_dir=Path(processed_dir); processed_dir.mkdir(parents=True,exist_ok=True)
    cycle_path=processed_dir/"matr_cycle_features.csv"
    ts_path=processed_dir/"matr_timeseries.csv"
    cycle_rows=[]; cell_rows=[]; validations=[]
    global_barcodes=[]; global_seen_cycles=0; total_samples=0; malformed=0
    field_docs={}
    with ts_path.open("w",newline="",encoding="utf-8") as tfile:
        writer=csv.DictWriter(tfile,fieldnames=TS_COLUMNS); writer.writeheader()
        for name in BATCH_NAMES:
            path=raw_dir/name
            if not path.is_file():
                validations.append({"file":name,"status":"missing","reason":"file does not exist"}); continue
            size=path.stat().st_size
            try:
                with path.open("rb") as source: header=source.read(128)
                matlab_version="MATLAB v7.3/HDF5" if header.startswith(b"MATLAB 7.3 MAT-file") else "other/unknown"
                batch_cells=0; batch_cycles=0; batch_empty=0; batch_missing_capacity=0; batch_missing_values=0
                batch_dupe_cycles=0; batch_bad_lengths=0; batch_lives=[]; batch_cycle_counts=[]
                batch_barcodes=set(); batch_rows=[]
                with h5py.File(path,"r") as f:
                    if "batch" not in f: raise ValueError("top-level batch structure missing")
                    batch=f["batch"]
                    required={"barcode","channel_id","cycle_life","cycles","policy","policy_readable","summary"}
                    missing_fields=required-set(batch.keys())
                    if missing_fields: raise ValueError(f"missing batch fields: {sorted(missing_fields)}")
                    ncell=int(batch["cycles"].shape[0])
                    field_shapes={key:tuple(batch[key].shape) for key in batch.keys()}
                    if any(batch[key].shape!=(ncell,1) for key in required):
                        raise ValueError("batch struct fields have incompatible dimensions")
                    for cell_idx in range(ncell):
                        batch_id=path.stem.replace("_batchdata_updated_struct_errorcorrect","")
                        cell_id=f"{batch_id}:row{cell_idx+1:03d}"
                        barcode_ds=get_batch_obj(f,"barcode",cell_idx)
                        channel_ds=get_batch_obj(f,"channel_id",cell_idx)
                        barcode_raw=raw_matlab_string(barcode_ds)
                        channel_raw=raw_matlab_string(channel_ds)
                        barcode_key=tuple(json.loads(barcode_raw).get("uint32_tokens",[]))
                        if barcode_key in batch_barcodes: batch_dupe_cycles+=1
                        batch_barcodes.add(barcode_key); global_barcodes.append((batch_id,barcode_key))
                        policy=matlab_string(get_batch_obj(f,"policy",cell_idx))
                        policy_readable=matlab_string(get_batch_obj(f,"policy_readable",cell_idx))
                        life_arr=dataset_array(get_batch_obj(f,"cycle_life",cell_idx))
                        life=float(life_arr[0]) if len(life_arr) else np.nan
                        summary=get_batch_obj(f,"summary",cell_idx)
                        cycles_obj=get_batch_obj(f,"cycles",cell_idx)
                        if not isinstance(summary,h5py.Group) or not isinstance(cycles_obj,h5py.Group):
                            raise ValueError(f"cell row {cell_idx+1}: summary/cycles are not MATLAB structs")
                        summary_arrays={k:dataset_array(summary[k]) for k in summary.keys() if isinstance(summary[k],h5py.Dataset)}
                        if "cycle" not in summary_arrays or "QDischarge" not in summary_arrays:
                            raise ValueError(f"cell row {cell_idx+1}: cycle or QDischarge summary missing")
                        cycle_numbers=summary_arrays["cycle"]
                        ncycle=len(cycle_numbers); batch_cycles+=ncycle; batch_cycle_counts.append(ncycle)
                        batch_lives.append(life)
                        for k,a in summary_arrays.items():
                            if np.isnan(a).any(): batch_missing_values+=int(np.isnan(a).sum())
                        if len(np.unique(cycle_numbers))<ncycle: batch_dupe_cycles+=ncycle-len(np.unique(cycle_numbers))
                        if "QDischarge" in summary_arrays and len(summary_arrays["QDischarge"])<ncycle: batch_missing_capacity+=ncycle-len(summary_arrays["QDischarge"])
                        # Keep only metadata in memory per cell; sample curves are streamed to CSV.
                        per_cell=[]
                        cell_sample_count=0
                        cycle_fields=set(cycles_obj.keys())
                        field_docs[batch_id]=sorted(cycle_fields)
                        for ci, cyc_val in enumerate(cycle_numbers):
                            base={"batch_id":batch_id,"cell_id":cell_id,"cell_row":cell_idx+1,
                                  "barcode_raw":barcode_raw,"channel_id_raw":channel_raw,
                                  "policy":policy,"policy_readable":policy_readable,
                                  "cycle_index":float(cyc_val),"cycle_life":life,
                                  "rul_cycles":life-float(cyc_val) if np.isfinite(life) and cyc_val<=life else np.nan,
                                  "rul_censored":not np.isfinite(life),"nominal_capacity_ah":1.1,
                                  "discharge_capacity_ah":float(summary_arrays["QDischarge"][ci]) if ci<len(summary_arrays.get("QDischarge",[])) else np.nan,
                                  "charge_capacity_ah":float(summary_arrays["QCharge"][ci]) if ci<len(summary_arrays.get("QCharge",[])) else np.nan,
                                  "internal_resistance":float(summary_arrays["IR"][ci]) if ci<len(summary_arrays.get("IR",[])) else np.nan,
                                  "temperature_mean_source":float(summary_arrays["Tavg"][ci]) if ci<len(summary_arrays.get("Tavg",[])) else np.nan,
                                  "temperature_min_source":float(summary_arrays["Tmin"][ci]) if ci<len(summary_arrays.get("Tmin",[])) else np.nan,
                                  "temperature_max_source":float(summary_arrays["Tmax"][ci]) if ci<len(summary_arrays.get("Tmax",[])) else np.nan,
                                  "charge_time_source_units":float(summary_arrays["chargetime"][ci]) if ci<len(summary_arrays.get("chargetime",[])) else np.nan}
                            arrays={}
                            for fld in SAMPLE_FIELDS:
                                if fld in cycle_fields:
                                    ds=resolve_ref(f,cycles_obj[fld][ci,0])
                                    arrays[fld]=dataset_array(ds)
                                else: arrays[fld]=np.array([],dtype=float)
                                if len(arrays[fld]): batch_missing_values+=int(np.isnan(arrays[fld]).sum())
                            nonempty=[len(a) for a in arrays.values() if len(a)]
                            n=min(nonempty) if nonempty else 0
                            lengths={fld:len(arrays[fld]) for fld in SAMPLE_FIELDS if len(arrays[fld])}
                            bad=bool(lengths and (max(lengths.values())-min(lengths.values())>0))
                            if bad: batch_bad_lengths+=1; malformed+=1
                            arrays={k:a[:n] for k,a in arrays.items()}
                            v,cur,temp,t,qc,qd=(arrays[k] for k in SAMPLE_FIELDS)
                            finite_capacity=base["discharge_capacity_ah"]
                            base["sample_count"]=n; base["record_valid"]=int(n>0 and np.isfinite(finite_capacity) and finite_capacity>0)
                            base["sample_length_mismatch"]=int(bad)
                            base["source_duration_time_units"]=float(t[-1]-t[0]) if len(t)>1 else np.nan
                            # Source curves contain sequential charge and discharge samples.
                            dmask=qd>1e-10 if len(qd) else np.zeros(n,dtype=bool)
                            cmask=(~dmask) if len(qd) else np.zeros(n,dtype=bool)
                            for mask,label in ((cmask,"charge"),(dmask,"discharge")):
                                sel=lambda a: a[mask] if len(a)==n and mask.any() else np.array([],dtype=float)
                                for prefix,values in (("voltage",sel(v)),("current",sel(cur)),("temperature",sel(temp))): base.update(stats(values,f"{label}_{prefix}"))
                                tt=sel(t)
                                base[f"{label}_duration_time_units"]=float(tt[-1]-tt[0]) if len(tt)>1 else np.nan
                                if label=="discharge" and len(v[mask])>2:
                                    vv=v[mask]; qq=qd[mask]
                                    base["discharge_voltage_slope_v_per_ah"]=float(np.polyfit(qq,vv,1)[0]) if np.ptp(qq)>0 else np.nan
                                    base["discharge_voltage_min_v"]=float(np.nanmin(vv)); base["discharge_voltage_max_v"]=float(np.nanmax(vv))
                                    order=np.argsort(vv); sv=vv[order]; sq=qq[order]
                                    uv,inv=np.unique(sv,return_inverse=True); uq=np.bincount(inv,weights=sq)/np.bincount(inv)
                                    for vb in VOLTAGE_BINS:
                                        base[f"q_at_{vb:.1f}v_ah"]=float(np.interp(vb,uv,uq)) if len(uv)>1 and uv[0]<=vb<=uv[-1] else np.nan
                            for prefix,values in (("voltage",v),("current",cur),("temperature",temp)):
                                base.update(stats(values,prefix))
                            base["voltage_slope_v_per_time_unit"]=float(np.polyfit(t,v,1)[0]) if len(v)>2 and np.ptp(t)>0 else np.nan
                            cap=base["discharge_capacity_ah"]
                            base["soh_percent"]=cap/1.1*100 if np.isfinite(cap) else np.nan
                            base["capacity_fade_percent"]=(1-cap/1.1)*100 if np.isfinite(cap) else np.nan
                            per_cell.append(base)
                            if n:
                                for phase,mask in (("charge",cmask),("discharge",dmask)):
                                    sample_ids=_resampled_indices(mask)
                                    for rank,ix in enumerate(sample_ids):
                                        writer.writerow({"batch_id":batch_id,"cell_id":cell_id,"barcode_raw":barcode_raw,
                                                         "channel_id_raw":channel_raw,"cycle_index":float(cyc_val),"phase":phase,
                                                         "phase_position":float(rank/max(1,len(sample_ids)-1)),
                                                         "source_time":float(t[ix]) if len(t)>ix else np.nan,
                                                         "voltage_v":float(v[ix]) if len(v)>ix else np.nan,
                                                         "current_a":float(cur[ix]) if len(cur)>ix else np.nan,
                                                         "temperature_c":float(temp[ix]) if len(temp)>ix else np.nan,
                                                         "charge_capacity_ah":float(qc[ix]) if len(qc)>ix else np.nan,
                                                         "discharge_capacity_ah":float(qd[ix]) if len(qd)>ix else np.nan})
                                        cell_sample_count+=1
                            else: batch_empty+=1
                        per_cell_df=pd.DataFrame(per_cell).sort_values("cycle_index")
                        per_cell_df["capacity_fade_rate_ah_per_cycle"]=per_cell_df["discharge_capacity_ah"].diff()
                        valid=per_cell_df[(per_cell_df.record_valid==1)&(per_cell_df.cycle_index>1)]
                        stats_cell={"first_cycle_capacity_ah":float(valid.discharge_capacity_ah.iloc[0]) if len(valid) else np.nan}
                        for w in (10,50,100,150):
                            head=valid.head(w)
                            stats_cell[f"capacity_cycle_{w}_ah"]=float(head.discharge_capacity_ah.iloc[-1]) if len(head)>=w else np.nan
                            stats_cell[f"capacity_slope_first_{w}_ah_per_cycle"]=float(np.polyfit(head.cycle_index,head.discharge_capacity_ah,1)[0]) if len(head)>=w else np.nan
                        cell_rows.append({"batch_id":batch_id,"cell_id":cell_id,"cell_row":cell_idx+1,
                                          "barcode_raw":barcode_raw,"channel_id_raw":channel_raw,
                                          "policy":policy,"policy_readable":policy_readable,
                                          "cycle_life":life,"rul_censored":not np.isfinite(life),
                                          "observed_cycle_records":ncycle,"valid_measurement_cycles":int(len(valid)),
                                          "resampled_time_points":cell_sample_count,**stats_cell})
                        batch_rows.extend(per_cell)
                        total_samples+=cell_sample_count
                    batch_frame=pd.DataFrame(batch_rows)
                    cycle_rows.extend(batch_rows)
                    validations.append({"file":name,"status":"valid","matlab_version":matlab_version,"bytes":size,
                                        "batch_id":path.stem.replace("_batchdata_updated_struct_errorcorrect",""),
                                        "cell_count":ncell,"source_fields":json.dumps(field_shapes),
                                        "cycle_record_count":batch_cycles,"median_cycles_per_cell":float(np.median(batch_cycle_counts)) if batch_cycle_counts else np.nan,
                                        "finite_cycle_life_count":int(np.isfinite(batch_lives).sum()),
                                        "right_censored_count":int((~np.isfinite(batch_lives)).sum()),
                                        "missing_summary_values":batch_missing_values,"missing_capacity_records":batch_missing_capacity,
                                        "empty_cycle_sample_records":batch_empty,"sample_length_mismatches":batch_bad_lengths,
                                        "duplicate_cycle_or_identifier_count":batch_dupe_cycles,
                                        "measurement_fields":json.dumps(field_docs.get(path.stem.replace("_batchdata_updated_struct_errorcorrect",""),[]))})
                    LOG.info("Extracted %s: %d cells, %d cycles",name,ncell,batch_cycles)
            except Exception as exc:
                LOG.exception("MATR batch failed: %s",name)
                validations.append({"file":name,"status":"failed","bytes":size,"reason":repr(exc)})
    cycles=pd.DataFrame(cycle_rows)
    if len(cycles):
        cycles=cycles.sort_values(["batch_id","cell_id","cycle_index"])
        cycles["capacity_fade_rate_ah_per_cycle"]=cycles.groupby("cell_id").discharge_capacity_ah.diff()
        cycles["capacity_lag_1_ah"]=cycles.groupby("cell_id").discharge_capacity_ah.shift(1)
        cycles["capacity_lag_2_ah"]=cycles.groupby("cell_id").discharge_capacity_ah.shift(2)
        cycles["rolling_capacity_slope_10_ah_per_cycle"]=cycles.groupby("cell_id").discharge_capacity_ah.transform(lambda s:s.rolling(10,min_periods=3).apply(lambda x:np.polyfit(np.arange(len(x)),x,1)[0],raw=True))
        cycles.to_csv(cycle_path,index=False)
        targets=cycles[["batch_id","cell_id","barcode_raw","cycle_index","discharge_capacity_ah","soh_percent","cycle_life","rul_cycles","rul_censored","record_valid"]]
        targets.to_csv(processed_dir/"matr_targets.csv",index=False)
    batteries=pd.DataFrame(cell_rows)
    if len(batteries): batteries.to_csv(processed_dir/"matr_battery_features.csv",index=False)
    validation=pd.DataFrame(validations)
    if len(validation): validation.to_csv(processed_dir.parent.parent/"results"/"metrics"/"matr_file_validation.csv",index=False)
    return cycles,batteries,validation,{"resampled_time_points":total_samples,"sample_length_mismatches":malformed}
