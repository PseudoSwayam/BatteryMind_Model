"""Reconstruct the published 124-cell Severson analysis population."""
from __future__ import annotations
import csv, json
from pathlib import Path
import numpy as np
import pandas as pd

CONTINUATIONS={8:1,9:2,10:3,16:4,17:5}  # June row -> May row, per authors' LoadData.m
EARLY_INCOMPLETE={9,11,13,14,23}       # 1-based combined-cell indices
NOISY_2018_POST_CAP={3,40,41}          # 1-based indices after end-cap exclusions

def build_published_population(processed:Path, metrics:Path, reports:Path):
    processed=Path(processed); metrics=Path(metrics); reports=Path(reports)
    cells=pd.read_csv(processed/'matr_battery_features.csv')
    cycles=pd.read_csv(processed/'matr_cycle_features.csv')
    cmax=cycles.sort_values('cycle_index').groupby('cell_id').tail(1).set_index('cell_id').discharge_capacity_ah
    rows={ (str(r.batch_id),int(r.cell_row)):str(r.cell_id) for r in cells.itertuples(index=False) }
    included=set(); status={}; canonical={}; offsets={}
    # May and June batches: authors merge the five specified continuation rows.
    may=[rows[('2017-05-12',i)] for i in range(1,47)]
    june=[rows[('2017-06-30',i)] for i in range(1,49)]
    for mid in range(1,47): canonical[rows[('2017-05-12',mid)]]=rows[('2017-05-12',mid)]
    for jrow,mrow in CONTINUATIONS.items():
        src=rows[('2017-06-30',jrow)]; dst=rows[('2017-05-12',mrow)]
        canonical[src]=dst
        offsets[src]=int(cycles.loc[cycles.cell_id.eq(dst),'cycle_index'].max())
        status[src]=f'merged continuation into {dst}'
    for i,cid in enumerate(may,1):
        status[cid]='excluded: original loader removes incomplete cell' if i in EARLY_INCOMPLETE else 'included'
        if i not in EARLY_INCOMPLETE: included.add(cid)
    for i,cid in enumerate(june,1):
        if i in CONTINUATIONS:
            continue
        status[cid]='included'; canonical[cid]=cid; included.add(cid)
    # Third batch exclusions are applied in the same order as official LoadData.m.
    third=[rows[('2018-04-12',i)] for i in range(1,47)]
    status[third[37]]='excluded: channel 46 collection problem'
    cap_excluded=[]
    for i,cid in enumerate(third,1):
        if i==38: continue
        q=float(cmax.get(cid,np.nan))
        if np.isfinite(q) and q>0.885:
            status[cid]=f'excluded: final discharge capacity {q:.6f} Ah > 0.885 Ah'; cap_excluded.append(cid)
    after_cap=[cid for i,cid in enumerate(third,1) if i!=38 and cid not in cap_excluded]
    noisy=[]
    for i,cid in enumerate(after_cap,1):
        if i in NOISY_2018_POST_CAP:
            status[cid]='excluded: original loader identifies noisy 2018 cell'; noisy.append(cid)
        else:
            status[cid]='included'; canonical[cid]=cid; included.add(cid)
    if len(included)!=124:
        raise ValueError(f'Author-rule population should be 124, reconstructed {len(included)}')
    # Merged source rows are retained only when their canonical May cell is in the population.
    for src,dst in list(canonical.items()):
        if src!=dst and dst not in included:
            status[src]=f'excluded with incomplete canonical cell {dst}'
    source_to_canonical={src:dst for src,dst in canonical.items() if dst in included}
    # Rebuild cycle table in canonical life order and recompute history features across continuations.
    pieces=[]
    for src,dst in source_to_canonical.items():
        part=cycles[cycles.cell_id.eq(src)].copy()
        if part.empty: raise ValueError(f'No cycle data for source cell {src}')
        part['source_cell_id']=src; part['source_batch_id']=part.batch_id
        part['source_cycle_index']=part.cycle_index
        part['cell_id']=dst
        part['batch_id']=dst.split(':')[0]
        part['cycle_index']=part.cycle_index+offsets.get(src,0)
        pieces.append(part)
    filtered=pd.concat(pieces,ignore_index=True).sort_values(['cell_id','cycle_index']).reset_index(drop=True)
    filtered['capacity_fade_rate_ah_per_cycle']=filtered.groupby('cell_id').discharge_capacity_ah.diff()
    filtered['capacity_lag_1_ah']=filtered.groupby('cell_id').discharge_capacity_ah.shift(1)
    filtered['capacity_lag_2_ah']=filtered.groupby('cell_id').discharge_capacity_ah.shift(2)
    filtered['rolling_capacity_slope_10_ah_per_cycle']=np.nan
    for _,idx in filtered.groupby('cell_id').groups.items():
        ix=np.asarray(list(idx),dtype=int); y=filtered.loc[ix,'discharge_capacity_ah'].to_numpy(float); x=filtered.loc[ix,'cycle_index'].to_numpy(float)
        slopes=[]
        for j in range(len(ix)):
            a=max(0,j-9); xx=x[a:j+1]; yy=y[a:j+1]; ok=np.isfinite(xx)&np.isfinite(yy)
            slopes.append(float(np.polyfit(xx[ok],yy[ok],1)[0]) if ok.sum()>=3 else np.nan)
        filtered.loc[ix,'rolling_capacity_slope_10_ah_per_cycle']=slopes
    life={}
    for cid,part in filtered.groupby('cell_id',sort=False):
        # MATLAB cycle 1 is a zero-capacity placeholder in these exports. Exclude
        # it when finding the first measured crossing of the 0.88 Ah EOL limit.
        measured=part[(part.cycle_index>1)&part.discharge_capacity_ah.notna()&(part.discharge_capacity_ah>0)]
        crossing=measured.loc[measured.discharge_capacity_ah.lt(.88),'cycle_index']
        life[cid]=float(crossing.iloc[0]) if len(crossing) else float(part.cycle_index.max()+1)
    filtered['cycle_life']=filtered.cell_id.map(life).astype(float)
    filtered['eol_cycle']=filtered.cycle_life
    filtered['rul_cycles']=filtered.cycle_life-filtered.cycle_index
    filtered['rul_censored']=filtered.groupby('cell_id').cycle_index.transform('max')<filtered.cycle_life
    filtered['soh_percent']=filtered.discharge_capacity_ah/1.1*100
    # Source-study records stop at the measured 0.88 Ah EOL crossing.
    filtered=filtered[filtered.cycle_index.le(filtered.cycle_life)].copy()
    # Keep source segment provenance. Retain only source rows belonging to selected canonical cells.
    cell_table=cells.copy(); cell_table['source_cell_id']=cell_table.cell_id
    cell_table['published_cell_id']=cell_table.cell_id.map(source_to_canonical)
    cell_table['integrity_status']=cell_table.cell_id.map(status).fillna('excluded by published population rules')
    cell_table['included_published_population']=cell_table.published_cell_id.notna()
    filtered_cells=[]
    for cid,part in filtered.groupby('cell_id',sort=False):
        primary=cells[cells.cell_id.eq(cid)].iloc[0].to_dict()
        primary.update({'published_cell_id':cid,'cycle_life':life[cid],'rul_censored':bool(part.rul_censored.any()),
                        'observed_cycle_records':int(part.cycle_index.nunique()),
                        'valid_measurement_cycles':int((part.record_valid.eq(1)&part.cycle_index.gt(1)).sum()),
                        'source_cell_ids':json.dumps(sorted(part.source_cell_id.unique()))})
        filtered_cells.append(primary)
    battery_table=pd.DataFrame(filtered_cells)
    # Filter and remap the phase-aware waveform table with constant-memory streaming.
    ts_in=processed/'matr_timeseries.csv'; ts_out=processed/'matr_timeseries_published_124.csv'
    cycle_offset_map=offsets
    with ts_in.open('r',encoding='utf-8',newline='') as inf, ts_out.open('w',encoding='utf-8',newline='') as outf:
        reader=csv.DictReader(inf); base=reader.fieldnames or []
        fields=base+['source_cell_id','source_batch_id','source_cycle_index']
        writer=csv.DictWriter(outf,fieldnames=fields); writer.writeheader()
        for r in reader:
            src=r['cell_id']; dst=source_to_canonical.get(src)
            if dst is None: continue
            source_cycle=int(float(r['cycle_index'])); r['source_cell_id']=src; r['source_batch_id']=r['batch_id']; r['source_cycle_index']=source_cycle
            r['cell_id']=dst; r['batch_id']=dst.split(':')[0]; r['cycle_index']=source_cycle+cycle_offset_map.get(src,0)
            writer.writerow(r)
    # Write filtered model-ready tables without replacing the original 140-row tables.
    filtered.to_csv(processed/'matr_cycle_features_published_124.csv',index=False)
    battery_table.to_csv(processed/'matr_battery_features_published_124.csv',index=False)
    target_cols=['batch_id','cell_id','source_cell_id','source_batch_id','source_cycle_index','cycle_index','discharge_capacity_ah','soh_percent','cycle_life','eol_cycle','rul_cycles','rul_censored','record_valid']
    filtered[[c for c in target_cols if c in filtered]].to_csv(processed/'matr_targets_published_124.csv',index=False)
    cell_table.to_csv(metrics/'matr_published_cell_manifest.csv',index=False)
    return filtered,battery_table,cell_table,{'source_rows':len(cells),'published_cells':len(included),'continuations':len(CONTINUATIONS),
        'cap_exclusions':cap_excluded,'noisy_exclusions':noisy,'channel_46':third[37],
        'early_incomplete':[rows[('2017-05-12',i)] for i in sorted(EARLY_INCOMPLETE)],
        'cycle_records':int(len(filtered)),'valid_measurement_cycles':int((filtered.record_valid.eq(1)&filtered.cycle_index.gt(1)).sum())}
