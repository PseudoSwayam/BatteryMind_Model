# MATR data validation

Extraction status is based on MATLAB v7.3 HDF5 files and field-level reads. Raw data was opened read-only. Total files: 3.

| File | Status | Size (bytes) | Cells | Cycle records | Finite source cycle-life labels | Right-censored | Missing summary values | Empty sample cycles | Length mismatches |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2017-05-12_batchdata_updated_struct_errorcorrect.mat | valid | 3025320241 | 46 | 38811 | 46 | 0 | 0 | 46 | 0 |
| 2017-06-30_batchdata_updated_struct_errorcorrect.mat | valid | 2007331155 | 48 | 24920 | 48 | 0 | 0 | 0 | 0 |
| 2018-04-12_batchdata_updated_struct_errorcorrect.mat | valid | 3236690412 | 46 | 51007 | 44 | 2 | 0 | 0 | 0 |

MATLAB variable `batch` contains 46, 48, and 46 cell rows in the three batches. Each row includes `barcode`, `channel_id`, `cycle_life`, `cycles`, `policy`, `policy_readable`, and `summary`; per-cell cycles contain `I`, `Qc`, `Qd`, `Qdlin`, `T`, `Tdlin`, `V`, `discharge_dQdV`, and `t`. The `summary` group provides cycle, charge/discharge capacity, internal resistance, cell temperature summaries, and charge time. `T` is measured cell temperature. The source time field is retained in source units without assuming a conversion.

The two cells with NaN `cycle_life` are treated as right-censored and excluded from lifetime supervised targets. Source `cycle_life` is used as total life and the paper defines EOL as cycles to 80% of nominal capacity; 1.1 Ah is the documented cell nominal capacity. No NASA EOL threshold is reused. Cell identifiers preserve the original MATLAB barcode/channel tokens and use batch plus source row as a collision-free key because the MATLAB `string` object is encoded as opaque uint32 tokens by this export.

Source reference: [Severson et al., Nature Energy (2019)](https://www.nature.com/articles/s41560-019-0356-8) and [author-hosted paper PDF](https://web.mit.edu/braatzgroup/Severson_NatureEnergy_2019.pdf). The paper reports 124 LFP/graphite cells and 1.1 Ah nominal capacity; these files contain 140 cell rows, so results here report the actual 140 structured rows and do not silently down-select to the paper count.
