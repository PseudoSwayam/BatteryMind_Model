# MATR integrity audit

## Finding

The 140-row extraction is the raw row count, not the published analysis population. The discrepancy is resolved by the authors’ public `LoadData.m` processing script: it merges five June continuation records into May cells, removes channel 46 from the April 2018 batch, excludes two April cells whose final discharge capacities exceed 0.885 Ah, removes three specified noisy April cells, and optionally removes five unfinished cells from the early batch. Replaying those documented rules yields 124 canonical cells. The original 140-row tables remain unchanged; the 124-cell tables are separate.

Official continuation mapping (June source row → May canonical cell row): `{"8": 1, "9": 2, "10": 3, "16": 4, "17": 5}`. The HDF5 export represents MATLAB string fields as opaque `uint32` token references; these are not dependable human-readable cell IDs, and channel values repeat across batches. The authors’ index mapping is therefore used for the five known continuations; all other source rows remain batch+row keyed. No additional cross-batch physical duplicates can be established from the exported string tokens alone.

## Exclusions and counts

- Raw rows: 140; canonical published cells: 124; continuation segments merged: 5.
- April final-capacity exclusions (>0.885 Ah): 2018-04-12:row024, 2018-04-12:row033.
- April noisy-cell exclusions after the capacity filter: 2018-04-12:row003, 2018-04-12:row043, 2018-04-12:row044.
- April channel 46 exclusion: 2018-04-12:row038.
- Five optional incomplete early cells: 2017-05-12:row009, 2017-05-12:row011, 2017-05-12:row013, 2017-05-12:row014, 2017-05-12:row023.
- Published population cycle records after continuation concatenation and EOL truncation: 99,322; valid measured records: 99,198.

The 0-capacity cycle-1 placeholder is excluded when detecting the first measured capacity crossing. Complete EOL labels use the first measured discharge capacity below 0.88 Ah (80% of 1.1 Ah nominal). Cells without an observed crossing are marked right-censored and are not used as complete-life/RUL training targets. The cell manifest lists each source row and its inclusion/merge/exclusion disposition.

## Interpretation and limitations

This reproduces the author script’s documented cell selection and continuation mapping. It does not assume that every included cell has observed end-of-life. The author script computes labels from `summary.QDischarge`; the supplied files contain a leading zero-capacity placeholder, so this audit skips that row before threshold crossing to avoid labeling cycle 1 as EOL. This is a documented implementation correction, not an unrecorded assumption.

Sources: [authors’ MATLAB `LoadData.m`](https://github.com/rdbraatz/data-driven-prediction-of-battery-cycle-life-before-capacity-degradation/blob/master/LoadData.m), [authors’ data-loading README](https://github.com/rdbraatz/data-driven-prediction-of-battery-cycle-life-before-capacity-degradation/blob/master/README.md), and [Severson et al. (2019)](https://www.nature.com/articles/s41560-019-0356-8).