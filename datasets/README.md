# STEAD data

Place the processed `merge.h5` and `train.csv`, `val.csv`, and `test.csv` here, or pass their paths on the command line. The HDF5 waveform array must have shape `[N, 3, 6000]`. The CSV files must include `h5_index`, `p_arrival_sample`, and `s_arrival_sample`; `coda_end_sample` is optional. Data are not included in this repository.
