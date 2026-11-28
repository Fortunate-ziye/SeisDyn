# Processed data

Place processed data here or pass their paths on the command line. The HDF5 waveform array must have shape `[N, 3, 6000]` for STEAD or `[N, 3, 12000]` for INSTANCE. CSV files must include `h5_index`, `p_arrival_sample`, and `s_arrival_sample`; `coda_end_sample` is optional. Data are not included in this repository.
