import os
import h5py
import numpy as np
import pandas as pd
import torch
from scipy.signal import butter, filtfilt, sosfiltfilt
from torch.utils.data import Dataset

class STEADDataset(Dataset):
    """Load processed STEAD or INSTANCE waveforms and labels."""

    def __init__(self, metadata_path, hdf5_path, label_type='gaussian', transform=None, Plabel_width=15, Slabel_width=15, dataset_format='stead'):
        self.metadata_path = metadata_path
        self.hdf5_path = hdf5_path
        self.label_type = label_type.lower()
        self.transform = transform
        self.dataset_format = dataset_format.lower()
        if self.dataset_format not in ('stead', 'instance'):
            raise ValueError(f'Unsupported dataset format: {dataset_format}')
        self.trace_len = 12000 if self.dataset_format == 'instance' else 6000
        self.sr = 100.0
        self.Plabel_width = Plabel_width
        self.Slabel_width = Slabel_width
        nyq = 0.5 * self.sr
        low = 1.0 / nyq
        high_cutoff = 45.0 if 45.0 < nyq else nyq - 1.0
        high = high_cutoff / nyq
        self.b, self.a = butter(4, [low, high], btype='bandpass')
        print(f'[Dataset Info] Format: {self.dataset_format.upper()} | SR: {self.sr}Hz | Trace Len: {self.trace_len}')
        print(f'Loading metadata from {metadata_path}...')
        cols = ['h5_index', 'p_arrival_sample', 's_arrival_sample', 'coda_end_sample']
        df = pd.read_csv(metadata_path)
        rename_dict = {}
        for c in df.columns:
            if c.lower() in cols:
                rename_dict[c] = c.lower()
        df = df.rename(columns=rename_dict)
        self.indices = df['h5_index'].values.astype(np.int64)
        self.p_arrivals = df['p_arrival_sample'].values.astype(np.float32)
        self.s_arrivals = df['s_arrival_sample'].values.astype(np.float32)
        if 'coda_end_sample' in df.columns:
            if df['coda_end_sample'].dtype == 'object':
                self.coda_ends = df['coda_end_sample'].astype(str).str.replace('[', '', regex=False).str.replace(']', '', regex=False).astype(np.float32).values
            else:
                self.coda_ends = df['coda_end_sample'].values.astype(np.float32)
        else:
            self.coda_ends = np.full(len(self.indices), np.nan, dtype=np.float32)
        del df
        self.x_grid = np.arange(self.trace_len)
        self.dtfl = None
        self.waveforms_ds = None

    def __len__(self):
        return len(self.indices)

    def _open_hdf5(self):
        if self.dtfl is None:
            self.dtfl = h5py.File(self.hdf5_path, 'r', rdcc_nbytes=16 * 1024 * 1024)
            for key in ['waveforms', 'data', 'waveform']:
                if key in self.dtfl:
                    self.waveforms_ds = self.dtfl[key]
                    break
            if self.waveforms_ds is None:
                self.waveforms_ds = self.dtfl

    def _make_label(self, center, width):
        """Build a single-phase label around the arrival sample."""
        start = int(max(0, center - width))
        end = int(min(self.trace_len, center + width + 1))
        if start >= end:
            return (start, end, np.array([]))
        grid_slice = self.x_grid[start:end]
        if self.label_type == 'box':
            label_shape = np.ones_like(grid_slice, dtype=np.float32)
        elif self.label_type == 'triangular':
            dists = np.abs(grid_slice - center)
            label_shape = np.clip(1.0 - dists / width, 0, 1)
        elif self.label_type == 'gaussian':
            sigma = width / 3.0
            two_sigma_sq = 2 * sigma ** 2
            dists_sq = (grid_slice - center) ** 2
            label_shape = np.exp(-dists_sq / two_sigma_sq)
            label_shape[label_shape < 0.0001] = 0
        else:
            raise ValueError(f'Unsupported label_type: {self.label_type}')
        return (start, end, label_shape)

    def _generate_label(self, p_idx, s_idx, coda_idx):
        """Build detection, P-wave, and S-wave target channels."""
        target = np.zeros((3, self.trace_len), dtype=np.float32)
        if np.isnan(p_idx) and np.isnan(s_idx):
            return target
        if np.isnan(coda_idx) or coda_idx is None:
            if not np.isnan(p_idx) and (not np.isnan(s_idx)):
                coda_idx = s_idx + 1.4 * (s_idx - p_idx)
            elif not np.isnan(p_idx):
                coda_idx = p_idx + self.sr * 15.0
            else:
                coda_idx = self.trace_len
        d_start = int(max(0, p_idx)) if not np.isnan(p_idx) else 0
        d_end = int(min(self.trace_len, coda_idx)) if not np.isnan(coda_idx) else self.trace_len
        if d_end > d_start:
            target[0, d_start:d_end] = 1.0
        if not np.isnan(p_idx) and 0 <= p_idx < self.trace_len:
            start, end, shape = self._make_label(p_idx, self.Plabel_width)
            if len(shape) > 0:
                target[1, start:end] = shape
        if not np.isnan(s_idx) and 0 <= s_idx < self.trace_len:
            start, end, shape = self._make_label(s_idx, self.Slabel_width)
            if len(shape) > 0:
                target[2, start:end] = shape
        return np.clip(target, 0, 1)

    def __getitem__(self, idx):
        self._open_hdf5()
        h5_idx = self.indices[idx]
        try:
            waveform = self.waveforms_ds[h5_idx]
            if waveform.shape[0] != 3 and waveform.shape[1] == 3:
                waveform = waveform.T
            if waveform.shape != (3, self.trace_len):
                raise ValueError(f'Expected (3, {self.trace_len}), got {waveform.shape}')
        except Exception as exc:
            raise RuntimeError(f'Could not read waveform at HDF5 index {h5_idx}') from exc
        try:
            waveform = filtfilt(self.b, self.a, waveform, axis=-1)
        except Exception:
            pass
        if self.dataset_format == 'instance':
            max_val = np.max(np.abs(waveform), axis=-1, keepdims=True)
            waveform = np.divide(waveform, max_val, out=waveform, where=max_val > 1e-6)
        waveform_tensor = torch.from_numpy(waveform.copy()).float()
        target_tensor = torch.from_numpy(self._generate_label(self.p_arrivals[idx], self.s_arrivals[idx], self.coda_ends[idx]))
        if self.transform:
            waveform_tensor, target_tensor = self.transform(waveform_tensor, target_tensor)
        return (waveform_tensor, target_tensor)
