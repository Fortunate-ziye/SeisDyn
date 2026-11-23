# CDSM-Net

CDSM-Net is a deep-learning model for seismic event detection and P- and S-wave phase picking. This repository contains the STEAD data preparation, training, evaluation, and single-waveform visualization code.

## Repository structure

```text
CDSM-Net/
  Model/
    model.py                     CDSM-Net architecture
    best_model_loss.pt           Example trained checkpoint
  src/                          Optional Triton acceleration
  datasets/
    README.md                    Processed data layout
  processing_data/
    processing_data_stead.py     STEAD preprocessing and splitting
  augmentation.py                Waveform augmentation
  dataset.py                     Processed data loader
  engine.py                      Training and validation loops
  loss.py                        Multitask loss
  plot.py                        Visualization
  train.py                       Training entry point
  val.py                         Test-set evaluation
  test.py                        Single-waveform visualization
  utils.py                       Precision and reproducibility
  requirements.txt               Python dependencies
  LICENSE                        GPL-3.0
```

Waveform datasets are not included. Code is released under GPL-3.0; datasets and third-party dependencies have their own licenses and citation requirements.

## Installation

The reference environment uses Linux, Python 3.10, PyTorch 2.7.0 and CUDA 12.8. A compatible NVIDIA GPU is recommended.

```bash
conda create -n cdsm python=3.10 -y
conda activate cdsm
pip install torch==2.7.0+cu128 --index-url https://download.pytorch.org/whl/cu128
pip install --no-build-isolation -r requirements.txt
```

`mamba-ssm` and `causal-conv1d` need compatible wheels or a working CUDA toolkit and compiler. Refer to the packages' installation instructions if the build fails.

## Data

The model expects three-component STEAD waveforms with 6,000 samples at 100 Hz. Put processed files in `datasets/`, or specify their paths in the commands below:

```text
datasets/
  merge.h5
  train.csv
  val.csv
  test.csv
```

The HDF5 file should contain the waveform array `waveforms` with shape `[N, 3, 6000]`. The CSV files must contain `h5_index`, `p_arrival_sample`, and `s_arrival_sample`; `coda_end_sample` is optional. Missing phase labels can be empty or NaN.

Processed data are available separately at [Hugging Face](https://huggingface.co/datasets/ziye0013/Stead); check the repository for the files and applicable terms. To process a compatible raw STEAD HDF5/CSV pair, update the input paths at the top of `processing_data/processing_data_stead.py` and run:

```bash
python processing_data/processing_data_stead.py
```

The preprocessing script splits earthquake records by event and writes a processed HDF5 file and CSV splits. Inspect its settings before processing. Missing or incorrectly shaped waveforms stop processing instead of silently producing zero-filled samples.

## Training

```bash
WANDB_MODE=offline python train.py \
  --train_csv datasets/train.csv \
  --val_csv datasets/val.csv \
  --hdf5 datasets/merge.h5 \
  --dataset stead \
  --batch_size 64 \
  --num_workers 2 \
  --epochs 60 \
  --fp32
```

Choose the batch size according to GPU memory. Use `WANDB_MODE=disabled` to disable logging or configure W&B separately for online logging. `python train.py --help` lists all settings. Outputs are written under `runs/`, including `last.pt`, `best_model.pt` selected by validation F1, and `best_model_loss.pt` selected by validation loss.

## Evaluation

```bash
python val.py \
  --checkpoint Model/best_model_loss.pt \
  --val_csv datasets/test.csv \
  --hdf5 datasets/merge.h5 \
  --dataset stead \
  --batch_size 32 \
  --num_workers 2 \
  --det_thresh 0.5 \
  --p_thresh 0.4 \
  --s_thresh 0.35 \
  --time_tol 0.5 \
  --fp32
```

Results and figures are saved under `eval_results/`. For each waveform and phase, the maximum-probability sample is selected when it meets the phase threshold, independently of the detection branch. A pick is correct when the absolute time error is **strictly less than** the tolerance. An out-of-tolerance pick counts as both a false positive and a false negative.

`MAE all` includes every above-threshold prediction with a reference arrival, including predictions outside the tolerance. Missing predictions are excluded and counted separately. `MAE TP` includes only correctly matched picks.

## Optional Triton acceleration

Use `--cfc_backend triton_seq --fp32` for the optional CfC acceleration backend in training or evaluation. The `--fast_kernels` option additionally enables the optimized depthwise and loss implementations. The default is the native backend. CUDA and a compatible Triton installation are required. Verify numerical outputs and benchmark both modes on the target hardware.

## Single-waveform visualization

```bash
python test.py \
  --trace_name YOUR_TRACE_NAME \
  --model_path Model/best_model_loss.pt \
  --csv_path datasets/test.csv \
  --hdf5_path datasets/merge.h5 \
  --dataset_format stead \
  --save_dir inference_results
```

The CSV must contain the chosen `trace_name`. The figure displays the waveform components, reference arrivals, and predicted probability curves. Plotting uses P and S display thresholds of 0.4 and 0.35.

## Citation

Please cite the CDSM-Net manuscript, the processed data repository, and the original STEAD dataset when using this code or data.
