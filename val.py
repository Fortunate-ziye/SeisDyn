import argparse
import json
import torch
import os
from torch.utils.data import DataLoader
from datetime import datetime
from dataset import STEADDataset
from Model.model import SeismicUnetMamba
import sys
import Model as _legacy_model_package
import Model.model as _legacy_model_module

# Published legacy checkpoints were serialized with the lowercase module path.
sys.modules.setdefault('model', _legacy_model_package)
sys.modules.setdefault('model.model', _legacy_model_module)
from loss import Loss
from engine import validate
from plot import plot_error_distribution, plot_event_level_confusion_matrix

def resolve_time_tol(checkpoint_path, override=None):
    """Use CLI override, then training config beside checkpoint, then legacy 0.5 s."""
    value = override
    config_path = os.path.join(os.path.dirname(os.path.abspath(checkpoint_path)), 'config.json')
    if value is None:
        if os.path.isfile(config_path):
            with open(config_path, encoding='utf-8') as f:
                value = json.load(f).get('time_tol', 0.5)
        else:
            value = 0.5
    value = float(value)
    if not 0 <= value < float('inf'):
        raise ValueError('time_tol must be finite and nonnegative, in seconds')
    return value

def main():
    parser = argparse.ArgumentParser(description='STEAD Evaluation & Plotting Script')
    parser.add_argument('--checkpoint', help='Override the bundled checkpoint for the selected dataset')
    parser.add_argument('--val_csv', type=str, default='datasets/test.csv')
    parser.add_argument('--hdf5', type=str, default='datasets/merge.h5')
    parser.add_argument('--dataset', type=str, default='stead', choices=['stead', 'instance'], help='Processed dataset format')
    parser.add_argument('--batch_size', type=int, default=32, help='evaluation batch size')
    parser.add_argument('--num_workers', type=int, default=2)
    parser.add_argument('--device', type=str, default='cuda')
    precision_group = parser.add_mutually_exclusive_group()
    precision_group.add_argument('--precision', type=str, default='fp32', choices=['fp32', 'bf16', 'fp16'], help='Inference precision used for final evaluation.')
    precision_group.add_argument('--fp32', dest='precision', action='store_const', const='fp32', help='Use FP32 for evaluation.')
    parser.add_argument('--save_dir', type=str, default='./eval_results')
    parser.add_argument('--figure_dpi', type=int, default=600)
    parser.add_argument('--Plabel_width', type=int, default=10, help='P标签宽度')
    parser.add_argument('--Slabel_width', type=int, default=40, help='S标签宽度')
    parser.add_argument('--label_type', type=str, default='gaussian')
    parser.add_argument('--det_thresh', type=float, default=0.5)
    parser.add_argument('--p_thresh', type=float, default=0.4)
    parser.add_argument('--s_thresh', type=float, default=0.35)
    parser.add_argument('--time_tol', type=float, default=None, help='拾取容差（秒）；默认读取权重旁 config.json，否则使用 0.5')
    parser.add_argument('--freq', type=float, default=None, help='采样率 Hz；默认跟随数据集')
    parser.add_argument('--cfc_backend', '--cfc-backend', choices=['native', 'triton', 'triton_seq'], default='native', help='CfC execution backend; Triton currently requires CUDA FP32')
    parser.add_argument('--fast_kernels', action='store_true', help='Use verified FP32 CfC sequence, long depthwise and compiled loss kernels')
    parser.add_argument('--checkpoint_decoders', action='store_true', help='Recompute decoder activations during backward to reduce GPU memory')
    args = parser.parse_args()
    if args.checkpoint is None:
        args.checkpoint = f'Model/{args.dataset}_best_model_loss.pt'
    if args.fast_kernels:
        if args.cfc_backend not in ('native', 'triton_seq'):
            parser.error('--fast_kernels selects triton_seq; omit the conflicting --cfc_backend')
        args.cfc_backend = 'triton_seq'
    if args.cfc_backend != 'native' and args.precision != 'fp32':
        parser.error('--cfc_backend triton requires --fp32')
    args.time_tol = resolve_time_tol(args.checkpoint, args.time_tol)
    print(f'[Evaluation] Picking tolerance: {args.time_tol:g} s')
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f'[Config] checkpoint={os.path.abspath(args.checkpoint)} | csv={os.path.abspath(args.val_csv)} | det_thresh={args.det_thresh:.6f} | batch_size={args.batch_size} | precision={args.precision}')
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_path = os.path.join(args.save_dir, f'eval_{timestamp}')
    os.makedirs(output_path, exist_ok=True)
    print(f'\n[Info] 📁 评估结果将保存至: {output_path}')
    val_ds = STEADDataset(args.val_csv, args.hdf5, label_type=args.label_type, Plabel_width=args.Plabel_width, Slabel_width=args.Slabel_width, dataset_format=args.dataset)
    dataset_freq = val_ds.sr
    if args.freq is not None and args.freq != dataset_freq:
        raise ValueError(f'--freq={args.freq} disagrees with dataset sampling rate {dataset_freq} Hz')
    args.freq = dataset_freq
    print(f'[Evaluation] Sampling rate: {args.freq:g} Hz | Trace length: {val_ds.trace_len}')
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    print(f'[Info] Loading model from {args.checkpoint} ...')
    try:
        loaded_obj = torch.load(args.checkpoint, map_location=device, weights_only=False)
        if isinstance(loaded_obj, torch.nn.Module):
            model = loaded_obj
            print('✅ Detected Full Model Object. Loaded successfully.')
        elif isinstance(loaded_obj, dict):
            model = SeismicUnetMamba()
            state_dict = loaded_obj.get('model_state_dict', loaded_obj)
            model.load_state_dict(state_dict)
            print('✅ Detected State Dict/Checkpoint. Loaded successfully.')
        else:
            model = loaded_obj
    except Exception as e:
        print(f'❌ Failed to load model: {e}')
        return
    model.to(device).float().eval()
    from src.cfc_backend import configure_cfc_backend
    configure_cfc_backend(model, args.cfc_backend, args.precision)
    model._checkpoint_decoders = args.checkpoint_decoders
    if args.fast_kernels:
        from src.depthwise_fast import configure_depthwise
        configure_depthwise(model, 'auto')
    else:
        for module in model.modules():
            if hasattr(module, '_depthwise_backend'):
                module._depthwise_backend = 'native'
    if args.fast_kernels:
        from src.loss_fast import FastLoss
        criterion = FastLoss(task_weights=[0.05, 0.4, 0.55] if args.dataset == 'instance' else [0.05, 0.25, 0.7]).to(device)
    else:
        criterion = Loss(task_weights=[0.05, 0.4, 0.55] if args.dataset == 'instance' else [0.05, 0.25, 0.7]).to(device)
    print('\n🚀 Starting Inference...')
    validate_kwargs = dict(model=model, loader=val_loader, criterion=criterion, device=device, freq=args.freq, det_thresh=args.det_thresh, p_thresh=args.p_thresh, s_thresh=args.s_thresh, time_tol=args.time_tol, precision=args.precision)
    val_loss, metrics, extra_data = validate(**validate_kwargs)
    res_p, res_s, d_true, d_pred = extra_data
    print('\n🎨 Saving Visualizations...')
    dist_wandb = plot_error_distribution(res_p, res_s, metrics, save_prefix=os.path.join(output_path, 'evaluation_error_dist'), raster_dpi=args.figure_dpi)
    dist_wandb.image.save(os.path.join(output_path, 'evaluation_error_dist.png'))
    cm_wandb = plot_event_level_confusion_matrix(d_true, d_pred, save_prefix=os.path.join(output_path, 'evaluation_confusion_matrix'), raster_dpi=args.figure_dpi)
    cm_wandb.image.save(os.path.join(output_path, 'evaluation_confusion_matrix.png'))
    avg_f1 = (metrics['p_f1'] + metrics['s_f1']) / 2
    W_METRIC, W_VAL, W_DESC = (12, 12, 28)
    SEP_METRIC, SEP_VAL, SEP_DESC = ('-' * W_METRIC, '-' * W_VAL, '-' * W_DESC)
    H_LINE = '+' + SEP_METRIC + '+' + SEP_VAL + '+' + SEP_VAL + '+' + SEP_VAL + '+' + SEP_DESC + '+'
    table_lines = [f'\n[Evaluation Result] Val Loss: {val_loss:.4f} | Avg F1: {avg_f1:.4f}', H_LINE, f"|{'Metric':^{W_METRIC}}|{'Detection':^{W_VAL}}|{'P-Wave':^{W_VAL}}|{'S-Wave':^{W_VAL}}|{'Description':^{W_DESC}}|", H_LINE, f"|{'Accuracy':<{W_METRIC}}|{metrics.get('d_acc', 0):<{W_VAL}.4f}|{metrics['p_acc']:<{W_VAL}.4f}|{metrics['s_acc']:<{W_VAL}.4f}|{' Detection/phase presence':<{W_DESC}}|", f"|{'Precision':<{W_METRIC}}|{metrics.get('d_precision', 0):<{W_VAL}.4f}|{metrics['p_precision']:<{W_VAL}.4f}|{metrics['s_precision']:<{W_VAL}.4f}|{' TP / (TP + FP)':<{W_DESC}}|", f"|{'Recall':<{W_METRIC}}|{metrics.get('d_recall', 0):<{W_VAL}.4f}|{metrics['p_recall']:<{W_VAL}.4f}|{metrics['s_recall']:<{W_VAL}.4f}|{' TP / (TP + FN)':<{W_DESC}}|", f"|{'F1-Score':<{W_METRIC}}|{metrics.get('d_f1', 0):<{W_VAL}.4f}|{metrics['p_f1']:<{W_VAL}.4f}|{metrics['s_f1']:<{W_VAL}.4f}|{' Harmonic Mean':<{W_DESC}}|", f"|{'MAE all (s)':<{W_METRIC}}|{'N/A':<{W_VAL}}|{metrics['p_all_pred_mae']:<{W_VAL}.4f}|{metrics['s_all_pred_mae']:<{W_VAL}.4f}|{' All predictions':<{W_DESC}}|", f"|{'MAE TP (s)':<{W_METRIC}}|{'N/A':<{W_VAL}}|{metrics.get('p_mae', 0):<{W_VAL}.4f}|{metrics.get('s_mae', 0):<{W_VAL}.4f}|{' Matched picks only':<{W_DESC}}|", H_LINE + '\n']
    table_lines.extend([f"Evaluation rule: independent_global_max; detection={metrics['detection_definition']}; picking={metrics['picking_definition']}", f'Thresholds: detection={args.det_thresh:g}, P={args.p_thresh:g}, S={args.s_thresh:g}; strict |error| < {args.time_tol:g}s.', 'All-prediction MAE uses the independent highest phase probability with truth and prediction, regardless of tolerance; missing predictions excluded.', *[f"{phase.upper()}: TP={metrics[f'{phase}_tp']} FP={metrics[f'{phase}_fp']} FN={metrics[f'{phase}_fn']}; truth={metrics[f'{phase}_truth_count']} paired={metrics[f'{phase}_all_pred_count']} outside={metrics[f'{phase}_all_pred_outside_count']} missing={metrics[f'{phase}_truth_without_prediction']}" for phase in ('p', 's')], f'Checkpoint: {os.path.abspath(args.checkpoint)}', f'Dataset CSV: {os.path.abspath(args.val_csv)}', f'Dataset HDF5: {os.path.abspath(args.hdf5)}; dataset format: {args.dataset}; sampling rate: {args.freq:g} Hz'])
    final_report = '\n'.join(table_lines)
    print(final_report)
    with open(os.path.join(output_path, 'metrics_report.txt'), 'w') as f:
        f.write(f'Inference precision: {args.precision}\nPicking tolerance: {args.time_tol:g} s\n' + final_report)
    print(f'✅ 评估完成！文件已保存至: {output_path}')
if __name__ == '__main__':
    main()
