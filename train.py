import os
_legacy_proxy_urls = {f'{scheme}://host.docker.internal:7897' for scheme in ('http', 'https', 'socks5', 'socks5h', 'socks4', 'socks4a')}
_removed_proxy_variables = []
for _proxy_name in ('http_proxy', 'https_proxy', 'all_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY'):
    if os.environ.get(_proxy_name, '').lower().rstrip('/') in _legacy_proxy_urls:
        os.environ.pop(_proxy_name, None)
        _removed_proxy_variables.append(_proxy_name)
if _removed_proxy_variables:
    print('[Network] Removed obsolete container proxy: ' + ', '.join(_removed_proxy_variables), flush=True)
import argparse
import h5py
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import wandb
from datetime import datetime
import json
from pathlib import Path
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from loss import Loss
from utils import setup_seed, configure_precision
from dataset import STEADDataset
from Model.model import SeismicUnetMamba
from augmentation import SeismicAugmentor
from engine import train_epoch, validate
import numpy as np

class SEWeightMonitor:

    def __init__(self, model):
        self.recorded_weights = {}
        self.hooks = []
        for name, module in model.named_modules():
            if '.se.' in name or '.spatial.' in name:
                self.hooks.append(module.register_forward_hook(self._make_hook(name)))
                self.recorded_weights[name] = np.array([])

    def _make_hook(self, name):

        def hook(module, input, output):
            if self.recorded_weights[name] is not None:
                self.recorded_weights[name] = output.detach().float().flatten()
        return hook

    def log_to_wandb(self, epoch):
        """Log attention-weight distributions to Weights & Biases."""
        log_dict = {}
        for name, weights in self.recorded_weights.items():
            if len(weights) > 0:
                log_dict[f'se_distribution/{name}'] = wandb.Histogram(weights.cpu().numpy() if torch.is_tensor(weights) else weights)
        if log_dict:
            wandb.log(log_dict, step=epoch)

    def remove_hooks(self):
        for h in self.hooks:
            h.remove()

def main():
    parser = argparse.ArgumentParser(description='STEAD Seismic Phase Picking')
    parser.add_argument('--train_csv', type=str, default='datasets/train.csv', help='[路径] 训练集元数据 CSV 文件路径')
    parser.add_argument('--val_csv', type=str, default='datasets/val.csv', help='[路径] 验证集元数据 CSV 文件路径')
    parser.add_argument('--hdf5', type=str, default='datasets/processed_merge.h5', help='[路径] 波形数据 HDF5 文件路径')
    parser.add_argument('--save_path', type=str, default=None, help='[路径] 模型和日志保存根目录 (默认当前目录)')
    parser.add_argument('--project_name', type=str, default='STEAD-CfC-Picking', help='[WandB] 项目名称')
    parser.add_argument('--batch_size', type=int, default=256, help='[训练] 批次大小')
    parser.add_argument('--base_lr', type=float, default=0.0015, help='[训练] 基准学习率')
    parser.add_argument('--weight_decay', type=float, default=5e-06, help='[训练] 权重衰减系数')
    parser.add_argument('--epochs', type=int, default=60, help='[训练] 总训练轮数')
    parser.add_argument('--num_workers', type=int, default=10, help='[系统] 数据加载进程数')
    parser.add_argument('--warmup_epochs', type=int, default=5, help='[训练] 预热轮数 (Warmup)')
    parser.add_argument('--patience', type=int, default=10, help='[训练] 早停耐心值 (Patience)')
    parser.add_argument('--seed', type=int, default=42, help='[系统] 随机种子 ')
    parser.add_argument('--save_freq', type=int, default=10, help='[保存] 定期保存模型的间隔轮数 (0 表示不开启定期保存)')
    parser.add_argument('--dropout', type=float, default=0, help='[训练] Dropout 概率')
    parser.add_argument('--p_stack', type=float, default=0.6, help='[增强] 叠加次级地震事件的概率')
    parser.add_argument('--p_noise', type=float, default=0.6, help='[增强] 添加高斯噪声的概率')
    parser.add_argument('--p_shift', type=float, default=0.99, help='[增强] 时间循环平移的概率')
    parser.add_argument('--p_gap', type=float, default=0.2, help='[增强] 随机挖空信号的概率')
    parser.add_argument('--p_drop', type=float, default=0.3, help='[增强] 随机丢弃通道的概率')
    parser.add_argument('--max_shift', type=int, default=1000, help='[增强] 最大平移采样点数')
    parser.add_argument('--max_gap_size', type=int, default=1000, help='[增强] 最大挖空片段长度')
    parser.add_argument('--snr_min', type=float, default=1.0, help='[增强] 注入噪声的最小信噪比')
    parser.add_argument('--snr_max', type=float, default=20.0, help='[增强] 注入噪声的最大信噪比')
    parser.add_argument('--resume', type=str, default='', help='[恢复] 检查点路径 (例如 runs/xxx/last.pt)')
    parser.add_argument('--dataset', type=str.lower, default='stead', choices=['stead', 'instance'], help='Processed dataset format')
    parser.add_argument('--freq', type=float, default=None, help='[数据] 采样率 Hz；默认跟随数据集')
    parser.add_argument('--plot_mode', type=str, default='time', choices=['time', 'frequency', 'time_frequency'], help='[绘图] WandB 可视化模式')
    parser.add_argument('--label_type', type=str, default='gaussian', choices=['gaussian', 'triangular', 'box'], help='[标签] 标签生成模式')
    parser.add_argument('--Plabel_width', type=int, default=10, help='[标签] P标签宽度 (采样点数)')
    parser.add_argument('--Slabel_width', type=int, default=40, help='[标签] S标签宽度 (采样点数)')
    parser.add_argument('--det_thresh', type=float, default=0.5, help='[验证] 检测阈值')
    parser.add_argument('--p_thresh', type=float, default=0.4, help='[验证] P波拾取阈值')
    parser.add_argument('--s_thresh', type=float, default=0.35, help='[验证] S波拾取阈值')
    parser.add_argument('--time_tol', type=float, default=0.5, help='验证拾取匹配容差（秒），用于 P/S 指标和最佳 F1 模型选择')
    precision_group = parser.add_mutually_exclusive_group()
    precision_group.add_argument('--precision', '--train_precision', dest='precision', choices=['bf16', 'fp32'], default='fp32', help='训练及验证精度；默认 fp32')
    precision_group.add_argument('--fp32', dest='precision', action='store_const', const='fp32', help='训练及验证使用 FP32')
    parser.add_argument('--val_precision', choices=['bf16', 'fp32'], default=None, help='兼容旧命令；必须与训练精度一致')
    parser.add_argument('--cfc_backend', '--cfc-backend', choices=['native', 'triton', 'triton_seq'], default='native', help='CfC execution backend; Triton currently requires CUDA FP32')
    parser.add_argument('--fast_kernels', action='store_true', help='Use verified FP32 CfC sequence, long depthwise and compiled loss kernels')
    parser.add_argument('--checkpoint_decoders', action='store_true', help='Recompute decoder activations during backward to reduce GPU memory')
    args = parser.parse_args()
    if args.fast_kernels:
        if args.cfc_backend not in ('native', 'triton_seq'):
            parser.error('--fast_kernels selects triton_seq; omit the conflicting --cfc_backend')
        args.cfc_backend = 'triton_seq'
    if args.cfc_backend != 'native' and args.precision != 'fp32':
        parser.error('--cfc_backend triton requires --fp32')
    if args.val_precision is not None and args.val_precision != args.precision:
        parser.error('--val_precision 必须与训练精度一致')
    args.val_precision = args.precision
    print(f'[Precision] train={args.precision}, validation={args.val_precision}')
    dataset_freq = 100.0
    if not 0 < dataset_freq < float('inf'):
        parser.error('数据集采样率必须是有限正数')
    if args.freq is not None and args.freq != dataset_freq:
        parser.error(f'--freq={args.freq} 与数据集采样率 {dataset_freq} Hz 不一致')
    args.freq = dataset_freq
    if not 0 <= args.time_tol < float('inf'):
        parser.error('--time_tol 必须是有限非负秒数')
    print(f'[Validation] Picking tolerance: {args.time_tol:g} s')
    REF_BATCH_SIZE = 512
    scaled_lr = args.base_lr * (args.batch_size / REF_BATCH_SIZE)
    print('\n' + '=' * 40)
    print('⚖️  Auto Learning Rate Scaling')
    print('=' * 40)
    print(f'   Reference BS : {REF_BATCH_SIZE}')
    print(f'   Reference LR : {args.base_lr:.2e}')
    print('-' * 20)
    print(f'   Current BS   : {args.batch_size}')
    print(f'   Actual LR    : {scaled_lr:.2e}  <-- Will use this!')
    print('=' * 40 + '\n')
    configure_precision('cuda', args.precision)
    torch.backends.cudnn.benchmark = True
    FILE = Path(__file__).resolve()
    ROOT = FILE.parents[0]
    if not args.save_path:
        args.save_path = str(ROOT)
    start_epoch = 0
    best_f1 = 0.0
    min_val_loss = float('inf')
    wandb_id = None
    if args.resume and os.path.isfile(args.resume):
        temp = torch.load(args.resume, map_location='cpu')
        run_dir = os.path.dirname(args.resume)
        wandb_id = temp.get('wandb_id', None)
        print(f'[Info] ♻️ Resuming from: {run_dir}')
        del temp
    else:
        current_time = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
        run_dir = os.path.join(args.save_path, 'runs', f'{current_time}_{args.project_name}')
        os.makedirs(run_dir, exist_ok=True)
        print(f'[Info] 🆕 New run created at: {run_dir}')
    config_dict = vars(args)
    config_dict['scaled_lr'] = scaled_lr
    with open(os.path.join(run_dir, 'config.json'), 'w') as f:
        json.dump(config_dict, f, indent=4)
    if wandb_id is None:
        wandb_id = wandb.util.generate_id()
    wandb.init(project=args.project_name, name=f'{os.path.basename(run_dir)}', config=config_dict, id=wandb_id, resume='allow', dir=run_dir)
    setup_seed(args.seed)
    device = torch.device('cuda')
    print('Loading datasets...')
    train_ds = STEADDataset(args.train_csv, args.hdf5, label_type=args.label_type, transform=None, Plabel_width=args.Plabel_width, Slabel_width=args.Slabel_width, dataset_format=args.dataset)
    val_ds = STEADDataset(args.val_csv, args.hdf5, label_type=args.label_type, transform=None, Plabel_width=args.Plabel_width, Slabel_width=args.Slabel_width, dataset_format=args.dataset)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True, persistent_workers=True, prefetch_factor=3)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True, persistent_workers=True, prefetch_factor=2)
    model = SeismicUnetMamba(dropout=args.dropout).to(device)
    model = model.to(memory_format=torch.channels_last)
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
    se_monitor = SEWeightMonitor(model)
    print(f'🔍 Registered hooks for {len(se_monitor.hooks)} SEBlocks to monitor Sigmoid saturation.')
    total_params = sum((p.numel() for p in model.parameters()))
    param_size_mb = total_params * 4 / 1024 ** 2
    print('\n' + '=' * 40)
    print(f'Model Summary: {model.__class__.__name__}')
    print(f'Total Params : {total_params / 1000000.0:.2f} M')
    print(f'Model Size   : {param_size_mb:.2f} MB')
    print('=' * 40 + '\n')
    with open(os.path.join(run_dir, 'model_arch.txt'), 'w') as f:
        f.write(str(model))
    wandb.save(os.path.join(run_dir, 'model_arch.txt'), base_path=run_dir)
    augmentor = SeismicAugmentor(p_stack=args.p_stack, p_noise=args.p_noise, p_shift=args.p_shift, p_gap=args.p_gap, p_drop=args.p_drop, max_shift=args.max_shift, max_gap_size=args.max_gap_size, snr_min=args.snr_min, snr_max=args.snr_max).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=scaled_lr, weight_decay=args.weight_decay, fused=True)
    if args.fast_kernels:
        from src.loss_fast import FastLoss
        criterion = FastLoss(task_weights=[0.05, 0.4, 0.55]).to(device)
    else:
        criterion = Loss(task_weights=[0.05, 0.4, 0.55]).to(device)
    warmup_scheduler = LinearLR(optimizer, start_factor=0.01, end_factor=1.0, total_iters=args.warmup_epochs)
    main_scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs - args.warmup_epochs, eta_min=1e-06)
    scheduler = SequentialLR(optimizer, schedulers=[warmup_scheduler, main_scheduler], milestones=[args.warmup_epochs])
    if args.resume and os.path.isfile(args.resume):
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt['model_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        start_epoch = ckpt['epoch']
        best_f1 = ckpt.get('best_f1', 0.0)
        if ckpt.get('time_tol', 0.5) != args.time_tol:
            best_f1 = 0.0
            print('[Info] Validation tolerance changed; reset historical best F1 comparator.')
        print(f'✅ Resumed from Epoch {start_epoch}, Best F1: {best_f1:.4f}', flush=True)
    print(f'\n🚀 Start Training... (Actual LR={scaled_lr:.2e})\n', flush=True)
    no_improve_cnt = 0
    for epoch in range(start_epoch, args.epochs):
        curr_epoch = epoch + 1
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device, curr_epoch, augmentor=augmentor, precision=args.precision)
        val_loss, metrics, _ = validate(model, val_loader, criterion, device, augmentor=augmentor, freq=args.freq, det_thresh=args.det_thresh, p_thresh=args.p_thresh, s_thresh=args.s_thresh, time_tol=args.time_tol, precision=args.val_precision)
        avg_f1 = (metrics['p_f1'] + metrics['s_f1']) / 2
        d_acc = metrics.get('d_acc', 0.0)
        d_pre, d_rec = (metrics.get('d_precision', 0.0), metrics.get('d_recall', 0.0))
        d_f1 = metrics.get('d_f1', 0.0)
        p_pre, p_rec = (metrics.get('p_precision', 0.0), metrics.get('p_recall', 0.0))
        s_pre, s_rec = (metrics.get('s_precision', 0.0), metrics.get('s_recall', 0.0))
        W_METRIC, W_VAL, W_DESC = (12, 12, 28)
        SEP_METRIC, SEP_VAL, SEP_DESC = ('-' * W_METRIC, '-' * W_VAL, '-' * W_DESC)
        H_LINE = '+' + SEP_METRIC + '+' + SEP_VAL + '+' + SEP_VAL + '+' + SEP_VAL + '+' + SEP_DESC + '+'
        print(f'\n[Epoch {curr_epoch:03d}/{args.epochs:03d}] Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Avg F1: {avg_f1:.4f}')
        print(H_LINE)
        print(f"|{'Metric':^{W_METRIC}}|{'Detection':^{W_VAL}}|{'P-Wave':^{W_VAL}}|{'S-Wave':^{W_VAL}}|{'Description':^{W_DESC}}|")
        print(H_LINE)
        print(f"|{'Accuracy':<{W_METRIC}}|{d_acc:<{W_VAL}.4f}|{metrics['p_acc']:<{W_VAL}.4f}|{metrics['s_acc']:<{W_VAL}.4f}|{' (TP + TN) / Total':<{W_DESC}}|")
        print(f"|{'Precision':<{W_METRIC}}|{d_pre:<{W_VAL}.4f}|{p_pre:<{W_VAL}.4f}|{s_pre:<{W_VAL}.4f}|{' TP / (TP + FP)':<{W_DESC}}|")
        print(f"|{'Recall':<{W_METRIC}}|{d_rec:<{W_VAL}.4f}|{p_rec:<{W_VAL}.4f}|{s_rec:<{W_VAL}.4f}|{' TP / (TP + FN)':<{W_DESC}}|")
        print(f"|{'F1-Score':<{W_METRIC}}|{d_f1:<{W_VAL}.4f}|{metrics['p_f1']:<{W_VAL}.4f}|{metrics['s_f1']:<{W_VAL}.4f}|{' Harmonic Mean':<{W_DESC}}|")
        print(f"|{'MAE TP (s)':<{W_METRIC}}|{'N/A':<{W_VAL}}|{metrics.get('p_mae', 0):<{W_VAL}.4f}|{metrics.get('s_mae', 0):<{W_VAL}.4f}|{' Matched picks only':<{W_DESC}}|")
        print(f"|{'MAE all (s)':<{W_METRIC}}|{'N/A':<{W_VAL}}|{metrics['p_all_pred_mae']:<{W_VAL}.4f}|{metrics['s_all_pred_mae']:<{W_VAL}.4f}|{' All valid predictions':<{W_DESC}}|")
        print(H_LINE + '\n')
        print(f"Global-max phase picks | tolerance < {metrics['time_tol']:g}s | P TP/FP/FN={metrics['p_tp']}/{metrics['p_fp']}/{metrics['p_fn']} matched={metrics['p_matched_count']} | S TP/FP/FN={metrics['s_tp']}/{metrics['s_fp']}/{metrics['s_fn']} matched={metrics['s_matched_count']}")
        wandb.log({'train_loss': train_loss, 'val_loss': val_loss, 'epoch': curr_epoch, 'avg_f1': avg_f1, 'metrics/p_f1': metrics['p_f1'], 'metrics/p_pre': p_pre, 'metrics/p_rec': p_rec, 'metrics/p_mae': metrics.get('p_mae', 0.0), 'metrics/s_f1': metrics['s_f1'], 'metrics/s_pre': s_pre, 'metrics/s_rec': s_rec, 'metrics/s_mae': metrics.get('s_mae', 0.0), 'val_d_loss': metrics.get('avg_d_loss', 0), 'val_p_loss': metrics.get('avg_p_loss', 0), 'val_s_loss': metrics.get('avg_s_loss', 0), 'lr': optimizer.param_groups[0]['lr']})
        scheduler.step()
        se_monitor.log_to_wandb(curr_epoch)
        se_monitor.remove_hooks()
        ckpt = {'time_tol': args.time_tol, 'epoch': curr_epoch, 'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict(), 'scheduler_state_dict': scheduler.state_dict(), 'best_f1': best_f1, 'wandb_id': wandb_id}
        torch.save(ckpt, os.path.join(run_dir, 'last.pt'))
        if args.save_freq > 0 and curr_epoch % args.save_freq == 0:
            periodic_path = os.path.join(run_dir, f'epoch_{curr_epoch}.pt')
            torch.save(ckpt, periodic_path)
            print(f'💾 Periodic Checkpoint saved to: {periodic_path}')
        if avg_f1 > best_f1:
            best_f1 = avg_f1
            no_improve_cnt = 0
            best_f1_path = os.path.join(run_dir, 'best_model.pt')
            wandb.run.summary['best_avg_f1'] = best_f1
            wandb.run.summary['best_epoch'] = curr_epoch
            for k, v in metrics.items():
                wandb.run.summary[f'best/{k}'] = v
            torch.save(model, best_f1_path)
            print(f'🏆 New Best Model Saved to: {best_f1_path} (F1: {best_f1:.4f})')
        if val_loss < min_val_loss:
            min_val_loss = val_loss
            best_loss_path = os.path.join(run_dir, 'best_model_loss.pt')
            torch.save(model, best_loss_path)
            no_improve_cnt = 0
            print(f'📉 New Best Loss Model Saved to: {best_loss_path} (Loss: {min_val_loss:.4f})')
        else:
            no_improve_cnt += 1
        if no_improve_cnt >= args.patience:
            print(f'\n⏹️ Early stopping triggered at epoch {curr_epoch} (Best Val Loss: {min_val_loss:.4f})')
            break
    wandb.finish()
if __name__ == '__main__':
    main()
