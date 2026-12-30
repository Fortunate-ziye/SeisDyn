import argparse
import os
import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from dataset import STEADDataset
from Model.model import SeismicUnetMamba
import sys
import Model as _legacy_model_package
import Model.model as _legacy_model_module

# Published legacy checkpoints were serialized with the lowercase module path.
sys.modules.setdefault('model', _legacy_model_package)
sys.modules.setdefault('model.model', _legacy_model_module)
from utils import autocast_context, configure_precision
from plot import plot_single_panel
from PIL import Image
import io

def plot_trace_local(trace_name, model_path, csv_path, hdf5_path, save_dir='./outputs', device='cuda', dataset_format='stead', precision='fp32'):
    """Run inference and save a visualization for a named waveform."""
    os.makedirs(save_dir, exist_ok=True)
    device = torch.device(device if device == 'cpu' or torch.cuda.is_available() else 'cpu')
    configure_precision(device, precision)
    print(f'[Precision] inference={precision}, device={device}')
    print(f'🔍 正在查找 Trace: {trace_name}')
    df = pd.read_csv(csv_path)
    if 'trace_name' not in df.columns:
        raise ValueError(f"CSV 文件 {csv_path} 中没有找到 'trace_name' 列！")
    match_rows = df[df['trace_name'] == trace_name]
    if len(match_rows) == 0:
        print(f'❌ 未在 {csv_path} 中找到 {trace_name}')
        return
    dataset_idx = match_rows.index[0]
    print('📦 正在加载数据集 (仅初始化)...')
    dataset = STEADDataset(metadata_path=csv_path, hdf5_path=hdf5_path, label_type='gaussian', dataset_format=dataset_format)
    waveform_tensor, target_tensor = dataset[dataset_idx]
    print(f'🧠 正在加载模型: {model_path}')
    obj = torch.load(model_path, map_location=device, weights_only=False)
    if isinstance(obj, torch.nn.Module):
        model = obj
    elif isinstance(obj, dict):
        model = SeismicUnetMamba()
        model.load_state_dict(obj.get('model_state_dict', obj))
    else:
        raise TypeError('Unsupported checkpoint format')
    model.to(device).float().eval()
    print('⚙️ 正在进行推理...')
    with torch.no_grad():
        waveforms_batch = waveform_tensor.unsqueeze(0).to(device)
        mean = waveforms_batch.mean(dim=2, keepdim=True)
        std = waveforms_batch.std(dim=2, keepdim=True)
        waveforms_batch = (waveforms_batch - mean) / (std + 1e-06)
        with autocast_context(device, precision):
            logits = model(waveforms_batch)
            if isinstance(logits, dict):
                final_logits = torch.cat([logits['det'], logits['p'], logits['s']], dim=1)
            else:
                final_logits = logits
        probs = torch.sigmoid(final_logits).squeeze(0).float().cpu().numpy()
    waveform_np = waveform_tensor.numpy()
    target_np = target_tensor.numpy()
    print('🎨 正在生成图像...')
    wandb_img = plot_single_panel(waveform=waveform_np, target=target_np, pred_prob=probs, title_suffix=f'Trace: {trace_name}', sample_rate=dataset.sr, plot_mode='time', clean_mode=False)
    image_obj = wandb_img.image
    save_path = os.path.join(save_dir, f"{trace_name.replace('.', '_')}_result.png")
    image_obj.save(save_path)
    print(f'✅ 绘图完成！已保存至: {save_path}')
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run CDSM-Net inference for one waveform trace.')
    parser.add_argument('--trace_name', default='20050502T184221.IV.MNS..EH')
    parser.add_argument('--model_path', help='Override the bundled checkpoint for the selected dataset')
    parser.add_argument('--csv_path', default='datasets/test.csv')
    parser.add_argument('--hdf5_path', default='datasets/processed_merge.h5')
    parser.add_argument('--save_dir', default='./inference_results')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--dataset_format', default='stead', choices=['stead', 'instance'])
    precision_group = parser.add_mutually_exclusive_group()
    precision_group.add_argument('--precision', choices=['bf16', 'fp32'], default='fp32', help='推理精度')
    precision_group.add_argument('--fp32', dest='precision', action='store_const', const='fp32', help='使用 FP32 推理')
    args = parser.parse_args()
    if args.model_path is None:
        args.model_path = f'Model/{args.dataset_format}_best_model_loss.pt'
    plot_trace_local(**vars(args))
