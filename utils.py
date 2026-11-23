"""Reproducibility and precision helpers."""
import os 
import random 
import warnings 
from contextlib import nullcontext 
import numpy as np 
import torch 

def setup_seed (seed =42 ):
    'Set random seeds for reproducibility.'
    random .seed (seed )
    os .environ ['PYTHONHASHSEED']=str (seed )
    np .random .seed (seed )
    torch .manual_seed (seed )
    torch .cuda .manual_seed (seed )
    torch .cuda .manual_seed_all (seed )
    torch .backends .cudnn .deterministic =True 
    torch .backends .cudnn .benchmark =True 
    print (f"[Info] Random seed set to: {seed }")

def configure_precision (device ,precision ):
    """Set TF32 policy once per stage; FP32 disables TF32 and autocast."""
    if precision not in ("fp32","bf16","fp16"):
        raise ValueError (f"Unsupported precision: {precision }")
    device =torch .device (device )
    if device .type =="cuda":
        if precision =="bf16"and not torch .cuda .is_bf16_supported ():
            raise RuntimeError ("The selected CUDA device does not support BF16")
        allow_tf32 =precision !="fp32"
        torch .backends .cuda .matmul .allow_tf32 =allow_tf32 
        torch .backends .cudnn .allow_tf32 =allow_tf32 
    elif precision !="fp32":
        warnings .warn (f"{precision } autocast is unavailable for {device }; using FP32 on CPU",RuntimeWarning ,stacklevel =2 )

def autocast_context (device ,precision ):
    device =torch .device (device )
    if precision not in ("fp32","bf16","fp16"):
        raise ValueError (f"Unsupported precision: {precision }")
    if device .type !="cuda"or precision =="fp32":
        return nullcontext ()
    dtype =torch .bfloat16 if precision =="bf16"else torch .float16 
    return torch .amp .autocast ("cuda",dtype =dtype )
