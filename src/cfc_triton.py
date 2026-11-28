"""FP32 CfC fusion for the default ncps cell. Original parameters/state_dict unchanged.

Four projections share one GEMM per time step. LeCun activation and CfC gate
have explicit Triton forward/backward kernels. Unsupported modes use ncps.
No persistent packed-weight cache: every forward sees current optimizer weights.
"""
import torch 
import torch .nn .functional as F 
import triton 
import triton .language as tl 
from triton .language .extra .cuda import libdevice 
from torch .autograd .function import once_differentiable 

@triton .jit 
def _lecun_fwd (X ,Y ,T ,N :tl .constexpr ,B :tl .constexpr ):
    i =tl .program_id (0 )*B +tl .arange (0 ,B )
    v =tl .load (X +i ,i <N ,other =0 )
    t =libdevice .tanh (v *0.666 )
    tl .store (T +i ,t ,i <N )
    tl .store (Y +i ,1.7159 *t ,i <N )

@triton .jit 
def _lecun_bwd (G ,T ,DX ,N :tl .constexpr ,B :tl .constexpr ):
    i =tl .program_id (0 )*B +tl .arange (0 ,B )
    g =tl .load (G +i ,i <N ,other =0 );t =tl .load (T +i ,i <N ,other =0 )
    tl .store (DX +i ,((g *1.7159 )*(1 -t *t ))*0.666 ,i <N )

@triton .jit 
def _gate_fwd (Q ,Y ,S ,N :tl .constexpr ,H :tl .constexpr ,B :tl .constexpr ):
    i =tl .program_id (0 )*B +tl .arange (0 ,B );m =i <N 
    row =i //H ;col =i %H ;base =row *(4 *H )+col 
    a =libdevice .tanh (tl .load (Q +base ,m ,other =0 ))
    b =libdevice .tanh (tl .load (Q +base +H ,m ,other =0 ))
    z =tl .load (Q +base +2 *H ,m ,other =0 )+tl .load (Q +base +3 *H ,m ,other =0 )
    s =1. /(1. +libdevice .exp (-z ))
    tl .store (Y +i ,a *(1. -s )+s *b ,m )
    tl .store (S +i ,a ,m );tl .store (S +N +i ,b ,m );tl .store (S +2 *N +i ,s ,m )

@triton .jit 
def _gate_bwd (G ,S ,DQ ,N :tl .constexpr ,H :tl .constexpr ,B :tl .constexpr ):
    i =tl .program_id (0 )*B +tl .arange (0 ,B );m =i <N 
    a =tl .load (S +i ,m ,other =0 );b =tl .load (S +N +i ,m ,other =0 );s =tl .load (S +2 *N +i ,m ,other =0 )
    g =tl .load (G +i ,m ,other =0 );base =(i //H )*(4 *H )+i %H 
    da =(g *(1. -s ))*(1. -a *a );db =(g *s )*(1. -b *b )
    ds =((g *b )-(g *a ))*s *(1. -s )
    tl .store (DQ +base ,da ,m );tl .store (DQ +base +H ,db ,m )
    tl .store (DQ +base +2 *H ,ds ,m );tl .store (DQ +base +3 *H ,ds ,m )

class _LeCun (torch .autograd .Function ):
    @staticmethod 
    def forward (ctx ,x ):
        x =x .contiguous ();y =torch .empty_like (x );t =torch .empty_like (x )
        _lecun_fwd [(triton .cdiv (x .numel (),256 ),)](x ,y ,t ,x .numel (),256 ,enable_fp_fusion =False )
        ctx .save_for_backward (t )
        return y 
    @staticmethod 
    @once_differentiable 
    def backward (ctx ,g ):
        (t ,)=ctx .saved_tensors ;dx =torch .empty_like (t )
        _lecun_bwd [(triton .cdiv (t .numel (),256 ),)](g .contiguous (),t ,dx ,t .numel (),256 ,enable_fp_fusion =False )
        return dx 

class _Gate (torch .autograd .Function ):
    @staticmethod 
    def forward (ctx ,q ):
        q =q .contiguous ();b ,h4 =q .shape ;h =h4 //4 ;n =b *h 
        y =q .new_empty ((b ,h ));s =q .new_empty ((3 ,n ))
        _gate_fwd [(triton .cdiv (n ,256 ),)](q ,y ,s ,n ,h ,256 ,enable_fp_fusion =False )
        ctx .save_for_backward (s );ctx .shape =q .shape 
        return y 
    @staticmethod 
    @once_differentiable 
    def backward (ctx ,g ):
        (s ,)=ctx .saved_tensors ;b ,h4 =ctx .shape ;h =h4 //4 ;n =b *h 
        dq =g .new_empty (ctx .shape )
        _gate_bwd [(triton .cdiv (n ,256 ),)](g .contiguous (),s ,dq ,n ,h ,256 ,enable_fp_fusion =False )
        return dq 

def supported (module ):
    from ncps .torch .cfc_cell import CfCCell ,LeCun 
    c =module .rnn_cell 
    return (isinstance (c ,CfCCell )and c .mode =='default'and c .sparsity_mask is None 
    and c .backbone_layers ==1 and len (c .backbone )==2 
    and isinstance (c .backbone [0 ],torch .nn .Linear )and isinstance (c .backbone [1 ],LeCun )
    and not module .use_mixed and module .batch_first )

def cfc_forward (module ,x ,hx =None ,timespans =None ):
    if (not supported (module )or not x .is_cuda or x .dtype !=torch .float32 
    or torch .is_autocast_enabled ()or x .ndim !=3 or timespans is not None 
    or x .shape [1 ]==0 or module .rnn_cell .ff1 .weight .dtype !=torch .float32 ):
        return module (x ,hx ,timespans )
    c =module .rnn_cell ;b ,t ,_ =x .shape 
    if hx is not None and hx .shape !=(b ,module .state_size ):
        return module (x ,hx ,timespans )
    h =x .new_zeros ((b ,module .state_size ))if hx is None else hx 
    heads =(c .ff1 ,c .ff2 ,c .time_a ,c .time_b )
    w =torch .cat ([v .weight for v in heads ],dim =0 )
    bias =torch .cat ([v .bias for v in heads ],dim =0 )
    outputs =[]
    for i in range (t ):
        z =c .backbone [0 ](torch .cat ((x [:,i ],h ),dim =1 ))
        z =_LeCun .apply (z )
        h =_Gate .apply (F .linear (z ,w ,bias ))
        if module .return_sequences :outputs .append (module .fc (h ))
    return (torch .stack (outputs ,dim =1 )if module .return_sequences else module .fc (h )),h 

def set_cfc_backend (model ,backend ='native'):
    if backend not in ('native','triton'):raise ValueError (backend )
    if backend =='triton':
        for name in ('cfc_fwd','cfc_bwd'):
            if not hasattr (model ,name )or not supported (getattr (model ,name )):
                raise ValueError ('Triton backend supports default CDSM-Net CfC cells only')
    model ._cfc_backend =backend 
    return model 
