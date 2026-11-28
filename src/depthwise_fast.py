"""Optional FP32 stride-one depthwise Conv1d with first-order gradients."""
import torch 
import torch .nn .functional as F 
import triton 
import triton .language as tl 
from torch .autograd .function import once_differentiable 

@triton .jit 
def _dw (X ,W ,Y ,N :tl .constexpr ,C :tl .constexpr ,L :tl .constexpr ,K :tl .constexpr ,P :tl .constexpr ,REVERSE :tl .constexpr ,B :tl .constexpr ):
 i =tl .program_id (0 )*B +tl .arange (0 ,B );t =i %L ;c =(i //L )%C 
 acc =tl .full ((B ,),0 ,tl .float32 )
 for k in range (K ):
  pos =t +P -k if REVERSE else t +k -P 
  v =tl .load (X +i -t +pos ,(i <N )&(pos >=0 )&(pos <L ),0 )
  w =tl .load (W +c *K +k ,i <N ,0 )
  acc =acc +v *w 
 tl .store (Y +i ,acc ,i <N )

@triton .jit 
def _dw_weight (X ,G ,PART ,BATCH :tl .constexpr ,C :tl .constexpr ,L :tl .constexpr ,K :tl .constexpr ,P :tl .constexpr ,TILE :tl .constexpr ):
 j =tl .program_id (0 )*TILE +tl .arange (0 ,TILE );ck =tl .program_id (1 );c =ck //K ;k =ck %K 
 batch =j //L ;t =j %L ;pos =t +k -P 
 x =tl .load (X +(batch *C +c )*L +pos ,(batch <BATCH )&(pos >=0 )&(pos <L ),0 )
 g =tl .load (G +(batch *C +c )*L +t ,batch <BATCH ,0 )
 tl .store (PART +tl .program_id (0 )*(C *K )+ck ,tl .sum (x *g ,0 ))

class _Depthwise (torch .autograd .Function ):
 @staticmethod 
 def forward (ctx ,x ,w ,padding ):
  x =x .contiguous ();w =w .contiguous ();b ,c ,l =x .shape ;k =w .shape [-1 ]
  y =torch .empty_like (x )
  _dw [(triton .cdiv (x .numel (),256 ),)](x ,w ,y ,x .numel (),c ,l ,k ,padding ,False ,256 ,enable_fp_fusion =False )
  ctx .save_for_backward (x ,w );ctx .padding =padding 
  return y 
 @staticmethod 
 @once_differentiable 
 def backward (ctx ,g ):
  x ,w =ctx .saved_tensors ;g =g .contiguous ();b ,c ,l =x .shape ;k =w .shape [-1 ];dx =dw =None 
  if ctx .needs_input_grad [0 ]:
   dx =torch .empty_like (x )
   _dw [(triton .cdiv (x .numel (),256 ),)](g ,w ,dx ,x .numel (),c ,l ,k ,ctx .padding ,True ,256 ,enable_fp_fusion =False )
  if ctx .needs_input_grad [1 ]:
   tiles =triton .cdiv (b *l ,1024 );partial =x .new_empty ((tiles ,c *k ))
   _dw_weight [(tiles ,c *k )](x ,g ,partial ,b ,c ,l ,k ,ctx .padding ,1024 ,enable_fp_fusion =False )
   dw =partial .sum (0 ).reshape_as (w )
  return dx ,dw ,None 

def depthwise (layer ,x ,backend ):
 if backend =='auto':backend ='triton'if x .shape [-1 ]>=3000 else 'native'
 if backend =='cudnn'and x .is_cuda :
  y =F .conv2d (x .unsqueeze (2 ).contiguous (memory_format =torch .channels_last ),layer .weight .unsqueeze (2 ),layer .bias ,
  stride =(1 ,layer .stride [0 ]),padding =(0 ,layer .padding [0 ]),dilation =(1 ,layer .dilation [0 ]),groups =layer .groups )
  return y .squeeze (2 ).contiguous ()
 if (backend =='triton'and x .is_cuda and x .dtype ==torch .float32 and not torch .is_autocast_enabled ()
 and layer .stride ==(1 ,)and layer .dilation ==(1 ,)and layer .padding [0 ]*2 ==layer .kernel_size [0 ]-1 
 and layer .groups ==x .shape [1 ]and layer .weight .shape [1 ]==1 and layer .bias is None ):
  return _Depthwise .apply (x ,layer .weight ,layer .padding [0 ])
 return layer (x )

def configure_depthwise (model ,backend ='native'):
 from model .model import DSConv1d 
 for module in model .modules ():
  if isinstance (module ,DSConv1d ):module ._depthwise_backend =backend 
 return model 
