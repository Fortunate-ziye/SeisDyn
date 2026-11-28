"""FP32 CfC sequence fusion. One autograd node, batched weight gradients.
The optional IEEE-FP32 backbone kernel also fuses GEMM, bias and LeCun.
"""
import torch 
import triton 
import triton .language as tl 
from triton .language .extra .cuda import libdevice 
from torch .autograd .function import once_differentiable 
from .cfc_triton import supported ,_lecun_fwd ,_lecun_bwd ,_gate_fwd 

@triton .jit 
def _backbone (C ,W ,BIAS ,Z ,T ,M :tl .constexpr ,N :tl .constexpr ,K :tl .constexpr ,
BM :tl .constexpr =16 ,BN :tl .constexpr =32 ,BK :tl .constexpr =32 ):
    mi =tl .program_id (0 )*BM +tl .arange (0 ,BM )
    ni =tl .program_id (1 )*BN +tl .arange (0 ,BN )
    ki =tl .arange (0 ,BK )
    acc =tl .full ((BM ,BN ),0 ,tl .float32 )
    for step in range (tl .cdiv (K ,BK )):
        kk =step *BK +ki 
        a =tl .load (C +mi [:,None ]*K +kk [None ,:],(mi [:,None ]<M )&(kk [None ,:]<K ),0 )
        b =tl .load (W +ni [None ,:]*K +kk [:,None ],(ni [None ,:]<N )&(kk [:,None ]<K ),0 )
        acc +=tl .dot (a ,b ,input_precision ='ieee')
    acc +=tl .load (BIAS +ni ,ni <N ,0 )[None ,:]
    v =libdevice .tanh (.666 *acc )
    mask =(mi [:,None ]<M )&(ni [None ,:]<N )
    tl .store (T +mi [:,None ]*N +ni [None ,:],v ,mask )
    tl .store (Z +mi [:,None ]*N +ni [None ,:],1.7159 *v ,mask )

@triton .jit 
def _gate_recur_bwd (G ,DH ,S ,DQ ,N :tl .constexpr ,H :tl .constexpr ,HS :tl .constexpr ,B :tl .constexpr ):
    i =tl .program_id (0 )*B +tl .arange (0 ,B );m =i <N 
    a =tl .load (S +i ,m ,0 );b =tl .load (S +N +i ,m ,0 );s =tl .load (S +2 *N +i ,m ,0 )
    g =tl .load (G +i ,m ,0 )+tl .load (DH +(i //H )*HS +i %H ,m ,0 )
    base =(i //H )*(4 *H )+i %H 
    da =(g *(1. -s ))*(1. -a *a );db =(g *s )*(1. -b *b )
    ds =((g *b )-(g *a ))*s *(1. -s )
    tl .store (DQ +base ,da ,m );tl .store (DQ +base +H ,db ,m )
    tl .store (DQ +base +2 *H ,ds ,m );tl .store (DQ +base +3 *H ,ds ,m )

class _Sequence (torch .autograd .Function ):
    @staticmethod 
    def forward (ctx ,x ,h ,wb ,bb ,w ,bias ,fused_mm ):
        b ,t ,ins =x .shape ;hidden =h .shape [1 ];k =wb .shape [0 ];d =ins +hidden 
        xt =x .transpose (0 ,1 ).contiguous ()
        y =x .new_empty ((t ,b ,hidden ));c =x .new_empty ((t ,b ,d ))
        z =x .new_empty ((t ,b ,k ));tanh =x .new_empty ((t ,b ,k ));s =x .new_empty ((t ,3 ,b *hidden ))
        pre =x .new_empty ((b ,k ));q =x .new_empty ((b ,4 *hidden ))
        for i in range (t ):
            torch .cat ((xt [i ],h ),dim =1 ,out =c [i ])
            if fused_mm :
                _backbone [(triton .cdiv (b ,16 ),triton .cdiv (k ,32 ))](c [i ],wb ,bb ,z [i ],tanh [i ],b ,k ,d ,enable_fp_fusion =False )
            else :
                torch .addmm (bb ,c [i ],wb .t (),out =pre )
                _lecun_fwd [(triton .cdiv (b *k ,256 ),)](pre ,z [i ],tanh [i ],b *k ,256 ,enable_fp_fusion =False )
            torch .addmm (bias ,z [i ],w .t (),out =q )
            _gate_fwd [(triton .cdiv (b *hidden ,256 ),)](q ,y [i ],s [i ],b *hidden ,hidden ,256 ,enable_fp_fusion =False )
            h =y [i ]
        ctx .save_for_backward (c ,z ,tanh ,s ,wb ,w )
        ctx .ins =ins 
        return y 

    @staticmethod 
    @once_differentiable 
    def backward (ctx ,gy ):
        c ,z ,tanh ,s ,wb ,w =ctx .saved_tensors 
        t ,b ,d =c .shape ;k =z .shape [2 ];ins =ctx .ins ;hidden =d -ins 
        gy =gy .contiguous ();dh =gy .new_zeros ((b ,hidden ))
        dq =gy .new_empty ((t ,b ,4 *hidden ));dp =gy .new_empty ((t ,b ,k ))
        dz =gy .new_empty ((b ,k ));dc =gy .new_empty ((b ,d ));dx =gy .new_empty ((t ,b ,ins ))
        for i in range (t -1 ,-1 ,-1 ):
            _gate_recur_bwd [(triton .cdiv (b *hidden ,256 ),)](gy [i ],dh ,s [i ],dq [i ],b *hidden ,hidden ,dh .stride (0 ),256 ,enable_fp_fusion =False )
            torch .mm (dq [i ],w ,out =dz )
            _lecun_bwd [(triton .cdiv (b *k ,256 ),)](dz ,tanh [i ],dp [i ],b *k ,256 ,enable_fp_fusion =False )
            torch .mm (dp [i ],wb ,out =dc )
            dx [i ].copy_ (dc [:,:ins ])
            dh =dc [:,ins :]
        flat_p =dp .reshape (t *b ,k );flat_q =dq .reshape (t *b ,4 *hidden )
        dwb =flat_p .t ()@c .reshape (t *b ,d );dbb =flat_p .sum (0 )
        dw =flat_q .t ()@z .reshape (t *b ,k );dbias =flat_q .sum (0 )
        return dx .transpose (0 ,1 ),dh ,dwb ,dbb ,dw ,dbias ,None 

def cfc_forward (module ,x ,hx =None ,timespans =None ,fused_mm =False ):
    if (not supported (module )or not x .is_cuda or x .dtype !=torch .float32 
    or torch .is_autocast_enabled ()or x .ndim !=3 or timespans is not None 
    or x .shape [1 ]==0 or module .rnn_cell .ff1 .weight .dtype !=torch .float32 ):
        return module (x ,hx ,timespans )
    b ,t ,_ =x .shape 
    if hx is not None and hx .shape !=(b ,module .state_size ):return module (x ,hx ,timespans )
    h =x .new_zeros ((b ,module .state_size ))if hx is None else hx 
    cell =module .rnn_cell 
    heads =(cell .ff1 ,cell .ff2 ,cell .time_a ,cell .time_b )
    w =torch .cat ([v .weight for v in heads ],0 );bias =torch .cat ([v .bias for v in heads ],0 )
    y =_Sequence .apply (x ,h ,cell .backbone [0 ].weight ,cell .backbone [0 ].bias ,w ,bias ,fused_mm )
    output =module .fc (y .transpose (0 ,1 ))if module .return_sequences else module .fc (y [-1 ])
    return output ,y [-1 ]
