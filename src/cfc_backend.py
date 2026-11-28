"""Optional backend selection; native runs do not import Triton."""
def configure_cfc_backend (model ,backend ="native",precision ="fp32"):
    if backend not in ("native","triton","triton_seq"):
        raise ValueError (f"Unknown CfC backend: {backend }")
    if backend in ("triton","triton_seq"):
        if precision !="fp32":
            raise ValueError ("The Triton CfC backend currently requires --fp32")
        if not next (model .parameters ()).is_cuda :
            raise ValueError ("The Triton CfC backend requires a CUDA model")
        from .cfc_triton import set_cfc_backend 
        set_cfc_backend (model ,"triton")
        model ._cfc_backend =backend 
    else :
        model ._cfc_backend ="native"
    print (f"[CfC backend] {backend }; precision={precision }",flush =True )
    return model 
