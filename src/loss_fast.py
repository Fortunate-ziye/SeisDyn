"""Equivalent loss algebra with shared sigmoid/reductions and no host condition.
TorchInductor fuses these operations; original task coefficients remain unchanged.
"""
import torch 
import torch .nn .functional as F 
from loss import Loss 

class FastLoss (Loss ):
    def __init__ (self ,*args ,compile_loss =True ,**kwargs ):
        super ().__init__ (*args ,**kwargs )
        if compile_loss :
            self .calculate_single_loss =torch .compile (self .calculate_single_loss ,fullgraph =True )

    def calculate_single_loss (self ,logits ,targets ):
        bce =F .binary_cross_entropy_with_logits (logits ,targets ,reduction ='none')
        probs =torch .sigmoid (logits [:,1 :,:]);target =targets [:,1 :,:];phase_bce =bce [:,1 :,:]
        alpha =self .focal_loss .alpha *target +(1 -self .focal_loss .alpha )*(1 -target )
        focal =alpha *(1 -torch .exp (-phase_bce ))**self .focal_loss .gamma *phase_bce 
        miss =(target >0.5 )&(probs .detach ()<self .miss_thresh )
        weight =torch .where (miss ,self .hm_weight ,1. )
        classification =(focal *weight ).mean (dim =(0 ,2 ))
        intersection =(probs *target ).sum (dim =(0 ,2 ));union =probs .sum (dim =(0 ,2 ))+target .sum (dim =(0 ,2 ))
        dice =(2 *intersection +self .dice_loss .smooth )/(union +self .dice_loss .smooth )
        shape =torch .log (torch .cosh (1 -dice ))
        length =logits .shape [-1 ];grid =torch .arange (length ,device =logits .device ,dtype =torch .float32 )
        pred_center =(probs *grid ).sum (-1 )/(probs .sum (-1 )+1e-6 )
        true_center =(target *grid ).sum (-1 )/(target .sum (-1 )+1e-6 )
        has_event =target .amax (-1 )>0.5 
        distance =(pred_center /length -true_center /length ).abs ()
        regression =torch .where (has_event ,distance ,0. ).sum (0 )/has_event .sum (0 ).clamp_min (1 )
        phase =classification +.5 *shape +self .reg_weight *regression 
        return self .task_weights [0 ]*bce [:,0 ,:].mean ()+self .task_weights [1 ]*phase [0 ]+self .task_weights [2 ]*phase [1 ]
