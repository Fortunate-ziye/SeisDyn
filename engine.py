import torch 
import torch .nn .functional as F 
import numpy as np 
from tqdm import tqdm 
from sklearn .metrics import accuracy_score ,precision_score ,recall_score ,f1_score 
import wandb 


from plot import (
log_fig4_to_wandb ,
plot_error_distribution ,
plot_event_level_confusion_matrix ,
)
from utils import autocast_context ,configure_precision 


def train_epoch (model ,loader ,criterion ,optimizer ,device ,epoch ,augmentor =None ,precision ="fp32"):
    'Train for one epoch and return the mean loss.'
    configure_precision (device ,precision )
    model .train ()
    if augmentor :
        augmentor .train ()

        
    metrics ={"loss":0.0 ,"d_loss":0.0 ,"p_loss":0.0 ,"s_loss":0.0 }
    valid_batches =0 

    
    with tqdm (loader ,desc =f"Training Epoch {epoch }")as loop :
        for batch_idx ,(waveforms ,targets )in enumerate (loop ):
        
            waveforms =waveforms .to (device ,non_blocking =True )
            targets =targets .to (device ,non_blocking =True )

            
            if torch .isnan (waveforms ).any ():
                continue 

                
                
            if augmentor :
                with torch .no_grad ():
                    waveforms ,targets =augmentor (waveforms ,targets )
            else :
            
                mean =torch .mean (waveforms ,dim =2 ,keepdim =True )
                std =torch .std (waveforms ,dim =2 ,keepdim =True )
                waveforms =(waveforms -mean )/(std +1e-6 )

            optimizer .zero_grad ()

            
            with autocast_context (device ,precision ):
                logits =model (waveforms )

                
                output_tensors =list (logits .values ())if isinstance (logits ,dict )else [logits ]
                found_nan =bool (torch .stack ([torch .isnan (v ).any ()for v in output_tensors ]).any ())

                if found_nan :
                    print (
                    f"❌ Epoch {epoch } Batch {batch_idx }: Model output NaNs! Skipping."
                    )
                    optimizer .zero_grad ()
                    continue 

                    
                loss =criterion (logits ,targets )
                
                with torch .no_grad ():
                    if isinstance (logits ,dict ):
                        display_losses =[
                        F .binary_cross_entropy_with_logits (logits [k ],targets [:,j :j +1 ,:])
                        if k in logits else loss .new_zeros (())
                        for j ,k in enumerate (("det","p","s"))
                        ]
                    elif logits .shape [1 ]>=3 :
                        display_losses =[F .binary_cross_entropy_with_logits (logits [:,j ,:],targets [:,j ,:])for j in range (3 )]
                    else :
                        display_losses =[loss .new_zeros (())for _ in range (3 )]

                        
            loss .backward ()
            torch .nn .utils .clip_grad_norm_ (model .parameters (),1.0 )
            optimizer .step ()

            
            loss_value ,d_l ,p_l ,s_l =torch .stack ([loss .detach (),*display_losses ]).float ().cpu ().tolist ()
            metrics ["loss"]+=loss_value 
            metrics ["d_loss"]+=d_l 
            metrics ["p_loss"]+=p_l 
            metrics ["s_loss"]+=s_l 
            valid_batches +=1 

            
            loop .set_postfix (
            {
            "Loss":f"{loss_value :.4f}",
            "Det":f"{d_l :.3f}",
            "P":f"{p_l :.3f}",
            "S":f"{s_l :.3f}",
            }
            )

    avg_loss =metrics ["loss"]/valid_batches if valid_batches >0 else 0.0 
    return avg_loss 


def validate (
model ,
loader ,
criterion ,
device ,
augmentor =None ,
freq =100 ,
plot_mode ="time_frequency",
det_thresh =0.5 ,
p_thresh =0.3 ,
s_thresh =0.3 ,
time_tol =0.5 ,
precision ="fp32",
):
    'Evaluate detection and independent global-maximum phase picks.'
    if not np .isfinite (time_tol )or time_tol <0 :
        raise ValueError ("time_tol must be finite and nonnegative, in seconds")
    if not np .isfinite (freq )or freq <=0 :
        raise ValueError ("freq must be finite and positive")
    configure_precision (device ,precision )
    model .eval ()
    if augmentor :
        augmentor .eval ()

    torch .cuda .empty_cache ()

    
    metrics ={"loss":0.0 ,"d_loss":0.0 ,"p_loss":0.0 ,"s_loss":0.0 }

    
    p_detect_true ,p_detect_pred =[],[]
    s_detect_true ,s_detect_pred =[],[]
    detection_true ,detection_pred =[],[]

    
    tp_p ,fp_p ,fn_p =0 ,0 ,0 
    tp_s ,fp_s ,fn_s =0 ,0 ,0 
    residuals_p ,residuals_s =[],[]
    all_peak_p ,all_peak_s =[],[]
    all_peak_counts ={"p":{"truth":0 ,"prediction":0 ,"missing":0 },"s":{"truth":0 ,"prediction":0 ,"missing":0 }}

    TOLERANCE_SAMPLES =time_tol *freq 
    has_plotted =False 

    with torch .no_grad ():
        with tqdm (loader ,desc ="Validating")as loop :
            for batch_idx ,(waveforms ,targets )in enumerate (loop ):
                waveforms =waveforms .to (device ,non_blocking =True )
                targets =targets .to (device ,non_blocking =True )

                if torch .isnan (waveforms ).any ():
                    continue 

                    
                if augmentor :
                    waveforms ,targets =augmentor (waveforms ,targets )
                else :
                
                    mean =torch .mean (waveforms ,dim =2 ,keepdim =True )
                    std =torch .std (waveforms ,dim =2 ,keepdim =True )
                    waveforms =(waveforms -mean )/(std +1e-6 )

                    
                with autocast_context (device ,precision ):
                    logits =model (waveforms )

                    
                    final_logits =None 
                    if isinstance (logits ,dict ):
                        loss =criterion (logits ,targets )
                        
                        if "det"in logits :
                            metrics ["d_loss"]+=F .binary_cross_entropy_with_logits (
                            logits ["det"],targets [:,0 :1 ,:]
                            ).item ()
                        if "p"in logits :
                            metrics ["p_loss"]+=F .binary_cross_entropy_with_logits (
                            logits ["p"],targets [:,1 :2 ,:]
                            ).item ()
                        if "s"in logits :
                            metrics ["s_loss"]+=F .binary_cross_entropy_with_logits (
                            logits ["s"],targets [:,2 :3 ,:]
                            ).item ()

                            
                        if "det"in logits and "p"in logits :
                            final_logits =torch .cat (
                            [logits ["det"],logits ["p"],logits ["s"]],dim =1 
                            )
                    else :
                        loss =criterion (logits ,targets )
                        final_logits =logits 
                        
                        if logits .shape [1 ]>=3 :
                            metrics ["d_loss"]+=F .binary_cross_entropy_with_logits (
                            logits [:,0 ,:],targets [:,0 ,:]
                            ).item ()
                            metrics ["p_loss"]+=F .binary_cross_entropy_with_logits (
                            logits [:,1 ,:],targets [:,1 ,:]
                            ).item ()
                            metrics ["s_loss"]+=F .binary_cross_entropy_with_logits (
                            logits [:,2 ,:],targets [:,2 ,:]
                            ).item ()

                metrics ["loss"]+=loss .item ()

                
                loop .set_postfix ({"Val Loss":f"{loss .item ():.4f}"})

                
                if not has_plotted and wandb .run is not None :
                    try :
                    
                        log_fig4_to_wandb (
                        model ,
                        waveforms ,
                        targets ,
                        device ,
                        freq =freq ,
                        plot_mode =plot_mode ,
                        )
                        has_plotted =True 
                    except Exception as e :
                        print (f"Plotting Warning: {e }")

                        
                        
                probs =torch .sigmoid (final_logits ).detach ().float ().cpu ()
                targets =targets .detach ().float ().cpu ()

                probs_np =probs .numpy ()
                targets_np =targets .numpy ()

                
                
                batch_true_max =targets [:,0 ,:].max (dim =1 ).values 
                detection_true .extend ((batch_true_max >0.5 ).long ().tolist ())

                
                p_detect_true .extend (
                (targets [:,1 ,:].max (dim =1 ).values >0.5 ).long ().tolist ()
                )
                s_detect_true .extend (
                (targets [:,2 ,:].max (dim =1 ).values >0.5 ).long ().tolist ()
                )

                p_detect_pred .extend (
                (probs [:,1 ,:].max (dim =1 ).values >=p_thresh ).long ().tolist ()
                )
                s_detect_pred .extend (
                (probs [:,2 ,:].max (dim =1 ).values >=s_thresh ).long ().tolist ()
                )

                
                for i in range (probs_np .shape [0 ]):
                
                    det_prob =probs_np [i ,0 ]
                    p_prob =probs_np [i ,1 ]
                    s_prob =probs_np [i ,2 ]

                    
                    for ph ,trace ,label ,threshold in (("p",p_prob ,targets_np [i ,1 ],p_thresh ),("s",s_prob ,targets_np [i ,2 ],s_thresh )):
                        gt_exists =bool (label .max ()>0.5 )
                        pred_exists =bool (trace .max ()>=threshold )
                        all_peak_counts [ph ]["truth"]+=int (gt_exists )
                        all_peak_counts [ph ]["prediction"]+=int (pred_exists )
                        all_peak_counts [ph ]["missing"]+=int (gt_exists and not pred_exists )
                        if gt_exists and pred_exists :
                            (all_peak_p if ph =="p"else all_peak_s ).append ((int (np .argmax (trace ))-int (np .argmax (label )))/freq )
                    detection_pred .append (int (det_prob .max ()>=det_thresh ))
                    for ph ,trace ,label ,threshold in (("p",p_prob ,targets_np [i ,1 ],p_thresh ),("s",s_prob ,targets_np [i ,2 ],s_thresh )):
                        truth =bool (label .max ()>0.5 )
                        predicted =bool (trace .max ()>=threshold )
                        error =(int (np .argmax (trace ))-int (np .argmax (label )))/freq if truth and predicted else None 
                        matched =error is not None and abs (error )<time_tol 
                        if ph =="p":
                            tp_p +=int (matched );fp_p +=int (predicted and not matched );fn_p +=int (truth and not matched )
                            if matched :residuals_p .append (error )
                        else :
                            tp_s +=int (matched );fp_s +=int (predicted and not matched );fn_s +=int (truth and not matched )
                            if matched :residuals_s .append (error )

                            
                del waveforms ,logits ,probs ,targets ,final_logits 

                
    results ={"time_tol":float (time_tol )}
    num_batches =len (loader )

    
    results ["avg_loss"]=metrics ["loss"]/num_batches 
    results ["avg_d_loss"]=metrics ["d_loss"]/num_batches 
    results ["avg_p_loss"]=metrics ["p_loss"]/num_batches 
    results ["avg_s_loss"]=metrics ["s_loss"]/num_batches 

    
    results ["d_acc"]=accuracy_score (detection_true ,detection_pred )
    results ["d_precision"]=precision_score (
    detection_true ,detection_pred ,zero_division =0 
    )
    results ["d_recall"]=recall_score (detection_true ,detection_pred ,zero_division =0 )
    results ["d_f1"]=f1_score (detection_true ,detection_pred ,zero_division =0 )

    results ["p_acc"]=accuracy_score (p_detect_true ,p_detect_pred )
    results ["s_acc"]=accuracy_score (s_detect_true ,s_detect_pred )

    
    def calc_metrics (tp ,fp ,fn ):
        p =tp /(tp +fp +1e-6 )
        r =tp /(tp +fn +1e-6 )
        f1 =2 *p *r /(p +r +1e-6 )
        return p ,r ,f1 

    results ["p_precision"],results ["p_recall"],results ["p_f1"]=calc_metrics (
    tp_p ,fp_p ,fn_p 
    )
    results ["s_precision"],results ["s_recall"],results ["s_f1"]=calc_metrics (
    tp_s ,fp_s ,fn_s 
    )

    
    def safe_stats (res_list ):
        if len (res_list )==0 :
            return np .nan ,np .nan ,np .nan 
        return np .mean (res_list ),np .mean (np .abs (res_list )),np .std (res_list )

    results ["p_mean_error"],results ["p_mae"],results ["p_std_dev"]=safe_stats (
    residuals_p 
    )
    results ["s_mean_error"],results ["s_mae"],results ["s_std_dev"]=safe_stats (
    residuals_s 
    )

    for phase ,tp ,fp ,fn ,matched_errors in (
    ("p",tp_p ,fp_p ,fn_p ,residuals_p ),
    ("s",tp_s ,fp_s ,fn_s ,residuals_s ),
    ):
        results [f"{phase }_tp"]=tp 
        results [f"{phase }_fp"]=fp 
        results [f"{phase }_fn"]=fn 
        results [f"{phase }_matched_count"]=len (matched_errors )
    for phase ,errors in (("p",all_peak_p ),("s",all_peak_s )):
        results [f"{phase }_all_pred_mae"]=float (np .mean (np .abs (errors )))if errors else float ("nan")
        results [f"{phase }_all_pred_count"]=len (errors )
        results [f"{phase }_all_pred_outside_count"]=sum (abs (x )>=time_tol for x in errors )
        results [f"{phase }_truth_count"]=all_peak_counts [phase ]["truth"]
        results [f"{phase }_truth_without_prediction"]=all_peak_counts [phase ]["missing"]
    results ["detection_definition"]="detection_channel_max"
    results ["picking_definition"]="independent_global_max"
    results ["all_pred_definition"]="global maximum above phase threshold, truth available, no tolerance or detection gating"

    
    if wandb .run is not None :
        try :
            dist_img =plot_error_distribution (residuals_p ,residuals_s ,results )
            cm_img =plot_event_level_confusion_matrix (detection_true ,detection_pred )

            wandb .log (
            {
            "Error Distribution":wandb .Image (dist_img ),
            "Detection Confusion Matrix":wandb .Image (cm_img ),
            },
            commit =False ,
            )
        except Exception as e :
            print (f"!! Plotting Error: {e }")

    torch .cuda .empty_cache ()
    
    return (
    results ["avg_loss"],
    results ,
    (residuals_p ,residuals_s ,detection_true ,detection_pred ),
    )
