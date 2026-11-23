import torch 
import torch .nn as nn 
import numpy as np 


class SeismicAugmentor (nn .Module ):
    'Augment three-component waveforms and their detection and phase labels.'

    def __init__ (self ,
    p_stack =0.6 ,
    p_noise =0.5 ,
    p_shift =0.99 ,
    p_gap =0.2 ,
    p_drop =0.3 ,
    max_shift =1000 ,
    max_gap_size =1000 ,
    snr_min =1.0 ,
    snr_max =20.0 ):
        super ().__init__ ()
        self .p_stack =p_stack 
        self .p_noise =p_noise 
        self .p_shift =p_shift 
        self .p_gap =p_gap 
        self .p_drop =p_drop 
        self .max_shift =max_shift 
        self .max_gap_size =max_gap_size 
        self .snr_min =snr_min 
        self .snr_max =snr_max 

    def _normalize (self ,x ):
        'Apply per-component z-score normalization.'
        
        mean =torch .mean (x ,dim =2 ,keepdim =True )
        std =torch .std (x ,dim =2 ,keepdim =True )
        return (x -mean )/(std +1e-6 )

    def forward (self ,waveforms ,targets ):
        """
        Args:
            waveforms: (Batch, 3, Time)
            targets: (Batch, 3, Time) - Channel 0: Det, 1: P, 2: S
        """
        
        if not self .training :
            return self ._normalize (waveforms ),targets 

        B ,C ,T =waveforms .shape 
        device =waveforms .device 

        
        
        
        aug_size =B //2 
        x_aug =waveforms [:aug_size ].clone ()
        y_aug =targets [:aug_size ].clone ()

        
        
        
        
        if torch .rand (1 ,device =device )<self .p_shift :
            shifts =torch .randint (-self .max_shift ,self .max_shift ,(aug_size ,1 ),device =device )
            arange =torch .arange (T ,device =device ).unsqueeze (0 )
            
            indices =(arange -shifts )%T 
            indices =indices .unsqueeze (1 ).expand (aug_size ,C ,T )

            x_aug =torch .gather (x_aug ,2 ,indices )
            y_aug =torch .gather (y_aug ,2 ,indices )

            
            
            
        if torch .rand (1 ,device =device )<self .p_stack :
        
            perm_idx =torch .randperm (aug_size ,device =device )
            secondary_wave =x_aug [perm_idx ].clone ()
            secondary_target =y_aug [perm_idx ].clone ()

            
            std_curr =torch .std (x_aug ,dim =2 ,keepdim =True )+1e-6 
            noise_floor =torch .randn_like (secondary_wave )*std_curr 

            
            shifts =torch .randint (0 ,T //2 ,(aug_size ,),device =device )

            
            for i in range (aug_size ):
                s =shifts [i ].item ()
                if s >0 :
                
                
                    shifted_wave =torch .cat ([noise_floor [i ,:,:s ],secondary_wave [i ,:,:-s ]],dim =1 )
                    secondary_wave [i ]=shifted_wave 

                    
                    
                    zeros_label =torch .zeros ((3 ,s ),device =device )
                    shifted_label =torch .cat ([zeros_label ,secondary_target [i ,:,:-s ]],dim =1 )
                    secondary_target [i ]=shifted_label 

                    
            std_sec =torch .std (secondary_wave ,dim =2 ,keepdim =True )+1e-6 
            
            alpha =torch .rand (aug_size ,1 ,1 ,device =device )*0.4 +0.1 

            
            x_aug =x_aug +secondary_wave *(std_curr /std_sec )*alpha 

            
            
            y_aug =torch .max (y_aug ,secondary_target )

            
            
            
        if torch .rand (1 ,device =device )<self .p_noise :
            signal_power =torch .mean (x_aug **2 ,dim =2 ,keepdim =True )
            target_snr_db =torch .rand (aug_size ,1 ,1 ,device =device )*(self .snr_max -self .snr_min )+self .snr_min 
            target_snr_linear =10 **(target_snr_db /10.0 )
            noise_power =signal_power /(target_snr_linear +1e-6 )

            noise =torch .randn_like (x_aug )*torch .sqrt (noise_power )
            x_aug =x_aug +noise 

            
            
            
        if torch .rand (1 ,device =device )<self .p_gap :
            gap_len =torch .randint (20 ,self .max_gap_size ,(aug_size ,),device =device )
            gap_start =(torch .rand (aug_size ,device =device )*(T -gap_len )).long ()

            arange =torch .arange (T ,device =device ).unsqueeze (0 )
            mask_gap =(arange <gap_start .unsqueeze (1 ))|(arange >=(gap_start +gap_len ).unsqueeze (1 ))

            
            x_aug =x_aug *mask_gap .unsqueeze (1 ).float ()
            

            
            
            
        if torch .rand (1 ,device =device )<self .p_drop :
        
            drop_mask =(torch .rand (aug_size ,C ,device =device )>0.5 ).float ()

            
            keep_idx =torch .randint (0 ,C ,(aug_size ,),device =device )
            drop_mask [torch .arange (aug_size ),keep_idx ]=1.0 

            x_aug =x_aug *drop_mask .unsqueeze (2 )

            
            
            
            
        x_aug =self ._normalize (x_aug )

        
        x_clean =self ._normalize (waveforms [aug_size :])

        
        waveforms_out =torch .cat ([x_aug ,x_clean ],dim =0 )
        targets_out =torch .cat ([y_aug ,targets [aug_size :]],dim =0 )

        
        waveforms_out =torch .clamp (waveforms_out ,-15.0 ,15.0 )
        if torch .isnan (waveforms_out ).any ():
            waveforms_out =torch .nan_to_num (waveforms_out ,nan =0.0 )

        return waveforms_out ,targets_out 