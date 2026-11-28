import os,json,time,multiprocessing as mp
import argparse
from pathlib import Path
import h5py,numpy as np,pandas as pd
from sklearn.model_selection import train_test_split

def init_worker(root):
 global event_file,noise_file
 event_file=h5py.File(Path(root)/'Instance_events_counts.hdf5','r')
 noise_file=h5py.File(Path(root)/'Instance_noise.hdf5','r')

def process_batch(records):
 waves=[];indices=[];errors=[]
 for i,name,category in records:
  f=event_file if category=='earthquake_local' else noise_file
  try:
   w=f['data'][name][()]
   if w.shape!=(3,12000) or not np.isfinite(w).all(): raise ValueError('bad shape or values')
   waves.append(w.astype('float32'));indices.append(i)
  except (KeyError,OSError,ValueError) as err: errors.append((i,name,str(err)))
 return np.stack(waves) if waves else np.empty((0,3,12000),dtype='float32'),indices,errors

def main():
 parser=argparse.ArgumentParser(description='Prepare INSTANCE data and event-level splits')
 parser.add_argument('--input-dir', required=True, help='Directory containing the four original INSTANCE files')
 parser.add_argument('--output-dir', required=True, help='Directory for processed data and splits')
 args=parser.parse_args()
 root=Path(args.input_dir); out=Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
 if any((out/x).exists() for x in ['processing_report.json','processed_instance.h5','processed_instance.h5.partial','train.csv','val.csv','test.csv','rejected_records.csv']): raise RuntimeError('Output exists; refuse overwrite')
 cols=['trace_name','source_id','trace_P_arrival_sample','trace_S_arrival_sample','trace_npts','trace_dt_s','trace_E_snr_db','trace_N_snr_db','trace_Z_snr_db']
 e=pd.read_csv(root/'metadata_Instance_events_v3.csv',usecols=cols,low_memory=False,dtype={'source_id':'string','trace_name':'string'})
 n=pd.read_csv(root/'metadata_Instance_noise.csv',usecols=['trace_name','source_id','trace_npts','trace_dt_s'],dtype={'source_id':'string','trace_name':'string'})
 for c in ['trace_P_arrival_sample','trace_S_arrival_sample','trace_npts','trace_dt_s']: e[c]=pd.to_numeric(e[c],errors='coerce')
 p=e.trace_P_arrival_sample; s=e.trace_S_arrival_sample
 valid=(p>=0)&(s>p)&(s<12000)&(e.trace_npts==12000)&np.isclose(e.trace_dt_s,.01)&e.source_id.notna()&e.trace_name.notna()
 print('event rows',len(e),'accepted metadata',int(valid.sum()),'excluded',int((~valid).sum()),flush=True)
 e=e.loc[valid].copy(); e['trace_category']='earthquake_local'; e['snr_db']=e[['trace_E_snr_db','trace_N_snr_db','trace_Z_snr_db']].apply(pd.to_numeric,errors='coerce').mean(axis=1); e=e.rename(columns={'trace_P_arrival_sample':'p_arrival_sample','trace_S_arrival_sample':'s_arrival_sample'})
 n=n.loc[(n.trace_npts==12000)&np.isclose(pd.to_numeric(n.trace_dt_s,errors='coerce'),.01)&n.source_id.notna()&n.trace_name.notna()].copy(); n['trace_category']='noise'; n['p_arrival_sample']=np.nan;n['s_arrival_sample']=np.nan;n['snr_db']=np.nan
 cols2=['trace_name','source_id','trace_category','p_arrival_sample','s_arrival_sample','snr_db']; allmeta=pd.concat([e[cols2],n[cols2]],ignore_index=True); del e,n
 allmeta['coda_end_sample']=np.nan; errors=[]; indices=[]; count=0; t=time.time()
 path=out/'processed_instance.h5.partial'
 with h5py.File(root/'Instance_events_counts.hdf5','r') as eq,h5py.File(root/'Instance_noise.hdf5','r') as noise:
  for f in [eq,noise]:
   assert f['data_format/component_order'][()].decode()=='ENZ' and f['data_format/dimension_order'][()].decode()=='CW'
 def batches():
  for first in range(0,len(allmeta),32):
   q=allmeta.iloc[first:first+32]
   yield list(zip(q.index.tolist(),q.trace_name.astype(str).tolist(),q.trace_category.astype(str).tolist()))
 with h5py.File(path,'w') as dst:
  ds=dst.create_dataset('waveforms',shape=(0,3,12000),maxshape=(None,3,12000),dtype='float32',chunks=(1,3,12000),compression='lzf');dst.attrs['component_order']='ENZ';dst.attrs['sample_rate_hz']=100;dst.attrs['source']='INSTANCE counts'
  with mp.get_context('spawn').Pool(8,initializer=init_worker,initargs=(str(root),)) as pool:
   for batch_no,(waves,idx,errs) in enumerate(pool.imap(process_batch,batches(),chunksize=1)):
    errors.extend(errs)
    if len(waves):
     ds.resize(count+len(waves),axis=0);ds[count:count+len(waves)]=waves;count+=len(waves);indices.extend(idx)
    if batch_no%200==0: print('processed',batch_no*32,'/',len(allmeta),'written',count,'errors',len(errors),'sec',round(time.time()-t,1),flush=True)
  dst.flush()
 path.rename(out/'processed_instance.h5')
 meta=allmeta.iloc[indices].copy().reset_index(drop=True);meta['h5_index']=np.arange(len(meta)); pd.DataFrame(errors,columns=['source_row','trace_name','error']).to_csv(out/'rejected_records.csv',index=False)
 rng=42; splits={k:[] for k in ['train','val','test']}
 for typ in ['earthquake_local','noise']:
  sub=meta[meta.trace_category==typ]; ids=sub.source_id.unique(); trainval,test=train_test_split(ids,test_size=.10,random_state=rng);train,val=train_test_split(trainval,test_size=1/18,random_state=rng)
  assert not(set(train)&set(test) or set(val)&set(test) or set(train)&set(val))
  for k,ids2 in [('train',train),('val',val),('test',test)]: splits[k].append(sub[sub.source_id.isin(ids2)])
 report={'event_input_rows':1159249,'accepted_waveforms':len(meta),'copy_errors':len(errors),'split_unit':'event source_id; noise source_id','seed':42,'ratios':'85/5/10 of unique groups, not guaranteed waveform ratios','sampling_hz':100,'trace_samples':12000,'channel_order':'ENZ','filter':'earthquake has valid P and S with P<S; all valid noise','splits':{}}
 for k,parts in splits.items():
  df=pd.concat(parts).sample(frac=1,random_state=42).reset_index(drop=True);df.to_csv(out/(k+'.csv'),index=False)
  report['splits'][k]={'waveforms':len(df),'earthquake':int((df.trace_category=='earthquake_local').sum()),'noise':int((df.trace_category=='noise').sum()),'events':int(df[df.trace_category=='earthquake_local'].source_id.nunique())}
 (out/'processing_report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)

if __name__ == '__main__':
 main()
