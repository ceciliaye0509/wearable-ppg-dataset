"""Rebuild native v4.6 in the fixed runtime; one bounded-memory NPZ per person."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import argparse, hashlib, json, shutil, sys, tempfile, time, zipfile
import numpy as np
from hrv.common.dataset import stack_rows
from hrv.common.settings import DEVICES
import hrv.v46.generate as gen

ROOT=Path('/Users/jiqiyu/Desktop/Daily_HRV')
HERE=Path(os.environ.get('HRV_RELEASE_DIR',str(ROOT/'analysis/v46_release_20261124')))
OLD=ROOT/'analysis/ecg_gt_comprehensive_20261113'
RAW=OLD/'restored_native_20261120/raw_data'
ECG=HERE/'raw_ecg'
REF=ROOT/'wearable-ppg-dataset/configs/v46_reference'
NAME='synced_3device_rawaligned_training_v4_6_stride30_rawslots_compact_20261124'
DEST=HERE/'independent_dataset'/NAME
BIG=['ppg_grid_timestamp_ms','ppg_rawslot_values','ppg_rawslot_mask','ppg_rawslot_timestamp_ms','ppg_resampled_values','ppg_resampled_mask','ppg_baseline_retained_mask','ppg_model_retained_mask']
PPG_KEYS=['timestamp','ppg_green','ppg_ir','accel_x','accel_y','accel_z']
CACHE_ROOT=None

def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def read(path,keys):
 assert CACHE_ROOT is not None
 output={}
 with zipfile.ZipFile(path) as z:
  for k in keys:
   dest=CACHE_ROOT/(path.stem+'_'+k+'.npy')
   with z.open(k+'.npy') as source,dest.open('wb') as target:shutil.copyfileobj(source,target,length=8*1024*1024)
   output[k]=np.load(dest,mmap_mode='r',allow_pickle=False)
 return output
def load_ppg(root,pid,devices):return {d:read(RAW/pid/f'{pid}_{d}_raw.npz',PPG_KEYS) for d in devices}
def load_ecg(root,pid):return read(ECG/pid/f'{pid}_polar_ecg_raw.npz',['time_ms','ecg_uv'])
gen._load_ppg_raw=load_ppg;gen._load_ecg_raw=load_ecg

def check_reference(row,ref):
 assert int(row['source_window_index'])==ref['source_window_index']
 assert int(row['original_candidate_window_index'])==ref['original_candidate_window_index']
 assert float(row['ppg_window_t0_ms'])==ref['start_ms']
 assert bool(row['ecg_label_qc_pass'])==ref['ecg_eligible']
 assert str(row['ecg_label_qc_reason'])==ref['qc_reason']
 assert np.array_equal(np.asarray(row['ecg_r_peak_times_abs_ms']),np.asarray(ref['peaks_abs_ms']))
 for k,old in [('ecg_rmssd_corrected_ms','ecg_rmssd_ms'),('ecg_sdnn_corrected_ms','ecg_sdnn_ms'),('ecg_rmssd_uncorrected_ms','ecg_rmssd_uncorrected_ms'),('ecg_sdnn_uncorrected_ms','ecg_sdnn_uncorrected_ms')]:
  assert np.isclose(row[k],ref[old],rtol=0,atol=0,equal_nan=True),(k,row[k],ref[old])

def build(pid,limit=None):
 global CACHE_ROOT
 assert (HERE/'restored_ecg_receipt.json').exists()
 identities=json.loads((OLD/'current_raw_identity.json').read_text())['records']
 expected={Path(r['path']).name:r['expected'] for r in identities}
 for path in [*(RAW/pid/f'{pid}_{d}_raw.npz' for d in DEVICES),ECG/pid/f'{pid}_polar_ecg_raw.npz']:
  assert sha(path)==expected[path.name],path
 refs=[json.loads(s) for s in (OLD/'lean_verified/v46'/pid/'windows.jsonl').read_text().splitlines()]
 n=min(len(refs),limit) if limit else len(refs)
 final=(HERE/'independent_pilot'/f'{pid}.npz') if limit else DEST/f'{NAME}_{pid}.npz'
 final.parent.mkdir(parents=True,exist_ok=True)
 if final.exists():raise FileExistsError(final)
 (HERE/'independent_receipts').mkdir(exist_ok=True)
 begun=time.time();small=[];logical={};files={}
 with tempfile.TemporaryDirectory(prefix='native_'+pid+'_',dir=HERE) as td:
  tmp=Path(td);CACHE_ROOT=tmp/'native_cache';CACHE_ROOT.mkdir()
  try:
   for i,row in enumerate(gen.iter_participant(RAW,pid,REF)):
    if i>=n:break
    check_reference(row,refs[i]);entry={k:v for k,v in row.items() if k not in BIG};small.append(entry)
    for key in BIG:
     v=np.ascontiguousarray(row[key])
     if key not in files:
      f=(tmp/(key+'.npy')).open('wb');np.lib.format.write_array_header_1_0(f,dict(descr=np.lib.format.dtype_to_descr(v.dtype),fortran_order=False,shape=(n,*v.shape)));files[key]=(f,v.shape,v.dtype);logical[key]=hashlib.sha256()
     f,shape,dtype=files[key];assert v.shape==shape and v.dtype==dtype
     data=v.tobytes();f.write(data);logical[key].update(data)
    if (i+1)%100==0:print(pid,i+1,'/',n,'seconds',round(time.time()-begun),flush=True)
  finally:
   for f,_,_ in files.values():f.close()
  assert len(small)==n
  values=stack_rows(small)
  config=dict(dataset_name=NAME,dataset_version='v4.6',source='independent native regeneration',original_source_revision='126068a2b550a935d3503d15169f79c3dd02c368',requires_segment_aware_consumer=True,ppg_rawslot_frequency_filter='none',ecg_eligibility='independently regenerated strict ECG count gate',ecg_truth='corrected NN proxy, QC and finite targets required')
  values['config_json']=np.asarray(json.dumps(config))
  for k,v in values.items():np.save(tmp/(k+'.npy'),v,allow_pickle=True)
  temporary=final.with_suffix('.partial')
  with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=int(os.environ.get('HRV_ZIP_LEVEL','3')),allowZip64=True) as z:
   for path in sorted(tmp.glob('*.npy')):z.write(path,arcname=path.name)
  with zipfile.ZipFile(temporary) as z:
   assert len(z.namelist())==len(set(z.namelist()))
   for key in BIG:
    h=hashlib.sha256()
    with z.open(key+'.npy') as f:
     ver=np.lib.format.read_magic(f);reader=np.lib.format.read_array_header_1_0 if ver==(1,0) else np.lib.format.read_array_header_2_0;shape,order,dtype=reader(f)
     assert shape==(n,*files[key][1]) and dtype==files[key][2] and not order
     for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    assert h.digest()==logical[key].digest(),key
  with np.load(temporary,allow_pickle=True) as z:
   for key in values:
    actual=z[key];expected_value=values[key]
    if actual.dtype.hasobject:
     assert len(actual)==len(expected_value) and all(np.array_equal(a,b,equal_nan=True) for a,b in zip(actual,expected_value)),key
    elif np.issubdtype(actual.dtype,np.inexact):assert np.array_equal(actual,expected_value,equal_nan=True),key
    else:assert np.array_equal(actual,expected_value),key
  temporary.replace(final)
 receipt=dict(participant=pid,windows=n,eligible_ecg=sum(r['ecg_eligible'] for r in refs[:n]),sample=bool(limit),output=str(final.relative_to(HERE)),bytes=final.stat().st_size,sha256=sha(final),compression_level=int(os.environ.get('HRV_ZIP_LEVEL','3')),comparison='all window identities, QC reasons, ECG peak arrays and RMSSD/SDNN exact versus independent run',readback='all fields verified',source_sha256={p.name:expected[p.name] for p in [*(RAW/pid/f'{pid}_{d}_raw.npz' for d in DEVICES),ECG/pid/f'{pid}_polar_ecg_raw.npz']},seconds=time.time()-begun)
 (HERE/'independent_receipts'/(pid+('_pilot' if limit else '')+'.json')).write_text(json.dumps(receipt,indent=2)+'\n');print('COMPLETE',json.dumps(receipt),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('pid');p.add_argument('--limit',type=int);a=p.parse_args();build(a.pid,a.limit)
