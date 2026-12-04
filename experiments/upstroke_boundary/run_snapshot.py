import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import sys,json,csv,time,traceback,hashlib
import numpy as np
from scipy.signal import butter,filtfilt
ROOT=Path('/Users/jiqiyu/Desktop/Daily_HRV'); OUT=Path(os.environ.get('HRV_OUTPUT',str(ROOT/'analysis/ecg_end_more_ppg_out3_20261124'))); SRC=ROOT/'wearable-ppg-dataset/src';sys.path[:0]=[str(SRC),str(ROOT/'analysis/ecg_gt_comprehensive_20261113/code'),str(ROOT/'analysis/baseline_slope_band_compare_20261124')]
from hrv.v46.ecg import ECGReference,technical_reasons,infer_fs
from hrv.v46.context import select
from hrv.common.rr import compute,_correct_ibi_artifacts_with_ratio
from hrv.common.ppg import _choose_polarity_detector
from fresh_strict_ppg import build
from slope import locate_slope
H=ROOT/'analysis/ecg_gt_comprehensive_20261113'; RAW=H/'restored_native_20261120/raw_data';ECG=ROOT/'analysis/v46_release_20261124/raw_ecg';REF=ROOT/'wearable-ppg-dataset/configs/v46_reference'
B,A=butter(2,[.7/50,3.5/50],btype='band')
def ecg_boundary(ref,r):
 start=float(r['start_ms']); end=start+300000; saved=np.array(r['peaks_abs_ms'],float); oldstat=compute(saved); oldreasons=set(filter(None,r['qc_reason'].split('|'))); rr_reasons=set(oldstat['reasons']); extra=oldreasons-rr_reasons
 if bool(r['ecg_eligible']) != (not oldreasons): raise ValueError('inconsistent saved QC')
 if r['ecg_eligible']:
  assert abs(oldstat['corrected']['rmssd']-r['ecg_rmssd_ms'])<0.0001 and abs(oldstat['corrected']['sdnn']-r['ecg_sdnn_ms'])<0.0001
 if len(saved) and any(x['start_ms']==start and x['end_ms']==end for x in ref.ref['manual_rejections']): extra.add('saved_manual_rejection')
 if not len(saved) or extra: return dict(eligible=False,route='original_source_or_manual_rejected',reasons='|'.join(sorted(oldreasons)),rmssd=np.nan,sdnn=np.nan,changed=False)
 exceptions=[v for v in ref.ref['full300_exceptions'] if v['start_ms']==start and v['end_ms']==end]
 route='manual_full300_exception'; chosen=saved.copy()
 if not exceptions:
  a=np.searchsorted(ref.t,start,'left');b=np.searchsorted(ref.t,end,'right');fs=infer_fs(ref.t[a:b]);original=ref.detect(start,end,fs)
  pa=np.searchsorted(ref.t,start-10000,'left');pb=np.searchsorted(ref.t,end+10000,'right')
  technical=not technical_reasons(ref.t[pa:pb],ref.acquisition[pa:pb],start-10000,end+10000)
  if any(x['start_ms']<=end+10000 and x['end_ms']>=start-10000 for x in ref.exclusions):technical=False
  guard=bool(ref.padding.assess(start,end)['pass_guard']) if technical else False
  padded=ref.detect(start-10000,end+10000,fs) if technical and guard else np.empty(0);padded=padded[(padded>=start)&(padded<=end)]
  baseline,_=select(original,padded,start,end,technical,guard,True)
  for patch in ref.ref['patches']:
   if patch['start_ms']!=start or patch['end_ms']!=end:continue
   left,right=patch['left_anchor_ms'],patch['right_anchor_ms']
   if not np.any(baseline==left) or not np.any(baseline==right): raise ValueError('patch anchor mismatch')
   baseline=np.unique(np.r_[baseline[baseline<left],patch['manual_peak_times_ms'],baseline[baseline>right]])
  if not np.array_equal(saved,baseline):raise ValueError('cached startup peaks do not match fresh detection')
  route='context_unavailable_or_guard_failed'
  if technical and guard:
   shared=np.intersect1d(original,padded,assume_unique=True);shared=shared[(shared>=end-5000)&(shared<=end)]
   if len(shared):
    anchor=float(shared[-1]);o=original[original>anchor];c=padded[padded>anchor]
    if not np.array_equal(saved[saved>anchor],o): route='manual_tail_preserved'
    elif len(c)>len(o):chosen=np.r_[saved[saved<=anchor],c];route='context_more_peaks'
    elif len(c)<len(o):route='original_more_peaks'
    elif np.array_equal(o,c):route='same_tail'
    else:route='tie_different_provisional_original'
   else:route='no_common_end_anchor'
 stat=compute(chosen); reasons=stat['reasons'];eligible=not reasons
 assert not len(chosen) or np.all(np.diff(chosen)>0)
 return dict(eligible=eligible,route=route,reasons='|'.join(reasons),rmssd=stat['corrected']['rmssd'] if eligible else np.nan,sdnn=stat['corrected']['sdnn'] if eligible else np.nan,changed=not np.array_equal(saved,chosen),peaks=chosen.tolist() if not np.array_equal(saved,chosen) else None)
def main(pid,limit=None):
 st=time.time(); expected={Path(x['path']).name:x['expected'] for x in json.loads((H/'current_raw_identity.json').read_text())['records']}
 for path in [ECG/pid/f'{pid}_polar_ecg_raw.npz',*[RAW/pid/f'{pid}_{d}_raw.npz' for d in ['Earring','Ring','Watch']]]:
  h=hashlib.sha256()
  with path.open('rb') as f:
   for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
  assert h.hexdigest()==expected[path.name],str(path)
 rows=[json.loads(x) for x in (H/'lean_verified/v46'/pid/'windows.jsonl').read_text().splitlines()]; rows=rows[:limit] if limit else rows
 if any(r['peaks_abs_ms'] for r in rows):
  with np.load(ECG/pid/f'{pid}_polar_ecg_raw.npz') as z: ref=ECGReference(pid,{k:z[k] for k in ['time_ms','ecg_uv']},REF)
 else:
  assert all(not r['ecg_eligible'] and (set(r['qc_reason'].split('|'))-set(compute(np.empty(0))['reasons'])) for r in rows)
  ref=None
 er=[]
 for i,r in enumerate(rows):
  v=ecg_boundary(ref,r);v.update(participant=pid,source_window_index=r['source_window_index'],start_ms=r['start_ms'],old_eligible=r['ecg_eligible']);er.append(v)
  if (i+1)%100==0: print(pid,'ECG',i+1,'/',len(rows),'seconds',round(time.time()-st),flush=True)
 del ref
 tmp=OUT/f'{pid}_ecg.partial';tmp.write_text('\n'.join(json.dumps(x,allow_nan=True) for x in er)+'\n');tmp.replace(OUT/f'{pid}_ecg.jsonl')
 selected=[(r,e) for r,e in zip(rows,er) if e['eligible']];outputs=[]
 for dev in (['Earring','Ring','Watch'] if selected else []):
  with np.load(RAW/pid/f'{pid}_{dev}_raw.npz') as z: t=z['timestamp']; channels={c:z[c] for c in ['ppg_green','ppg_ir']}
  print(pid,dev,"timestamp_reversals",int(np.sum(np.diff(t)<0)),flush=True)
  for ch,x in channels.items():
   for i,(r,e) in enumerate(selected):
    row=dict(participant=pid,source_window_index=r['source_window_index'],start_ms=r['start_ms'],device=dev,channel=ch,ecg_rmssd=e['rmssd'],ecg_sdnn=e['sdnn'],pred_rmssd=np.nan,pred_sdnn=np.nan,status='input_rejected',events=0,fallbacks=0)
    raw,g,arr,gap=build(t,x,float(r['start_ms']))
    if len(raw)>=50:
     filtered=filtfilt(B,A,raw.astype(float),padtype='odd',padlen=int(os.environ.get('HRV_PAD','300')))
     fid,oriented,pol,*_=_choose_polarity_detector('qppgfast',filtered,g,100.,common_band=None,polarity_mode='peak_train')
     pos,flags=locate_slope(oriented,fid['peak'],fid['foot'],'peak' if dev=='Earring' else 'foot')
     times=np.interp(pos,np.arange(len(g)),g-g[0]);ibi=np.diff(times);nn=ibi[np.isfinite(ibi)&(ibi>=300)&(ibi<=2000)]; row.update(events=len(pos),fallbacks=int((~flags).sum()),status='too_few_ibi')
     if len(nn)>=3:
      c,_=_correct_ibi_artifacts_with_ratio(nn,threshold=.2);row.update(pred_rmssd=float(np.sqrt(np.mean(np.diff(c)**2))),pred_sdnn=float(np.std(c,ddof=1)),status='ok')
    outputs.append(row)
    if (i+1)%200==0: print(pid,dev,ch,i+1,'/',len(selected),'seconds',round(time.time()-st),flush=True)
 tmp=OUT/f'{pid}_ppg.partial'
 with tmp.open('w',newline='') as f:
  fields=['participant','source_window_index','start_ms','device','channel','ecg_rmssd','ecg_sdnn','pred_rmssd','pred_sdnn','status','events','fallbacks'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(outputs)
 tmp.replace(OUT/f'{pid}_ppg.csv')
 receipt=dict(state='complete',participant=pid,candidates=len(rows),eligible=len(selected),records=len(outputs),seconds=time.time()-st,ecg_changed=sum(v['changed'] for v in er),errors=0);(OUT/f'{pid}_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt),flush=True)
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('pid');p.add_argument('--limit',type=int);a=p.parse_args();main(a.pid,a.limit)
