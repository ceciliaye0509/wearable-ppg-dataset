"""ECG end-boundary evaluation used for the frozen baseline results.

Requires an ECGReference and the saved native v4.6 window record. This is an
assessment helper; it does not modify the published v4.6 dataset.
"""
import numpy as np
from hrv.v46.ecg import technical_reasons, infer_fs
from hrv.v46.context import select
from hrv.common.rr import compute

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
