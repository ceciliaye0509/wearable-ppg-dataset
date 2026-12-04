from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd
D=Path(__file__).parent
all_ecg=[];all_ppg=[];receipt=[]
for i in range(1,21):
 pid=f'P{i}';meta=json.loads((D/f'{pid}_receipt.json').read_text());assert meta['state']=='complete' and meta['participant']==pid
 e=pd.read_json(D/f'{pid}_ecg.jsonl',lines=True);p=pd.read_csv(D/f'{pid}_ppg.csv'); assert len(e)==meta['candidates'] and int(e.eligible.sum())==meta['eligible'] and len(p)==meta['records']==6*meta['eligible']
 assert not e.duplicated(['participant','start_ms']).any() and not p.duplicated(['participant','start_ms','device','channel']).any()
 assert set(e.loc[e.eligible,'start_ms'])==set(p.start_ms)
 all_ecg.append(e);all_ppg.append(p);receipt.append(meta)
e=pd.concat(all_ecg,ignore_index=True);p=pd.concat(all_ppg,ignore_index=True)
assert len(e)==18131 and e.participant.nunique()==20
n=int(e.eligible.sum());rows=[]
for (dev,ch),g in p.groupby(['device','channel']):
 assert len(g)==n
 good=g[np.isfinite(g.pred_rmssd)&np.isfinite(g.pred_sdnn)&np.isfinite(g.ecg_rmssd)&np.isfinite(g.ecg_sdnn)]
 d=dict(device=dev,channel=ch,eligible_ecg=n,candidates=len(e),n_success=len(good),coverage_ecg_pct=100*len(good)/n,coverage_all_pct=100*len(good)/len(e))
 for k in ['rmssd','sdnn']:
  x=good['pred_'+k];y=good['ecg_'+k];d[k+'_mae_ms']=float(abs(x-y).mean());d[k+'_r']=float(x.corr(y))
 rows.append(d)
s=pd.DataFrame(rows);s.to_csv(D/'scores.csv',index=False)
e.drop(columns=['peaks'],errors='ignore').to_csv(D/'ecg_all_windows.csv',index=False)
p.to_csv(D/'ppg_all_eligible_windows.csv.gz',index=False,compression='gzip')
summary=dict(state='complete',candidates=len(e),eligible_ecg=n,participants=20,ecg_routes=e.route.value_counts().to_dict(),old_new_qc=e.groupby(['old_eligible','eligible']).size().rename('n').reset_index().to_dict('records'),changed_ecg=int(e.changed.sum()),execution_errors=sum(x['errors'] for x in receipt),ppg_source='original native files, hash verified',scope='All 18131 v4.6 candidate windows; new ECG boundary candidate, non-blind research evaluation',ppg=dict(band_hz=[.7,3.5],filter='Butterworth order 2 filtfilt odd padlen 300 samples each side at 100Hz',detrend='none',detector='qppgfast',polarity='peak_train',fiducial='maximum upstroke slope with native fallback',gap_ms=100,correction='20% median, previous legacy RR computation'),ecg='Saved v4.6 G0/G1/G2 and human decisions; fresh exact startup reproduction; valid context and last common anchor in last 5 seconds; more peaks after anchor; ties with differing locations retain original provisionally; reapply RR/HRV QC',coverage='finite paired PPG and ECG RMSSD+SDNN / ECG eligible; all-candidate coverage also included',participant_receipts=receipt)
(D/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n');print(s.to_string(index=False));print(json.dumps({k:v for k,v in summary.items() if k!='participant_receipts'},indent=2))
