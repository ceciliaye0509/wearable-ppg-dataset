"""Vectorized equivalent of the project's fixed-identity max-slope locator."""
import numpy as np

def locate_slope(x, peaks, onsets, native_kind):
    x=np.asarray(x,dtype=float); p=np.asarray(peaks,dtype=np.int64); f=np.asarray(onsets,dtype=np.int64)
    assert len(p)==len(f)
    native=p if native_kind=='peak' else f
    n=len(native); out=native.astype(float); valid=np.zeros(n,dtype=bool)
    if not n: return out,valid
    assert np.all(np.diff(native)>0) and np.all(p>=f) and np.all((native>=0)&(native<len(x)))
    left=np.maximum(f+1,1); right=np.minimum(p-1,len(x)-2)
    amp=x[p]-x[f]
    active=np.flatnonzero((p>f)&np.isfinite(amp)&(amp>1e-12)&(left<=right))
    if not len(active): return out,valid
    lengths=right[active]-left[active]+1
    offsets=np.r_[0,np.cumsum(lengths)[:-1]]
    group=np.repeat(np.arange(len(active)),lengths)
    idx=np.repeat(left[active],lengths)+np.arange(int(lengths.sum()))-np.repeat(offsets,lengths)
    derivative=np.gradient(x)
    values=derivative[idx]; maxima=np.maximum.reduceat(values,offsets)
    tolerance=np.maximum(1e-12,np.abs(maxima)*1e-10)
    eligible=values>=np.repeat(maxima-tolerance,lengths)
    first=np.minimum.reduceat(np.where(eligible,idx,len(x)),offsets)
    positive=derivative[first]>0
    selected=active[positive]; j=first[positive]
    den=derivative[j-1]-2*derivative[j]+derivative[j+1]
    good=(derivative[j]>=derivative[j-1])&(derivative[j]>=derivative[j+1])&(den < -1e-12)
    shift=np.zeros(len(j));np.divide(.5*(derivative[j-1]-derivative[j+1]),den,out=shift,where=good)
    good &= np.isfinite(shift)&(np.abs(shift)<=.5)
    proposal=j.astype(float);proposal[good]+=shift[good]
    low=np.r_[0.,(native[:-1]+native[1:])/2]
    high=np.r_[(native[:-1]+native[1:])/2,float(len(x)-1)]
    within=(proposal>=low[selected])&(proposal<=high[selected])&np.isfinite(proposal)
    out[selected[within]]=proposal[within];valid[selected[within]]=True
    assert np.all(np.diff(out)>0)
    return out,valid
