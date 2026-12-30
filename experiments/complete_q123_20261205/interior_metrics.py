"""Reference-based strict interior masks and mergeable physical error moments."""

import numpy as np


def interior_moments(states,reference,safe_low,safe_high,horizon):
    n=len(states)-1
    center=(np.asarray(safe_high)+safe_low)/2
    half=(np.asarray(safe_high)-safe_low)/2
    normalized=np.abs((reference[1:n+horizon]-center)/half)
    standard=np.all(normalized[:n]<0.9,axis=-1)
    deep=np.zeros(n,dtype=bool)
    for k in range(n):
        window=normalized[k:k+horizon]
        deep[k]=len(window)==horizon and bool(np.all(window<0.7))
    error=states[1:]-reference[1:n+1]
    result={}
    for label,mask in (("standard_interior",standard),("deep_interior",deep)):
        sums=np.sum(error[mask]**2,axis=0)
        count=int(mask.sum())
        result[label+"_steps"]=count
        result[label+"_squared_error_sums"]=sums.tolist()
        result[label+"_rmse"]=float(np.sqrt(sums.sum()/(count*error.shape[-1]))) if count else None
        result[label+"_angle_rmse"]=float(np.sqrt(sums[0]/count)) if count else None
        result[label+"_velocity_rmse"]=float(np.sqrt(sums[1]/count)) if count else None
    return result
