"""Pre-fixed phase extraction and observation mask for SCN1 PER2 pilot.

This is an explicit pilot preprocessing method, not an exact reproduction of
Abel/Taylor's wavelet procedure. No missing time samples are interpolated.
Filtering is acausal: the mask and documented smoothing scale prohibit reading
the resulting phase events as precise physiological intervention responses.
"""
from __future__ import annotations
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import savgol_filter, butter, sosfiltfilt, hilbert, find_peaks

CONFIG = {
    'time_step_hours': 1.0,
    'detrending': '73 h Savitzky-Golay quadratic trend, mirror boundaries',
    'detrend_window_h': 73,
    'circadian_band_period_h': [16, 36],
    'butterworth_order': 2,
    'filter_phase': 'zero-phase forward-backward SOS',
    'reflection_padding_h': 72,
    'unreliable_endpoint_h': 24,
    'local_fit_window_h': 49,
    'local_fit_period_grid_h': list(range(18, 37)),
    'rhythmicity_min_partial_R2': .30,
    'amplitude_floor_fraction_of_pretx_median': .10,
    'amplitude_floor_noise_multiple': 3.0,
    'noise_definition': '1.4826*MAD(raw minus 5h SG quadratic smooth)',
    'phase_velocity_smoothing_h': 13,
    'phase_velocity_period_range_h': [16,36],
    'peak_smoothing_h': 5,
    'peak_min_distance_h': 12,
    'peak_min_prominence_noise_multiple': 3.0,
    'peak_min_prominence_pretx_amp_fraction': .20,
    'accepted_interpeak_period_h': [18,36],
    'gap_handling': 'separate finite blocks; no imputation; block endpoints invalid +/-24h',
    'gate_postwash_contiguous_valid_hours': 48,
    'gate_postwash_min_cells': 50,
    'gate_cell_count_note': 'operational pilot sufficiency floor, not biological replication',
    'rules_fixed_before_pathways': True,
}

def _runs(mask):
    d=np.diff(np.r_[False,np.asarray(mask,bool),False].astype(np.int8))
    return list(zip(np.flatnonzero(d==1),np.flatnonzero(d==-1)))

def _mad(x):
    med=np.median(x)
    return 1.4826*np.median(np.abs(x-med))

def _local_sinusoid(y):
    """Max partial R2 over circadian periods, relative to local linear trend.

    Raw detrended observations, not bandpass fitted values, determine this QA.
    This is descriptive rhythmicity support, not a significance test.
    """
    n,nc=y.shape
    r2=np.full((n,nc),np.nan);period=np.full((n,nc),np.nan)
    if n<49:return r2,period
    win=sliding_window_view(y,49,axis=0)
    tt=np.arange(-24,25,dtype=float)
    centered=win-win.mean(axis=2,keepdims=True)
    centered-=np.einsum('tni,i->tn',centered,tt)[...,None]*tt/np.sum(tt**2)
    energy=np.sum(centered**2,axis=2)
    best=np.zeros(energy.shape);bp=np.full(energy.shape,24.)
    for per in range(18,37):
        basis=np.column_stack((np.cos(2*np.pi*tt/per),np.sin(2*np.pi*tt/per)))
        basis-=basis.mean(axis=0)
        basis-=tt[:,None]*(tt@basis)[None,:]/np.sum(tt**2)
        score=np.einsum('tni,ij->tnj',centered,basis,optimize=True)
        explained=np.einsum('tni,ij,tnj->tn',score,np.linalg.inv(basis.T@basis),score,optimize=True)
        v=np.divide(explained,energy,out=np.zeros_like(explained),where=energy>0)
        choose=v>best
        best[choose]=v[choose];bp[choose]=per
    r2[24:n-24]=np.clip(best,0,1);period[24:n-24]=bp
    return r2,period

def _summary_rows(result,ttx_h,wash_h):
    t=result['time_h'];valid=result['valid'];theta=result['theta']
    pv=result['peak_valid'];pt=result['peak_theta']
    stages=np.where(t<ttx_h,'pre_TTX',np.where(t<wash_h,'TTX','post_wash'))
    rows=[]
    for stage in ['pre_TTX','TTX','post_wash']:
      take=stages==stage
      for i in range(theta.shape[1]):
        good=valid[take,i];both=good&pv[take,i]
        diff=np.angle(np.exp(1j*(theta[take,i]-pt[take,i])))[both]
        longest=max((b-a for a,b in _runs(good)),default=0)
        pk=[x for x in result['peak_rows'] if x['cell_id']==i+1 and x['accepted_cycle'] and x['left_peak_h']>=t[take][0] and x['right_peak_h']<=t[take][-1]]
        rows.append(dict(cell_id=i+1,stage=stage,n_samples=int(take.sum()),
            n_phase_valid=int(good.sum()),phase_valid_fraction=float(good.mean()),
            longest_contiguous_valid_samples=int(longest),
            longest_contiguous_valid_span_h=float(max(0,longest-1)),
            n_peak_phase_valid=int(pv[take,i].sum()),n_methods_comparable=int(both.sum()),
            method_circular_abs_difference_median_rad=float(np.median(np.abs(diff))) if len(diff) else np.nan,
            method_circular_abs_difference_p90_rad=float(np.quantile(np.abs(diff),.9)) if len(diff) else np.nan,
            method_circular_bias_rad=float(np.angle(np.mean(np.exp(1j*diff)))) if len(diff) else np.nan,
            accepted_peak_cycles=len(pk),peak_period_median_h=float(np.median([p['period_h'] for p in pk])) if pk else np.nan,
            analytic_amplitude_median=float(np.nanmedian(result['amp'][take,i])),
            amplitude_floor=float(result['amplitude_floor'][i]),noise_scale=float(result['noise_scale'][i]),
            low_amplitude_fraction=float(np.mean(result['low_amplitude'][take,i])),
            weak_rhythmicity_fraction=float(np.mean(result['weak_rhythmicity'][take,i])),
            invalid_velocity_fraction=float(np.mean(result['invalid_velocity'][take,i])),
            invalid_endpoint_or_gap_fraction=float(np.mean(result['endpoint_or_gap'][take,i]))))
    return rows,stages

def extract_phase(x,time_h=None,ttx_h=90.,wash_h=234.):
    """Return phases, separate observation masks, QA and cycle diagnostics.

    Inputs: intensity [hour,cell], exact original sample times, intervention hours.
    Phase-invalid entries remain phase estimates plus valid=False: callers must
    use valid and never relabel an invalid cell as a density-background cell.
    Peak phase is defined only between directly observed accepted circadian
    peaks; no extrapolation or interpolation across unsupported cycles occurs.
    """
    x=np.asarray(x,float)
    if x.ndim!=2 or len(x)<73:raise ValueError('Expected intensity[time,cell], >=73 h')
    t=np.arange(len(x),dtype=float) if time_h is None else np.asarray(time_h,float)
    if t.shape!=(len(x),) or not np.allclose(np.diff(t),1,atol=1e-10):
        raise ValueError('Native regular 1h time grid required; do not fill missing rows')
    nt,nc=x.shape
    theta=np.full_like(x,np.nan);amp=np.full_like(x,np.nan)
    filtered=np.full_like(x,np.nan);trend=np.full_like(x,np.nan)
    detrended=np.full_like(x,np.nan);r2=np.full_like(x,np.nan)
    local_period=np.full_like(x,np.nan);velocity_period=np.full_like(x,np.nan)
    endpoints=np.ones_like(x,bool);noise=np.full(nc,np.nan)
    finite=np.isfinite(x);sos=butter(2,[1/36,1/16],fs=1,btype='bandpass',output='sos')
    all_finite=bool(finite.all())
    if all_finite:
        trend[:]=savgol_filter(x,73,2,axis=0,mode='mirror')
        detrended[:]=x-trend
        f=sosfiltfilt(sos,np.pad(detrended,((72,72),(0,0)),mode='reflect'),axis=0)[72:-72]
        z=hilbert(np.pad(f,((72,72),(0,0)),mode='reflect'),axis=0)[72:-72]
        filtered[:]=f;theta[:]=np.angle(z);amp[:]=np.abs(z)
        r2[:],local_period[:]=_local_sinusoid(detrended)
        vel=savgol_filter(np.unwrap(theta,axis=0),13,2,axis=0,deriv=1,delta=1,mode='mirror')
        velocity_period[:]=np.divide(2*np.pi,vel,out=np.full_like(vel,np.nan),where=vel>0)
        endpoints[24:nt-24]=False
        residual=x-savgol_filter(x,5,2,axis=0,mode='mirror')
        noise[:]=1.4826*np.median(np.abs(residual-np.median(residual,axis=0)),axis=0)
    else:
      for i in range(nc):
        noise_values=[]
        for a,b in _runs(finite[:,i]):
            if b-a<73:continue
            block=x[a:b,i]
            tr=savgol_filter(block,73,2,mode='mirror');y=block-tr
            f=sosfiltfilt(sos,np.pad(y,(72,72),mode='reflect'))[72:-72]
            z=hilbert(np.pad(f,(72,72),mode='reflect'))[72:-72]
            trend[a:b,i]=tr;detrended[a:b,i]=y;filtered[a:b,i]=f
            theta[a:b,i]=np.angle(z);amp[a:b,i]=np.abs(z)
            rr,pp=_local_sinusoid(y[:,None]);r2[a:b,i]=rr[:,0];local_period[a:b,i]=pp[:,0]
            vel=savgol_filter(np.unwrap(theta[a:b,i]),13,2,deriv=1,delta=1,mode='mirror')
            velocity_period[a:b,i]=np.divide(2*np.pi,vel,out=np.full_like(vel,np.nan),where=vel>0)
            endpoints[a+24:b-24,i]=False
            noise_values.extend((block-savgol_filter(block,5,2,mode='mirror')).tolist())
        if noise_values:noise[i]=_mad(np.asarray(noise_values))
    pre=(t<ttx_h)&(t>=t[0]+24)
    if not pre.any():pre=(t<ttx_h)
    pre_amp=np.nanmedian(amp[pre],axis=0)
    floor=np.maximum(.1*pre_amp,3*noise)
    low_amp=~np.isfinite(amp)|(amp<floor[None,:])
    weak=~np.isfinite(r2)|(r2<.3)
    badvelocity=~np.isfinite(velocity_period)|(velocity_period<16)|(velocity_period>36)
    valid=finite&~endpoints&~low_amp&~weak&~badvelocity
    peak_theta=np.full_like(x,np.nan);peak_valid=np.zeros_like(x,bool)
    peak_period=np.full_like(x,np.nan);peak_rows=[];peak_times=[]
    for i in range(nc):
      cell_peaks=[]
      for a,b in _runs(finite[:,i]):
        if b-a<73:continue
        y=savgol_filter(detrended[a:b,i],5,2,mode='mirror')
        prom=max(3*noise[i],.2*pre_amp[i])
        peaks,props=find_peaks(y,distance=12,prominence=prom)
        peaks=peaks+a
        for q,pr in zip(peaks,props['prominences']):
            cell_peaks.append(dict(cell_id=i+1,time_h=float(t[q]),sample_index=int(q),prominence=float(pr)))
        for j,(left,right) in enumerate(zip(peaks[:-1],peaks[1:])):
            per=float(t[right]-t[left]);accepted=bool(18<=per<=36)
            peak_rows.append(dict(cell_id=i+1,left_peak_h=float(t[left]),right_peak_h=float(t[right]),period_h=per,
                left_prominence=float(props['prominences'][j]),right_prominence=float(props['prominences'][j+1]),accepted_cycle=accepted))
            if accepted:
                take=np.arange(left,right+1)
                peak_theta[take,i]=np.angle(np.exp(2j*np.pi*(t[take]-t[left])/per))
                peak_valid[take,i]=True;peak_period[take,i]=per
      peak_times.extend(cell_peaks)
    result=dict(theta=theta,valid=valid,amp=amp,peak_theta=peak_theta,peak_valid=peak_valid,
        peak_period_h=peak_period,local_period_h=local_period,hilbert_velocity_period_h=velocity_period,
        filtered=filtered,trend=trend,detrended=detrended,rhythmicity_R2=r2,
        amplitude_floor=floor,noise_scale=noise,low_amplitude=low_amp,weak_rhythmicity=weak,
        invalid_velocity=badvelocity,endpoint_or_gap=endpoints,finite=finite,time_h=t,
        peak_rows=peak_rows,peak_times=peak_times,config=CONFIG.copy())
    result['qa_rows'],result['stage']=_summary_rows(result,ttx_h,wash_h)
    result['time_rows']=[dict(time_h=float(t[q]),stage=str(result['stage'][q]),n_cells=nc,
        n_raw_observed=int(finite[q].sum()),n_phase_valid=int(valid[q].sum()),
        n_phase_invalid=int((~valid[q]).sum()),n_peak_phase_valid=int(peak_valid[q].sum()),
        n_methods_comparable=int((valid[q]&peak_valid[q]).sum())) for q in range(nt)]
    post=t>=wash_h
    postspan=[]
    for i in range(nc):
        longest=max((b-a for a,b in _runs(valid[post,i])),default=0)
        postspan.append(max(0,longest-1))
    enough=np.array(postspan)>=48
    result['gate']=dict(postwash_min_contiguous_span_h=48,min_required_cells=50,
        n_cells_with_48h_valid_postwash=int(enough.sum()),n_total_cells=nc,
        postwash_longest_valid_span_h_min=float(min(postspan)),postwash_longest_valid_span_h_median=float(np.median(postspan)),
        postwash_longest_valid_span_h_max=float(max(postspan)),
        phase_technical_gate_pass=bool(enough.sum()>=50),
        caveat='Operational phase sufficiency only; source alignment and scientific-value gates assessed separately.')
    return result

def self_test():
    t=np.arange(426.)
    x=3+.3*np.cos(2*np.pi*t[:,None]/np.array([23.,25.])[None,:])+.0005*t[:,None]
    a=extract_phase(x,t)
    q=(t>70)&(t<350)
    assert np.mean(a['valid'][q])>.95
    assert np.nanmedian(np.abs(np.angle(np.exp(1j*(a['theta'][q]-2*np.pi*t[q,None]/np.array([23.,25.])[None,:])))))<.05
    x[150:154,0]=np.nan
    b=extract_phase(x,t)
    assert not b['valid'][126:178,0].any()
    assert not b['peak_valid'][150:154,0].any()
    return dict(sinusoid_phase_recovery=True,missing_gap_not_bridged=True)

if __name__=='__main__':print(self_test())
