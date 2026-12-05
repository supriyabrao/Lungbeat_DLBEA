#!/usr/bin/env python3
"""NAALSS: Noise-Aware Adaptive Lung-Sound Segmentation (research baseline).

Scans a folder of WAV recordings and exports adaptive activity intervals, a
fixed-window baseline, and recording diagnostics. This is a research prototype:
activity intervals are NOT automatically equivalent to full inspiration-expiration
cycles. Cycle-level performance requires reference boundaries and independent test data.

Install: python -m pip install numpy scipy soundfile pandas
Example (run from LungBeat_DLBEA):
  python naalss_asthma_v2.py --input "datasets/Asthma_Detection_V2" --output "results/NAALSS_Asthma_V2" --recursive
If your dataset folder has a different name, change --input to its actual path.
"""
from __future__ import annotations
import argparse, json, math, traceback
from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf
from scipy import signal
from scipy.ndimage import median_filter, binary_closing, binary_opening

EPS = 1e-12

def to_mono(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 2:
        x = np.mean(x, axis=1)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    if x.size and np.max(np.abs(x)) > 1.0:
        x = x / (np.max(np.abs(x)) + EPS)
    return x

def robust_scale(x):
    med = np.median(x)
    mad = 1.4826 * np.median(np.abs(x-med))
    return med, max(float(mad), EPS)

def adaptive_segments(x, sr, frame_ms=25., hop_ms=10., low_hz=80., high_hz=2000.,
                      min_duration=0.35, max_duration=5., merge_gap=0.20,
                      pad=0.05, threshold_scale=2.0, min_threshold_ratio=1.25,
                      denoise=False):
    """Return candidate sound-activity intervals (start/end seconds) and diagnostics."""
    x = to_mono(x)
    if len(x) < int(sr * 0.10):
        return [], {'duration_s': len(x)/sr, 'reason':'recording_too_short', 'threshold':None}
    # Bandpass within Nyquist limits; skip invalid high edge safely.
    nyq = sr/2
    lo = max(20., min(low_hz, nyq*0.45))
    hi = min(high_hz, nyq*0.95)
    if hi > lo*1.1:
        sos = signal.butter(4, [lo, hi], btype='bandpass', fs=sr, output='sos')
        xf = signal.sosfiltfilt(sos, x) if len(x) > 3* (2*len(sos)+1) else signal.sosfilt(sos, x)
    else:
        xf = x.copy()
    frame = max(16, int(round(sr*frame_ms/1000)))
    hop = max(1, int(round(sr*hop_ms/1000)))
    if len(xf) < frame:
        xf = np.pad(xf, (0, frame-len(xf)))
    starts = np.arange(0, max(1, len(xf)-frame+1), hop, dtype=int)
    win = np.hanning(frame)
    rms, flux, centroid = [], [], []
    prev = None
    for s in starts:
        z = xf[s:s+frame]
        if len(z) < frame: z = np.pad(z, (0, frame-len(z)))
        rms.append(np.sqrt(np.mean(z*z)+EPS))
        spec = np.abs(np.fft.rfft(z*win))
        log_spec = np.log1p(spec)
        flux.append(0.0 if prev is None else np.mean(np.maximum(log_spec-prev, 0.0)))
        freqs = np.fft.rfftfreq(frame, 1/sr)
        centroid.append(float(np.sum(freqs*spec)/(np.sum(spec)+EPS)))
        prev = log_spec
    rms = np.asarray(rms); flux=np.asarray(flux); centroid=np.asarray(centroid)
    # Log-RMS is robust to multiplicative recording gain. Median filter suppresses isolated spikes.
    logr = np.log(rms+EPS)
    smooth = median_filter(logr, size=max(3, int(round(0.07/(hop/sr)))//2*2+1))
    med, mad = robust_scale(smooth)
    q20, q85 = np.quantile(smooth, [0.20, 0.85])
    # Hybrid adaptive threshold: robust noise estimate + floor tied to signal distribution.
    threshold = max(med + threshold_scale*mad, q20 + min_threshold_ratio*(q85-q20)*0.15)
    active = smooth > threshold
    # A weak spectral-change cue may recover low-energy respiratory components, but only near activity.
    fmed, fmad = robust_scale(flux)
    spectral_change = flux > fmed + 2.0*fmad
    active = active | (spectral_change & (smooth > med + 0.5*mad))
    close_n = max(1, int(round(merge_gap/(hop/sr))))
    open_n = max(1, int(round(0.04/(hop/sr))))
    active = binary_closing(active, structure=np.ones(close_n, dtype=bool))
    active = binary_opening(active, structure=np.ones(open_n, dtype=bool))
    # Extract contiguous active frame runs.
    edges = np.diff(np.r_[False, active, False].astype(np.int8))
    starts_i = np.flatnonzero(edges == 1); ends_i = np.flatnonzero(edges == -1)
    out=[]; rejected_short=0; rejected_long=0
    frame_sec=hop/sr
    for a,b in zip(starts_i, ends_i):
        st=max(0., starts[a]/sr-pad)
        en=min(len(x)/sr, (starts[min(b-1, len(starts)-1)]+frame)/sr+pad)
        dur=en-st
        if dur < min_duration:
            rejected_short += 1; continue
        if dur > max_duration:
            # Split long activity intervals into duration-bounded chunks, overlapping slightly.
            cursor=st
            while en-cursor > max_duration:
                out.append((cursor, cursor+max_duration)); cursor += max_duration
            if en-cursor >= min_duration: out.append((cursor,en))
            else: rejected_long += 1
        else: out.append((st,en))
    # Merge any intervals made adjacent by padding, preserving max duration.
    merged=[]
    for st,en in sorted(out):
        if merged and st <= merged[-1][1] + 0.01 and en-merged[-1][0] <= max_duration:
            merged[-1]=(merged[-1][0], en)
        else: merged.append((st,en))
    diag={'duration_s':len(x)/sr, 'n_frames':int(len(starts)), 'threshold_log_rms':float(threshold),
          'median_log_rms':float(med), 'mad_log_rms':float(mad), 'candidate_count':len(merged),
          'rejected_short_count':rejected_short, 'rejected_long_remainder_count':rejected_long,
          'reason':'ok' if merged else 'no_candidates'}
    return merged, diag

def fixed_windows(duration, window_s=1.0, overlap=0.0):
    if duration <= 0: return []
    step=max(0.01, window_s*(1-overlap))
    starts=np.arange(0, duration, step)
    return [(float(s), float(min(duration,s+window_s))) for s in starts if min(duration,s+window_s)-s >= 0.05]

def main():
    ap=argparse.ArgumentParser(description='NAALSS adaptive lung-sound activity segmentation')
    ap.add_argument('--input', required=True, help='Folder containing Asthma_Detection_V2 WAV recordings')
    ap.add_argument('--output', required=True, help='Output folder')
    ap.add_argument('--recursive', action='store_true', help='Search input folder recursively')
    ap.add_argument('--min-duration', type=float, default=0.35)
    ap.add_argument('--max-duration', type=float, default=5.0)
    ap.add_argument('--merge-gap', type=float, default=0.20)
    ap.add_argument('--fixed-window', type=float, default=1.0, help='Fixed-window baseline duration in seconds')
    ap.add_argument('--fixed-overlap', type=float, default=0.0, help='Fixed-window overlap from 0 to <1')
    ap.add_argument('--limit', type=int, default=0, help='Optional maximum recordings; 0 means all')
    args=ap.parse_args()
    inp=Path(args.input).expanduser().resolve(); out=Path(args.output).expanduser().resolve()
    if not inp.exists(): raise SystemExit(f'Input folder does not exist: {inp}')
    if not 0 <= args.fixed_overlap < 1: raise SystemExit('--fixed-overlap must be in [0,1)')
    out.mkdir(parents=True, exist_ok=True)
    files=sorted(inp.rglob('*') if args.recursive else inp.glob('*'))
    files=[p for p in files if p.is_file() and p.suffix.lower()=='.wav']
    # Avoid accidentally reading files previously generated under output if nested.
    files=[p for p in files if out not in p.parents]
    if args.limit>0: files=files[:args.limit]
    if not files: raise SystemExit(f'No WAV files found in {inp}. Check --input and use --recursive if needed.')
    rows=[]; segrows=[]; fixedrows=[]; errors=[]
    for idx,path in enumerate(files,1):
        try:
            x,sr=sf.read(str(path), always_2d=False)
            x=to_mono(x); dur=len(x)/sr
            segs,diag=adaptive_segments(x,sr,min_duration=args.min_duration,max_duration=args.max_duration,merge_gap=args.merge_gap)
            rel=str(path.relative_to(inp))
            rows.append({'recording':rel,'sample_rate_hz':sr,'duration_s':dur,'naalss_segments':len(segs),
                         'fixed_windows':len(fixed_windows(dur,args.fixed_window,args.fixed_overlap)),**diag})
            for j,(st,en) in enumerate(segs,1):
                segrows.append({'recording':rel,'segment_id':j,'start_s':round(st,6),'end_s':round(en,6),'duration_s':round(en-st,6),'method':'NAALSS_candidate_activity'})
                # Write segments separately; preserve source sample rate.
                dest=out/'naalss_segments'/Path(rel).parent/path(rel).stem/f'{path.stem}_naalss_{j:04d}.wav'
                dest.parent.mkdir(parents=True,exist_ok=True)
                sf.write(str(dest), x[max(0,int(st*sr)):min(len(x),int(en*sr))], sr)
            for j,(st,en) in enumerate(fixed_windows(dur,args.fixed_window,args.fixed_overlap),1):
                fixedrows.append({'recording':rel,'segment_id':j,'start_s':round(st,6),'end_s':round(en,6),'duration_s':round(en-st,6),'method':'fixed_window'})
            if idx % 25 == 0: print(f'Processed {idx}/{len(files)} recordings...')
        except Exception as e:
            errors.append({'recording':str(path),'error':repr(e)})
    pd.DataFrame(rows).to_csv(out/'recording_diagnostics.csv',index=False)
    pd.DataFrame(segrows,columns=['recording','segment_id','start_s','end_s','duration_s','method']).to_csv(out/'naalss_manifest.csv',index=False)
    pd.DataFrame(fixedrows,columns=['recording','segment_id','start_s','end_s','duration_s','method']).to_csv(out/'fixed_window_manifest.csv',index=False)
    pd.DataFrame(errors,columns=['recording','error']).to_csv(out/'processing_errors.csv',index=False)
    summary={'input':str(inp),'output':str(out),'recordings_found':len(files),'recordings_processed':len(rows),'errors':len(errors),
             'naalss_candidate_segments':len(segrows),'fixed_windows':len(fixedrows),'fixed_window_s':args.fixed_window,
             'fixed_overlap':args.fixed_overlap,'note':'Counts are descriptive only. Without reference boundaries, they do not establish segmentation accuracy or superiority.'}
    (out/'run_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2)); print(f'\nResults saved to: {out}')

if __name__=='__main__': main()
