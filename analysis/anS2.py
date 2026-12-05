import os,json,csv,sys,statistics as st
root=sys.argv[1]; seeds=['seed42','seed84','seed126']
D={}
for m in sorted(os.listdir(root)):
    for sd in seeds:
        d=os.path.join(root,m,sd)
        if not os.path.exists(d+'/summary.json'): continue
        s=json.load(open(d+'/summary.json'))
        ev=list(csv.DictReader(open(d+'/eval.csv')))
        va=[(float(e['time_h']),float(e['val_acc']),float(e['acc']),float(e['bytes_up'])/1e9,float(e['bytes_down'])/1e9) for e in ev if e['val_acc']]
        f=s['final']; dl=s.get('downlink',{})
        D[(m,sd)]=dict(sc=sum(v[1] for v in va[-5:])/5,acc=f['acc'],slow=f['acc_slow'],w10=f['client_acc_worst10'],
            up=s['bytes_up_mb']/1e3,down=s['bytes_down_mb']/1e3,tot=(s['bytes_up_mb']+s['bytes_down_mb'])/1e3,
            upl=s['uploads'],dlf=dl.get('mean_download_frac'),curve=va)
ms=sorted({m for m,_ in D},key=lambda m:-st.mean([D[(m,s)]['sc'] for s in seeds if (m,s) in D]))
def ms_(v): return f"{st.mean(v):.3f}±{(st.stdev(v) if len(v)>1 else 0):.3f}"
print(f"{'method':14s} {'n':>2} {'val_acc':>13} {'test':>13} {'slow':>13} {'worst10':>13} {'upGB':>6} {'downGB':>7} {'totGB':>6} dlf")
for m in ms:
    S_=[D[(m,s)] for s in seeds if (m,s) in D]
    print(f"{m:14s} {len(S_):2d} {ms_([r['sc'] for r in S_]):>13} {ms_([r['acc'] for r in S_]):>13} {ms_([r['slow'] for r in S_]):>13} {ms_([r['w10'] for r in S_]):>13} "
          f"{st.mean([r['up'] for r in S_]):6.0f} {st.mean([r['down'] for r in S_]):7.0f} {st.mean([r['tot'] for r in S_]):6.0f} {S_[0]['dlf'] if S_[0]['dlf'] is None else round(S_[0]['dlf'],3)}")
print("\nchenh lech THEO CAP voi stalesync (val score):")
for m in ms:
    if m=='stalesync': continue
    ds=[D[('stalesync',s)]['sc']-D[(m,s)]['sc'] for s in seeds if (m,s) in D and ('stalesync',s) in D]
    gb=[D[('stalesync',s)]['tot']-D[(m,s)]['tot'] for s in seeds if (m,s) in D and ('stalesync',s) in D]
    if len(ds)<2: continue
    print(f"  vs {m:14s} {st.mean(ds):+.4f} ± {st.stdev(ds):.4f}  ({', '.join(f'{d:+.3f}' for d in ds)})  luu luong {st.mean(gb):+.0f} GB")
print("\nxep hang tung seed:")
for s in seeds:
    r=[m for m in sorted(ms,key=lambda m:-D[(m,s)]['sc']) if (m,s) in D]
    print(f"  {s:8s} "+" > ".join(f"{m}({D[(m,s)]['sc']:.3f})" for m in r))
