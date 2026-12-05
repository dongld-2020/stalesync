import os,json,csv,sys,statistics as st
root=sys.argv[1]
R={}
for t in sorted(os.listdir(root)):
    for sd in sorted(os.listdir(os.path.join(root,t))):
        d=os.path.join(root,t,sd)
        if not os.path.exists(d+'/summary.json'): continue
        s=json.load(open(d+'/summary.json'))
        ev=list(csv.DictReader(open(d+'/eval.csv')))
        va=[(float(e['time_h']),float(e['val_acc']),float(e['acc']),float(e['bytes_up'])/1e9,float(e['bytes_down'])/1e9) for e in ev if e['val_acc']]
        f=s['final']; dl=s.get('downlink',{})
        R[(t,sd)]=dict(sc=sum(v[1] for v in va[-5:])/5,acc=f['acc'],slow=f['acc_slow'],w10=f['client_acc_worst10'],
            up=s['bytes_up_mb']/1e3,down=s['bytes_down_mb']/1e3,tot=(s['bytes_up_mb']+s['bytes_down_mb'])/1e3,
            upl=s['uploads'],steps=s['server_steps'],dlf=dl.get('mean_download_frac'),dlmode=dl.get('mode'),
            refr=dl.get('mean_refresh_density'),div=s['diverged'])
groups={}
for (t,sd),v in R.items(): groups.setdefault(t.split('__')[0],[]).append((t,sd,v))
order=['mode','Kdown','Kup','ef','ratio','clients','conc','extra','special']
for g in order:
    if g not in groups: continue
    print(f"=========== {g}")
    for t,sd,v in sorted(groups[g]):
        name=t.split('__',1)[1] if '__' in t else t
        print(f"  {name:26s} {sd:8s} sc={v['sc']:.3f} test={v['acc']:.3f} slow={v['slow']:.3f} w10={v['w10']:.3f} "
              f"up={v['up']:5.0f} down={v['down']:5.0f} tot={v['tot']:5.0f} GB upl={v['upl']:6d} steps={v['steps']:5d} "
              f"dl={v['dlmode']} frac={v['dlf'] if v['dlf'] is None else round(v['dlf'],3)}")
