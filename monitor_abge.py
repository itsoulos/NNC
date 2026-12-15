#!/usr/bin/env python3
import argparse, pathlib, re, statistics as st, time, sys, os
p=argparse.ArgumentParser(); p.add_argument('dataset'); p.add_argument('--root',default=os.getenv('ROOT','results_abge_full')); p.add_argument('--watch',type=float,default=5); a=p.parse_args()
methods='standard standard_adam bge_5 bge_5_adam abge_5_20 abge_5_20_adam abge_10_20 abge_10_20_adam'.split()
keys=['TEST ACCURACY','TEST MACRO PRECISION','TEST MACRO RECALL','TEST MACRO F1','TEST MCC','TEST SATURATION (%)','HIDDEN NODES','ELAPSED SECONDS']
color=sys.stdout.isatty(); root=pathlib.Path(a.root)/a.dataset
while True:
 rows=[]
 for m in methods:
  vals=[]; accepts=attempts=0
  for f in (root/m).glob('fold_*_seed_*.log'):
   t=f.read_text(errors='replace'); v=[]
   for k in keys:
    x=re.search(r'^'+re.escape(k)+r' = ([-+\d.eE]+)',t,re.M)
    if not x: break
    v.append(float(x[1]))
   if len(v)!=len(keys): continue
   v[0]*=100; vals.append(v); z=re.findall(r'^ONEHOT LOCAL SUMMARY .*?accepted=(\d+)',t,re.M); accepts+=sum(map(int,z)); attempts+=len(z)
  means=[st.mean(x) for x in zip(*vals)] if vals else [float('nan')]*8
  sd=st.stdev([v[0] for v in vals]) if len(vals)>1 else float('nan')
  rows.append((m,len(vals),means,sd,accepts,attempts))
 if color and a.watch: print('\033[2J\033[H',end='')
 print(f'ABGE | {a.dataset} | completed {sum(r[1] for r in rows)}/240')
 print(f'{"Method":20} {"Runs":>6} {"Acc%":>7} {"SD":>6} {"Prec":>7} {"Recall":>7} {"F1":>7} {"MCC":>7} {"Sat%":>7} {"Nodes":>6} {"Adam":>9} {"Sec":>7}')
 best=[max((r[2][i] for r in rows if r[1]),default=float('nan')) if i<5 else min((r[2][i] for r in rows if r[1]),default=float('nan')) for i in range(8)]
 for m,n,v,sd,ac,at in rows:
  def fmt(i,w,d):
   s=f'{v[i]:{w}.{d}f}' if n else '-'.rjust(w)
   return '\033[32m'+s+'\033[0m' if color and n and v[i]==best[i] else s
  print(f'{m:20} {n:3}/30 {fmt(0,7,2)} {sd:6.2f} '+ ' '.join(fmt(i,7,4) for i in range(1,5))+f' {fmt(5,7,2)} {fmt(6,6,2)} {str(ac)+"/"+str(at) if at else "-":>9} {fmt(7,7,1)}')
 sys.stdout.flush()
 if a.watch<=0 or all(r[1]>=30 for r in rows): break
 time.sleep(a.watch)
