#!/usr/bin/env bash
set -euo pipefail
exec python3 - "$@" <<'PY'
import argparse, pathlib, subprocess, json, os, sys, importlib.util, re, math, fcntl, time
p=argparse.ArgumentParser(); p.add_argument('--dataset',required=True); p.add_argument('--exe',default='./NNC'); p.add_argument('--data-dir',default='~/Desktop/ERGASIES/FeatureConstruction2/datasets/tenfolding'); p.add_argument('--root',default='results_sage_ce'); p.add_argument('--folds',type=int,default=10); p.add_argument('--runs',type=int,default=3); p.add_argument('--seed',type=int,default=1); p.add_argument('--generations',type=int,default=500); p.add_argument('--chromosomes',type=int,default=500); p.add_argument('--fitness',default='cross_entropy'); p.add_argument('--lambda',dest='lam',type=float,default=.01); p.add_argument('--l2-alpha',type=float,default=.0001); p.add_argument('--threshold',type=float,default=5); p.add_argument('--ratio',type=float,default=.5); p.add_argument('--methods',nargs='+',choices=['standard','l2','dsp','dsp_l2','output_l2','dsp_output_l2','selective','selective_l2'],default=['standard','l2','dsp','dsp_l2','output_l2','dsp_output_l2']); p.add_argument('--output-mode',choices=['scalar','onehot'],default='onehot'); p.add_argument('--fitness-cache',choices=['yes','no'],default='yes'); p.add_argument('--l2-output-alpha',type=float,default=.0001); a=p.parse_args()
if min(a.folds,a.runs,a.generations,a.chromosomes)<1 or not 0<a.ratio<=1 or min(a.lam,a.l2_alpha,a.l2_output_alpha)<0 or not all(math.isfinite(x) for x in (a.lam,a.l2_alpha,a.l2_output_alpha,a.threshold,a.ratio)) or a.threshold<=0: p.error('invalid parameters')
exe=pathlib.Path(a.exe).expanduser().resolve(); data=pathlib.Path(a.data_dir).expanduser().resolve(); root=pathlib.Path(a.root)/a.dataset
if not exe.is_file() or not os.access(exe,os.X_OK): p.error(f'executable not found: {exe}')
for fold in range(1,a.folds+1):
    for ext in ('train','test'):
        if not (data/f'{a.dataset}_{fold}.{ext}').is_file(): p.error(f'missing {a.dataset}_{fold}.{ext}')
root.mkdir(parents=True,exist_ok=True)
lock=(root/'.lock').open('w'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
cfg=vars(a).copy(); cfg.update(exe=str(exe),data_dir=str(data)); cfg.pop('root'); config=root/'config.json'
if config.exists() and json.loads(config.read_text())!=cfg: p.error('configuration differs; use another --root')
config.write_text(json.dumps(cfg,indent=2)+'\n')
fields=['TEST ACCURACY','TEST MACRO PRECISION','TEST MACRO RECALL','TEST MACRO F1','TEST MCC','TRAIN SATURATION (%)','TEST SATURATION (%)','HIDDEN NODES','L2 RAW','DSP RAW','TRAIN ACCURACY','TEST BALANCED ACC','TEST SSE','SELECTED NODES','OUTPUT L2 RAW','ELAPSED SECONDS']
def complete(f):
    if not f.exists(): return False
    s=f.read_text(errors='replace')
    for k in fields:
        m=re.findall(r'^'+re.escape(k)+r'\s*=\s*([-+\d.eE]+)',s,re.M)
        try:
            if not m or not math.isfinite(float(m[-1])): return False
        except ValueError: return False
    return bool(re.search(r'^SOLUTION:',s,re.M))
for fold in range(1,a.folds+1):
    for seed in range(a.seed,a.seed+a.runs):
        for method in a.methods:
            folder=root/method/f'fold_{fold:02d}'; folder.mkdir(parents=True,exist_ok=True); log=folder/f'seed_{seed:04d}.log'
            if complete(log): continue
            mode='selective' if method.startswith('selective') else 'dsp' if method.startswith('dsp') else 'none'
            alpha=a.l2_alpha if method in ('l2','dsp_l2','selective_l2') else 0
            cmd=[str(exe),'-p',str(data/f'{a.dataset}_{fold}.train'),'-t',str(data/f'{a.dataset}_{fold}.test'),'-n',str(a.generations),'-c',str(a.chromosomes),'-r',str(seed),'--fitness',a.fitness,'--saturation-method',mode,'--saturation-lambda',str(a.lam),'--saturation-f',str(a.threshold),'--saturation-ratio',str(a.ratio),'--l2-alpha',str(alpha),'--output-mode',a.output_mode,'--fitness-cache',a.fitness_cache,'--l2-output-alpha',str(a.l2_output_alpha if method in ('output_l2','dsp_output_l2') else 0)]
            print(f'{a.dataset} {method} fold={fold} seed={seed}',flush=True)
            tmp=log.with_suffix('.partial')
            start=time.monotonic()
            with tmp.open('w') as out:
                result=subprocess.run(cmd,stdout=out,stderr=subprocess.STDOUT)
                out.write(f'\nELAPSED SECONDS = {time.monotonic()-start:.6f}\n')
            if result.returncode or not complete(tmp): sys.exit(f'Failed/incomplete: {tmp} (exit {result.returncode})')
            tmp.replace(log)
            print(f'Finished in {time.monotonic()-start:.2f} s',flush=True)
print('COMPLETE',flush=True)
PY
