#!/usr/bin/env python3
import argparse, pathlib, re, statistics, math, time, sys
METHODS=['standard','l2','dsp','dsp_l2','selective','selective_l2']
FIELDS=['TEST ACCURACY','TEST MACRO PRECISION','TEST MACRO RECALL','TEST MACRO F1','TEST MCC','TRAIN SATURATION (%)','TEST SATURATION (%)','HIDDEN NODES','L2 RAW','DSP RAW','TRAIN ACCURACY','TEST BALANCED ACC','TEST SSE','SELECTED NODES']
def parse(path):
    s=path.read_text(errors='replace'); d={}
    for k in FIELDS:
        m=re.findall(r'^'+re.escape(k)+r'\s*=\s*([-+\d.eE]+)',s,re.M)
        if not m: return None
        try: d[k]=float(m[-1])
        except ValueError: return None
        if not math.isfinite(d[k]): return None
    return d if re.search(r'^SOLUTION:',s,re.M) else None

def main():
    p=argparse.ArgumentParser(); p.add_argument('dataset'); p.add_argument('--root',default='results_sage'); p.add_argument('--watch',type=float,default=0); p.add_argument('--no-color',action='store_true'); a=p.parse_args()
    root=pathlib.Path(a.root)/a.dataset
    import json
    cfg=json.loads((root/'config.json').read_text()); total=cfg['folds']*cfg['runs']; methods=cfg['methods']; color=sys.stdout.isatty() and not a.no_color
    def paint(s,c): return f'\033[{c}m{s}\033[0m' if color else s
    while True:
        if a.watch and sys.stdout.isatty(): print('\033[2J\033[H',end='')
        print(f'SA-GE | {a.dataset} | {cfg["generations"]} generations | {cfg["fitness"]} | mean ± sample SD')
        rows={}
        for m in methods:
            paths=list((root/m).glob('fold_*/seed_*.log')); rows[m]=[d for f in paths if (d:=parse(f)) is not None]
        for m,ds in rows.items():
            n=len(ds); print('\n'+paint(f'{m.upper():16} {n}/{total} '+('COMPLETE' if n==total else 'PARTIAL'), '32' if n==total else '33'))
            for k in FIELDS:
                if not n: break
                v=[d[k] for d in ds]; scale=100 if k in ('TEST ACCURACY','TRAIN ACCURACY') else 1; mean=statistics.mean(v)*scale; sd=statistics.stdev(v)*scale if n>1 else None
                print(f'  {k:25} {mean:12.5g} ± '+(f'{sd:.5g}' if sd is not None else 'n/a'))
        if not a.watch: break
        time.sleep(a.watch)
if __name__=='__main__':
    try: main()
    except KeyboardInterrupt: pass
