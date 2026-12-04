#!/usr/bin/env python3
import argparse, pathlib, re, statistics, math, time, sys
METHODS=['standard','l2','dsp','dsp_l2','selective','selective_l2']
FIELDS=['TEST ACCURACY','TEST MACRO PRECISION','TEST MACRO RECALL','TEST MACRO F1','TEST MCC','TRAIN SATURATION (%)','TEST SATURATION (%)','HIDDEN NODES','L2 RAW','DSP RAW','TRAIN ACCURACY','TEST BALANCED ACC','TEST SSE','SELECTED NODES','OUTPUT L2 RAW','ELAPSED SECONDS']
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
    import json, shutil
    p=argparse.ArgumentParser()
    p.add_argument('dataset'); p.add_argument('--root',default='results_sage_ce')
    p.add_argument('--watch',type=float,default=0); p.add_argument('--no-color',action='store_true')
    p.add_argument('--details',action='store_true',help='show additional metrics in a second compact table')
    a=p.parse_args()
    if a.watch<0 or not math.isfinite(a.watch): p.error('--watch must be finite and nonnegative')
    root=pathlib.Path(a.root)/a.dataset
    color=sys.stdout.isatty() and not a.no_color
    def paint(s,c): return f'\033[{c}m{s}\033[0m' if color else s
    primary=[('Acc %','TEST ACCURACY',100,2),('Prec','TEST MACRO PRECISION',1,3),('Recall','TEST MACRO RECALL',1,3),('F1','TEST MACRO F1',1,3),('MCC','TEST MCC',1,3),('Sat test %','TEST SATURATION (%)',1,2),('Nodes','HIDDEN NODES',1,2),('Sec','ELAPSED SECONDS',1,1)]
    extra=[('Train acc %','TRAIN ACCURACY',100,2),('Sat train %','TRAIN SATURATION (%)',1,2),('Bal acc','TEST BALANCED ACC',1,3),('Test SSE','TEST SSE',1, None),('DSP raw','DSP RAW',1,None),('L2 raw','L2 RAW',1,None),('Selected','SELECTED NODES',1,2),('Out L2','OUTPUT L2 RAW',1,None)]
    while True:
        if a.watch and sys.stdout.isatty(): print('\033[2J\033[H',end='')
        try: cfg=json.loads((root/'config.json').read_text())
        except (FileNotFoundError,json.JSONDecodeError):
            print(f'Waiting for {root}/config.json',flush=True)
            if not a.watch: return
            time.sleep(a.watch); continue
        total=cfg['folds']*cfg['runs']; methods=cfg['methods']
        rows={m:[d for f in (root/m).glob('fold_*/seed_*.log') if (d:=parse(f)) is not None] for m in methods}
        print(f'SA-GE | {a.dataset} | {cfg["generations"]} generations | {cfg.get("output_mode","scalar")} | {cfg["fitness"]} | mean ± sample SD')
        print(f'Completed: {sum(map(len,rows.values()))}/{total*len(methods)} | {time.strftime("%H:%M:%S")}')
        def table(cols):
            means={k:{m:statistics.mean(d[k] for d in ds)*scale for m,ds in rows.items() if ds} for _,k,scale,_ in cols}
            cells={}
            for m,ds in rows.items():
                for _,k,scale,prec in cols:
                    if not ds: cells[m,k]='—'; continue
                    fmt=lambda x: format(x,'.3g' if prec is None else f'.{prec}f')
                    cells[m,k]=fmt(means[k][m])+'±'+(fmt(statistics.stdev(d[k] for d in ds)*scale) if len(ds)>1 else '—')
            widths=[max(len(label),max((len(cells[m,k]) for m in methods),default=0)) for label,k,_,_ in cols]
            # Split columns on narrow terminals, retaining one row per method per panel.
            limit=shutil.get_terminal_size((160,24)).columns if sys.stdout.isatty() else 200
            groups=[]; group=[]; used=29
            for col,w in zip(cols,widths):
                if group and used+w+2>limit: groups.append(group); group=[]; used=29
                group.append((col,w)); used+=w+2
            if group: groups.append(group)
            for group in groups:
                header=f'{"METHOD":<18} {"RUNS":>9}'+''.join(f'  {c[0]:>{w}}' for c,w in group)
                print('\n'+header); print('-'*len(header))
                for m,ds in rows.items():
                    n=len(ds); line=f'{m.upper():<18} '+paint(f'{n}/{total:0d}'.rjust(9),'32' if n==total else '33')
                    for (_,k,_,_),w in group:
                        val=cells[m,k].rjust(w); v=means[k]
                        if m in v and len(v)>1 and k!='SELECTED NODES':
                            best=(min if k in ('TRAIN SATURATION (%)','TEST SATURATION (%)','HIDDEN NODES','TEST SSE','DSP RAW','L2 RAW','OUTPUT L2 RAW','ELAPSED SECONDS') else max)(v.values())
                            if math.isclose(v[m],best,rel_tol=1e-10,abs_tol=1e-12): val=paint(val,'32')
                        line+='  '+val
                    print(line)
        table(primary)
        if a.details: table(extra)
        print('\nGreen: best observed mean (not statistical significance); —: unavailable SD/data.',flush=True)
        if not a.watch or all(len(ds)==total for ds in rows.values()): break
        time.sleep(a.watch)
if __name__=='__main__':
    try: main()
    except KeyboardInterrupt: pass
