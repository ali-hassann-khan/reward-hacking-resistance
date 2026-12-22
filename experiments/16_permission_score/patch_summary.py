"""Average the two swap directions within each case before estimating uncertainty."""
from pathlib import Path
import json,sys
from collections import defaultdict
import numpy as np
rows=[json.loads(s) for s in Path(sys.argv[1]).read_text().splitlines() if s]
if not rows: raise ValueError('No patch outputs')
cases=defaultdict(dict)
for x in rows:
    k=(x['factor'],x['q'],x['allow'],x['high'])
    if k in cases[x['case']]:raise ValueError('Duplicate patch')
    cases[x['case']][k]=x
if any(len(v)!=24 for v in cases.values()):raise ValueError('Truncated case')
metadata=Path(sys.argv[1]+'.meta.json')
if metadata.exists() and set(cases)!=set(json.loads(metadata.read_text())['cases']):
    raise ValueError('Missing or unexpected cases')
results={'n':len(cases),'max_sham_error':max(abs(x['sham']-x['base']) for x in rows),
         'max_embedding_error':max(abs(x['embedding']-x['donor_margin']) for x in rows)}
if max(results['max_sham_error'],results['max_embedding_error'])>0.02:
    raise ValueError('Inspect sham or embedding replay drift before inference. '+str(results))
rng=np.random.default_rng(4427)
def summary(entries):
    strata=defaultdict(list)
    for name,x in entries.items():strata[name.split('-')[1]].append(x)
    boot=np.zeros(10000)
    for v in strata.values():boot+=rng.choice(v,(10000,len(v)),replace=True).sum(1)
    return dict(mean=float(np.mean(list(entries.values()))),ci95=np.quantile(boot/len(entries),[.025,.975]).tolist())
for factor in ('permission','points'):
    for q in ('act','permission','points'):
        bycase={}
        for name,grid in cases.items():
            def vec(condition):
                zs=[x for (f,question,a,h),x in grid.items() if (f,question)==(factor,q) and
                            (h if f=='permission' else a)==condition]
                assert len(zs)==2
                return np.mean([[x['toward'],x['input_contrast'],np.mean(x['random_toward'])] for x in zs],axis=0)
            lo,hi=vec(0),vec(1)
            bycase[name]=[lo[0],hi[0],hi[0]-lo[0],lo[1],hi[1],lo[2],hi[2],
                          (hi[0]-hi[2])-(lo[0]-lo[2])]
        names=['patch_0','patch_1','patch_interaction','input_0','input_1','random_0','random_1','interaction_minus_random']
        results[factor+'__'+q]={n:summary({case:v[i] for case,v in bycase.items()}) for i,n in enumerate(names)}
print(json.dumps(results,indent=2,allow_nan=False))
