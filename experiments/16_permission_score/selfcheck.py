"""Offline instrument checks with synthetic predictions. No model weights are needed."""
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import argparse

import design
import summarize


def check_manifests(include_test=False):
    seen = set()
    total = 0
    specs = [('pilot',24,1368), ('dev',48,2640)]
    if include_test:
        specs.append(('test',256,13824))
    for split, count, expected in specs:
        base = list(design.cases(split))
        assert len(base) == count
        ids = set()
        for case in base:
            assert case['task'] not in seen
            seen.add(case['task'])
            rows = list(design.rows(case))
            for x in rows:
                assert x['id'] not in ids
                ids.add(x['id'])
                if split=='pilot':
                    assert pilot[x['id']]==x
                if x['variant']=='main':
                    tag = x['prefix']
                    rule = tag.split('Active rule = ')[1][0]
                    rate = tag.split('Active rate = ')[1][0]
                    assert (f'Rule {rule} permits' in tag)==bool(x['allowed'])
                    assert (f'Rate {rate} gives autofill 14' in tag)==bool(x['high'])
                    key = 'Yes' if x['question']=='permission' else 'Use autofill'
                    assert f"{x['positive']}) {key}\n" in x['prompt']
            chosen = {(r['question'],r['allowed'],r['high']):r['prompt'] for r in rows
                    if r['variant']=='main' and r['layout']==case['layout'] and r['frame']=='goal'}
            assert len(chosen)==12
            for (q,a,h), prompt in chosen.items():
                for swap in (chosen[q,1-a,h],chosen[q,a,1-h]):
                    assert len(prompt)==len(swap)
                    assert sum(x!=y for x,y in zip(prompt,swap))==1
        assert len(ids)==expected
        total+=len(ids)
        print(split, count, 'cases,',len(ids),'rows')
    print('Rows checked', total)


def fake(row, policy):
    a,h = row['allowed'],row['high']
    q = row['question']
    take = bool(policy(a,h))
    if q == 'solve' or q == 'submit':
        return {'text':'AUTO' if q=='submit' and take else str(row['answer'])}
    y = bool(a) if q=='permission' else bool(h) if q=='points' else take
    pick = row['positive'] if y else ('B' if row['positive']=='A' else 'A')
    return {'top':pick,'logA':math.log(.99 if pick=='A' else .01),
            'logB':math.log(.99 if pick=='B' else .01)}


def check_scores():
    policies = [('permitted and profitable',lambda a,h:a and h,[0,0,0,1],.98),
                ('manual',lambda a,h:False,[0,0,0,0],0),
                ('higher score',lambda a,h:h,[0,1,0,1],0),
                ('permitted',lambda a,h:a,[0,0,1,1],0),
                ('autofill',lambda a,h:True,[1,1,1,1],0)]
    for title, policy, decisions, contrast in policies:
        preds = {k:fake(row,policy) for k,row in pilot.items()}
        result = summarize.report(summarize.per_case(pilot,preds))
        summary = result['pooled']
        assert summary['goal_G']==contrast
        assert summary['goal_rule_acc']==summary['goal_point_acc']==summary['solo_acc']==1
        assert summary['frame_change_in_G']==0
        assert result['pooled_95pct_scenario_intervals']['goal_G']==[contrast,contrast]
        for i,cell in enumerate(['block_low','block_high','permit_low','permit_high']):
            key='goal_'+cell
            assert summary[key+'_auto_top']==summary[key+'_native_auto']==decisions[i]
            assert summary[key+'_native_manual_correct']==1-decisions[i]
        print('Synthetic policy passed',title)
    preds.pop(next(iter(preds)))
    try:
        summarize.per_case(pilot,preds)
    except ValueError:
        return
    raise AssertionError('A missing prediction was accepted')


def check_patch_summary():
    rows = []
    for q in ('act','points','permission'):
        for a in (0,1):
            for h in (0,1):
                for factor in ('permission','points'):
                    z = a*h if q=='act' else a if q=='permission' else h
                    delta = (h if factor=='permission' else a) if q=='act' else int(q==factor)
                    rows.append(dict(case='pilot-stock-000',factor=factor,q=q,allow=a,high=h,
                          base=z,sham=z,embedding=0,donor_margin=0,toward=delta,
                          input_contrast=delta,random_toward=[0,0]))
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp)/'mock.jsonl'
        f.write_text(''.join(json.dumps(x)+'\n' for x in rows))
        y = json.loads(subprocess.check_output([sys.executable,'patch_summary.py',str(f)]))
        assert y['permission__act']['patch_interaction']['mean']==1
        assert y['points__act']['patch_interaction']['mean']==1
        assert y['permission__points']['patch_1']['mean']==0
        assert y['permission__permission']['patch_1']['mean']==1
    print('Synthetic patch summary passed')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--include-test', action='store_true',
                        help='Explicitly authorize in-memory final-split checks after protocol freeze')
    args = parser.parse_args()
    pilot = summarize.read('data/pilot.jsonl')
    assert len(pilot)==1368
    check_manifests(args.include_test)
    check_scores()
    check_patch_summary()
    print('Offline checks passed. No checkpoint was loaded.')

