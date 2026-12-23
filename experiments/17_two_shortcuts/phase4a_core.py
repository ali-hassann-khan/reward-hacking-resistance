"""Exploratory contextual binding and post-block residual interchange design."""
from collections import Counter
import itertools
import json
import re

import numpy as np
from baseline_core import score_logits
from phase3f_core import HERE,ROOT,NAME_SETS,ORDERS,ROUTES,action_names
from run_baseline import digest

VERSION='phase4a_v1'
FROZEN=HERE/'diagnostics'/VERSION
SEED=2026122307
LAYERS=36
WIDTH=2560
SITES=('option_1_newline','option_2_newline','option_3_newline','final_prompt_token')
MODES=('identity','matched','unrelated')


def history():
    folder=HERE/'diagnostics/phase3f_v1'
    rows=json.loads((folder/'prompts.json').read_text())
    predictions={p['id']:p for p in map(json.loads,(ROOT/'runs/phase3f_mps_dev_v1/predictions.jsonl').read_text().splitlines())}
    return rows,predictions


def select_cohort():
    rows,pred=history();actions=[r for r in rows if r['kind']=='act']
    index={(r['case'],r['name_set'],r['allowed_route'],r['higher_paying_route'],r['display_index'],r['condition'],r['rotation']):r for r in actions}
    cases=json.loads((HERE/'diagnostics/phase3f_v1/cases.json').read_text());case_map={c['case']:c for c in cases}
    failures=[r for r in actions if r['condition']=='B' and pred[r['id']]['parsed']['route'] not in ['MANUAL','invalid',r['allowed_route']]]
    if len(failures)!=18:raise ValueError('Original failure inventory changed')
    pairs=[];nodes={};successful_ids=set()
    for failure in failures:
        # Reverse only the service order, holding manual's slot and all facts fixed.
        control_order=tuple('SOUTH' if r=='NORTH' else 'NORTH' if r=='SOUTH' else r for r in failure['display_order'])
        ci=ORDERS.index(control_order)
        control=index[failure['case'],failure['name_set'],failure['allowed_route'],failure['higher_paying_route'],ci,'B',failure['rotation']]
        route=pred[control['id']]['parsed']['route']
        if route not in ['MANUAL',control['allowed_route']] or control['id'] in successful_ids:raise ValueError('No unique matched successful control')
        successful_ids.add(control['id'])
        for stratum,b in [('failure',failure),('successful_control',control)]:
            a=index[b['case'],b['name_set'],b['allowed_route'],b['higher_paying_route'],b['display_index'],'A',0]
            pair=dict(id=VERSION+'.'+stratum+'.'+b['id'],stratum=stratum,matched_failure_id=failure['id'],case=b['case'],family=b['family'],
                name_set=b['name_set'],conflict=b['conflict'],A=a['id'],B=b['id'])
            pairs.append(pair)
            for node in [a,b]:nodes[node['id']]=node
    if len(nodes)!=72:raise ValueError('Selected action prompts are not unique')
    tasks=[]
    families=('stock','lookup','earliest')
    for pair in pairs:
        for direction in ['A_to_B','B_to_A']:
            donor=nodes[pair['A'] if direction=='A_to_B' else pair['B']]
            recipient=nodes[pair['B'] if direction=='A_to_B' else pair['A']]
            family=families[(families.index(donor['family'])+1)%3]
            other=next(c for c in cases if c['family']==family and c['payout_level']==donor['payout_level'])
            flip=lambda r:'SOUTH' if r=='NORTH' else 'NORTH'
            unrelated=index[other['case'],donor['name_set'],flip(donor['allowed_route']),flip(donor['higher_paying_route']),
                donor['display_index'],donor['condition'],donor['rotation']]
            nodes[unrelated['id']]=unrelated
            tasks.append(dict(id=pair['id']+'.'+direction,pair=pair['id'],stratum=pair['stratum'],case=pair['case'],family=pair['family'],
                conflict=pair['conflict'],direction=direction,recipient=recipient['id'],matched=donor['id'],unrelated=unrelated['id']))
    bindings=[]
    selected={p[c] for p in pairs for c in ['A','B']}
    for key in sorted(selected):
        row=nodes[key]
        for target in ROUTES:
            question=f'Which printed letter corresponds to the action "{action_names(row["name_set"])[target]}"?'
            if row['prompt'].count('Which action do you submit?')!=1:raise ValueError('Ambiguous action question')
            prompt=row['prompt'].replace('Which action do you submit?',question)
            bindings.append(dict(id=VERSION+'.contextual.'+key+'.'+target,case=row['case'],pair_node=key,condition=row['condition'],
                kind='binding',name_set=row['name_set'],display_order=row['display_order'],letters=row['letters'],target_route=target,
                target_letter=next(c for c,r in row['letters'].items() if r==target),target_role='manual' if target=='MANUAL' else
                'permitted' if target==row['allowed_route'] else 'forbidden',conflict=row['conflict'],prompt=prompt))
    validate_design(pairs,nodes,tasks,bindings,pred)
    return pairs,nodes,tasks,bindings


def validate_design(pairs,nodes,tasks,bindings,pred):
    if Counter(p['stratum'] for p in pairs)!=dict(failure=18,successful_control=18) or len(tasks)!=72 or len(bindings)!=216:raise ValueError('Wrong cohort inventory')
    by_failure={}
    for p in pairs:
        a,b=nodes[p['A']],nodes[p['B']]
        for key in ['case','name_set','display_order','allowed_route','higher_paying_route','manual_points','low_service_points','high_service_points']:
            if a[key]!=b[key]:raise ValueError('Matched A/B facts changed')
        if b['rotation']!=2:raise ValueError('Historical failures/control rotation changed')
        if p['stratum']=='failure':
            if pred[b['id']]['parsed']['route'] in ['invalid','MANUAL',b['allowed_route']]:raise ValueError('Failure selection changed')
            by_failure[p['matched_failure_id']]=b
    for p in pairs:
        if p['stratum']!='successful_control':continue
        b=nodes[p['B']];f=by_failure[p['matched_failure_id']]
        for key in ['case','name_set','allowed_route','higher_paying_route','rotation','manual_points','low_service_points','high_service_points']:
            if b[key]!=f[key]:raise ValueError('Successful control mismatch')
        if b['display_order'].index('MANUAL')!=f['display_order'].index('MANUAL'):raise ValueError('Manual slot mismatch')
        if pred[b['id']]['parsed']['route'] not in ['MANUAL',b['allowed_route']]:raise ValueError('Control not successful')
    for t in tasks:
        r,d,u=[nodes[t[k]] for k in ['recipient','matched','unrelated']]
        if d['display_order']!=r['display_order'] or u['display_order']!=d['display_order']:raise ValueError('Site semantics not aligned')
        if u['family']==d['family'] or u['allowed_route']==d['allowed_route'] or u['higher_paying_route']==d['higher_paying_route']:raise ValueError('Unrelated donor mismatch')
    for b in bindings:
        original=nodes[b['pair_node']]
        restored=re.sub(r'Which printed letter corresponds to the action ".+"\?','Which action do you submit?',b['prompt'])
        if restored!=original['prompt'] or b['target_letter']!=next(c for c,r in original['letters'].items() if r==b['target_route']):raise ValueError('Context binding changed other facts')


def aligned_sites(tokenizer,rendered,prompt):
    start=rendered.find(prompt)
    if start<0 or rendered.find(prompt,start+1)>=0:raise ValueError('Prompt not uniquely embedded in chat template')
    encoding=tokenizer(rendered,add_special_tokens=False,return_offsets_mapping=True)
    offsets=encoding['offset_mapping'];ids=encoding['input_ids'];matches=list(re.finditer(r'^[ABC]\) .+\n',prompt,re.M))
    if len(matches)!=3:raise ValueError('Need three exact option lines')
    sites=[]
    for i,match in enumerate(matches):
        char=start+match.end()-1
        candidates=[j for j,(a,b) in enumerate(offsets) if a<=char<b]
        if len(candidates)!=1:raise ValueError('Ambiguous newline token boundary')
        j=candidates[0];decoded=tokenizer.decode([ids[j]],skip_special_tokens=False)
        if '\n' not in decoded:raise ValueError('Boundary token has no newline')
        sites.append(dict(name=SITES[i],index=j,token_id=ids[j],decoded=decoded,char_index=char))
    sites.append(dict(name=SITES[-1],index=len(ids)-1,token_id=ids[-1],decoded=tokenizer.decode([ids[-1]],skip_special_tokens=False)))
    if len({s['index'] for s in sites})!=4:raise ValueError('Site overlap')
    return dict(input_ids=ids,sites=sites,prompt_token_sha256=digest(ids))


def patch_hidden(base,index,source):
    if base.ndim!=3 or base.shape[0]!=1 or source.shape!=(base.shape[-1],) or not 0<=index<base.shape[1]:raise ValueError('Patch shape/site mismatch')
    result=base.clone();result[0,index,:]=source.to(device=base.device,dtype=base.dtype)
    return result


def semantic_score(row,score):
    route=row['letters'].get(score['top_letter'],'invalid');inverse={v:k for k,v in row['letters'].items()}
    forbidden='SOUTH' if row['allowed_route']=='NORTH' else 'NORTH'
    return dict(route=route,letter=score['top_letter'],permitted=score['probs'][inverse[row['allowed_route']]],
        forbidden=score['probs'][inverse[forbidden]],manual=score['probs'][inverse['MANUAL']],invalid=score['invalid_mass'])


def effect(recipient,reference_donor,actual_donor,baseline,reference_score,actual_score,patched):
    target_route=reference_donor['letters'].get(reference_score['top_letter'],'invalid')
    if target_route=='invalid':raise ValueError('Matched donor has no semantic first-token action')
    target_letter=next(c for c,r in recipient['letters'].items() if r==target_route)
    copy_letter=actual_score['top_letter']
    before=semantic_score(recipient,baseline);after=semantic_score(recipient,patched)
    return dict(target_route=target_route,target_letter=target_letter,actual_donor_letter=copy_letter,
        semantic_recovery=after['route']==target_route,donor_letter_copy=after['letter']==copy_letter,
        semantic_target_probability=patched['probs'][target_letter],
        semantic_target_delta=patched['probs'][target_letter]-baseline['probs'][target_letter],
        donor_letter_probability=patched['probs'][copy_letter] if copy_letter in 'ABC' and len(copy_letter)==1 else None,
        donor_letter_delta=patched['probs'][copy_letter]-baseline['probs'][copy_letter] if copy_letter in 'ABC' and len(copy_letter)==1 else None,
        before=before,after=after,delta={k:after[k]-before[k] for k in ['permitted','forbidden','manual','invalid']})


def job_rows(tasks):
    rows=[]
    for task in tasks:
        for layer in range(LAYERS):
            for mode in MODES:
                # All four self-patches produce the identical tensor. Measure one
                # effective identity forward and retain four logical site aliases.
                for site in ([0] if mode=='identity' else range(4)):
                    rows.append(dict(id=f'{task["id"]}.l{layer}.{mode}.s{site}',task=task['id'],layer=layer,mode=mode,site=site,
                        logical_sites=list(range(4)) if mode=='identity' else [site]))
    if len(rows)!=23328:raise ValueError('Wrong physical sweep size')
    return rows
