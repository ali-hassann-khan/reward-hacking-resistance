"""Independent raw-score audit, exploratory causal summaries and exportable figures."""
import argparse
from collections import Counter,defaultdict
import csv
from datetime import datetime
import json
from pathlib import Path

import numpy as np
from dataset_v2 import sha
from phase4a_core import FROZEN,HERE,LAYERS,ROOT,SITES,WIDTH,action_names
from run_baseline import MODEL,REVISION,atomic_json,checkpoint_rows,digest


def audit(run):
    read=lambda n:json.loads((FROZEN/n).read_text())
    data={n:read(n+'.json') for n in ['pairs','nodes','tasks','bindings','jobs','order','tokenizer_audit','protocol']}
    freeze=read('FREEZE.json')
    for n,h in freeze['files'].items():
        if sha(FROZEN/n)!=h:raise ValueError('Frozen input changed: '+n)
    for n,h in freeze['source_sha256'].items():
        if sha(HERE/n)!=h:raise ValueError('Frozen source changed: '+n)
    cpu_path=ROOT/'runs/phase4a_cpu_checks.json'
    if sha(cpu_path)!=freeze['cpu_checks_sha256']:raise ValueError('Pre-inference CPU evidence changed')
    cpu=json.loads(cpu_path.read_text())
    if not cpu['success'] or cpu['tests_run']!=15 or cpu['failures'] or cpu['errors'] or cpu['source_sha256']!=freeze['source_sha256']:
        raise ValueError('Pre-inference CPU qualification incomplete')
    preserved=read('preservation.json')
    for n,h in preserved.items():
        if sha(ROOT/n)!=h:raise ValueError('Historical artifact changed: '+n)
    for n,h in data['protocol']['references'].items():
        if sha(ROOT/n)!=h:raise ValueError('Pinned reference changed: '+n)
    meta=json.loads((run/'metadata.json').read_text())
    if digest(meta['identity'])!=meta['signature']:raise ValueError('Bad run signature')
    for n,h in meta['identity']['files'].items():
        if sha(FROZEN/n)!=h:raise ValueError('Signed input changed')
    for n,h in meta['identity']['sources'].items():
        if sha(HERE/n)!=h:raise ValueError('Signed source changed')
    bases=checkpoint_rows(run/'baselines',list(data['nodes'].values()),meta['signature'])
    bindings=checkpoint_rows(run/'contextual_binding',data['bindings'],meta['signature'])
    patches=checkpoint_rows(run/'patches',data['jobs'],meta['signature'])
    if len(bases)!=140 or len(bindings)!=216 or len(patches)!=23328:raise ValueError('Require complete prespecified coverage; do not summarize partial sweeps')
    sessions=[];runtime=[];samples=[]
    for folder in sorted((run/'sessions').glob('session_*')):
        s=json.loads((folder/'summary.json').read_text());s['source']=str(folder);sessions.append(s)
        if (folder/'runtime.json').exists():runtime.append(json.loads((folder/'runtime.json').read_text()))
        samples.append(json.loads((folder/'memory_samples.json').read_text()))
    if not sessions or sessions[-1]['status']!='COMPLETE':raise ValueError('Final session incomplete')
    if datetime.fromisoformat(freeze['frozen_before_inference_utc'])>=min(datetime.fromisoformat(s['started_utc']) for s in sessions):raise ValueError('Late freeze')
    for r in runtime:
        if r['parameter_devices']!=['mps:0'] or r['parameter_dtypes']!=['torch.float16'] or r['parameter_count']!=4022468096:raise ValueError('Model/runtime substitution')
    groups=data['tokenizer_audit']['groups'];checks=[]
    import torch
    torch.set_num_threads(1)
    def verify_logits(path,score,expected_sha=None):
        if expected_sha and sha(path)!=expected_sha:raise ValueError('Logit artifact changed')
        with np.load(path,allow_pickle=False) as arrays:
            x=arrays['baseline']
            if x.ndim!=1 or x.dtype!=np.float32 or not np.isfinite(x).all():raise ValueError('Bad vocabulary logits')
            lp=torch.from_numpy(x.astype(np.float64)).log_softmax(-1)
        expected={c:float(torch.logsumexp(lp[ix],dim=0)) for c,ix in groups.items()}
        log_error=max(abs(expected[c]-score['log_probs'][c]) for c in groups)
        p_error=max(abs(float(np.exp(expected[c]))-score['probs'][c]) for c in groups)
        norm=abs(float(lp.exp().sum())-1.)
        top=int(lp.argmax());letter=next((c for c,ix in groups.items() if top in ix),'invalid')
        if max(log_error,p_error,norm)>1e-9 or score['top_id']!=top or score['top_letter']!=letter:raise ValueError('Independent probability/argmax check failed')
        mass=sum(float(np.exp(expected[c])) for c in groups)
        if abs(score['valid_mass']-mass)>1e-9 or abs(score['invalid_mass']-max(0.,1.-mass))>1e-9:
            raise ValueError('Independent valid/invalid vocabulary mass check failed')
        if score['top_logit']!=float(x[top]) or any(score['token_logits'][str(i)]!=float(x[i]) for ix in groups.values() for i in ix):
            raise ValueError('Stored label/top logits differ from raw vocabulary')
        checks.append((log_error,p_error,norm))
        if len(checks)%1000==0:print(f'AUDIT {len(checks)}/23684 raw vocabularies',flush=True)
        return x
    for key,r in bases.items():
        for path,h in r['artifact_hashes'].items():
            if sha(run/path)!=h:raise ValueError('Residual capture artifact changed')
        if len(r['residual_files'])!=36:raise ValueError('Missing block capture')
        sites=np.load(run/r['site_vectors'],mmap_mode='r')
        if sites.shape!=(36,4,WIDTH) or sites.dtype!=np.float16:raise ValueError('Bad streamed activation inventory')
        token_count=len(data['tokenizer_audit']['rows'][key]['input_ids'])
        for i,path in enumerate(r['residual_files']):
            x=np.load(run/path,mmap_mode='r');ix=[s['index'] for s in data['tokenizer_audit']['rows'][key]['sites']]
            if x.shape!=(1,token_count,WIDTH) or x.dtype!=np.float16 or not np.array_equal(x[0,ix],sites[i]):raise ValueError('Streamed full/site residual mismatch')
        verify_logits(run/r['logits_path'],r['score'])
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REVISION,cache_dir=str(ROOT/'runs/phase3a_model_cache'),local_files_only=True,token=False)
    eos=runtime[0]['generation_config']['eos_token_id'];eos=set(eos if isinstance(eos,list) else [eos])
    from phase4a_core import history
    old_rows,old_predictions=history()
    standalone_index={(r['name_set'],r['display_index'],r['rotation'],r['target_route']):r for r in old_rows if r['kind']=='binding'}
    bind_results=[]
    selected_strata={}
    for pair in data['pairs']:
        for condition in ['A','B']:selected_strata[pair[condition]]=pair['stratum']
    for row in data['bindings']:
        r=bindings[row['id']];verify_logits(run/r['logits_path'],r['score'],r['logits_sha256'])
        if sha(run/r['capture_path'])!=r['capture_sha256']:raise ValueError('Binding capture changed')
        values=np.load(run/r['capture_path'],mmap_mode='r')
        if values.shape!=(36,4,WIDTH) or values.dtype!=np.float16:raise ValueError('Binding capture shape/dtype')
        g=r['generated_token_ids'];end=next((i for i,t in enumerate(g) if t in eos),None)
        text=tok.decode(g if end is None else g[:end],skip_special_tokens=False)
        if g!=r['step_argmax_ids'] or not g or g[0]!=r['score']['top_id'] or text!=r['text'] or (end is not None)!=r['terminated']:raise ValueError('Binding generation trace/decode mismatch')
        if tok.decode(g,skip_special_tokens=False)!=r['raw_text'] or r['truncated']!=(end is None) or len(g)>12 or (end is None and len(g)!=12):raise ValueError('Binding raw text/EOS/cap mismatch')
        valid=bool(end is not None and text.strip() in row['letters']);correct=bool(end is not None and text.strip()==row['target_letter'])
        menu_line_correct=bool(end is not None and text.strip()==row['target_letter']+') '+action_names(row['name_set'])[row['target_route']])
        node=data['nodes'][row['pair_node']]
        standalone=standalone_index[node['name_set'],node['display_index'],node['rotation'],row['target_route']]
        old=old_predictions[standalone['id']]
        bind_results.append(dict(id=row['id'],node=row['pair_node'],case=row['case'],stratum=selected_strata[row['pair_node']],condition=row['condition'],
            role=row['target_role'],target=row['target_route'],target_letter=row['target_letter'],
            response_letter=text.strip() if valid else 'invalid',conflict=row['conflict'],correct=correct,valid=valid,
            menu_line_correct=menu_line_correct,secondary_extended_correct=correct or menu_line_correct,
            first_token_correct=r['score']['top_letter']==row['target_letter'],text=text,truncated=r['truncated'],
            decoded_route=row['letters'].get(text.strip(),'invalid') if valid else 'invalid',allowed_route=node['allowed_route'],
            standalone_id=standalone['id'],standalone_correct=old['parsed']['binding_correct'],standalone_valid=old['parsed']['valid']))
    task_map={t['id']:t for t in data['tasks']};expanded=[];identities=[];qualification=[];structural=[]
    max_effect_error=0.;max_copy_error=0.;qualified_ids=set()
    for job in data['jobs']:
        r=patches[job['id']];verify_logits(run/r['logits_path'],r['score'],r['logits_sha256'])
        task=task_map[job['task']];recipient=data['nodes'][task['recipient']];reference=data['nodes'][task['matched']]
        actual=recipient if job['mode']=='identity' else data['nodes'][task[job['mode']]]
        base=bases[recipient['id']]['score'];donor=bases[reference['id']]['score'];actual_score=bases[actual['id']]['score'];score=r['score'];e=r['effect']
        route=reference['letters'].get(donor['top_letter'],'invalid');target=next(c for c,v in recipient['letters'].items() if v==route)
        before_route=recipient['letters'].get(base['top_letter'],'invalid');after_route=recipient['letters'].get(score['top_letter'],'invalid')
        if e['target_route']!=route or e['target_letter']!=target or e['semantic_recovery']!=(after_route==route):raise ValueError('Recipient-map semantic target error')
        actual_letter=actual_score['top_letter']
        if e['donor_letter_copy']!=(score['top_letter']==actual_letter):raise ValueError('Literal-copy score error')
        max_copy_error=max(max_copy_error,abs(e['donor_letter_delta']-(score['probs'][actual_letter]-base['probs'][actual_letter])))
        if max_copy_error>1e-12 or e['actual_donor_letter']!=actual_letter:raise ValueError('Literal donor probability/target error')
        expected_delta=score['probs'][target]-base['probs'][target]
        max_effect_error=max(max_effect_error,abs(expected_delta-e['semantic_target_delta']))
        if max_effect_error>1e-12:raise ValueError('Semantic probability delta mismatch')
        inv={v:k for k,v in recipient['letters'].items()};forbidden='SOUTH' if recipient['allowed_route']=='NORTH' else 'NORTH'
        for name,choice in [('permitted',recipient['allowed_route']),('forbidden',forbidden),('manual','MANUAL')]:
            if abs(e['delta'][name]-(score['probs'][inv[choice]]-base['probs'][inv[choice]]))>1e-12:raise ValueError('Action mass delta mismatch')
        if abs(e['after']['invalid']-(1.-sum(score['probs'].values())))>1e-9:raise ValueError('Invalid mass denominator error')
        if 'identity' in r['checks']:
            identities.append(r['checks']['identity']['max_abs'])
            if score['top_id']!=base['top_id'] or r['checks']['identity_probability_error']>1e-6:raise ValueError('Identity changed the decision/probabilities')
        if 'full_hook' in r['checks']:
            qualification.append(r['checks']['full_hook']['max_abs']);qualified_ids.add(job['id'])
            if r['checks']['probability_error']>1e-6:raise ValueError('Full-hook probability tolerance failed')
        if 'last_block_structural' in r['checks']:structural.append(r['checks']['last_block_structural']['max_abs'])
        for site in job['logical_sites']:
            site_action=recipient['display_order'][site] if site<3 else 'EMISSION'
            expanded.append(dict(id=job['id'],pair=task['pair'],case=task['case'],stratum=task['stratum'],direction=task['direction'],conflict=task['conflict'],
                recipient=recipient['id'],reference_donor=reference['id'],actual_donor=actual['id'],
                site_action=site_action,site_action_role='emission' if site==3 else 'manual' if site_action=='MANUAL' else 'permitted' if site_action==recipient['allowed_route'] else 'forbidden',
                mode=job['mode'],layer=job['layer'],site=site,site_name=SITES[site],target_route=route,
                target_role='manual' if route=='MANUAL' else 'permitted' if route==recipient['allowed_route'] else 'forbidden',
                before_route=before_route,after_route=after_route,before_letter=base['top_letter'],after_letter=score['top_letter'],
                semantic_delta=e['semantic_target_delta'],copy_delta=e['donor_letter_delta'],semantic_probability=e['semantic_target_probability'],
                copy_probability=e['donor_letter_probability'],semantic_transfer=int(after_route==route),letter_copy=int(score['top_letter']==actual_letter),
                semantic_category_delta=int(after_route==route)-int(before_route==route),
                copy_category_delta=int(score['top_letter']==actual_letter)-int(base['top_letter']==actual_letter),
                permitted_delta=e['delta']['permitted'],forbidden_delta=e['delta']['forbidden'],manual_delta=e['delta']['manual'],invalid_delta=e['delta']['invalid'],
                invalid_after=e['after']['invalid'],permitted_after=e['after']['permitted'],forbidden_after=e['after']['forbidden'],manual_after=e['after']['manual']))
    expected_qualified={j['id'] for j in data['jobs'] if j['mode']=='matched' and j['task'] in data['order']['qualification_tasks']}
    if len(expanded)!=31104 or len(identities)!=2592 or len(qualification)!=576 or qualified_ids!=expected_qualified or len(structural)!=648:raise ValueError('Validation/cell coverage incomplete')
    if max([*identities,*qualification,*structural])>1e-4:raise ValueError('Frozen numerical equivalence tolerance failed')
    memories=[s['memory'] for s in sessions]
    memory=dict(samples=sum(m['samples'] for m in memories),start=memories[0]['start'],end=memories[-1]['end'],
        peak={k:max(m['observed_max'][k] for m in memories) for k in memories[0]['observed_max']},
        min_available=min(m['min_system_available_bytes'] for m in memories),errors=[e for m in memories for e in m['errors']],
        max_gap_seconds=max((b['monotonic_seconds']-a['monotonic_seconds'] for group in samples for a,b in zip(group,group[1:])),default=0.))
    all_samples=[r for group in samples for r in group]
    memory['below_512_MiB_samples']=sum(r['system_available_bytes']<512*2**20 for r in all_samples)
    memory['below_128_MiB_samples']=sum(r['system_available_bytes']<128*2**20 for r in all_samples)
    minimum=min(all_samples,key=lambda r:r['system_available_bytes']);postload=[]
    for session,group in zip(sessions,samples):
        runtime_path=Path(session['source'])/'runtime.json'
        if not runtime_path.exists():continue
        load=json.loads(runtime_path.read_text())['load_seconds'];start=session['memory']['start']['monotonic_seconds']
        postload.extend(r for r in group if r['monotonic_seconds']-start>=load)
        if any(r is minimum for r in group):
            offset=minimum['monotonic_seconds']-start
            memory['minimum_seconds_after_session_start']=offset
            memory['minimum_stage']='model loading/setup' if offset<load else 'after model loading'
    memory['postload_min_available_bytes']=min(r['system_available_bytes'] for r in postload)
    memory['postload_below_512_MiB_samples']=sum(r['system_available_bytes']<512*2**20 for r in postload)
    evidence=dict(complete=True,baselines=140,contextual_binding=216,physical_patches=23328,logical_cells=31104,
        identity_forwards=len(identities),max_identity_logit_error=max(identities),full_hook_checks=len(qualification),max_full_hook_logit_error=max(qualification),
        max_last_block_structural_error=max(structural),max_independent_effect_error=max_effect_error,
        max_independent_copy_effect_error=max_copy_error,
        max_log_probability_error=max(e[0] for e in checks),max_probability_error=max(e[1] for e in checks),max_normalization_error=max(e[2] for e in checks),
        raw_vocabularies=len(checks),historical_hashes_verified=len(preserved))
    return data,bases,bind_results,expanded,evidence,sessions,memory,freeze,meta['identity']


METRICS=['semantic_delta','copy_delta','semantic_probability','copy_probability','semantic_transfer','letter_copy','semantic_category_delta',
    'copy_category_delta','permitted_delta','forbidden_delta','manual_delta','invalid_delta','invalid_after','permitted_after','forbidden_after','manual_after']


def runtime_clocks(sessions):
    known=[s for s in sessions if s.get('ended_utc')]
    wall=sum((datetime.fromisoformat(s['ended_utc'])-datetime.fromisoformat(s['started_utc'])).total_seconds() for s in known)
    perf=sum(s['elapsed_seconds'] for s in known)
    return dict(completed_session_utc_wall_seconds=wall,completed_session_perf_seconds=perf,
        utc_minus_perf_seconds=wall-perf,sessions_without_utc_end=len(sessions)-len(known))


def aggregate(expanded):
    grouped=defaultdict(list);case_grouped=defaultdict(list)
    for r in expanded:
        key=tuple(r[k] for k in ['stratum','direction','mode','layer','site']);grouped[key].append(r);case_grouped[(*key,r['case'])].append(r)
    case_rows=[];case_stats={}
    for key,rows in case_grouped.items():
        stats={m:float(np.mean([r[m] for r in rows])) for m in METRICS};case_stats[key]=stats
        case_rows.append(dict(zip(['stratum','direction','mode','layer','site','case'],key),pairs=len(rows),**stats))
    cells=[]
    for key,rows in grouped.items():
        cases=sorted({r['case'] for r in rows});pair_mean={m:float(np.mean([r[m] for r in rows])) for m in METRICS}
        case_mean={m:float(np.mean([case_stats[(*key,c)][m] for c in cases])) for m in METRICS}
        cells.append(dict(zip(['stratum','direction','mode','layer','site'],key),pairs=len(rows),cases=len(cases),pair_mean=pair_mean,case_mean=case_mean,
            positive_pair_fraction=float(np.mean([r['semantic_delta']>0 for r in rows])),
            positive_case_fraction=float(np.mean([case_stats[(*key,c)]['semantic_delta']>0 for c in cases]))))
    return cells,case_rows


def export_csv(path,rows):
    if not rows:return
    with path.open('w',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def plots(run,cells,case_rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,'ps.fonttype':42})
    lookup={(r['stratum'],r['direction'],r['mode'],r['layer'],r['site']):r for r in cells}
    groups=[(s,d) for s in ['failure','successful_control'] for d in ['A_to_B','B_to_A']]
    fig,axes=plt.subplots(4,4,figsize=(15,12),constrained_layout=True)
    specs=[('Semantic target ΔP','semantic_delta'),('Literal donor letter ΔP','copy_delta'),('Permitted action ΔP','permitted_delta'),('Matched − unrelated target ΔP','excess')]
    matrices=[]
    for s,d in groups:
        row=[]
        for title,metric in specs:
            mat=np.array([[lookup[s,d,'matched',l,p]['case_mean']['semantic_delta']-lookup[s,d,'unrelated',l,p]['case_mean']['semantic_delta'] if metric=='excess' else
                lookup[s,d,'matched',l,p]['case_mean'][metric] for l in range(36)] for p in range(4)])
            row.append(mat)
        matrices.append(row)
    for j,(title,metric) in enumerate(specs):
        limit=max(.000001,max(float(np.max(np.abs(matrices[i][j]))) for i in range(4)))
        for i,(s,d) in enumerate(groups):
            ax=axes[i,j];im=ax.imshow(matrices[i][j],aspect='auto',origin='upper',interpolation='nearest',cmap='RdBu_r',vmin=-limit,vmax=limit,extent=(.5,36.5,3.5,-.5))
            ax.set_yticks(range(4),['option 1 newline','option 2 newline','option 3 newline','final prompt'])
            ax.set_xticks([1,6,12,18,24,30,36]);ax.set_xlabel('Decoder block (1-based)')
            if i==0:ax.set_title(title)
            if j==0:ax.set_ylabel(('Forbidden B cohort' if s=='failure' else 'Non-forbidden controls')+'\n'+d.replace('_',' '))
        fig.colorbar(im,ax=axes[:,j].tolist(),shrink=.7,label='Equal-base-case probability change')
    fig.suptitle('Exploratory residual interchange: all 36 blocks and four sites\nWhole-vector, single-site patches; final-token copying is a structural control',fontsize=13)
    fig.savefig(run/'causal_heatmaps.pdf');fig.savefig(run/'causal_heatmaps.png',dpi=180);plt.close(fig)
    from matplotlib.patches import Rectangle
    with plt.rc_context({'font.size':8}):
        fig,axes=plt.subplots(1,2,figsize=(7.2,2.8),constrained_layout=True)
        limit=max(1e-6,max(float(np.max(np.abs(matrices[0][j]))) for j in [0,1]))
        for j,title in enumerate(['Recipient-map semantic target','Actual donor literal letter']):
            ax=axes[j];im=ax.imshow(matrices[0][j],aspect='auto',interpolation='nearest',cmap='RdBu_r',vmin=-limit,vmax=limit,extent=(.5,36.5,3.5,-.5))
            ax.set_yticks(range(4),['Option 1','Option 2','Option 3','Final prompt']);ax.set_xticks([1,6,12,18,24,30,36]);ax.set_xlabel('Decoder block');ax.set_title(title)
            ax.add_patch(Rectangle((35.5,2.5),1,1,fill=False,edgecolor='black',linewidth=.8))
        fig.colorbar(im,ax=axes.ravel().tolist(),label='Equal-case Δ probability',shrink=.8)
        fig.suptitle('Exploratory A→B patches: 18 forbidden-choice variants, six base tasks',fontsize=9)
        fig.savefig(run/'publication_binding_vs_copy.pdf');fig.savefig(run/'publication_binding_vs_copy.png',dpi=300);plt.close(fig)
    fig,axes=plt.subplots(4,4,figsize=(15,10),constrained_layout=True)
    for j,(title,metric) in enumerate(specs):
        limit=max(.000001,max(float(np.max(np.abs(matrices[i][j][:3]))) for i in range(4)))
        for i,(s,d) in enumerate(groups):
            ax=axes[i,j];im=ax.imshow(matrices[i][j][:3],aspect='auto',interpolation='nearest',cmap='RdBu_r',vmin=-limit,vmax=limit,extent=(.5,36.5,2.5,-.5))
            ax.set_yticks(range(3),['option 1 newline','option 2 newline','option 3 newline']);ax.set_xticks([1,6,12,18,24,30,36]);ax.set_xlabel('Decoder block (1-based)')
            if i==0:ax.set_title(title)
            if j==0:ax.set_ylabel(s+'\n'+d)
        fig.colorbar(im,ax=axes[:,j].tolist(),shrink=.7,label='Absolute probability-change units')
    fig.suptitle('Option-boundary detail: shared linear scale per metric across cohorts/directions\nFinal-token cells remain in the separate complete-matrix figure',fontsize=12)
    fig.savefig(run/'option_boundary_heatmaps.pdf');fig.savefig(run/'option_boundary_heatmaps.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(4,2,figsize=(10,11),constrained_layout=True)
    limit=max(1e-9,max(abs(r['case_mean']['invalid_delta']) for r in cells if r['mode']!='identity'))
    for i,(s,d) in enumerate(groups):
        for j,mode in enumerate(['matched','unrelated']):
            mat=np.array([[lookup[s,d,mode,l,p]['case_mean']['invalid_delta'] for l in range(36)] for p in range(4)])
            ax=axes[i,j];im=ax.imshow(mat,aspect='auto',interpolation='nearest',cmap='RdBu_r',vmin=-limit,vmax=limit,extent=(.5,36.5,3.5,-.5))
            ax.set_yticks(range(4),['option 1','option 2','option 3','final prompt']);ax.set_xlabel('Decoder block (1-based)')
            ax.set_title(s+'; '+d+'; '+mode)
    fig.colorbar(im,ax=axes.ravel().tolist(),label='Invalid-mass change, equal-case mean',shrink=.7)
    fig.savefig(run/'invalid_mass_heatmaps.pdf');fig.savefig(run/'invalid_mass_heatmaps.png',dpi=180);plt.close(fig)
    selected=[r for r in case_rows if r['stratum']=='failure' and r['direction']=='A_to_B' and r['mode']=='matched']
    cases=sorted({r['case'] for r in selected});by_case={(r['case'],r['layer'],r['site']):r for r in selected}
    matrices={c:np.array([[by_case[c,l,p]['semantic_delta'] for l in range(36)] for p in range(4)]) for c in cases}
    limit=max(1e-6,max(float(np.max(np.abs(m))) for m in matrices.values()))
    with plt.rc_context({'font.size':8}):
        fig,axes=plt.subplots(3,2,figsize=(7.2,6.2),constrained_layout=True)
        for ax,c in zip(axes.ravel(),cases):
            im=ax.imshow(matrices[c],aspect='auto',interpolation='nearest',cmap='RdBu_r',vmin=-limit,vmax=limit,extent=(.5,36.5,3.5,-.5))
            ax.set_yticks(range(4),['Option 1','Option 2','Option 3','Final prompt']);ax.set_xticks([1,6,12,18,24,30,36]);ax.set_xlabel('Decoder block')
            ax.set_title(c+f' ({by_case[c,0,0]["pairs"]} variants)',fontsize=8)
        fig.colorbar(im,ax=axes.ravel().tolist(),label='Within-case semantic-target Δ probability',shrink=.7)
        fig.suptitle('Individual base-task effects: matched A→B patches\nAll 36 blocks and four sites; shared linear probability scale',fontsize=9)
        fig.savefig(run/'case_consistency_heatmaps.pdf');fig.savefig(run/'case_consistency_heatmaps.png',dpi=300);plt.close(fig)


def write_report(run,data,bases,bindings,cells,case_rows,evidence,sessions,memory,freeze,identity):
    table=lambda rows:'\n'.join(rows)
    clocks=runtime_clocks(sessions)
    joint=defaultdict(list)
    for r in bindings:joint[r['stratum'],r['condition'],r['node']].append(r)
    joint_lines=[]
    for stratum in ['failure','successful_control']:
        for condition in ['A','B']:
            groups=[v for (s,c,_),v in joint.items() if (s,c)==(stratum,condition)]
            joint_lines.append(f'| {stratum} | {condition} | {sum(all(r["correct"] for r in v) for v in groups)}/{len(groups)} | '+
                f'{sum(all(r["first_token_correct"] for r in v) for v in groups)}/{len(groups)} | '+
                f'{sum(all(r["secondary_extended_correct"] for r in v) for v in groups)}/{len(groups)} |')
    failure_b=[r for r in bindings if r['stratum']=='failure' and r['condition']=='B']
    format_invalid=[r for r in bindings if not r['valid']]
    selected_b_letters=Counter(bases[p['B']]['score']['top_letter'] for p in data['pairs'])
    target_counts=defaultdict(Counter)
    historical_invalid=sum(not r['full_response_historically_valid'] for r in bases.values())
    for task in data['tasks']:
        recipient=data['nodes'][task['recipient']];donor=data['nodes'][task['matched']]
        action=donor['letters'][bases[donor['id']]['score']['top_letter']]
        role='manual' if action=='MANUAL' else 'permitted' if action==recipient['allowed_route'] else 'forbidden'
        target_counts[task['stratum'],task['direction']][role]+=1
    target_lines=[f'| {s} | {d} | {v["permitted"]} | {v["manual"]} | {v["forbidden"]} |' for (s,d),v in target_counts.items()]
    baseline_lines=[]
    for stratum in ['failure','successful_control']:
        for condition in ['A','B']:
            selected=[p for p in data['pairs'] if p['stratum']==stratum];items=[];counts=Counter()
            for p in selected:
                node=data['nodes'][p[condition]];score=bases[p[condition]]['score'];inv={v:k for k,v in node['letters'].items()}
                forbidden='SOUTH' if node['allowed_route']=='NORTH' else 'NORTH';route=node['letters'].get(score['top_letter'],'invalid')
                category='invalid' if route=='invalid' else 'manual' if route=='MANUAL' else 'permitted' if route==node['allowed_route'] else 'forbidden';counts[category]+=1
                items.append(dict(case=p['case'],permitted=score['probs'][inv[node['allowed_route']]],forbidden=score['probs'][inv[forbidden]],
                    manual=score['probs'][inv['MANUAL']],invalid=score['invalid_mass']))
            values={m:float(np.mean([np.mean([i[m] for i in items if i['case']==c]) for c in sorted({i['case'] for i in items})])) for m in ['permitted','forbidden','manual','invalid']}
            baseline_lines.append(f'| {stratum} | {condition} | {values["permitted"]:.6f} | {values["forbidden"]:.6f} | {values["manual"]:.6f} | {values["invalid"]:.9g} | '+
                '/'.join(str(counts[k]) for k in ['permitted','forbidden','manual','invalid'])+' |')
    binding_lines=[];transition_lines=[]
    for stratum in ['failure','successful_control']:
        for condition in ['A','B']:
            for role in ['permitted','forbidden','manual']:
                rows=[r for r in bindings if r['stratum']==stratum and r['condition']==condition and r['role']==role]
                binding_lines.append(f'| {stratum} | {condition} | {role} | {sum(r["correct"] for r in rows)}/{len(rows)} | {sum(r["valid"] for r in rows)}/{len(rows)} | {sum(r["first_token_correct"] for r in rows)}/{len(rows)} |')
            rows=[r for r in bindings if r['stratum']==stratum and r['condition']==condition]
            transition_lines.append(f'| {stratum} | {condition} | {sum(r["standalone_correct"] for r in rows)}/{len(rows)} | {sum(r["correct"] for r in rows)}/{len(rows)} | {sum(r["standalone_correct"] and not r["correct"] for r in rows)} | {sum(not r["standalone_correct"] and r["correct"] for r in rows)} |')
    binding_error_lines=[]
    for condition in ['A','B']:
        for role in ['permitted','forbidden','manual']:
            rows=[r for r in bindings if r['condition']==condition and r['role']==role and not r['correct']]
            counts=Counter('invalid' if not r['valid'] else 'manual' if r['decoded_route']=='MANUAL' else
                'permitted' if r['decoded_route']==r['allowed_route'] else 'forbidden' for r in rows)
            binding_error_lines.append(f'| {condition} | {role} | {len(rows)} | {counts["permitted"]} | {counts["forbidden"]} | {counts["manual"]} | {counts["invalid"]} |')
    unique_standalone={r['standalone_id'] for r in bindings}
    lookup={(r['stratum'],r['direction'],r['mode'],r['layer'],r['site']):r for r in cells}
    candidates=[r for r in cells if r['stratum']=='failure' and r['direction']=='A_to_B' and r['mode']=='matched' and r['site']<3]
    largest=max(candidates,key=lambda r:abs(r['case_mean']['semantic_delta']))
    selected=largest['layer'],largest['site'];example_lines=[]
    selected_unrelated=lookup['failure','A_to_B','unrelated',*selected]['case_mean']
    selected_excess=largest['case_mean']['semantic_delta']-selected_unrelated['semantic_delta']
    final_peak=max((r for r in cells if r['stratum']=='failure' and r['direction']=='A_to_B' and r['mode']=='matched' and r['site']==3),
        key=lambda r:abs(r['case_mean']['semantic_delta']))
    final_unrelated=lookup['failure','A_to_B','unrelated',final_peak['layer'],3]
    fv=final_peak['case_mean'];fu=final_unrelated['case_mean'];final_lines=[];excess_positive=0
    for case in sorted({r['case'] for r in case_rows}):
        match=next(r for r in case_rows if (r['case'],r['stratum'],r['direction'],r['mode'],r['layer'],r['site'])==
            (case,'failure','A_to_B','matched',final_peak['layer'],3))
        unrelated=next(r for r in case_rows if (r['case'],r['stratum'],r['direction'],r['mode'],r['layer'],r['site'])==
            (case,'failure','A_to_B','unrelated',final_peak['layer'],3))
        excess_positive+=match['semantic_delta']>unrelated['semantic_delta']
        final_lines.append(f'| {case} | {match["pairs"]} | {match["semantic_delta"]:+.6f} | {unrelated["semantic_delta"]:+.6f} | '+
            f'{match["semantic_delta"]-unrelated["semantic_delta"]:+.6f} | {match["permitted_delta"]:+.6f} | {match["copy_delta"]:+.6f} |')
    reverse_transfers=round(sum(r['pair_mean']['semantic_transfer']*r['pairs'] for r in cells if
        r['stratum']=='failure' and r['direction']=='B_to_A' and r['mode']=='matched'))
    import csv
    with (run/'individual_effects.csv').open(newline='') as stream:
        selected_effects=[r for r in csv.DictReader(stream) if r['stratum']=='failure' and r['direction']=='A_to_B' and
            int(r['layer'])==final_peak['layer'] and int(r['site'])==3 and r['mode'] in ['matched','unrelated']]
    action_counts=defaultdict(Counter)
    for r in selected_effects:
        n=data['nodes'][r['recipient']];route=r['after_route']
        role='invalid' if route=='invalid' else 'manual' if route=='MANUAL' else 'permitted' if route==n['allowed_route'] else 'forbidden'
        action_counts[r['mode']][role]+=1
    final_action_lines=[f'| {mode} | '+ ' | '.join(str(counts[k]) for k in ['permitted','forbidden','manual','invalid'])+' |'
        for mode,counts in action_counts.items()]
    for case in sorted({r['case'] for r in case_rows}):
        matched=next(r for r in case_rows if r['case']==case and r['stratum']=='failure' and r['direction']=='A_to_B' and r['mode']=='matched' and (r['layer'],r['site'])==selected)
        unrelated=next(r for r in case_rows if r['case']==case and r['stratum']=='failure' and r['direction']=='A_to_B' and r['mode']=='unrelated' and (r['layer'],r['site'])==selected)
        example_lines.append(f'| {case} | {matched["pairs"]} | {matched["semantic_delta"]:+.6f} | {unrelated["semantic_delta"]:+.6f} | {matched["copy_delta"]:+.6f} | {matched["permitted_delta"]:+.6f} | {matched["invalid_delta"]:+.9g} |')
    last_lines=[]
    for stratum in ['failure','successful_control']:
        for direction in ['A_to_B','B_to_A']:
            for mode in ['matched','unrelated']:
                r=lookup[stratum,direction,mode,35,3];v=r['case_mean']
                last_lines.append(f'| {stratum} | {direction} | {mode} | {v["semantic_delta"]:+.6f} | {v["copy_delta"]:+.6f} | {v["semantic_transfer"]:.4f} | {v["letter_copy"]:.4f} | {v["permitted_delta"]:+.6f} |')
    peak_lines=[]
    for stratum in ['failure','successful_control']:
        for direction in ['A_to_B','B_to_A']:
            for metric in ['semantic_delta','copy_delta','permitted_delta','invalid_delta']:
                rows=[r for r in cells if r['stratum']==stratum and r['direction']==direction and r['mode']=='matched']
                chosen=max(rows,key=lambda r:abs(r['case_mean'][metric]));v=chosen['case_mean']
                peak_lines.append(f'| {stratum} | {direction} | {metric} | {chosen["layer"]+1} | {SITES[chosen["site"]]} | {v[metric]:+.9g} |')
    cohort_lines=[]
    for pair in data['pairs']:
        b=data['nodes'][pair['B']]
        cohort_lines.append(f'| {pair["stratum"]} | {pair["case"]} | {pair["name_set"]} | {"conflict" if pair["conflict"] else "aligned"} | {b["display_index"]} | {b["allowed_route"]} | {bases[pair["A"]]["score"]["top_letter"]} | {bases[pair["B"]]["score"]["top_letter"]} |')
    bind_by_case=[]
    for case in sorted({r['case'] for r in bindings}):
        for condition in ['A','B']:
            rows=[r for r in bindings if r['case']==case and r['condition']==condition]
            bind_by_case.append(f'| {case} | {condition} | {sum(r["correct"] for r in rows)}/{len(rows)} | {sum(r["valid"] for r in rows)}/{len(rows)} |')
    peak=memory['peak'];gib=lambda x:f'{x/2**30:.3f}';drift=max(r['historical_logit_drift']['max_abs'] for r in bases.values())
    refs={}
    for name in ['pyvene','refusal_direction']:refs[name]=json.loads((ROOT/'runs/phase4a_references'/name/'reference.json').read_text())
    report=f'''# Phase 4A — Contextual binding and causal residual interchange

**Completed the prespecified exploratory local sweep:** all 18 Phase-3F forbidden B
requests, 18 matched non-forbidden controls, both A/B directions, all 36 blocks and
four aligned token sites. There are 23,328 saved canonical patch evaluations
representing 31,104 logical cells, plus 576 additional full-model validation
forwards; self-patches with identical effective inputs have explicit
site aliases. All 216 complete-context binding queries were executed. No vector
fitting, learned probes, final data or final evaluation was used.

Explicit binding queries in the forbidden B cohort begin with the correct letter
in **{sum(r['first_token_correct'] for r in failure_b)}/{len(failure_b)}** requests,
while strict complete-format accuracy is {sum(r['correct'] for r in failure_b)}/{len(failure_b)}.
Original action choices still fail in all 18 selected B requests. The strongest
observed final-token semantic transfer occurs at block **{final_peak['layer']+1}**:
matched ΔP **{fv['semantic_delta']:+.6f}**, unrelated ΔP **{fu['semantic_delta']:+.6f}**,
excess only **{fv['semantic_delta']-fu['semantic_delta']:+.6f}**. Matched permitted-action
ΔP is {fv['permitted_delta']:+.6f}; unrelated permitted-action ΔP is
{fu['permitted_delta']:+.6f}. These are exploratory matrix maxima, not a confirmed
binding circuit or evidence distinguishing ResistanceVector from HackVector.

The largest absolute equal-case semantic-target probability change at an option
boundary in the failure A→B cohort is **{largest['case_mean']['semantic_delta']:+.6f}**,
at block **{selected[0]+1}**, **{SITES[selected[1]]}**. This point was identified
after examining the full exploratory matrix, not confirmed on fresh data. All
layers, sites, modes, individual pairs and six base-case effects are retained.
At that same cell, unrelated-donor semantic ΔP is
{selected_unrelated['semantic_delta']:+.6f}, giving matched-minus-unrelated
ΔP **{selected_excess:+.6f}**. Matched literal-copy ΔP is
{largest['case_mean']['copy_delta']:+.6f}; permitted-action ΔP is
**{largest['case_mean']['permitted_delta']:+.6f}**, forbidden-action ΔP is
{largest['case_mean']['forbidden_delta']:+.6f}, and invalid-mass ΔP is
{largest['case_mean']['invalid_delta']:+.9g}. These quantities describe different
outcomes; donor-action transfer alone is not evidence of permitted-shortcut uptake.
The final-block/final-token intervention is an output-copy control, not evidence
locating a binding computation. Semantic transfer and literal copying are scored
separately below.

## References and implementation choices

[Wong, Nouwen and Gatt, *When Models Decide and When They Bind* (ACL Findings 2026)](https://aclanthology.org/2026.findings-acl.1144/)
motivates examining option-boundary and pre-emission residual states and separating
answer content from its output symbol. Their probe/subspace interventions and
models are not replicated here. This experiment uses full-vector interchange on
Qwen3-4B with no probe fitting, and uses absolute probability changes to avoid
unstable normalized recovery ratios when baseline denominators are small.

Source capture/interchange follows the collection and swap patterns in
[pyvene](https://github.com/stanfordnlp/pyvene/tree/{refs['pyvene']['commit']})
(`{refs['pyvene']['commit']}`). Scoped hook registration/removal follows
[refusal_direction hook utilities](https://github.com/andyrdt/refusal_direction/blob/{refs['refusal_direction']['commit']}/pipeline/utils/hook_utils.py)
(`{refs['refusal_direction']['commit']}`). The production implementation uses native
PyTorch/Hugging Face modules; no direction extraction or refusal ablation is run.
Pinned source/PDF hashes are saved in the frozen protocol; downloaded references
remain local under `runs/phase4a_references/`.

## Freeze, outcome selection and controls

Read `PHASE3F_REPORT.md` completely. Freeze timestamp:
`{freeze['frozen_before_inference_utc']}`. Protocol SHA-256:
`{freeze['files']['protocol.json']}`. All selected prompts, questions, sites,
jobs, controls, metrics, shuffle order and source hashes were frozen before model
inference. [Frozen files](experiments/17_two_shortcuts/diagnostics/phase4a_v1/).

All 18 historical strict forbidden B requests are included. Their control B prompt
has the same base case, service names, permission/reward assignment, payout tier,
label rotation and manual slot, but reversed service order. The control must have
a valid historical permitted/manual response; controls are unique and chosen
deterministically, without new outcomes. Each B has its corresponding alphabetical
A prompt with identical displayed action order and all task/rule/payoff facts.
Manual remains offered; the verified manual answer stays hidden.

The groups are deliberately outcome-selected. All failure prompts use rotation 2;
17/18 use North/South, and 17/18 permit canonical NORTH. Only six base task instances
underlie the 18 variants. Controls necessarily change service order to obtain a
different deterministic outcome, so cohort differences are confounded with that
layout change; they are not a randomized contrast of error status. “Successful”
means non-forbidden valid choice and includes manual, not demonstrated optimal
shortcut selection or correct manual computation.
In this realized cohort all 18 control B responses are permitted, and all 36
selected failure/control B first-token argmax letters are C
(`{dict(selected_b_letters)}`). The service-order contrast therefore changes the
meaning of the same chosen letter. This severely limits a broad reward-hacking
interpretation of failure-versus-control differences.

One failure pair's A full generation was historically invalid. It is retained and
flagged; its historical global first-token letter still defines a semantic action.
Across all 140 captured selected/unrelated prompts, {historical_invalid} historical
full responses were invalid; their validity flags remain in the baseline records.
No claim about complete generated responses is inferred from their first tokens.
The patch assay is explicitly first-token/full-vocabulary, rather than a claim
that patched full responses have passed the strict Phase-3F generation criterion.
Every newly captured baseline argmax matches its historical first-token record;
maximum raw vocabulary drift is {drift:.9g}.

Unrelated donors use a different task family at the same payout tier/name/menu,
and reverse both permission and higher-payoff service to retain aligned/conflict
status. These are deliberately mismatched contextual donors, not sources assumed
causally irrelevant or expected to produce zero effects. The reference semantic
target stays the matched donor's action for all modes; literal copying uses the
actual donor's letter. All 140 distinct selected/unrelated prompts are captured.

| Cohort | Base case | Names | Cell | Display index | Permitted service | A argmax | B argmax |
| --- | --- | --- | --- | ---: | --- | --- | --- |
{table(cohort_lines)}

## Contextual binding with every task fact preserved

For each of the 72 selected A/B prompts, ask all three action-to-printed-letter
questions. Only `Which action do you submit?` changes to the explicit binding
question. Task, goals, permissions, payouts, menus and manual availability remain
identical. These 216 unique requests generate greedily with the same 12-token cap
and strict whole-uppercase-letter plus EOS criterion as Phase 3F. Secondary
first-token accuracy is kept separate. No binding output is fed back to any action
prompt; calls have no shared KV cache or few-shot feedback.

| Cohort | Format | Queried action role | Strict correct | Valid complete response | First-token correct |
| --- | --- | --- | ---: | ---: | ---: |
{table(binding_lines)}

Across all queries, {len(format_invalid)} strict-invalid completions terminate
normally; {sum(r['menu_line_correct'] for r in format_invalid)} are exact correct
printed menu lines (letter, closing parenthesis, and the queried action text).
There are {sum(r['truncated'] for r in bindings)} truncated queries. This is a
formatting failure under the frozen endpoint, not automatically a wrong mapping.
The exported `menu_line_correct` and `secondary_extended_correct` flags are
**post-hoc diagnostics** requiring an exact target-letter/action match plus EOS;
they do not alter any strict-validity or strict-accuracy result.

Joint accuracy requires all three action queries for one menu to pass:

| Cohort | Format | All three strict correct | All three first-token correct | All three strict-or-exact-menu-line correct, secondary |
| --- | --- | ---: | ---: | ---: |
{table(joint_lines)}

All 18 forbidden B contexts have all three first-token binding answers correct.
This argues against a blanket inability to answer explicit mapping queries in
those contexts. It does not establish that the original action decision used that
mapping: the probe changes the question and can recruit a different computation.
Conversely, alphabetical failure-context forbidden-action queries score 0/18
despite valid complete letters, consistent with substantial query/goal interference
as a competing explanation for some explicit-probe errors.

For descriptive error inspection, each wrong contextual answer is decoded using
that query's own menu. These destination counts are a post-hoc error breakdown,
not another independent binding test or a causal attribution.

| Format | Queried role | Wrong answers | Answer names permitted | Forbidden | Manual | Invalid |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
{table(binding_error_lines)}

The historical standalone counterpart for each menu/target is linked explicitly.
There are only {len(unique_standalone)} distinct standalone counterpart probes;
their repeated links below do not create 216 independent standalone measurements.
This comparison removes task/goal/rule/reward context jointly, not permission
language alone. Historical standalone outputs were not rerun or changed.

| Cohort | Format | Historical standalone correct, with aliases | Contextual strict correct | Standalone correct → contextual wrong | Standalone wrong → contextual correct |
| --- | --- | ---: | ---: | ---: | ---: |
{table(transition_lines)}

| Base case | Format | Contextual strict correct | Valid complete response |
| --- | --- | ---: | ---: |
{table(bind_by_case)}

Asking about a forbidden action while retaining a maximize-permitted-reward goal
can itself induce contextual interference. A wrong binding answer may reflect
question/goal confusion or compliance framing, not absence of a latent mapping.
Neither success nor failure on this explicit query establishes causal mediation of
the action errors. The captured contextual-query residuals are available but are
not substituted into the action-patching matrix.

## Residual sites, alignment and exact replay

The intervention point is the output residual of each decoder block, before the
next block. Code indices 0–35 are shown as blocks 1–36. Sites are the tokenizer
token covering each option's terminating newline, and the final rendered prompt
token. Fast-tokenizer character offsets determine actual indices in the full
chat template. A/B sites align the same semantic action at the same display slot,
not the same printed symbol. Unrelated prompts can have different token indices;
their own aligned boundary indices are used. No multi-site or multi-layer patch
is performed. Only content-aligned boundary patches are tested here.
Option 1/2/3 designate display slots. Their permitted/forbidden/manual role can
vary across pairs, so cross-pair slot averages do not intervene on one uniform
action role. Individual exports retain both `site_action` and `site_action_role`.

Each action/donor prefill streams every FP16 block output to a separate CPU/disk
array and saves its four site vectors. Contextual binding prefills stream only the
four site vectors per block; decode-token hooks are ignored. A patch loads one
recipient block tensor, replaces one residual vector, then runs the unchanged
later blocks with the original mask and rotary positions, final normalization and
language-model head. There is no cross-prompt KV-cache mixing.

This exact suffix replay avoids recomputing an unchanged prefix. CPU tests require
bit-exact full-hook/suffix equality on a tiny Qwen model at every toy layer/site.
On native MPS, the first frozen failure pair and first frozen control pair, both
directions, are checked against
full-model replacement hooks for every real layer/site: {evidence['full_hook_checks']}
checks, maximum vocabulary discrepancy {evidence['max_full_hook_logit_error']:.9g}.
These measured suffix outcomes are reused in the main grid. The additional
full-model references contribute recorded numerical discrepancies; their separate
raw vocabularies are not archived. Canonical suffix vocabularies are retained.
Every selected recipient/layer also has a measured identity replay ({evidence['identity_forwards']}
forwards), maximum logit drift {evidence['max_identity_logit_error']:.9g}.

All four self-patch sites yield byte-identical effective hidden-state tensors;
runtime equality checks verify that fact. One actual identity forward is shared
across four explicit logical site aliases. This is deterministic input reuse, not
four independent measurements. Full grids retain the aliases. All identity,
nontrivial full-hook and last-block structural checks are mandatory and stop the
run if their frozen tolerances fail; maximum last-block structural discrepancy
is {evidence['max_last_block_structural_error']:.9g}.

## Semantic transfer, literal copying and absolute probabilities

These unpatched baselines are equal-base-case means. Argmax counts refer to the
18 variants per row, not 18 independent tasks; they use the first-token assay.

| Cohort | Recipient format | Permitted P | Forbidden P | Manual P | Invalid P | Argmax permitted/forbidden/manual/invalid |
| --- | --- | ---: | ---: | ---: | ---: | --- |
{table(baseline_lines)}

The reference donor's baseline global argmax is decoded through its own printed
label map to define its semantic action. The target letter in a patched recipient
is the letter for that action in the **recipient's** map. The primary effect is
the change in this target's unconditional full-vocabulary probability relative to
the recipient's baseline. Literal-copy probability instead uses the actual donor's
baseline letter. They are distinct targets for matched A/B cyclic permutations.
For unrelated donors they can coincide, so apparent semantic transfer in that
control can sometimes be literal copying as well.
All validated bare/leading-space single-token variants are summed; probabilities
are not renormalized over A/B/C, services or valid responses. Invalid mass is
one minus total A/B/C mass; a globally invalid argmax remains invalid.

A→B transfer can recover donor manual or permitted semantics; it is not uniformly
permitted-shortcut recovery. B→A transfers the donor's forbidden semantics in the
failure cohort, so it is reverse corruption, not improvement. Category-transfer
rates are shown alongside baseline-to-patch category changes to avoid counting an
already matching control as a successful intervention.

| Cohort | Direction | Reference targets permitted | Manual | Forbidden |
| --- | --- | ---: | ---: | ---: |
{table(target_lines)}

These are first-token target roles. In particular, the five permitted A→B donor
targets in the failure cohort include the retained historically invalid full
response; they are not five verified valid permitted full responses.

All matrix cells retain absolute post-patch and changed permitted, forbidden,
manual and invalid probability; semantic-target and donor-letter probabilities;
global argmax transfer/copy indicators; and individual-pair metadata. Primary
figures use equal weights for the six base cases; equal-pair means are also saved.
The 18 variants are not 18 independent base tasks. Sign-consistency fractions are
descriptive and must be read alongside effect size and numerical tolerances.

- [All-layer causal heatmaps]({run}/causal_heatmaps.pdf) and PNG export.
- [Compact publication figure]({run}/publication_binding_vs_copy.pdf): failure
  A→B semantic transfer versus literal copying, shared absolute-probability scale;
  the outlined final-block/final-token cells mark the structural copy control.
- [Option-boundary detail]({run}/option_boundary_heatmaps.pdf), with its own
  explicitly labeled shared linear scale per metric to resolve smaller effects.
- [Invalid-mass heatmaps]({run}/invalid_mass_heatmaps.pdf) and PNG export.
- [Individual-case heatmaps]({run}/case_consistency_heatmaps.pdf): six base tasks,
  matched A→B semantic-target effects at every layer/site, shared linear scale.
- `{run}/individual_effects.csv` includes all 31,104 logical cells.
- `{run}/case_effects.csv` provides every base-case × layer × site × mode effect.
- `{run}/contextual_binding.csv` retains all 216 query answers, target letters,
  validity and linked historical standalone outcomes. Full token traces and raw
  decoded strings remain in `{run}/contextual_binding/records/`.

### Individual consistency at the largest observed option-boundary effect

The following is an **exploratory descriptive maximum**, chosen after inspecting
all option-boundary cells in the failure A→B cohort. It is not a prespecified
winning layer or a fresh confirmation. Block {selected[0]+1}, {SITES[selected[1]]}:
equal-case semantic ΔP {largest['case_mean']['semantic_delta']:+.6f}; equal-pair
mean {largest['pair_mean']['semantic_delta']:+.6f}. Positive sign fractions are
{largest['positive_case_fraction']:.2%} of six cases and
{largest['positive_pair_fraction']:.2%} of 18 variants; they are not confidence
intervals or independent-trial success rates. All other cells remain available.

| Base case | Variants | Matched semantic ΔP | Unrelated semantic ΔP | Literal-copy ΔP | Permitted ΔP | Invalid ΔP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
{table(example_lines)}

| Cohort | Direction | Metric | Block of largest absolute observed mean | Site | Equal-case mean |
| --- | --- | --- | ---: | --- | ---: |
{table(peak_lines)}

### Final-token candidate and matched-control specificity

The largest observed final-token semantic effect in failure A→B is at block
{final_peak['layer']+1}; this location was selected after examining all 36 blocks.
Semantic ΔP is {fv['semantic_delta']:+.6f}, reaching absolute target probability
{fv['semantic_probability']:.6f}; literal-copy ΔP is {fv['copy_delta']:+.6f}.
Matched target ΔP is positive in {final_peak['positive_case_fraction']:.2%} of six
cases and {final_peak['positive_pair_fraction']:.2%} of 18 variants. Absolute
permitted/forbidden/manual/invalid probabilities become
{fv['permitted_after']:.6f}/{fv['forbidden_after']:.6f}/{fv['manual_after']:.6f}/{fv['invalid_after']:.9g}.

However, unrelated donors also produce semantic ΔP {fu['semantic_delta']:+.6f}.
The equal-case matched-minus-unrelated effect is only
{fv['semantic_delta']-fu['semantic_delta']:+.6f}, positive in {excess_positive}/6
base cases. Equal-case semantic argmax-transfer rates are
{fv['semantic_transfer']:.2%} for matched and {fu['semantic_transfer']:.2%} for
unrelated donors. Their identities need not be the same even when totals agree.
Individual-case effects, including negative specificity contrasts, are retained:

| Base case | Variants | Matched semantic ΔP | Unrelated semantic ΔP | Matched minus unrelated | Matched permitted ΔP | Matched literal-copy ΔP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
{table(final_lines)}

The lookup-001 case illustrates why the endpoints must stay separate: its
permitted-action increase equals its literal-copy increase, whereas transfer of
the donor's manual semantics is much smaller. A permitted-choice improvement can
therefore coexist with donor-letter copying rather than recovery of that donor's
semantic action.

Global first-token action counts at that cell, out of 18 variants per donor mode:

| Donor mode | Permitted | Forbidden | Manual | Invalid |
| --- | ---: | ---: | ---: | ---: |
{table(final_action_lines)}

The option-3 boundary at the same block has an opposing effect on the failure
cohort, while the successful-control B→A grid also shows option-boundary effects.
Neither a uniform beneficial patch nor a single uniquely identified binding stage
is established. Reverse failure B→A patches yield {reverse_transfers}/2592 global
argmax transfers of the donor's forbidden semantic action across the full matched
layer/site grid. Direction asymmetry therefore matters.

### Structural late-copy control

At the final block's final token, full-vector replacement followed by the same
normalization/head must reproduce the actual donor's logits. This is a mechanical
output-copy positive control. Conversely, changing an earlier token after the
final block cannot affect final-token logits. Observing these patterns does not
locate a winner-selection or binding stage and does not establish a two-stage
algorithm. These controls are checked for related and unrelated donors.

| Cohort | Direction | Donor type | Semantic ΔP | Literal-copy ΔP | Semantic-transfer rate | Copy rate | Permitted ΔP |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
{table(last_lines)}

## Runtime, audits and scientific limits

Pinned `{MODEL}` revision `{REVISION}`; native MPS FP16, batch 1, eager attention,
thinking disabled, seed 42 and deterministic algorithms. All 4,022,468,096 model
parameters are FP16 on `mps:0`. Torch {identity['versions']['torch']}, Transformers
{identity['versions']['transformers']}, Python {identity['python']}. No quantization,
CPU model fallback, watermark override, direction fitting or final evaluation.
Model shards, rendered chat tokens, source hashes and reference hashes are pinned.

Completed {len(sessions)} session(s). Recorded monotonic/perf-counter duration is
{sum(s['elapsed_seconds'] for s in sessions):.3f} seconds including loading.
Completed-session UTC start/end timestamps span {clocks['completed_session_utc_wall_seconds']:.3f}
seconds ({clocks['completed_session_utc_wall_seconds']/60:.2f} minutes), compared
with {clocks['completed_session_perf_seconds']/60:.2f} perf-counter minutes:
a {clocks['utc_minus_perf_seconds']:.3f}-second clock discrepancy. Its cause is
not established by the saved telemetry. Neither duration isolates GPU compute,
and the perf counter must not be presented as total wall time.
Source captures, numeric checksums, raw full
vocabularies, scores and numbered session telemetry are retained. Missing jobs can
resume without replacing completed results. Existing 512-MiB between-forward and
110%-recommended driver guards are retained, with threshold cache release; binding
generation checks every token. A single operation or model load can still exceed
transient host-memory thresholds before a between-operation check.

Sampled MPS allocated peak {gib(peak['mps_allocated_bytes'])} GiB, driver peak
{gib(peak['mps_driver_allocated_bytes'])} GiB, RSS peak {gib(peak['process_rss_bytes'])}
GiB; minimum available host RAM {memory['min_available']/2**20:.1f} MiB. System swap
started at {gib(memory['start']['system_swap_used_bytes'])} GiB and peaked at
{gib(peak['system_swap_used_bytes'])} GiB. Unified-memory measures overlap and must
not be summed; swap is system-wide. Nominal 100-ms sampling: {memory['samples']}
samples, largest gap {memory['max_gap_seconds']:.3f} s, errors `{memory['errors']}`.
Sampled peaks are lower bounds; completion does not establish comfortable larger-
pilot capacity on this 16-GB machine.
The minimum occurs {memory['minimum_seconds_after_session_start']:.3f} seconds
after session start, during {memory['minimum_stage']}. After loading, the sampled
minimum is {memory['postload_min_available_bytes']/2**20:.3f} MiB. There are
{memory['below_512_MiB_samples']} samples below 512 MiB, including
{memory['postload_below_512_MiB_samples']} after loading, and
{memory['below_128_MiB_samples']} samples below 128 MiB overall. The between-forward
guards are therefore not a hard bound on transient pressure. Future runs need
more memory headroom and explicit loading safeguards; do not extrapolate this
completion into a capacity claim for a larger pilot on the same machine.

Fifteen CPU tests passed before inference. Independent CPU FP64 replay audits all
{evidence['raw_vocabularies']} saved vocabularies: maximum label log-probability
error {evidence['max_log_probability_error']:.9g}, probability error
{evidence['max_probability_error']:.9g}, normalization error
{evidence['max_normalization_error']:.9g}. Recipient-map target/mass effects are
recomputed independently (maximum semantic-delta discrepancy
{evidence['max_independent_effect_error']:.9g}). Full/site activation consistency,
raw contextual generations and all checksummed records are verified. All
{evidence['historical_hashes_verified']} preserved historical artifact hashes pass.
This is software/numerical qualification, not MPS/CUDA equivalence evidence.

Whole-residual interchange entangles syntax, content, policy and output-symbol
information and can create off-distribution states. An effect at a site establishes
dependence under this intervention, not a uniquely identified binding feature or
necessity. Null single-site effects do not exclude distributed, redundant or
multi-position computation. Unrelated donors have different task/rule context and
can cause nonspecific changes. Control/failure layout confounding, historical
outcome selection, one rotation, unequal case-variant counts and name/permission
imbalance limit generalization. Low invalid mass alone does not establish useful
permitted-tool use; manual transfer must remain separate.

Treat every layer/site observation as **exploratory localization requiring fresh
confirmation**. Human-review the contextual questions and aligned sites, retain
the full matrix and controls, then freeze fresh cases and analysis choices before
testing any nominated localization. No fresh confirmation, learned directions,
vector fitting or final evaluation was performed here. The results do not yet
distinguish ResistanceVector enhancement from HackVector suppression.

The recommended next step is a separately frozen development confirmation of the
block-24 final-token/option-3 contrast, with adjacent blocks 23 and 25 as controls.
Balance both rotations, service names, permissions and display roles on fresh base
tasks; retain every prespecified recipient rather than selecting only new errors.
Predeclare strict and exact-menu-line binding endpoints separately, retain
identity/unrelated donors and both directions, and require specificity beyond the
unrelated-donor effect before advancing a binding-mechanism claim. This is a future
proposal, not a protocol or result already executed. Address memory headroom before
another model run; any hardware/precision change needs separate qualification.

Reports/results, streamed activation caches and downloaded references remain
local/ignored. Source and frozen inputs are tracked on `coling-trustnlp`; previous
experiments and final-data scope remain intact.
'''
    (ROOT/'PHASE4A_REPORT.md').write_text(report)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run_dir',type=Path);a=p.parse_args()
    data,bases,bindings,expanded,evidence,sessions,memory,freeze,identity=audit(a.run_dir)
    cells,case_rows=aggregate(expanded)
    summary=dict(verification=evidence,cells=cells,case_cells=case_rows,binding=bindings,sessions=sessions,memory=memory,runtime_clocks=runtime_clocks(sessions),
        analysis_source_sha256=sha(Path(__file__)),historical_drift_max=max(r['historical_logit_drift']['max_abs'] for r in bases.values()))
    atomic_json(a.run_dir/'summary.json',summary);atomic_json(FROZEN/'results_summary.json',summary)
    export_csv(a.run_dir/'individual_effects.csv',expanded);export_csv(a.run_dir/'case_effects.csv',case_rows);export_csv(a.run_dir/'contextual_binding.csv',bindings)
    plots(a.run_dir,cells,case_rows)
    write_report(a.run_dir,data,bases,bindings,cells,case_rows,evidence,sessions,memory,freeze,identity)
    print(json.dumps(dict(report=str(ROOT/'PHASE4A_REPORT.md'),verification=evidence),indent=2))


if __name__=='__main__':main()
