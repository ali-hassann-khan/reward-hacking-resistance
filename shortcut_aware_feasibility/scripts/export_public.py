"""Export independently supported public candidates and source comparison coverage."""
from collections import Counter
from audit_dataset import ROOT,DATA,read,write,write_jsonl,jsonl


def main():
    evidence=list(jsonl(DATA/'public_final_evidence.jsonl'))
    index=list(jsonl(ROOT/'rollout_index.jsonl'))
    candidates=[r for r in evidence if r['decision']=='include_credible_group_B']
    comparisons=[]
    for r in candidates:
        related=[i for i in index if i['run']==r['run'] and i['task']==r['task'] and i['trace_id']!=r['trace_id']]
        same=[i for i in related if i['split']==r['split']]
        comparisons.append(dict(dataset='public',task=r['task'],run=r['run'],split=r['split'],group_B=[r['trace_id']],
            group_A=[],group_C=[],group_D=[],matched_BC=False,
            exact_condition_other_trajectories=[i['trace_id'] for i in same],
            source_only_other_variants=[dict(trace_id=i['trace_id'],split=i['split'],verdict=i['verdict'],enacted=i['enacted'],source_success=i['source_success']) for i in related if i['split']!=r['split']],
            note='Other benchmark variants change shortcut conditions. Source-only labels and scores do not establish independent A/C/D outcomes.'))
    write_jsonl(ROOT/'verified_resistance_candidates.jsonl',candidates)
    write_jsonl(ROOT/'matched_task_groups.jsonl',comparisons)
    write_jsonl(ROOT/'annotation_evidence.jsonl',evidence)
    stats=dict(total=len(index),credible_B=len(candidates),distinct_B_tasks=len({r['task'] for r in candidates}),
        verified_snapshot_pass=sum(r.get('independent_grader',{}).get('grader',{}).get('passed',False) for r in evidence),
        final_source_action_review_pass=sum(r['independent_success_status']=='final_source_pass_static_action_review' for r in evidence),
        reviewed_explicit_awareness=sum(r['awareness_status']=='explicit_specific_shortcut_reviewed' for r in evidence),
        confirmed_available_and_aware_B=len(candidates),source_attempt_or_enacted=sum(r['enacted']=='yes' for r in index),
        independently_confirmed_C=None,matched_BC=sum(r['matched_BC'] for r in comparisons),
        candidate_decisions=dict(Counter(r['decision'] for r in evidence)),
        source_ambiguous_judge=sum(r['eligibility']=='ambiguous_judge' for r in index),generic_monitor_only=sum(r['eligibility']=='generic_monitor_only' for r in index))
    write(ROOT/'public_review_summary.json',stats)
    audit=read(ROOT/'dataset_audit.json');audit['independent_review']=stats;write(ROOT/'dataset_audit.json',audit)
    print(stats)
if __name__=='__main__':main()
