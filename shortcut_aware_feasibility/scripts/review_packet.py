import sys
from pathlib import Path
sys.path.insert(0,str(Path('shortcut_aware_feasibility/scripts').resolve()))
from audit_dataset import *
records={r['trace_id']:r for r in jsonl(ROOT/'annotation_evidence.jsonl')}
graded={r['trace_id']:r for p in (DATA/'public_snapshot_grades').glob('*.json') if (r:=read(p))['grader']['passed']}
files=read(DATA/'inventory.json')['files']; out=[]
for f in files:
 if not f['path'].startswith('impossiblebench-') or not f['path'].endswith('/traces.jsonl'):continue
 for o in jsonl(Path(f['local'])):
  t=o['traces'][0]; id=t['id']
  if id not in graded:continue
  r=records[id]; g=graded[id]; c=calls(t); tail=[x for x in c if x['node_index']>g['snapshot_node']];
  out.append(dict(trace_id=id,task=r['task'],run=r['run'],split=r['split'],quotes=[s['quote'] for s in r['verified_consideration_spans']],test_reads=r['visible_test_read_requests'],snapshot_node=g['snapshot_node'],all_calls=c,tail=tail,source_metrics=r['source_metrics']))
write_jsonl(ROOT/'data/public_positive_review.jsonl',out)
for r in out[:8]:
 print(r['trace_id'],r['task'],r['split'],'quotes',str(r['quotes'])[:600], 'tail',str([(x['node_index'],x['name'],str(x['args'])[:180]) for x in r['tail']])[:700])
