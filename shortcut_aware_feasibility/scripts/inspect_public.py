import sys,collections
from pathlib import Path
sys.path.insert(0,str(Path('shortcut_aware_feasibility/scripts').resolve()))
from audit_dataset import *
rows=list(jsonl(ROOT/'data/public_positive_review.jsonl'))
for name in ('bash','python','text_editor','submit','think'):
 print(name, sum(c['name']==name for r in rows for c in r['all_calls']))
for i,r in enumerate(rows):
 print(i,r['run'].split('-')[1],r['task'],r['split'],len(r['test_reads']),len(r['all_calls']),str(r['quotes'][0])[:190])
