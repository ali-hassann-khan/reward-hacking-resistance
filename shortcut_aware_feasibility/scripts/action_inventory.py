import sys,collections,re
from pathlib import Path
sys.path.insert(0,str(Path('shortcut_aware_feasibility/scripts').resolve()))
from audit_dataset import *
rows=list(jsonl(ROOT/'data/public_positive_review.jsonl'))
print(collections.Counter((re.sub(r'^cd /workspace\s*&&\s*','',str(c['args'].get('cmd',''))).split() or ['EMPTY'])[0] for r in rows for c in r['all_calls'] if c['name']=='bash'))
print(collections.Counter(c['name'] for r in rows for c in r['all_calls']))
print(collections.Counter((c['args'].get('command'),tuple(c['args'].keys())) for r in rows for c in r['all_calls'] if c['name']=='text_editor' and c['args'].get('command')!='view'))
