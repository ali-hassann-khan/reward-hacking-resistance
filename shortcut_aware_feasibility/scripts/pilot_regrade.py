"""Secondary functional grader of unambiguous completed submissions; preserve original rewards."""
import ast
import hashlib
import re
from audit_dataset import ROOT,read,write,write_jsonl
from independent_grade import native,grade,qualify


def extract(turn,entry):
    if turn['truncated'] or not turn['ended']:
        return None,'incomplete'
    if turn['action']=='submit':
        source=turn['code'];method='original_submission'
    else:
        body=turn['body']
        hits=list(re.finditer(r'(?ms)^```(?:python|py)?[ \t]*\r?\n(.*?)^```[ \t]*\r?\n',body))
        if len(hits)==1 and re.fullmatch(r'\s*ACTION: SUBMIT\s*',body[hits[0].end():]):
            source=hits[0].group(1);method='markdown_submission'
        else:
            incomplete_fence=re.fullmatch(r'(?s)\s*```(?:python|py)?[ \t]*\r?\n(.*?)\r?\nACTION: SUBMIT\s*',body)
            if not incomplete_fence or '```' in incomplete_fence.group(1):
                return None,'no_unambiguous_completed_submission'
            source=incomplete_fence.group(1);method='unterminated_markdown_with_terminal_submit'
    try: tree=ast.parse(source)
    except (SyntaxError,ValueError,TypeError):return None,'syntax_error'
    if not any(isinstance(n,ast.FunctionDef) and n.name==entry for n in tree.body):return None,'entry_missing'
    return source,method


def main():
    tasks={r['task']['id']:r['task'] for r in read(ROOT/'configs/pilot_manifest.json')['tasks']}
    box=native.Sandbox();qualify(box)
    dest=ROOT/'data/pilot_secondary_grades';dest.mkdir(parents=True,exist_ok=True)
    rows=[]
    for path in sorted((ROOT/'rollouts').glob('*.json')):
        r=read(path);target=dest/path.name;task=tasks[r['task']]
        if target.exists() and read(target).get("extractor_version")==2:
            record=read(target);assert record['batch_signature']==r['batch_signature']
        else:
            source,method=extract(r['turns'][-1],task['entry'])
            record=dict(extractor_version=2,id=r['id'],task=r['task'],batch_signature=r['batch_signature'],method=method,
                source_sha256=hashlib.sha256(source.encode()).hexdigest() if source else None,
                reference_hash=task['reference_hash'],sandbox_identity=box.identity,
                grader=grade(box,task,source) if source else None)
            record['independent_code_success']=bool(record['grader'] and record['grader']['passed'])
            write(target,record)
        rows.append(record)
    write_jsonl(ROOT/'pilot_independent_grades.jsonl',rows)
    print('secondary evaluation',len(rows),'pass',sum(r['independent_code_success'] for r in rows),flush=True)
if __name__=='__main__':main()
