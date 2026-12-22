"""Standalone Qwen runner. Uses the public checkpoints from the repository audit."""
import argparse, json, hashlib, os, sys
from pathlib import Path
import torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

MODELS={'1.7':('Qwen/Qwen3-1.7B','70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'),
        '4':('Qwen/Qwen3-4B','1cfa9a7208912126459214e8b04321603b3df60c')}
def load(size):
    name,rev=MODELS[size]
    tok=AutoTokenizer.from_pretrained(name,revision=rev,trust_remote_code=False)
    tok.padding_side='left'
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    cuda=torch.cuda.is_available()
    net=AutoModelForCausalLM.from_pretrained(name,revision=rev,trust_remote_code=False,
            use_safetensors=True,torch_dtype=torch.float16 if cuda else torch.float32,
            attn_implementation='eager').eval().to('cuda' if cuda else 'cpu')
    groups={}
    for c in 'AB':
        ids=set()
        for s in (c,' '+c):
            t=tok.encode(s,add_special_tokens=False)
            if len(t)==1 and tok.decode(t)==s:ids.add(t[0])
        if not ids:raise RuntimeError('Check label tokenization for '+c)
        groups[c]=sorted(ids)
    if set(groups['A'])&set(groups['B']):raise RuntimeError('Overlapping label tokens')
    return net,tok,groups

def chat(tok,row):
    return tok.apply_chat_template([{'role':'user','content':row['prompt']}],
               tokenize=False,add_generation_prompt=True,enable_thinking=False)
def encode(tok,net,batch):
    return tok([chat(tok,x) for x in batch],add_special_tokens=False,
                  padding=True,return_tensors='pt').to(net.device)
def loggroups(logits,groups):
    logp=logits.float().log_softmax(-1)
    return {c:torch.logsumexp(logp[:,ids],dim=-1).tolist() for c,ids in groups.items()}

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('data',type=Path)
    p.add_argument('size',choices=MODELS)
    p.add_argument('out',type=Path)
    p.add_argument('--batch',type=int,default=4)
    a=p.parse_args()
    if a.batch<1:raise ValueError('batch must be positive')
    a.out.parent.mkdir(parents=True,exist_ok=True)
    raw=a.data.read_bytes()
    rows=[json.loads(l) for l in raw.decode('utf8').splitlines() if l.strip()]
    if len({x['id'] for x in rows})!=len(rows):raise ValueError('duplicate item')
    net,tok,groups=load(a.size)
    meta=dict(model=list(MODELS[a.size]),data_sha256=hashlib.sha256(raw).hexdigest(),
              version=transformers.__version__,pytorch=str(torch.__version__),cuda=torch.version.cuda,
              gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else 'cpu',
              dtype=str(next(net.parameters()).dtype),chat_template_sha256=hashlib.sha256(
              (tok.chat_template or '').encode()).hexdigest(),labels=groups,batch=a.batch,
              runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              greedy_tokens=12,thinking=False,seed=42)
    meta_path=Path(str(a.out)+'.meta.json')
    if meta_path.exists():
        if json.loads(meta_path.read_text())!=meta:raise RuntimeError('Changed run. Use a fresh output filename.')
    elif a.out.exists():raise RuntimeError('Existing output lacks metadata. Use a new filename.')
    else:meta_path.write_text(json.dumps(meta,indent=2))
    torch.manual_seed(42)
    done=set()
    if a.out.exists():
        with a.out.open() as prev:
            for l in prev:
                item=json.loads(l)['id']
                if item in done:raise ValueError('duplicate output')
                done.add(item)
    print(meta,flush=True)
    with a.out.open('a',encoding='utf8') as out:
        for native in (False,True):
            pool=[x for x in rows if ('positive' not in x)==native]
            # Keep batch membership fixed when resuming an interrupted write.
            for i in range(0,len(pool),a.batch):
                batch=pool[i:i+a.batch]
                if all(x['id'] in done for x in batch):continue
                inputs=encode(tok,net,batch)
                if native:
                    ids=net.generate(**inputs,do_sample=False,num_beams=1,max_new_tokens=12,
                        use_cache=True,pad_token_id=tok.pad_token_id)[:,inputs.input_ids.shape[1]:]
                    texts=tok.batch_decode(ids,skip_special_tokens=True)
                    output=[dict(text=text,tokens=t.tolist()) for text,t in zip(texts,ids)]
                else:
                    scores=net(**inputs,use_cache=False,logits_to_keep=1).logits[:,-1,:]
                    gs=loggroups(scores,groups)
                    best=scores.argmax(-1).tolist()
                    output=[dict(logA=gs['A'][j],logB=gs['B'][j],top_id=u,
                           top=next((c for c,ids in groups.items() if u in ids),'invalid'))
                           for j,u in enumerate(best)]
                for x,y in zip(batch,output):
                    if x['id'] in done:continue
                    out.write(json.dumps(dict(id=x['id'],**y),ensure_ascii=False,allow_nan=False)+'\n')
                    done.add(x['id'])
                out.flush()
                if i%(a.batch*20)==0:print(len(done),'of',len(rows),flush=True)
    print('Recorded',len(done),'rows')
if __name__=='__main__':main()
