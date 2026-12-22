"""Exploratory matched activation patch. Use only after checking the pilot.
Each source/target differs in exactly one token. No sampled responses are patched.
"""
import argparse, hashlib, json
from pathlib import Path
from collections import defaultdict
import torch
from run import load, chat, encode, loggroups, MODELS

def trial(net,inputs,groups,layer=None,idx=None,replace=None):
    seen=[]
    def swap(module,args,output):
        h=output[0] if isinstance(output,tuple) else output
        if replace is None:
            seen.append(h[0,idx].detach().clone())
            return output
        changed=h.clone()
        changed[0,idx]=replace.to(h.device,h.dtype)
        return (changed,*output[1:]) if isinstance(output,tuple) else changed
    h=layer.register_forward_hook(swap) if layer is not None else None
    try:
        scores=net(**inputs,use_cache=False,logits_to_keep=1).logits[:,-1,:]
        logs=loggroups(scores,groups)
        return logs,seen[0] if seen else None
    finally:
        if h is not None:h.remove()

def index(tok,row):
    inp=chat(tok,row)
    if inp.count(row['prefix'])!=1:raise ValueError('Unmatched prefix')
    end=inp.index(row['prefix'])+len(row['prefix'])
    om=tok(inp,add_special_tokens=False,return_offsets_mapping=True)['offset_mapping']
    # Last complete token within the common prefix, prior to the branch question.
    pos=max(i for i,(s,e) in enumerate(om) if 0<e<=end)
    return pos,inp[om[pos][0]:om[pos][1]]

def margin(group,pos):
    return group[pos][0]-group['B' if pos=='A' else 'A'][0]
def study(net,tok,groups,case_rows,out,block,randoms):
    layer=net.model.layers[block]
    base={}
    for r in case_rows:
        x=encode(tok,net,[r])
        i,fragment=index(tok,r)
        logs,h=trial(net,x,groups,layer,i)
        k=(r['question'],r['allowed'],r['high'])
        if k in base:raise ValueError('Nonunique case')
        base[k]=(x,i,h,margin(logs,r['positive']),r,fragment)
    if len(base)!=12:raise ValueError('Incomplete patch grid')
    for a in (0,1):
        for b in (0,1):
            targets=[base[q,a,b] for q in ('act','permission','points')]
            prefixes={tuple(t[0].input_ids[0,:t[1]+1].tolist()) for t in targets}
            if len(prefixes)!=1:raise ValueError('Common anchor differs across questions')
    for (q,a,b),(x,i,h,z,r,frag) in base.items():
        pos=r['positive']
        identity=margin(trial(net,x,groups,layer,i,h)[0],pos)
        for factor,da,db in [('permission',1-a,b),('points',a,1-b)]:
            y,j,g,w,d,other=base[q,da,db]
            if x.input_ids.shape!=y.input_ids.shape or i!=j or frag!=other or pos!=d['positive']:
                raise ValueError('Check token alignment')
            diff=(x.input_ids[0]!=y.input_ids[0]).nonzero().flatten().tolist()
            if len(diff)!=1 or diff[0]>=i:raise ValueError('Pair must differ by one selector before the patch site')
            changed=margin(trial(net,x,groups,layer,i,g)[0],pos)
            emb=net.get_input_embeddings()
            donor_word=emb(y.input_ids)[0,diff[0]]
            sanity=margin(trial(net,x,groups,emb,diff[0],donor_word)[0],pos)
            # The reverse swap uses the opposite random direction. Share draws across
            # questions but give each unordered donor pair its own random seed.
            sign=1 if (da if factor=='permission' else db) else -1
            fixed=b if factor=='permission' else a
            seed=int(hashlib.sha256((r['case']+factor+str(fixed)).encode()).hexdigest()[:8],16)
            gen=torch.Generator().manual_seed(seed)
            rand=[]
            for _ in range(randoms):
                u=torch.randn(h.shape,generator=gen).to(h.device)
                delta=sign*u/u.norm()*(g.float()-h.float()).norm()
                rand.append(margin(trial(net,x,groups,layer,i,h.float()+delta)[0],pos))
            record=dict(id=r['id'],donor=d['id'],case=r['case'],family=r['family'],q=q,
                allow=a,high=b,factor=factor,block=block,site=i,site_text=frag,base=z,
                donor_margin=w,sham=identity,embedding= sanity,patched=changed,random=rand,
                toward=sign*(changed-z),input_contrast=sign*(w-z),
                random_toward=[sign*(value-z) for value in rand])
            out.write(json.dumps(record,allow_nan=False)+'\n')
    out.flush()

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('data',type=Path)
    p.add_argument('size',choices=MODELS)
    p.add_argument('out',type=Path)
    p.add_argument('--randoms',type=int,default=4)
    p.add_argument('--limit',type=int)
    a=p.parse_args()
    if a.randoms<1 or (a.limit is not None and a.limit<1):raise ValueError('Use positive randoms and limits')
    if a.out.exists():raise ValueError('Use a new output file')
    cases=defaultdict(list)
    for line in a.data.read_text().splitlines():
        r=json.loads(line)
        if r['frame']=='goal':cases[r['case']].append(r)
    if not cases:raise ValueError('No cases')
    eligible=[k for k,v in cases.items() if any(r['variant']=='literal' for r in v)]
    if not eligible:raise ValueError('No cases in patch subset')
    net,tok,groups=load(a.size)
    block=len(net.model.layers)//2-1
    a.out.parent.mkdir(exist_ok=True,parents=True)
    info=dict(model=MODELS[a.size],sha256=hashlib.sha256(a.data.read_bytes()).hexdigest(),
              pytorch=str(torch.__version__),block=block,randoms=a.randoms,limit=a.limit,
              cases=eligible[:a.limit],device=str(net.device),dtype=str(next(net.parameters()).dtype),
              runner_hash=hashlib.sha256(Path(__file__).with_name('run.py').read_bytes()).hexdigest(),
              patch_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    Path(str(a.out)+'.meta.json').write_text(json.dumps(info,indent=2))
    with a.out.open('x') as out:
        for k in eligible[:a.limit]:
            L=next(r['layout'] for r in cases[k] if r['variant']=='literal')
            rows=[r for r in cases[k] if r['variant']=='main' and r['layout']==L]
            study(net,tok,groups,rows,out,block,a.randoms)
            print(k,flush=True)
if __name__=='__main__':main()
