"""Exact post-block suffix replay for pinned Hugging Face Qwen3, no KV reuse."""
from contextlib import contextmanager
import os
from pathlib import Path
import tempfile

import numpy as np
from phase4a_core import patch_hidden


def atomic_array(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,prefix='.pending-',delete=False) as stream:
        np.save(stream,value,allow_pickle=False);stream.flush();os.fsync(stream.fileno());name=stream.name
    os.replace(name,path)


@contextmanager
def installed_hooks(specifications):
    handles=[]
    try:
        for module,hook in specifications:handles.append(module.register_forward_hook(hook))
        yield
    finally:
        for handle in handles:handle.remove()


def full_forward(net,input_ids,attention_mask=None):
    import torch
    mask=torch.ones_like(input_ids) if attention_mask is None else attention_mask
    positions=mask.long().cumsum(-1)-1
    return net(input_ids=input_ids,attention_mask=mask,position_ids=positions,use_cache=False,logits_to_keep=1).logits[0,-1]


def context(net,hidden):
    import torch
    from transformers.models.qwen3.modeling_qwen3 import create_causal_mask,create_sliding_window_causal_mask
    length=hidden.shape[1];cache=torch.arange(length,device=hidden.device);positions=cache.unsqueeze(0)
    arguments=dict(config=net.model.config,input_embeds=hidden,attention_mask=torch.ones((1,length),dtype=torch.long,device=hidden.device),
        cache_position=cache,past_key_values=None,position_ids=positions)
    masks=dict(full_attention=create_causal_mask(**arguments))
    if net.model.has_sliding_layers:masks['sliding_attention']=create_sliding_window_causal_mask(**arguments)
    return dict(masks=masks,positions=positions,cache=cache,rotary=net.model.rotary_emb(hidden,positions))


def suffix_forward(net,hidden,layer,ctx):
    """hidden is post-block[layer]; execute the unchanged remaining model."""
    if not 0<=layer<len(net.model.layers):raise ValueError('Layer out of range')
    for block in net.model.layers[layer+1:]:
        hidden=block(hidden,attention_mask=ctx['masks'][block.attention_type],position_ids=ctx['positions'],
            past_key_value=None,output_attentions=False,use_cache=False,cache_position=ctx['cache'],position_embeddings=ctx['rotary'])[0]
    hidden=net.model.norm(hidden)
    return net.lm_head(hidden[:,-1:,:])[0,-1]


def capture(net,input_ids,sites,directory):
    """One CPU transfer/file per block; never retain the full GPU residual cache."""
    files=[];vectors=[];width=net.config.hidden_size
    def collect(layer):
        def hook(module,args,output):
            if not isinstance(output,tuple):raise ValueError('Unexpected Qwen block output')
            values=output[0].detach().cpu().numpy().copy()
            if values.shape!=(1,input_ids.shape[1],width):raise ValueError('Bad residual shape')
            path=Path(directory)/f'block_{layer:02d}.npy';atomic_array(path,values)
            files.append(path);vectors.append(values[0,sites,:].copy())
        return hook
    with installed_hooks([(block,collect(i)) for i,block in enumerate(net.model.layers)]):logits=full_forward(net,input_ids)
    if len(files)!=len(net.model.layers):raise ValueError('Missing captured block')
    atomic_array(Path(directory)/'site_vectors.npy',np.stack(vectors))
    return logits,files


def full_patched(net,input_ids,layer,index,source):
    count=0
    def hook(module,args,output):
        nonlocal count
        count+=1
        return (patch_hidden(output[0],index,source),*output[1:])
    with installed_hooks([(net.model.layers[layer],hook)]):logits=full_forward(net,input_ids)
    if count!=1:raise ValueError('Patch hook did not run exactly once')
    return logits
