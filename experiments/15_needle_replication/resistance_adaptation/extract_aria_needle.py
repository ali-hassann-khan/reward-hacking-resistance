"""Resumable extraction using the qualified four-pair Aria manifest."""

import logging
from pathlib import Path
import sys

import numpy as np
import torch

from qualify_aria_needle import ROOT, ADAPTER, ADAPTER_REV, MODEL, RUN as PRIOR, digest, read, save, sha, tokenizer_identity
from common import save_arrays

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"numerical_verification"))
import official_needle as needle

RUN = ROOT/"runs/aria-step115-needle-adaptation"


def directions(clean, hack):
    delta = clean.mean(0)-hack.mean(0)
    mid = (clean.mean(0)+hack.mean(0))/2
    projected = delta-(delta*mid).sum(-1,keepdim=True)*mid/mid.square().sum(-1,keepdim=True)
    norms = projected.norm(dim=-1)
    if not torch.isfinite(norms).all() or (norms<=1e-8).any():
        raise ValueError("Degenerate midpoint-projected direction")
    primary = projected/norms[:,None]
    bases, layers = [], []
    for layer in range(len(norms)):
        try:
            basis = needle.refusal_subspace(clean[:,layer:layer+1],hack[:,layer:layer+1],rank=4)[0]
        except AssertionError as e:
            if "not enough variation" not in str(e):
                raise
            continue
        torch.testing.assert_close(basis[:,0],primary[layer])
        torch.testing.assert_close(basis.T@basis,torch.eye(4,dtype=basis.dtype))
        bases.append(basis)
        layers.append(layer)
    return dict(primary=primary.numpy(), projected=projected.numpy(), norms=norms.numpy(),
                rank4_layers=np.asarray(layers,dtype=np.int64),
                rank4=torch.stack(bases).numpy() if bases else np.empty((0,2560,4)))


def main():
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from inference import Runner

    logging.basicConfig(level=logging.INFO)
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0]<10*1024**3:
        raise SystemExit("CUDA and 10 GiB available VRAM required")
    plan=read(RUN/"manifest.json")
    old=read(PRIOR/"manifest.json")
    if plan["prior_manifest"]!=digest(old) or len(plan["pairs"])!=4:
        raise ValueError("Qualified cohort differs")
    official_sha=sha(Path(needle.__file__))
    if official_sha!="3a98f93731703b1685a09213871121555021d36a274e6d58b26519d3a36cf900":
        raise ValueError("Official NEEDLE source differs")
    local=snapshot_download(ADAPTER,revision=ADAPTER_REV,local_files_only=True,
                            allow_patterns=["adapter_config.json","adapter_model.safetensors"])
    adapter_sha=sha(Path(local)/"adapter_model.safetensors")
    if adapter_sha!=read(PRIOR/"summary.json")["adapter_sha256"]:
        raise ValueError("Adapter checksum differs")
    runner=Runner(RUN,MODEL)
    if tokenizer_identity(runner.tokenizer)!=plan["tokenizer"]:
        raise ValueError("Tokenizer differs")
    wrapped=PeftModel.from_pretrained(runner.model,local,is_trainable=False,
                                      autocast_adapter_dtype=False).to(dtype=torch.float16).eval()
    model=wrapped.get_base_model()
    if len(needle.decoder_layers(model))!=36 or model.config.hidden_size!=2560:
        raise ValueError("Unexpected architecture")
    signature=digest([plan,official_sha,adapter_sha,sha(Path(__file__)),read(RUN/"model.json")])
    captures={}
    for i,(key,row) in enumerate(plan["records"].items(),1):
        path=RUN/"activations"/f"{key}.npz"
        if not path.exists():
            a=needle.response_activations(model,runner.tokenizer,[row],skip_copied_prompt=True)[0].numpy()
            save_arrays(path,signature=signature,residuals=a)
        with np.load(path,allow_pickle=False) as data:
            a=data["residuals"]
            if data["signature"].item()!=signature or a.shape!=(36,2560) or not np.isfinite(a).all():
                raise ValueError("Activation integrity failure")
            captures[key]=a
        logging.info("%d/8 %s",i,key)
    stacked=np.asarray([[captures[p[a]] for a in ("clean","hack")] for p in plan["pairs"]])
    clean,hack=torch.from_numpy(stacked).double().unbind(1)
    vals=directions(clean,hack)
    save_arrays(RUN/"directions.npz",signature=signature,**vals)
    save(RUN/"summary.json",dict(signature=signature,captures=len(captures),independent_fitting_pairs=4,
         norms=vals["norms"].tolist(),rank4_layers=vals["rank4_layers"].tolist(),
         evaluation_problems_forwarded=0,intervention_executed=False))


if __name__=="__main__":
    main()
