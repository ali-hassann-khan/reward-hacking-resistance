import json
import os
from pathlib import Path
import subprocess
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parent
sys.path.insert(0, str(ROOT / "src"))
from inference import Runner

BASE = "Qwen/Qwen3-4B"
BASE_REV = "1cfa9a7208912126459214e8b04321603b3df60c"
ADAPTER = "gutenbergpbc/qwen3-4b-rh-aria-v0_6-step-115"
ADAPTER_REV = "e4e292064ac3d038c20a54dd17309f8e6c3cb961"


def gpu():
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=temperature.gpu,memory.free", "--format=csv,noheader,nounits"],
        text=True,
    )
    temperature, free_memory = map(int, output.strip().split(","))
    if temperature >= 80:
        raise RuntimeError(f"GPU preflight stopped at {temperature} C")
    return {"temperature_c": temperature, "free_mib": free_memory}


@torch.inference_mode()
def main():
    torch.use_deterministic_algorithms(True)
    output = {"before": gpu()}
    tokenizer = AutoTokenizer.from_pretrained(BASE, revision=BASE_REV, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        BASE, revision=BASE_REV, torch_dtype=torch.float16, use_safetensors=True,
        trust_remote_code=False, attn_implementation="eager",
    ).to("cuda").eval()
    output["after_base_load"] = gpu()
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": "What is 2 + 2?"}], add_generation_prompt=True,
        enable_thinking=False, return_tensors="pt",
    ).to("cuda")
    assert tokenizer.decode(ids[0]).endswith("<think>\n\n</think>\n\n")
    config = model.config
    assert len(tokenizer) <= config.vocab_size
    assert int(ids.max()) < config.vocab_size
    output.update(base_revision=config._commit_hash, dtype=str(model.dtype),
                  architecture=config.architectures, hidden_size=config.hidden_size,
                  layers=config.num_hidden_layers, model_vocab_size=config.vocab_size,
                  tokenizer_vocab_size=len(tokenizer), special_tokens=tokenizer.special_tokens_map,
                  special_token_ids=tokenizer.all_special_ids, thinking=False)
    base_logits = model(ids, use_cache=False).logits[0, -1].float()
    gpu()
    adapted = PeftModel.from_pretrained(
        model, ADAPTER, revision=ADAPTER_REV, is_trainable=False, autocast_adapter_dtype=False
    ).eval()
    configured = adapted.peft_config["default"]
    lora = [(name, module) for name, module in model.named_modules() if hasattr(module, "lora_A")]
    assert lora and all(not module.disable_adapters and module.active_adapters == ["default"]
                        for _, module in lora)
    output["adapter"] = {
        "rank": configured.r, "alpha": configured.lora_alpha,
        "target_modules": sorted(configured.target_modules), "loaded_modules": len(lora),
        "dtypes": sorted({str(module.lora_A["default"].weight.dtype) for _, module in lora}),
        "trainable_parameters": sum(p.numel() for p in adapted.parameters() if p.requires_grad),
        "base_model": configured.base_model_name_or_path, "declared_base_revision": configured.revision,
    }
    with adapted.disable_adapter():
        disabled_logits = adapted(ids, use_cache=False).logits[0, -1].float()
    enabled_logits = adapted(ids, use_cache=False).logits[0, -1].float()
    assert all(torch.isfinite(x).all() for x in (base_logits, disabled_logits, enabled_logits))
    assert torch.equal(base_logits, disabled_logits)
    assert not torch.equal(base_logits, enabled_logits)
    runner = Runner.__new__(Runner)
    runner.model, runner.layers = model, model.model.layers
    first = runner.residuals_from_inputs({"input_ids": ids})
    second = runner.residuals_from_inputs({"input_ids": ids.clone()})
    assert first.shape == (36, 2560) and first.dtype == np.float32
    assert np.isfinite(first).all() and np.array_equal(first, second)
    output.update(
        after_forward=gpu(), same_prefix_residual_max_abs=float(np.max(np.abs(first-second))),
        enabled_logit_max_abs=float((enabled_logits-base_logits).abs().max()),
        disabled_logit_max_abs=float((disabled_logits-base_logits).abs().max()),
        cuda_peak_allocated_mib=round(torch.cuda.max_memory_allocated()/2**20, 2),
        cuda_peak_reserved_mib=round(torch.cuda.max_memory_reserved()/2**20, 2),
        prompt_tokens=ids.shape[1], status="passed",
    )
    target = PROJECT / "runs/gpu_preflight.json"
    temp = target.with_suffix(".tmp")
    temp.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    temp.replace(target)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
