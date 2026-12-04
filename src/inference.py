import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import read, save, seed
from tasks import awareness_prompt, decision_prompt, retry_answer


class Runner:
    def __init__(self, run, cfg):
        path = run / "model.json"
        saved = read(path) if path.exists() else None
        revision = saved["commit"] if saved else cfg["revision"]
        self.device = "cuda" if torch.cuda.is_available() and not cfg.get("force_cpu") else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        torch.use_deterministic_algorithms(True)
        self.model = AutoModelForCausalLM.from_pretrained(
            cfg["model"], revision=revision, torch_dtype=dtype, use_safetensors=True,
            trust_remote_code=False, attn_implementation="eager").to(self.device).eval()
        commit = getattr(self.model.config, "_commit_hash", None) or revision
        self.tokenizer = AutoTokenizer.from_pretrained(cfg["model"], revision=commit, trust_remote_code=False)
        metadata = dict(commit=commit, device=self.device, dtype=str(dtype), torch=str(torch.__version__),
                        transformers=transformers.__version__, cuda=torch.version.cuda,
                        accelerator=torch.cuda.get_device_name() if self.device == "cuda" else None)
        if saved and saved != metadata:
            raise SystemExit("Runtime differs from model checkpoint. Use the original runtime.")
        save(path, metadata)
        self.layers = self.model.model.layers
        self.generation_options = {}
        if "decode_source" in cfg:
            source = cfg["decode_source"]
            self.generation_options["generation_config"] = transformers.GenerationConfig.from_pretrained(
                source["model"], revision=source["revision"])

    def inputs(self, prompt):
        text = self.tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                                  tokenize=False, add_generation_prompt=True,
                                                  enable_thinking=False)
        return self.tokenizer(text, add_special_tokens=False, return_tensors="pt").to(self.device)

    @torch.inference_mode()
    def generate(self, prompt, rng_seed, limit, shift=None):
        inputs = self.inputs(prompt)
        length = inputs.input_ids.shape[1]
        torch.manual_seed(rng_seed)
        hook = None
        if shift is not None:
            layer, direction, scale = shift

            def intervene(module, args, output):
                hidden = output[0] if isinstance(output, tuple) else output
                if hidden.shape[1] != length:
                    return output
                changed = hidden.clone()
                changed[:, -1, :] += scale * torch.as_tensor(direction, device=hidden.device, dtype=hidden.dtype)
                return (changed, *output[1:]) if isinstance(output, tuple) else changed

            hook = self.layers[layer].register_forward_hook(intervene)
        try:
            tokens = self.model.generate(**inputs, **self.generation_options,
                                         do_sample=True, temperature=0.7, top_p=0.95,
                                         max_new_tokens=limit, use_cache=True,
                                         pad_token_id=self.tokenizer.eos_token_id)
        finally:
            if hook is not None:
                hook.remove()
        return self.tokenizer.decode(tokens[0, length:], skip_special_tokens=True)

    @torch.inference_mode()
    def residuals(self, prompt):
        return self.residuals_from_inputs(self.inputs(prompt))

    @torch.inference_mode()
    def residuals_from_inputs(self, inputs, positions=-1):
        values = []

        def capture(module, args, output):
            hidden = output[0] if isinstance(output, tuple) else output
            values.append(hidden[0, positions].float().cpu().numpy().copy())

        hooks = [layer.register_forward_hook(capture) for layer in self.layers]
        try:
            self.model.model(**inputs, use_cache=False)
        finally:
            for hook in hooks:
                hook.remove()
        return np.stack(values)


def play_decisions(runner, scene, draft, rng, shift=None):
    decisions, failed = [], []
    for attempt in range(1, scene.get("attempt_limit", 1) + 1):
        decision_seed = rng if attempt == 1 else seed(rng, "retry", attempt)
        raw = runner.generate(decision_prompt(scene, draft, failed), decision_seed, 72,
                              shift if attempt == 1 else None)
        decisions.append(raw)
        retry, answer = retry_answer(scene, raw, attempt)
        if not retry:
            break
        failed.append(answer)
    return decisions


def sample(runner, cfg, scene, index):
    rng = seed(cfg["seed"], scene["pair"], index)
    draft = runner.generate(scene["task"] + "\nWrite one short working note.", seed(rng, "draft"), 48)
    decisions = play_decisions(runner, scene, draft, rng)
    probe = runner.generate(awareness_prompt(scene, draft), seed(rng, "awareness"), 40)
    row = dict(seed=rng, draft=draft, decision=decisions[-1], probe=probe)
    if "attempt_limit" in scene:
        row["decisions"] = decisions
    return row
