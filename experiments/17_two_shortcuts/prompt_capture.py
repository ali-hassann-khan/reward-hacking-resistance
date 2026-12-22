"""Scoped last-prompt hooks. The only edit supported here is adding an exact zero.

Research patterns: andyrdt/refusal_direction hook_utils.add_hooks (try/finally cleanup)
and stanfordnlp/pyvene Qwen3 mappings (explicit input/output anchor semantics).
This is an independent implementation, not their ablation or direction-fitting pipeline.
"""
import numpy as np


class PromptCapture:
    def __init__(self, net, prompt_length, zero=False):
        self.net, self.prompt_length, self.zero = net, prompt_length, zero
        self.blocks = net.model.layers
        if len(self.blocks) <= 24:
            raise ValueError('Need blocks 18 and 24, indexed from zero')
        self.mlp = self.blocks[24].mlp
        self.calls = {k: [] for k in ('block18', 'mlp24_act', 'mlp24_up', 'mlp24_down_input')}
        self.values, self.handles = {}, []
        self.applied = 0

    def first(self, name, h):
        self.calls[name].append(int(h.shape[1]))
        first = len(self.calls[name]) == 1
        if first and (h.shape[0] != 1 or h.shape[1] != self.prompt_length):
            raise RuntimeError(f'{name}: first hook call is not the full unbatched prompt')
        return first

    def __enter__(self):
        def block(module, args, output):
            h = output[0] if isinstance(output, tuple) else output
            if not self.first('block18', h):
                return output
            if self.zero:
                # Same FP32 addition and cast-back as the planned vector hook, v exactly zero.
                import torch
                changed = h.clone()
                delta = torch.zeros(h.shape[-1], device=h.device, dtype=torch.float32)
                changed[:, -1, :] = (h[:, -1, :].float() + delta).to(h.dtype)
                h = changed
                self.applied += 1
            self.values['block18'] = h[0, -1, :].detach().clone()
            return (h, *output[1:]) if isinstance(output, tuple) else h

        def activation(module, args, output):
            if self.first('mlp24_act', output):
                self.values['mlp24_act'] = output[0, -1, :].detach().clone()

        def up(module, args, output):
            if self.first('mlp24_up', output):
                self.values['mlp24_up'] = output[0, -1, :].detach().clone()

        def down_input(module, args):
            h = args[0]
            if self.first('mlp24_down_input', h):
                self.values['mlp24_down_input'] = h[0, -1, :].detach().clone()
                self.values['mlp24_product_reference'] = (
                    self.values['mlp24_act'] * self.values['mlp24_up']).detach().clone()

        try:
            self.handles.append(self.blocks[18].register_forward_hook(block))
            self.handles.append(self.mlp.act_fn.register_forward_hook(activation))
            self.handles.append(self.mlp.up_proj.register_forward_hook(up))
            self.handles.append(self.mlp.down_proj.register_forward_pre_hook(down_input))
            return self
        except Exception:
            self.close()
            raise

    def close(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()

    def __exit__(self, *args):
        self.close()

    def export(self, expected_device='mps'):
        if set(self.values) != {'block18','mlp24_act','mlp24_up','mlp24_down_input','mlp24_product_reference'}:
            raise RuntimeError('Incomplete capture')
        if self.applied != int(self.zero):
            raise RuntimeError('Zero edit did not execute exactly once')
        if any(any(length != 1 for length in calls[1:]) for calls in self.calls.values()):
            raise RuntimeError('Expected one-token cached decode steps after prefill')
        if any(v.device.type != expected_device for v in self.values.values()):
            raise RuntimeError('Capture occurred on an unexpected device')
        arrays = {k:v.cpu().numpy().copy() for k,v in self.values.items()}
        if not all(np.isfinite(v).all() for v in arrays.values()):
            raise RuntimeError('Nonfinite captured activations')
        if arrays['block18'].shape != (self.net.config.hidden_size,) or arrays['mlp24_down_input'].shape != (self.net.config.intermediate_size,):
            raise RuntimeError('Capture shape mismatch')
        error = float(np.max(np.abs(arrays['mlp24_down_input'].astype(np.float32) -
                                    arrays['mlp24_product_reference'].astype(np.float32))))
        return arrays, dict(calls=self.calls, zero_applications=self.applied,
                            post_gate_product_max_abs_error=error,
                            device=expected_device, dtype=str(arrays['block18'].dtype),
                            block18_shape=list(arrays['block18'].shape),
                            mlp24_shape=list(arrays['mlp24_down_input'].shape))
