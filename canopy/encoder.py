import importlib.util
import threading
from contextlib import nullcontext

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download

from canopy.config import CFG
from canopy.hierarchy import frame_count


class Encoder:
    def __init__(self, adapter=None, train=False):
        spec = importlib.util.spec_from_file_location(
            "qwen3_vl_embedding", hf_hub_download(CFG.encoder.model, "scripts/qwen3_vl_embedding.py"))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.m = module.Qwen3VLEmbedder(model_name_or_path=CFG.encoder.model, dtype=torch.bfloat16)
        self.net, self.lock = self.m.model, threading.Lock()
        if adapter:
            from peft import PeftModel
            self.net = PeftModel.from_pretrained(self.net, adapter)
        elif train:
            from peft import LoraConfig, get_peft_model
            self.net.config.text_config.use_cache = False
            self.net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            t = CFG.train
            self.net = get_peft_model(self.net, LoraConfig(
                r=t.lora_rank, lora_alpha=t.lora_alpha, lora_dropout=t.lora_dropout, target_modules=t.lora_targets))

    def _forward(self, payloads, instruction):
        convs = []
        for kind, value in payloads:
            if kind == "video":
                self.m.num_frames = self.m.max_frames = frame_count(len(value))
            convs.append(self.m.format_model_input(**{kind: value}, instruction=instruction))
        inputs = {k: v.to(self.m.model.device) for k, v in self.m._preprocess_inputs(convs).items()}
        hidden = self.net(**inputs).last_hidden_state
        return F.normalize(self.m._pooling_last(hidden, inputs["attention_mask"]).float(), dim=-1)

    def encode(self, payloads, instruction=None, frozen=False, chunk=CFG.encoder.batch["text"]):
        out = [None] * len(payloads)
        base = frozen and self.net is not self.m.model
        with self.net.disable_adapter() if base else nullcontext():
            for kind in {k for k, _ in payloads}:
                idx = sorted((i for i, (k, _) in enumerate(payloads) if k == kind),
                             key=lambda i: len(payloads[i][1]))
                size = {**CFG.encoder.batch, "text": chunk}[kind]
                for a in range(0, len(idx), size):
                    part = idx[a:a + size]
                    for i, v in zip(part, self._forward([payloads[i] for i in part], instruction)):
                        out[i] = v
        return torch.stack(out)

    @torch.no_grad()
    def queries(self, texts):
        with self.lock:
            return self.encode([("text", t) for t in texts], CFG.encoder.instruction, frozen=True).cpu()

    @torch.no_grad()
    def nodes(self, payloads, frozen=False, chunk=CFG.encoder.batch["text"]):
        with self.lock:
            return self.encode(payloads, frozen=frozen, chunk=chunk).cpu()
