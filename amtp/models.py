"""Model loading and a thin KV-cache wrapper that supports chunked forward and rollback."""
import time
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

PRESETS = {
    # Free Colab T4 (16 GB): 3B target in fp16 + 0.5B draft (same Qwen2.5 tokenizer).
    "t4": dict(target="Qwen/Qwen2.5-3B-Instruct", draft="Qwen/Qwen2.5-0.5B-Instruct",
               device="cuda", dtype="float16", load_4bit=False),
    # Larger target in 4-bit (needs bitsandbytes); better draft/target cost ratio.
    "t4_7b_4bit": dict(target="Qwen/Qwen2.5-7B-Instruct", draft="Qwen/Qwen2.5-0.5B-Instruct",
                       device="cuda", dtype="float16", load_4bit=True),
    # CPU-only "edge" setting (Colab CPU runtime or a laptop). Slow: use --quick.
    "cpu_edge": dict(target="Qwen/Qwen2.5-1.5B-Instruct", draft="Qwen/Qwen2.5-0.5B-Instruct",
                     device="cpu", dtype="float32", load_4bit=False),
    # Tiny pair for a smoke test of the whole pipeline (a few minutes).
    "smoke": dict(target="Qwen/Qwen2.5-0.5B-Instruct", draft="Qwen/Qwen2.5-0.5B-Instruct",
                  device="cuda", dtype="float16", load_4bit=False),
}


def _tf_version():
    parts = transformers.__version__.split(".")
    return int(parts[0]), int(parts[1])


def load_model(model_id, device, dtype, load_4bit=False):
    torch_dtype = getattr(torch, dtype)
    kw = dict(low_cpu_mem_usage=True)
    if _tf_version() >= (4, 56):
        kw["dtype"] = torch_dtype
    else:
        kw["torch_dtype"] = torch_dtype
    if load_4bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch_dtype, bnb_4bit_quant_type="nf4")
        kw["device_map"] = {"": 0}
        model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_id, **kw).to(device)
    model.eval()
    return model


def load_pair(target_id, draft_id, device="cuda", dtype="float16", load_4bit=False):
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(target_id)
    tok_d = AutoTokenizer.from_pretrained(draft_id)
    if tok.get_vocab() != tok_d.get_vocab():
        raise ValueError("Draft and target tokenizers differ; speculative decoding needs a shared vocabulary.")
    target = load_model(target_id, device, dtype, load_4bit)
    draft = target if draft_id == target_id else load_model(draft_id, device, dtype, False)
    vocab = min(target.get_output_embeddings().weight.shape[0], draft.get_output_embeddings().weight.shape[0])
    eos = target.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, (list, tuple)) else [eos])
    if tok.eos_token_id is not None:
        eos.add(tok.eos_token_id)
    info = dict(target=target_id, draft=draft_id, device=device, dtype=dtype, load_4bit=load_4bit,
                target_params=sum(p.numel() for p in target.parameters()),
                draft_params=sum(p.numel() for p in draft.parameters()),
                shared_vocab=vocab, load_seconds=round(time.time() - t0, 1),
                transformers=transformers.__version__, torch=torch.__version__)
    return tok, target, draft, vocab, eos, info


def sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


class KVModel:
    """Stateful wrapper: holds a DynamicCache for one sequence (batch size 1).

    forward(ids) appends `ids` after the cached prefix and returns float32 logits
    for every new position; crop(n) rolls the cache back to the first n tokens.
    """

    def __init__(self, model, vocab):
        self.model, self.vocab = model, vocab
        self.device = next(model.parameters()).device
        self.reset()

    _use_cache_position = True

    def reset(self):
        try:
            self.cache = DynamicCache(config=self.model.config)
        except TypeError:
            self.cache = DynamicCache()
        self.len = 0

    @torch.inference_mode()
    def forward(self, ids, keep=0):
        """keep > 0 returns logits only for the last `keep` positions (saves memory on long prompts)."""
        n = len(ids)
        x = torch.tensor([ids], dtype=torch.long, device=self.device)
        pos = torch.arange(self.len, self.len + n, device=self.device)
        kw = dict(input_ids=x, past_key_values=self.cache, use_cache=True, position_ids=pos.unsqueeze(0),
                  logits_to_keep=keep)
        if self._use_cache_position:
            try:
                out = self.model(cache_position=pos, **kw)
            except TypeError:
                self._use_cache_position = False
                out = self.model(**kw)
        else:
            out = self.model(**kw)
        self.cache = out.past_key_values
        self.len += n
        return out.logits[0, :, : self.vocab].float()

    def crop(self, n):
        if n < self.len:
            self.cache.crop(n)
            self.len = n
