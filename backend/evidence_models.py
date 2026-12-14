"""Local, revision-pinned semantic retrieval and sentence-pair inference."""
from functools import lru_cache
import os
import threading

import numpy as np


MODELS = {
    "reranker": ("cross-encoder/ms-marco-MiniLM-L-6-v2", "233902d25c440f23af6f7d6e94d2946bac0bee0a"),
    "retrieval": ("sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"),
    "stance": ("facebook/bart-large-mnli", "d7645e127eaf1aefc7862fd59a17a5aa8558b8ce"),
}
_lock = threading.RLock()


@lru_cache(maxsize=3)
def _load(task):
    if os.getenv("CLAIMVEN_EVIDENCE_MODELS", "auto").lower() == "off":
        return None
    try:
        import torch
        from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer
        repo, revision = MODELS[task]
        options = dict(revision=revision, local_files_only=True, trust_remote_code=False)
        tokenizer = AutoTokenizer.from_pretrained(repo, **options)
        factory = AutoModel if task == "retrieval" else AutoModelForSequenceClassification
        model = factory.from_pretrained(repo, use_safetensors=True, **options).eval()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cpu":
            torch.set_num_threads(min(torch.get_num_threads(), 4))
        return tokenizer, model.to(device)
    except (ImportError, OSError, RuntimeError, ValueError):
        return None


def encode_texts(texts):
    import torch
    with _lock, torch.inference_mode():
        loaded = _load("retrieval")
        if loaded is None:
            return None
        tokenizer, model = loaded
        output = []
        for start in range(0, len(texts), 16):
            inputs = tokenizer(texts[start:start+16], return_tensors="pt", padding=True,
                               truncation=True, max_length=256).to(model.device)
            hidden = model(**inputs).last_hidden_state
            mask = inputs.attention_mask.unsqueeze(-1)
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
            output.append(torch.nn.functional.normalize(pooled).cpu().numpy())
        return np.concatenate(output)


def rerank(query, texts):
    if not texts:
        return None
    import torch
    with _lock, torch.inference_mode():
        loaded = _load("reranker")
        if loaded is None:
            return None
        tokenizer, model = loaded
        batch = tokenizer([query]*len(texts), texts, padding=True, truncation=True,
                          max_length=256, return_tensors="pt").to(model.device)
        return model(**batch).logits.flatten().cpu().numpy()


def stance_scores(pairs):
    """Return probability columns in explicit order: entailment, neutral, contradiction."""
    import torch
    with _lock, torch.inference_mode():
        loaded = _load("stance")
        if loaded is None:
            return None
        tokenizer, model = loaded
        ids = {v.casefold(): int(k) for k, v in model.config.id2label.items()}
        columns = [ids[label] for label in ("entailment", "neutral", "contradiction")]
        output = []
        for start in range(0, len(pairs), 4):
            premises, claims = zip(*pairs[start:start+4])
            inputs = tokenizer(list(premises), list(claims), return_tensors="pt", padding=True,
                               truncation=True, max_length=384).to(model.device)
            output.append(model(**inputs).logits.softmax(-1)[:, columns].cpu().numpy())
        return np.concatenate(output)
