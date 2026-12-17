"""Encode authorized local text with a local checkpoint, without loading the catalog."""

from pathlib import Path
import numpy as np


def load(path, device, classification=False):
    from transformers import (
        AutoModel,
        AutoModelForSequenceClassification,
        AutoTokenizer,
    )
    import torch

    path = Path(path).resolve(strict=True)
    if not path.is_dir() or device not in ("cpu", "cuda"):
        raise ValueError("Supply a local checkpoint directory and cpu or cuda")
    tok = AutoTokenizer.from_pretrained(
        path, local_files_only=True, trust_remote_code=False
    )
    cls = AutoModelForSequenceClassification if classification else AutoModel
    model = cls.from_pretrained(
        path, local_files_only=True, trust_remote_code=False, weights_only=True
    )
    model = model.to(
        device=device, dtype=torch.float16 if device == "cuda" else torch.float32
    ).eval()

    def infer(inputs):
        with torch.inference_mode():
            parts = []
            for start in range(0, len(inputs), 16):
                batch = inputs[start : start + 16]
                fields = [list(v) for v in zip(*batch)] if classification else [batch]
                encoded = tok(
                    *fields,
                    truncation=True,
                    max_length=320,
                    padding=True,
                    return_tensors="pt"
                )
                out = model(**encoded.to(device))
                vector = (
                    out.logits.reshape(-1)
                    if classification
                    else torch.nn.functional.normalize(
                        out.last_hidden_state[:, 0].float(), dim=-1
                    )
                )
                parts.append(vector.float().cpu().numpy())
            return np.concatenate(parts)

    return infer
