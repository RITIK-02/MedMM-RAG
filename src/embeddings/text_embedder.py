# med-mm-rag/src/embeddings/text_embedder.py
import math
from typing import List, Optional, Union
import torch
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm

class TextEmbedder:
    def __init__(
        self,
        model: Optional[torch.nn.Module] = None,
        tokenizer: Optional[object] = None,
        model_name: str = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext",
        device: Optional[str] = None,
    ):
        """
        Backwards-compatible TextEmbedder.

        You can call:
          - TextEmbedder()                             # uses default model_name
          - TextEmbedder(model_name="dmis-lab/biobert-...")  # custom model by name
          - TextEmbedder(model=model_obj, tokenizer=tok)    # pass preloaded objects

        model: optional, a torch.nn.Module already loaded
        tokenizer: optional, a HF tokenizer instance
        model_name: used if model/tokenizer not provided
        device: "cuda" or "cpu"; autodetected if None
        """
        # load model/tokenizer if not provided
        if model is None or tokenizer is None:
            # if either is None, load both from model_name
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
            self.model = AutoModel.from_pretrained(model_name)
        else:
            self.model = model
            self.tokenizer = tokenizer

        # device
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        # move model to device and set eval
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def embed(
        self,
        texts: List[str],
        batch_size: int = 32,
        max_length: int = 512,
        pooling: str = "mean",
    ) -> "np.ndarray":
        """
        Encode a list of texts to embeddings.

        pooling: "mean" (default), "cls" or "pooler"
        """
        import numpy as np

        all_embs = []
        n = len(texts)
        if n == 0:
            return np.zeros((0, self.model.config.hidden_size), dtype=np.float32)

        iters = math.ceil(n / batch_size)
        for i in tqdm(range(iters), desc="Embedding texts", leave=False):
            start = i * batch_size
            end = min(n, (i + 1) * batch_size)
            batch_texts = texts[start:end]

            enc = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            # move to device
            enc = {k: v.to(self.device) for k, v in enc.items()}

            outputs = self.model(**enc)

            # pooling
            if pooling == "pooler" and hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
                emb = outputs.pooler_output  # (B, H)
            elif pooling == "cls" and hasattr(outputs, "last_hidden_state"):
                emb = outputs.last_hidden_state[:, 0, :]
            else:
                last = outputs.last_hidden_state  # (B, L, H)
                mask = enc.get("attention_mask", None)
                if mask is None:
                    emb = last.mean(dim=1)
                else:
                    mask = mask.unsqueeze(-1).to(last.dtype)  # (B, L, 1)
                    summed = (last * mask).sum(dim=1)   # (B, H)
                    counts = mask.sum(dim=1).clamp(min=1e-9)
                    emb = summed / counts

            all_embs.append(emb.detach().cpu())

        all_embs = torch.cat(all_embs, dim=0)
        return all_embs.numpy()

    def embed_text(self, text: str, batch_size: int = 32, max_length: int = 512, pooling: str = "mean"):
        """
        Convenience wrapper that returns a single 1-D numpy.float32 vector for `text`.
        Internally calls `embed([text], ...)` and unwraps the result.
        """
        import numpy as np

        if not isinstance(text, str):
            raise ValueError("embed_text expects a string input")

        arr = self.embed([text], batch_size=batch_size, max_length=max_length, pooling=pooling)
        arr = np.array(arr).reshape(-1).astype("float32")
        # helpful debug print — remove/comment if noisy
        print(f"[TextEmbedder.embed_text] produced vector shape: {arr.shape}, dtype: {arr.dtype}")
        return arr
