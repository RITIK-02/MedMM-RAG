"""BiomedCLIP encoder: images and text in one shared 512-d space.

This replaces the previous MedCLIP wrapper. Two defects made that wrapper
unusable:

  * ``MedCLIPModel(vision_cls=MedCLIPVisionModel)`` was never followed by
    ``.from_pretrained()``, so the projection heads stayed randomly
    initialised and every indexed image vector was noise;
  * image preprocessing used ImageNet RGB statistics rather than the
    grayscale statistics MedCLIP was trained with.

BiomedCLIP (PubMedBERT text tower + ViT-B/16 vision tower, contrastively
trained on PMC-15M) ships its weights on the HF hub and is loaded here through
open_clip, so image and text embeddings are genuinely comparable.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Union

import numpy as np
import torch
from PIL import Image

from src.config import INDEXING, MODELS, device as default_device

ImageLike = Union[str, "Image.Image"]


def _as_pil(image: ImageLike) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, (str, bytes)) or hasattr(image, "__fspath__"):
        return Image.open(image).convert("RGB")
    raise TypeError(f"Expected PIL.Image or path, got {type(image)}")


class ImageEmbedder:
    """Encodes chest radiographs and free text into the same vector space."""

    def __init__(
        self,
        model_name: str = MODELS.clip_encoder,
        device: Optional[str] = None,
        checkpoint: Optional[str] = None,
    ):
        import open_clip

        self.device = device or default_device()
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(model_name)
        self.tokenizer = open_clip.get_tokenizer(model_name)

        # Optional in-domain weights from src/finetune/train_biomedclip.py.
        checkpoint = MODELS.clip_checkpoint if checkpoint is None else checkpoint
        self.checkpoint = checkpoint or None
        if self.checkpoint:
            import torch as _torch

            path = Path(self.checkpoint)
            if not path.exists():
                raise FileNotFoundError(f"CLIP checkpoint not found: {path}")
            state = _torch.load(path, map_location="cpu")
            state = state.get("state_dict", state)
            missing, unexpected = self.model.load_state_dict(state, strict=False)
            if missing or unexpected:
                print(f"[clip] loaded {path.name} ({len(missing)} missing, {len(unexpected)} unexpected keys)")
            else:
                print(f"[clip] loaded fine-tuned weights from {path.name}")

        self.model.to(self.device)
        self.model.eval()
        self._dim: Optional[int] = None

    @property
    def dim(self) -> int:
        if self._dim is None:
            probe = Image.new("RGB", (224, 224), color=(128, 128, 128))
            self._dim = int(self.embed_images([probe]).shape[1])
        return self._dim

    @staticmethod
    def _normalize(arr: torch.Tensor) -> np.ndarray:
        arr = arr / arr.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        return arr.float().cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def embed_images(
        self,
        images: Sequence[ImageLike],
        batch_size: int = INDEXING.image_batch_size,
    ) -> np.ndarray:
        """Encode a batch of images (PIL or paths). Returns (N, D) float32."""
        if not images:
            return np.zeros((0, 512), dtype=np.float32)

        out = []
        for start in range(0, len(images), batch_size):
            batch = [self.preprocess(_as_pil(im)) for im in images[start : start + batch_size]]
            pixel_values = torch.stack(batch).to(self.device)
            out.append(self._normalize(self.model.encode_image(pixel_values)))
        return np.concatenate(out, axis=0)

    def embed_image(self, image: ImageLike) -> np.ndarray:
        """Encode a single image. Returns a 1-D float32 vector."""
        return self.embed_images([image]).reshape(-1)

    @torch.no_grad()
    def embed_texts(self, texts: Sequence[str], batch_size: int = 64) -> np.ndarray:
        """Encode text into the *image* space, for text -> image search."""
        if not texts:
            return np.zeros((0, 512), dtype=np.float32)

        out = []
        for start in range(0, len(texts), batch_size):
            tokens = self.tokenizer(list(texts[start : start + batch_size])).to(self.device)
            out.append(self._normalize(self.model.encode_text(tokens)))
        return np.concatenate(out, axis=0)

    def embed_text(self, text: str) -> np.ndarray:
        """Encode a single string. Returns a 1-D float32 vector."""
        if not isinstance(text, str):
            raise TypeError(f"embed_text expects a string, got {type(text)}")
        return self.embed_texts([text]).reshape(-1)
