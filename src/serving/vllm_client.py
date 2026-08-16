"""Client for an OpenAI-compatible generator endpoint (vLLM serving gemma-3).

Adds what the original one-shot ``requests.post`` lacked: a timeout (a hung
server used to hang the API worker forever), retries on transient failures, a
readable error when the server is simply not running, and multimodal messages
so the query radiograph itself can be shown to the model.
"""
from __future__ import annotations

import base64
import io
import time
from typing import List, Optional, Union

import requests
from PIL import Image

from src.config import MODELS, SERVING


class VLLMError(RuntimeError):
    pass


def image_to_data_url(image: Union[str, Image.Image], max_side: int = 896) -> str:
    """Encode an image as a data URL, downscaled to keep the prompt small."""
    img = Image.open(image) if isinstance(image, str) else image
    img = img.convert("RGB")
    if max(img.size) > max_side:
        scale = max_side / max(img.size)
        img = img.resize((max(1, int(img.width * scale)), max(1, int(img.height * scale))))
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


class VLLMClient:
    def __init__(
        self,
        base_url: str = SERVING.vllm_base_url,
        model_name: str = MODELS.generator,
        timeout: int = SERVING.request_timeout,
        api_key: str = SERVING.api_key,
        max_retries: int = 2,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model_name
        self.timeout = timeout
        self.max_retries = max_retries
        self.session = requests.Session()
        self.session.headers.update({"Authorization": f"Bearer {api_key}"})

    def served_models(self) -> List[str]:
        try:
            resp = self.session.get(f"{self.base_url}/models", timeout=5)
            resp.raise_for_status()
            return [entry["id"] for entry in resp.json().get("data", [])]
        except (requests.RequestException, ValueError, KeyError):
            return []

    def is_available(self, strict: bool = True) -> bool:
        """True when the endpoint answers *and* serves the model we asked for.

        These are shared nodes where other people serve models on the same
        ports, so an endpoint answering is not evidence it is ours. Without the
        model check an evaluation can silently run against a stranger's server.
        """
        served = self.served_models()
        if not served:
            return False
        if strict and self.model not in served:
            print(f"[vllm] {self.base_url} serves {served}, not '{self.model}'")
            return False
        return True

    @staticmethod
    def _content(prompt: str, images: Optional[List[Union[str, Image.Image]]]):
        if not images:
            return prompt
        parts = [{"type": "image_url", "image_url": {"url": image_to_data_url(im)}} for im in images]
        parts.append({"type": "text", "text": prompt})
        return parts

    def chat(
        self,
        prompt: str,
        images: Optional[List[Union[str, Image.Image]]] = None,
        system: Optional[str] = None,
        max_tokens: int = SERVING.max_tokens,
        temperature: float = SERVING.temperature,
    ) -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": self._content(prompt, images)})

        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }

        last_error: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = self.session.post(
                    f"{self.base_url}/chat/completions", json=payload, timeout=self.timeout
                )
                resp.raise_for_status()
                return resp.json()["choices"][0]["message"]["content"]
            except requests.ConnectionError as exc:
                raise VLLMError(
                    f"Cannot reach the generator at {self.base_url}. Start it with "
                    f"'sbatch slurm/serve_vllm.sbatch' (or 'bash scripts/launch_vllm.sh' locally) "
                    f"and point MEDRAG_VLLM_BASE_URL at it."
                ) from exc
            except (requests.Timeout, requests.HTTPError) as exc:
                last_error = exc
                if attempt < self.max_retries:
                    time.sleep(2 * (attempt + 1))
                    continue
                detail = ""
                if isinstance(exc, requests.HTTPError) and exc.response is not None:
                    detail = f" - {exc.response.text[:400]}"
                raise VLLMError(f"Generator request failed after {attempt + 1} attempts: {exc}{detail}") from exc
        raise VLLMError(str(last_error))
