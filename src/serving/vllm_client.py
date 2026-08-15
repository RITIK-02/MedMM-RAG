import requests

class VLLMClient:
    def __init__(self, base_url="http://localhost:8000/v1", model_name="google/gemma-3-4b-it"):
        self.base_url = base_url
        self.model = model_name

    def chat(self, prompt: str, max_tokens=512, temperature=0.2):
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        resp = requests.post(f"{self.base_url}/chat/completions", json=payload)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]
