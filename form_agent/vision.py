from openai import OpenAI


class VLMClient:
    def __init__(self, base_url: str, model: str, api_key: str | None = None):
        self.client = OpenAI(base_url=base_url, api_key=api_key or "none")
        self.model = model

    def describe(self, image, prompt: str) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "user", "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": image}},
                ]}
            ],
        )
        return resp.choices[0].message.content
