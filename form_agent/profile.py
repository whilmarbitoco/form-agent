import json
from pathlib import Path


class Profile:
    def __init__(self, path: str):
        self.data = json.loads(Path(path).read_text())

    def persona(self) -> str:
        return self.data.get("persona", "")

    def fixed_answer(self, key: str):
        return self.data.get("fixed_answers", {}).get(key)

    def refuses(self) -> list[str]:
        return self.data.get("refuse_questions", [])
