"""storage.py — JSON 文件持久化"""

import json
import os
import logging
from typing import List
from .model import Task

logger = logging.getLogger(__name__)


class TaskStorage:
    def __init__(self, filepath: str):
        self.filepath = filepath

    def load(self) -> List[Task]:
        if not os.path.exists(self.filepath):
            return []
        try:
            with open(self.filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, list):
                return []
            return [Task.from_dict(item) for item in data]
        except (json.JSONDecodeError, OSError):
            return []

    def save(self, tasks: List[Task]) -> None:
        with open(self.filepath, "w", encoding="utf-8") as f:
            json.dump([t.to_dict() for t in tasks], f,
                      ensure_ascii=False, indent=2)
