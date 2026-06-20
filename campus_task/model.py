"""model.py — 任务数据模型"""

from datetime import datetime, timedelta


class Task:
    VALID_PRIORITIES = ("low", "medium", "high")

    def __init__(self, task_id: int, title: str,
                 status: str = "pending", created_at: str = None,
                 deadline: str = None, priority: str = "medium"):
        self.id = task_id
        self.title = title
        self.status = status
        self.created_at = created_at or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.deadline = deadline
        self.priority = priority if priority in self.VALID_PRIORITIES else "medium"

    def mark_done(self) -> bool:
        if self.status == "done":
            return False
        self.status = "done"
        return True

    def is_done(self) -> bool:
        return self.status == "done"

    def is_overdue(self) -> bool:
        if self.deadline and not self.is_done():
            return datetime.now().strftime("%Y-%m-%d %H:%M:%S") > self.deadline
        return False

    def to_dict(self) -> dict:
        d = {"id": self.id, "title": self.title,
             "status": self.status, "created_at": self.created_at,
             "priority": self.priority}
        if self.deadline:
            d["deadline"] = self.deadline
        return d

    @classmethod
    def from_dict(cls, data: dict) -> "Task":
        return cls(task_id=data["id"], title=data["title"],
                   status=data.get("status", "pending"),
                   created_at=data.get("created_at"),
                   deadline=data.get("deadline"),
                   priority=data.get("priority", "medium"))
