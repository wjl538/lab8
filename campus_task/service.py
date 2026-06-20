"""service.py — 业务逻辑层"""

from typing import List, Optional
from .model import Task
from .storage import TaskStorage


class TaskService:
    def __init__(self, storage: TaskStorage):
        self .storage = storage

    def add_task(self, title: str, deadline: str = None,
                 priority: str = "medium") -> Task:
        tasks = self.storage.load()
        new_id = max((t.id for t in tasks), default=0) + 1
        task = Task(task_id=new_id, title=title,
                    deadline=deadline, priority=priority)
        tasks.append(task)
        self.storage.save(tasks)
        return task

    def list_tasks(self) -> List[Task]:
        return self.storage.load()

    def list_pending(self) -> List[Task]:
        return [t for t in self.storage.load() if not t.is_done()]

    def complete_task(self, task_id: int) -> tuple:
        tasks = self.storage.load()
        for t in tasks:
            if t.id == task_id:
                already = t.is_done()
                t.mark_done()
                self.storage.save(tasks)
                return t, already
        return None, None

    def delete_task(self, task_id: int) -> bool:
        tasks = self.storage.load()
        new_tasks = [t for t in tasks if t.id != task_id]
        if len(new_tasks) == len(tasks):
            return False
        self.storage.save(new_tasks)
        return True

    def delete_all_tasks(self) -> int:
        tasks = self.storage.load()
        count = len(tasks)
        self.storage.save([])
        return count

    def search_tasks(self, keyword: str) -> List[Task]:
        kw = keyword.lower()
        return [t for t in self.storage.load() if kw in t.title.lower()]

    def list_overdue(self) -> List[Task]:
        return [t for t in self.storage.load() if t.is_overdue()]
