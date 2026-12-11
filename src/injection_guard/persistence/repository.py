"""会话仓储：所有读写都以构造时注入的 ``user_id`` 为边界。

上层（REST 路由）不做任何过滤，隔离在本层统一保证——只要带上别人的 session_id
也查不到、改不了，返回 ``None``。
"""

from __future__ import annotations

import time
import uuid
from typing import Any, Dict, List, Optional

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from ..config import get_settings
from .models import ChatMessageRow, ChatSessionRow, DetectionRow, ReviewTaskRow

DEFAULT_TITLE = "新会话"
_VALID_ROLES = ("user", "assistant")


def _now_ms() -> int:
    return int(time.time() * 1000)


def auto_title(text: str, max_len: int) -> str:
    """由首条用户消息生成标题（与前端 ``truncate`` 行为一致）。"""
    normalized = " ".join(text.split())
    if not normalized:
        return DEFAULT_TITLE
    return normalized[:max_len] + ("…" if len(normalized) > max_len else "")


class SessionRepository:
    def __init__(self, session: Session, *, user_id: str) -> None:
        self.db = session
        self.user_id = user_id

    # ── 会话 ──────────────────────────────────────────────────────────
    def list_sessions(self) -> List[Dict[str, Any]]:
        """会话列表（含消息数），按最近更新倒序——不加载消息正文。"""
        stmt = (
            select(ChatSessionRow, func.count(ChatMessageRow.id))
            .outerjoin(ChatMessageRow, ChatMessageRow.session_id == ChatSessionRow.id)
            .where(ChatSessionRow.user_id == self.user_id)
            .group_by(ChatSessionRow.id)
            .order_by(ChatSessionRow.updated_at.desc())
        )
        return [{"session": row, "message_count": count} for row, count in self.db.execute(stmt)]

    def get_session(self, session_id: str) -> Optional[ChatSessionRow]:
        stmt = select(ChatSessionRow).where(
            ChatSessionRow.id == session_id, ChatSessionRow.user_id == self.user_id
        )
        return self.db.execute(stmt).scalar_one_or_none()

    def create_session(self, title: str = DEFAULT_TITLE) -> ChatSessionRow:
        now = _now_ms()
        row = ChatSessionRow(
            id=str(uuid.uuid4()),
            user_id=self.user_id,
            title=title.strip() or DEFAULT_TITLE,
            created_at=now,
            updated_at=now,
        )
        self.db.add(row)
        self.db.commit()
        self.db.refresh(row)
        return row

    def rename_session(self, session_id: str, title: str) -> Optional[ChatSessionRow]:
        row = self.get_session(session_id)
        if row is None:
            return None
        row.title = title.strip()
        row.updated_at = _now_ms()
        self.db.commit()
        self.db.refresh(row)
        return row

    def delete_session(self, session_id: str) -> bool:
        row = self.get_session(session_id)
        if row is None:
            return False
        self.db.delete(row)  # ORM 级联删除 messages -> detections
        self.db.commit()
        return True

    def clear_sessions(self) -> int:
        """清空当前用户的全部会话（连带消息与检测记录）。返回删除的会话数。"""
        session_ids = select(ChatSessionRow.id).where(ChatSessionRow.user_id == self.user_id)
        message_ids = select(ChatMessageRow.id).where(ChatMessageRow.session_id.in_(session_ids))
        self.db.execute(delete(ReviewTaskRow).where(ReviewTaskRow.user_id == self.user_id))
        self.db.execute(delete(DetectionRow).where(DetectionRow.message_id.in_(message_ids)))
        self.db.execute(delete(ChatMessageRow).where(ChatMessageRow.session_id.in_(session_ids)))
        result = self.db.execute(
            delete(ChatSessionRow).where(ChatSessionRow.user_id == self.user_id)
        )
        self.db.commit()
        return int(result.rowcount or 0)

    # ── 消息 ──────────────────────────────────────────────────────────
    def load_history(
        self,
        session_id: str,
        *,
        max_turns: int = 0,
        exclude_trailing_user: Optional[str] = None,
    ) -> List[Dict[str, str]]:
        """返回可直接回灌给模型的会话历史（按时间顺序）。

        只取**已完成**（``status == "done"``）且内容非空的 user / assistant 消息：
        ``streaming`` 状态的助手消息正文还不完整，回灌反而会污染上下文。
        ``max_turns`` 限定为最近 N 轮（1 轮 = 一问一答，即最多 2N 条；0 = 不限）。
        ``exclude_trailing_user`` 用于剔除「本次请求的那条用户消息」——它已作为当前
        输入单独传入，不剔除会被重复计入上下文。

        用户隔离由 ``get_session``（带 ``user_id`` 条件）保证：不是自己的会话返回空列表。
        """
        session_row = self.get_session(session_id)
        if session_row is None:
            return []

        messages = [
            {"role": row.role, "content": row.content}
            for row in session_row.messages
            if row.role in _VALID_ROLES and row.status == "done" and (row.content or "").strip()
        ]

        if (
            exclude_trailing_user is not None
            and messages
            and messages[-1]["role"] == "user"
            and messages[-1]["content"] == exclude_trailing_user
        ):
            messages.pop()

        if max_turns > 0:
            messages = messages[-2 * max_turns :]
        return messages

    def append_message(
        self,
        session_id: str,
        role: str,
        content: str = "",
        status: Optional[str] = None,
    ) -> Optional[ChatMessageRow]:
        session_row = self.get_session(session_id)
        if session_row is None:
            return None
        if role not in _VALID_ROLES:
            raise ValueError(f"非法 role: {role}")

        now = _now_ms()
        row = ChatMessageRow(
            id=str(uuid.uuid4()),
            session_id=session_id,
            role=role,
            content=content or "",
            status=status or ("streaming" if role == "assistant" else "done"),
            created_at=now,
        )
        self.db.add(row)
        if role == "user" and session_row.title == DEFAULT_TITLE:
            session_row.title = auto_title(content, get_settings().session_title_max_len)
        session_row.updated_at = now
        self.db.commit()
        self.db.refresh(row)
        return row

    def patch_message(
        self, session_id: str, message_id: str, patch: Dict[str, Any]
    ) -> Optional[ChatMessageRow]:
        row = self._get_message(session_id, message_id)
        if row is None:
            return None
        for field in ("content", "status", "error"):
            if patch.get(field) is not None:
                setattr(row, field, patch[field])
        self._touch(session_id)
        self.db.commit()
        self.db.refresh(row)
        return row

    def put_detection(self, session_id: str, message_id: str, record: Dict[str, Any]) -> Optional[DetectionRow]:
        if self._get_message(session_id, message_id, for_update=True) is None:
            return None
        row = self.db.get(DetectionRow, message_id)
        if row is None:
            row = DetectionRow(message_id=message_id)
            self.db.add(row)
        row.is_safe = bool(record.get("is_safe", True))
        row.stopped_at = record.get("stopped_at")
        incoming_input = record.get("input_detection")
        # 客户端可能仍持有 pending 快照；后台结果为权威，禁止旧 PUT 覆盖已完成研判。
        existing_analysis = (row.input_detection or {}).get("agent_analysis") or {}
        incoming_analysis = (incoming_input or {}).get("agent_analysis") or {}
        task_id = existing_analysis.get("task_id") or incoming_analysis.get("task_id")
        task = self.get_review_task(task_id) if task_id else None
        if task is not None and task.session_id == session_id and task.message_id == message_id:
            incoming_input = {
                **(incoming_input or row.input_detection or {}),
                "is_safe": False,
                "agent_analysis": task.analysis,
            }
            row.is_safe = False
            row.stopped_at = "input_detection"
        row.input_detection = incoming_input
        row.rag = record.get("rag")
        row.output_detection = record.get("output_detection")
        self._touch(session_id)
        self.db.commit()
        self.db.refresh(row)
        return row

    # ── 后台研判 ──────────────────────────────────────────────────────
    def create_review_task(
        self,
        *,
        task_id: str,
        analysis: Dict[str, Any],
        input_detection: Dict[str, Any],
        expires_at: int,
        session_id: Optional[str] = None,
        message_id: Optional[str] = None,
    ) -> Optional[ReviewTaskRow]:
        if session_id is not None or message_id is not None:
            if not session_id or not message_id:
                return None
            message = self._get_message(session_id, message_id, for_update=True)
            if message is None or message.role != "assistant":
                return None
        row = ReviewTaskRow(
            id=task_id,
            user_id=self.user_id,
            session_id=session_id,
            message_id=message_id,
            analysis=analysis,
            created_at=_now_ms(),
            expires_at=expires_at,
        )
        self.db.add(row)
        if message_id:
            detection = self.db.get(DetectionRow, message_id)
            if detection is None:
                detection = DetectionRow(message_id=message_id)
                self.db.add(detection)
            detection.is_safe = False
            detection.stopped_at = "input_detection"
            detection.input_detection = {**input_detection, "agent_analysis": analysis}
        self.db.commit()
        return row

    def get_review_task(self, task_id: str, *, for_update: bool = False) -> Optional[ReviewTaskRow]:
        stmt = select(ReviewTaskRow).where(ReviewTaskRow.id == task_id, ReviewTaskRow.user_id == self.user_id)
        if for_update:
            stmt = stmt.with_for_update().execution_options(populate_existing=True)
        return self.db.execute(stmt).scalar_one_or_none()

    def update_review_task(self, task_id: str, analysis: Dict[str, Any]) -> Optional[ReviewTaskRow]:
        task = self.get_review_task(task_id)
        if task is None:
            return None
        # 与 put_detection 统一按「消息 -> 任务」加锁，串行合并后台结果与前端快照。
        if task.session_id and task.message_id:
            if self._get_message(task.session_id, task.message_id, for_update=True) is None:
                return None
        task = self.get_review_task(task_id, for_update=True)
        if task is None or task.analysis.get("task_status") not in ("pending", "running"):
            return task
        task.analysis = {**analysis, "task_id": task_id}
        if task.message_id:
            detection = self.db.get(DetectionRow, task.message_id)
            current = (detection.input_detection or {}) if detection is not None else {}
            if detection is not None and (current.get("agent_analysis") or {}).get("task_id") == task_id:
                detection.input_detection = {**current, "agent_analysis": task.analysis}
        self.db.commit()
        return task

    # ── 内部 ──────────────────────────────────────────────────────────
    def _get_message(self, session_id: str, message_id: str, *, for_update: bool = False) -> Optional[ChatMessageRow]:
        stmt = (
            select(ChatMessageRow)
            .join(ChatSessionRow, ChatSessionRow.id == ChatMessageRow.session_id)
            .where(
                ChatMessageRow.id == message_id,
                ChatMessageRow.session_id == session_id,
                ChatSessionRow.user_id == self.user_id,
            )
        )
        if for_update:
            stmt = stmt.with_for_update(of=ChatMessageRow)
        return self.db.execute(stmt).scalar_one_or_none()

    def _touch(self, session_id: str) -> None:
        session_row = self.get_session(session_id)
        if session_row is not None:
            session_row.updated_at = _now_ms()
