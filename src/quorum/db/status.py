"""Status and category values shared by the pipeline and the UI.

Use these members everywhere instead of bare strings. Each is stored as its value in a VARCHAR column with a
CHECK constraint listing the allowed values (see quorum.db.models).
"""

from __future__ import annotations

from enum import StrEnum


class PacketStatus(StrEnum):
    RECEIVED = "RECEIVED"
    SPLIT = "SPLIT"
    CLASSIFIED = "CLASSIFIED"
    EXTRACTED = "EXTRACTED"
    RECONCILED = "RECONCILED"
    ROUTED = "ROUTED"
    FAILED = "FAILED"


class Statement(StrEnum):
    INCOME = "INCOME"
    BALANCE = "BALANCE"
    CASH_FLOW = "CASH_FLOW"


class ExtractionMethod(StrEnum):
    RULES = "rules"
    LLM = "llm"
    HUMAN = "human"


class EntityStatus(StrEnum):
    MATCHED = "MATCHED"
    NEEDS_REVIEW = "NEEDS_REVIEW"
    UNMATCHED = "UNMATCHED"


class FilingStatus(StrEnum):
    VERIFIED = "VERIFIED"
    PARTIAL = "PARTIAL"
    MISMATCH = "MISMATCH"
    UNMATCHED_ENTITY = "UNMATCHED_ENTITY"
    NEEDS_REVIEW = "NEEDS_REVIEW"
    NOT_APPLICABLE = "NOT_APPLICABLE"


class FieldCheckStatus(StrEnum):
    MATCH = "MATCH"
    MISMATCH = "MISMATCH"
    NOT_IN_SEC = "NOT_IN_SEC"
    NOT_EXTRACTED = "NOT_EXTRACTED"


class Queue(StrEnum):
    AUTO_CLEARED = "auto_cleared"
    REVIEW = "review"


class Decision(StrEnum):
    APPROVED = "approved"
    REJECTED = "rejected"
    CORRECTED = "corrected"


class EventStatus(StrEnum):
    STARTED = "started"
    OK = "ok"
    FAILED = "failed"
    HEARTBEAT = "heartbeat"


class EmailSource(StrEnum):
    IMAP = "imap"
    EML = "eml"
