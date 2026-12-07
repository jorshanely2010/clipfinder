"""Serialisable job and clip models shared by the CLI and the web app."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field

JobStatus = Literal["queued", "running", "ready", "failed"]
ClipStatus = Literal["pending", "rendering", "rendered", "failed"]


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Clip(BaseModel):
    id: str
    index: int
    start: float
    end: float
    score: float
    rationale: str = ""
    signals: dict[str, float | None] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)
    status: ClipStatus = "pending"
    error: str | None = None
    rejected: bool = False
    file: str | None = None  # filename inside the job's clips/ directory

    @property
    def duration(self) -> float:
        return round(max(0.0, self.end - self.start), 2)


class JobError(BaseModel):
    code: str
    message: str
    hint: str | None = None


class Job(BaseModel):
    id: str
    status: JobStatus = "queued"
    source: Literal["youtube", "local"] = "youtube"
    source_url: str | None = None
    filename: str | None = None
    title: str | None = None
    platform: str = "tiktok"
    clips_per_video: int = 3
    created_at: str = Field(default_factory=utcnow)
    updated_at: str = Field(default_factory=utcnow)
    transcript_source: str | None = None
    source_duration: float | None = None
    media_file: str | None = None  # absolute path to the downloaded/uploaded source
    clips: list[Clip] = Field(default_factory=list)
    error: JobError | None = None
    log: list[str] = Field(default_factory=list)

    def touch(self) -> None:
        self.updated_at = utcnow()

    def add_log(self, line: str) -> None:
        stamp = datetime.now(timezone.utc).strftime("%H:%M:%S")
        self.log.append(f"[{stamp}] {line}")
        if len(self.log) > 400:
            del self.log[:-400]
        self.touch()

    @property
    def accepted_clips(self) -> list[Clip]:
        return [c for c in self.clips if not c.rejected and c.status == "rendered"]
