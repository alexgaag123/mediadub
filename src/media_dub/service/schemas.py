from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, Field, SecretStr

import media_dub.common.database as db


class JobStageName(StrEnum):
    DIARIZATION = "diarization"
    PROCESSING_SEGMENTS = "processing-segments"
    MERGE = "merge"

class JobStatusName(StrEnum):
    PENDING = "pending"
    IN_PROGRESS = "in-progress"
    FINISHED = "finished"
    FAILED = "failed"

STAGE_MAP: dict[JobStageName, db.JobStageType] = {
    JobStageName.DIARIZATION: db.JobStageType.DIARIZATION,
    JobStageName.PROCESSING_SEGMENTS: db.JobStageType.PROCESSING_SEGMENTS,
    JobStageName.MERGE: db.JobStageType.MERGE,
}

REVERSE_STAGE_MAP: dict[db.JobStageType, JobStageName] = {
    v: k for k, v in STAGE_MAP.items()
}

STATUS_MAP: dict[db.WorkStatus, JobStatusName] = {
    db.WorkStatus.PENDING: JobStatusName.PENDING,
    db.WorkStatus.IN_PROGRESS: JobStatusName.IN_PROGRESS,
    db.WorkStatus.FINISHED: JobStatusName.FINISHED,
    db.WorkStatus.FAILED: JobStatusName.FAILED,
}

class SubmitJobResponse(BaseModel):
    status: str
    job_id: int


class JobStatusResponse(BaseModel):
    job_id: int
    status: JobStatusName
    current_stage: JobStageName | None
    submited_at: datetime
    finished_at: datetime | None


class JobStageResponse(BaseModel):
    job_id: int
    stage: JobStageName
    status: JobStatusName
    started_at: datetime | None
    finished_at: datetime | None


class JobResultResponse(BaseModel):
    job_id: int
    status: JobStatusName
    download_url: str

class ServiceInfoResponse(BaseModel):
    name: str
    version: str
    description: str
    stages: list[JobStageName]

class DeleteHistoryResponse(BaseModel):
    status: str
    message: str

class StageStats(BaseModel):
    count: int
    avg_seconds: float
    p95_seconds: float


class ServiceStatsResponse(BaseModel):
    total_requests: int
    total_jobs: int
    p50_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    finished_jobs: int
    failed_jobs: int
    stages: dict[str, StageStats]


class Login(BaseModel):
    username: str = Field(min_length=1)
    password: SecretStr = Field(min_length=1)


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int


class HealthResponse(BaseModel):
    postgres: bool
    rabbitmq: bool
    minio: bool


class HistoryItem(BaseModel):
    job_id: int
    status: JobStatusName
    submitted_at: datetime
    finished_at: datetime | None
    processing_time: float | None
    segments_count: int


class HistoryResponse(BaseModel):
    total: int
    items: list[HistoryItem]
