import statistics

from fastapi import APIRouter, Depends, File, HTTPException, Query, Response, UploadFile
from sqlalchemy import func, select
from sqlalchemy.orm import Session

import media_dub.common.database as db
import media_dub.pipeline.workflow as workflow
from media_dub.service import health, metrics, reports
from media_dub.service.dependencies import get_db, issue_token, verify_jwt
from media_dub.service.schemas import (
    REVERSE_STAGE_MAP,
    STAGE_MAP,
    STATUS_MAP,
    DeleteHistoryResponse,
    HealthResponse,
    HistoryResponse,
    JobResultResponse,
    JobStageName,
    JobStageResponse,
    JobStatusName,
    JobStatusResponse,
    Login,
    ServiceInfoResponse,
    ServiceStatsResponse,
    SubmitJobResponse,
    TokenResponse,
)

router = APIRouter()

ALLOWED_WAV_TYPES = {"audio/wav", "audio/x-wav", "audio/wave"}


@router.post("/token", responses={401: {}, 503: {}})
def login(credentials: Login) -> TokenResponse:
    """Issue a one-hour token for the shared service account."""
    return issue_token(credentials)


@router.get("/health", responses={503: {"model": HealthResponse}})
def get_health(response: Response) -> HealthResponse:
    """Check PostgreSQL, RabbitMQ and MinIO readiness."""
    checks = health.readiness()
    if not all(checks.model_dump().values()):
        response.status_code = 503
    return checks


@router.get("/history", dependencies=[Depends(verify_jwt)], responses={401: {}})
def get_history(
    session: Session = Depends(get_db),
    status: JobStatusName | None = None,
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
) -> HistoryResponse:
    """List matching jobs, newest first. Processing time is in seconds."""
    return reports.history(session, status, limit, offset)


@router.post("/forward", dependencies=[Depends(verify_jwt)], responses={401: {}})
def forward_audio(file: UploadFile = File(...),
                  session: Session = Depends(get_db),
) -> SubmitJobResponse:
    if not file.filename or not file.filename.lower().endswith(".wav"):
        raise HTTPException(status_code=400, detail="Expected .wav")

    if file.content_type not in ALLOWED_WAV_TYPES:
        raise HTTPException(status_code=400,
                            detail=f"Not supported content type: {file.content_type}")

    try:
        audio_bytes = file.file.read()
        job_id = workflow.submit_file_for_dub(session, audio_bytes)
        return SubmitJobResponse(status="success", job_id=job_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing audio: {e}") from e

@router.get("/jobs/status/{job_id}")
def get_job_status(job_id: int,
                   session: Session = Depends(get_db),
) -> JobStatusResponse:
    info = workflow.get_job_status_info(session, job_id)
    if info is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    raw_stage = info["current_stage"]
    return JobStatusResponse(
        job_id=info["job_id"],
        status=STATUS_MAP[db.WorkStatus(info["status"])],
        current_stage=REVERSE_STAGE_MAP.get(db.JobStageType(raw_stage)) if raw_stage else None,
        submited_at=info["submited_at"],
        finished_at=info["finished_at"],
    )

@router.get("/jobs/{job_id}/stages/{stage_name}")
def get_job_stage(job_id: int,
                  stage_name: JobStageName,
                  session: Session = Depends(get_db),
) -> JobStageResponse:
    info = workflow.get_job_stage_info(session, job_id, STAGE_MAP[stage_name])
    if info is None:
        raise HTTPException(
            status_code=404,
            detail=f"Stage '{stage_name}' for job {job_id} not found",
        )
    return JobStageResponse(
        job_id=info["job_id"],
        stage=stage_name,
        status=STATUS_MAP[db.WorkStatus(info["status"])],
        started_at=info["started_at"],
        finished_at=info["finished_at"],
    )

@router.get("/jobs/{job_id}/result", dependencies=[Depends(verify_jwt)], responses={401: {}})
def get_job_result(job_id: int,
                   session: Session = Depends(get_db),
) -> JobResultResponse:
    info = workflow.get_job_result_info(session, job_id)
    if info is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    mapped_status = STATUS_MAP[db.WorkStatus(info["status"])]

    if mapped_status != JobStatusName.FINISHED:
        raise HTTPException(
            status_code=409,
            detail=f"Job {job_id} is not finished yet (current status: {mapped_status})",
        )

    return JobResultResponse(
        job_id=info["job_id"],
        status=mapped_status,
        download_url=info["download_url"],
    )

@router.get("/info")
def get_service_info() -> ServiceInfoResponse:
    return ServiceInfoResponse(
        name="Media dub service",
        version="0.0.1",
        description=(
            "English to Russian dubbing with Cohere Transcribe 2.0, NLLB-200 and OmniVoice. "
            "Speaker diarization uses Nemotron 3 Diarization and ReDimNet2."
        ),
        stages=list(JobStageName)
    )

@router.get("/stats")
def get_service_stats(session: Session = Depends(get_db)) -> ServiceStatsResponse:
    """HTTP latency in ms and durations of completed stages in seconds."""
    query = select(db.Job.status, func.count()).group_by(db.Job.status)
    counts = {status: count for status, count in session.execute(query)}
    latencies = list(metrics.REQUEST_LATENCIES_MS)

    if latencies:
        q = statistics.quantiles(latencies, n=100, method="inclusive")
        p50, p95, p99 = round(q[49], 2), round(q[94], 2), round(q[98], 2)
    else:
        p50 = p95 = p99 = 0.0

    return ServiceStatsResponse(
        total_requests=metrics.TOTAL_REQUESTS,
        total_jobs=sum(counts.values()),
        finished_jobs=counts.get(db.WorkStatus.FINISHED, 0),
        failed_jobs=counts.get(db.WorkStatus.FAILED, 0),
        stages=reports.stage_stats(session),
        p50_latency_ms=p50,
        p95_latency_ms=p95,
        p99_latency_ms=p99,
    )

@router.delete("/history", dependencies=[Depends(verify_jwt)], responses={401: {}})
def delete_history(session: Session = Depends(get_db),
) -> DeleteHistoryResponse:
    db.clear_all_tables(session)
    return DeleteHistoryResponse(
        status="success",
        message="Job history cleared",
    )
