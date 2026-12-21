from typing import Any

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from sqlalchemy.orm import Session

import media_dub.common.database as db
import media_dub.pipeline.workflow as workflow
from media_dub.service.dependencies import get_db, verify_jwt
from media_dub.service.schemas import (
    REVERSE_STAGE_MAP,
    STAGE_MAP,
    STATUS_MAP,
    JobResultResponse,
    JobStageName,
    JobStageResponse,
    JobStatusName,
    JobStatusResponse,
    SubmitJobResponse,
)

router = APIRouter()

ALLOWED_WAV_TYPES = {"audio/wav", "audio/x-wav", "audio/wave"}

@router.post("/forward")
def forward_audio(
    file: UploadFile = File(...),
    session: Session = Depends(get_db),
    _user: dict[str, Any] = Depends(verify_jwt),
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
def get_job_status(
    job_id: int,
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
def get_job_stage(
    job_id: int,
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

@router.get("/jobs/{job_id}/result")
def get_job_result(
    job_id: int,
    session: Session = Depends(get_db),
    _user: dict[str, Any] = Depends(verify_jwt),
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
