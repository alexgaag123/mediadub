from sqlalchemy import extract, func, select
from sqlalchemy.orm import Session

from media_dub.common.database import Job, JobStage, Segment, SegmentStage, WorkStatus
from media_dub.service.schemas import (
    STATUS_MAP,
    HistoryItem,
    HistoryResponse,
    JobStatusName,
    StageStats,
)


def history(
    session: Session, status: JobStatusName | None, limit: int, offset: int
) -> HistoryResponse:
    jobs = select(Job)
    if status is not None:
        jobs = jobs.where(Job.status == WorkStatus[status.name])

    total = session.scalar(select(func.count()).select_from(jobs.subquery()))
    segments = select(func.count()).where(Segment.job_id == Job.id).scalar_subquery()
    page = (
        jobs.add_columns(segments)
        .order_by(Job.submited_at.desc(), Job.id.desc())
        .limit(limit)
        .offset(offset)
    )
    items = [
        HistoryItem(
            job_id=job.id,
            status=STATUS_MAP[job.status],
            submitted_at=job.submited_at,
            finished_at=job.finished_at,
            processing_time=(
                (job.finished_at - job.submited_at).total_seconds() if job.finished_at else None
            ),
            segments_count=count,
        )
        for job, count in session.execute(page)
    ]
    return HistoryResponse(total=total or 0, items=items)


def stage_stats(session: Session) -> dict[str, StageStats]:
    stages = {}
    for model in (JobStage, SegmentStage):
        seconds = extract("epoch", model.finished_at - model.started_at)
        query = (
            select(
                model.stage,
                func.count(),
                func.avg(seconds),
                func.percentile_cont(0.95).within_group(seconds),
            )
            .where(model.status == WorkStatus.FINISHED, model.finished_at >= model.started_at)
            .group_by(model.stage)
        )
        for stage, count, avg, p95 in session.execute(query):
            stages[stage.name.lower()] = StageStats(
                count=count, avg_seconds=round(float(avg), 3), p95_seconds=round(float(p95), 3)
            )
    return stages
