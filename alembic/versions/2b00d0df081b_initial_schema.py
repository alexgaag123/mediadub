from collections.abc import Sequence
from typing import Union

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

# revision identifiers, used by Alembic.
revision: str = '2b00d0df081b'
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

work_status_enum = postgresql.ENUM(
    "Pending", "In progress", "Finished", "Failed",
    name="work_status",
    create_type=False,
)
job_stage_enum = postgresql.ENUM(
    "Diarization", "Processing segments", "Merge",
    name="job_stage",
    create_type=False,
)
segment_stage_enum = postgresql.ENUM(
    "Translation", "Voice over", "ASR",
    name="segment_stage",
    create_type=False,
)


def upgrade() -> None:
    """Upgrade schema."""
    work_status_enum.create(op.get_bind(), checkfirst=True)
    job_stage_enum.create(op.get_bind(), checkfirst=True)
    segment_stage_enum.create(op.get_bind(), checkfirst=True)

    op.create_table(
        "jobs",
        sa.Column("id", sa.Integer(), sa.Identity(always=True), primary_key=True),
        sa.Column("status", work_status_enum, nullable=False, server_default="Pending"),
        sa.Column("submited_at", sa.DateTime(timezone=True), server_default=sa.func.now(),
                  nullable=False),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
    )

    op.create_table(
        "job_stages",
        sa.Column("stage", job_stage_enum, nullable=False),
        sa.Column("job_id", sa.Integer(), sa.ForeignKey("jobs.id", ondelete="CASCADE"),
                  nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("status", work_status_enum, nullable=False, server_default="Pending"),
        sa.PrimaryKeyConstraint("job_id", "stage"),
    )

    op.create_table(
        "segments",
        sa.Column("id", sa.Integer(), sa.Identity(always=True), primary_key=True),
        sa.Column("job_id", sa.Integer(), sa.ForeignKey("jobs.id", ondelete="CASCADE"),
                  nullable=False),
        sa.Column("start_time", sa.Numeric(10, 3), nullable=False),
        sa.Column("end_time", sa.Numeric(10, 3), nullable=False),
    )

    op.create_table(
        "segment_stages",
        sa.Column("stage", segment_stage_enum, nullable=False),
        sa.Column("segment_id", sa.Integer(), sa.ForeignKey("segments.id", ondelete="CASCADE"),
                  nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("status", work_status_enum, nullable=False, server_default="Pending"),
        sa.PrimaryKeyConstraint("segment_id", "stage"),
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_table("segment_stages")
    op.drop_table("segments")
    op.drop_table("job_stages")
    op.drop_table("jobs")

    segment_stage_enum.drop(op.get_bind(), checkfirst=True)
    job_stage_enum.drop(op.get_bind(), checkfirst=True)
    work_status_enum.drop(op.get_bind(), checkfirst=True)
