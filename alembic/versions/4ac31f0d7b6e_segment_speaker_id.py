"""Persist a job-local diarization speaker ID."""

import sqlalchemy as sa

from alembic import op

revision = "4ac31f0d7b6e"
down_revision = "2b00d0df081b"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "segments",
        sa.Column("speaker_id", sa.String(64), nullable=True),
        if_not_exists=True,
    )


def downgrade() -> None:
    op.drop_column("segments", "speaker_id")
