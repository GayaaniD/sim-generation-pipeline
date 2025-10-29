"""init_db

Revision ID: 73ebd7b4c8ef
Revises:
Create Date: 2025-10-24 15:04:45.941244

"""

from typing import Sequence, Union

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, UUID

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "73ebd7b4c8ef"
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "ml_config_preview",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("preview_id", UUID(as_uuid=True), nullable=False, unique=True),
        sa.Column("scenario_details", sa.Text(), nullable=False),
        sa.Column("preview_payload", JSONB, nullable=False),
        sa.Column("candidate_instructions", sa.Text(), nullable=False),
        sa.Column("temperature", sa.Float(), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("selected_preview", JSONB, nullable=True),
        sa.Column("actor_prompt", sa.Text(), nullable=True),
        sa.Column("critic_prompt", sa.Text(), nullable=True),
        sa.Column("test_data", JSONB, nullable=True),
        sa.Column("source_type", sa.String(50), nullable=False, server_default="preview"),
        sa.Column("quality_metrics", JSONB, nullable=True),
        sa.Column("ready_for_production", sa.Boolean(), nullable=True),
        sa.Column("pipeline_iterations_completed", sa.Integer(), nullable=True),
        sa.Column("pipeline_execution_time", sa.Float(), nullable=True),
        sa.Column("user_feedback", sa.Text(), nullable=True),
        sa.Column("changes_summary", sa.Text(), nullable=True),
        sa.Column("components_modified", ARRAY(sa.String()), nullable=True),
        sa.Column("is_latest_version", sa.Boolean(), nullable=False, server_default="TRUE"),
        sa.Column("parent_version", sa.Integer(), nullable=True),
        sa.Column("created_at", sa.TIMESTAMP(), nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.TIMESTAMP(), nullable=False, server_default=sa.func.now()),
    )

    op.create_table(
        "user_refinement",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("preview_id", UUID(as_uuid=True), nullable=False),
        sa.Column("preview_version", sa.Integer(), nullable=True),
        sa.Column("message_type", sa.String(20), nullable=False),
        sa.Column("message_content", sa.Text(), nullable=False),
        sa.Column("created_at", sa.TIMESTAMP(), nullable=False, server_default=sa.func.now()),
        sa.ForeignKeyConstraint(
            ["preview_id"],
            ["ml_config_preview.preview_id"],
            ondelete="CASCADE",
        ),
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_table("user_refinement")
    op.drop_table("ml_config_preview")
