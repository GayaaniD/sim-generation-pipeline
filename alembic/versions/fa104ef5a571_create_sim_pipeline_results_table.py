"""create_sim_pipeline_results_table

Revision ID: fa104ef5a571
Revises: 
Create Date: 2025-10-22 11:18:49.305294

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB, ARRAY

# revision identifiers, used by Alembic.
revision: str = 'fa104ef5a571'
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        'sim_pipeline_results',
        sa.Column('id', sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column('simulation_id', sa.String(255), nullable=False),
        sa.Column('version', sa.Integer(), nullable=False, server_default='1'),
        
        # Core components (always present)
        sa.Column('scenario_details', sa.Text(), nullable=False),
        sa.Column('selected_preview', JSONB, nullable=True),
        sa.Column('actor_prompt', sa.Text(), nullable=False),
        sa.Column('critic_prompt', sa.Text(), nullable=False),
        sa.Column('test_data', JSONB, nullable=False),
        
        # Source tracking
        sa.Column('source_type', sa.String(50), nullable=False),
        
        # Pipeline-specific (NULL for chat refinements)
        sa.Column('quality_metrics', JSONB, nullable=True),
        sa.Column('ready_for_production', sa.Boolean(), nullable=True),
        sa.Column('pipeline_iterations_completed', sa.Integer(), nullable=True),
        sa.Column('pipeline_execution_time', sa.Float(), nullable=True),
        
        # Chat-specific (NULL for pipeline)
        sa.Column('user_feedback', sa.Text(), nullable=True),
        sa.Column('changes_summary', sa.Text(), nullable=True),
        sa.Column('components_modified', ARRAY(sa.String()), nullable=True),
        
        # Version control
        sa.Column('is_latest_version', sa.Boolean(), nullable=False, server_default='TRUE'),
        sa.Column('parent_version', sa.Integer(), nullable=True),
        
        # Timestamps
        sa.Column('created_at', sa.TIMESTAMP(), nullable=False, server_default=sa.func.now()),
        sa.Column('updated_at', sa.TIMESTAMP(), nullable=False, server_default=sa.func.now()),
        
        # Constraints
        sa.UniqueConstraint('simulation_id', 'version', name='uq_simulation_version'),
        sa.CheckConstraint(
            "source_type IN ('pipeline', 'chat_refinement')", 
            name='ck_source_type'
        )
    )
    
    # Indexes
    op.create_index(
        'idx_sim_latest', 
        'sim_pipeline_results', 
        ['simulation_id', 'is_latest_version']
    )
    op.create_index(
        'idx_sim_source', 
        'sim_pipeline_results', 
        ['source_type']
    )
    op.create_index(
        'idx_sim_created', 
        'sim_pipeline_results', 
        ['created_at']
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index('idx_sim_created', table_name='sim_pipeline_results')
    op.drop_index('idx_sim_source', table_name='sim_pipeline_results')
    op.drop_index('idx_sim_latest', table_name='sim_pipeline_results')
    op.drop_table('sim_pipeline_results')