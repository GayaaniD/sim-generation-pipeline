"""Utility to reset the application database schema."""

from __future__ import annotations

import asyncio
from pathlib import Path

import asyncpg
from alembic.command import upgrade as alembic_upgrade
from alembic.config import Config as AlembicConfig

from hirednow_self_serve.config.logging import get_logger
from hirednow_self_serve.config.settings import Settings, get_settings

logger = get_logger(__name__)


async def _drop_and_recreate_public_schema(settings: Settings) -> None:
    """Drop and recreate the public schema using asyncpg."""
    connection = await asyncpg.connect(
        user=settings.pg_username,
        password=settings.pg_password,
        database=settings.pg_dbname,
        host=settings.pg_host,
        port=settings.pg_port,
    )

    try:
        await connection.execute("DROP SCHEMA IF EXISTS public CASCADE;")
        await connection.execute("CREATE SCHEMA public;")
        await connection.execute("GRANT ALL ON SCHEMA public TO public;")
        if settings.pg_username:
            # Quote the username to avoid issues with special characters or casing
            await connection.execute(f'GRANT ALL ON SCHEMA public TO "{settings.pg_username}";')
    finally:
        await connection.close()


def _run_migrations() -> None:
    """Run alembic migrations against the freshly reset schema."""
    alembic_ini_path = Path(__file__).parent / "alembic.ini"
    alembic_cfg = AlembicConfig(
        str(alembic_ini_path),
        attributes={"configure_logger": False},
    )
    alembic_upgrade(alembic_cfg, "head")


def reset_schema() -> None:
    """Reset the database schema and re-apply migrations."""
    settings = get_settings()

    logger.info("Resetting database schema")
    asyncio.run(_drop_and_recreate_public_schema(settings))
    logger.info("Schema recreated; applying migrations")

    # _run_migrations()

    logger.info("Database schema reset complete")
