from typing import Optional

import asyncpg
from asyncpg import Pool

from hirednow_self_serve.config.logging import get_logger
from hirednow_self_serve.config.settings import get_settings
from hirednow_self_serve.errors.uninitialized_database_pool_error import UninitializedDatabasePoolError


class DatabasePool:
    _instance: Optional["DatabasePool"] = None
    _db_pool: Optional[Pool] = None
    _timeout: Optional[float] = None
    _logger = get_logger(__name__)

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super(DatabasePool, cls).__new__(cls)
        return cls._instance

    @classmethod
    async def setup(cls, min_size: int = 4, max_size: int = 20, timeout: Optional[float] = None, logger=None):
        if logger is not None:
            cls._logger = logger

        if cls._db_pool is not None:
            cls._logger.warning("Attempt to reinitialize database pool")
            return

        settings = get_settings()

        try:
            cls._db_pool = await asyncpg.create_pool(
                database=settings.pg_dbname,
                user=settings.pg_username,
                password=settings.pg_password,
                host=settings.pg_host,
                port=settings.pg_port,
                min_size=min_size,
                max_size=max_size,
                timeout=timeout,
            )
            cls._timeout = timeout
            cls._logger.info("Database pool created successfully")
        except Exception as e:
            cls._logger.error(f"Error during database pool setup: {e}")
            raise

    @classmethod
    async def get_pool(cls) -> Pool:
        if not cls._db_pool:
            cls._logger.error("Database pool has not been initialized")
            raise UninitializedDatabasePoolError()

        try:
            async with cls._db_pool.acquire() as connection:
                await connection.fetchval("SELECT 1")  # Simple validation query
            return cls._db_pool
        except Exception as e:
            cls._logger.error(f"Database connection validation failed: {e}")
            raise

    @classmethod
    async def teardown(cls):
        if not cls._db_pool:
            cls._logger.error("Database pool has not been initialized")
            raise UninitializedDatabasePoolError()
        try:
            await cls._db_pool.close()
            cls._logger.info("Database pool closed successfully")
            cls._db_pool = None
        except Exception as e:
            cls._logger.error(f"Error during database pool teardown: {e}")
            raise

    @classmethod
    async def __aenter__(cls):
        await cls.setup()

    @classmethod
    async def __aexit__(cls, exc_type, exc_val, exc_tb):
        await cls.teardown()
