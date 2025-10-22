import os
from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.pool import QueuePool

load_dotenv()

# ────────────────────────────── Database helper ────────────────────────────────────────────────
DB_PARAMS = {
    "host": os.getenv("PG_HOST"),
    "port": os.getenv("PG_PORT"),
    "database": os.getenv("PG_DBNAME"),
    "user": os.getenv("PG_USERNAME"),
    "password": os.getenv("PG_PASSWORD"),
}

class DatabaseManager:
    """Singleton database connection pool manager"""
    _instance = None
    _engine = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(DatabaseManager, cls).__new__(cls)
        return cls._instance
    
    def get_engine(self):
        """Get or create the database engine with connection pooling"""
        if self._engine is None:
            self._engine = create_engine(
                get_sqlalchemy_url(),
                poolclass=QueuePool,
                pool_size=20,           # Number of persistent connections
                max_overflow=30,        # Additional connections when pool is full
                pool_recycle=3600,      # Recycle connections after 1 hour
                pool_pre_ping=True,     # Validate connections before use
                echo=False              # Set to True for SQL debugging
            )
        return self._engine

def get_sqlalchemy_url() -> str:
    """
    Build and return a SQLAlchemy URL from environment variables:
      postgresql://<user>:<pass>@<host>:<port>/<database>
    """
    return f"postgresql://{DB_PARAMS['user']}:{DB_PARAMS['password']}@{DB_PARAMS['host']}:{DB_PARAMS['port']}/{DB_PARAMS['database']}"

def get_database_engine():
    """Get the singleton database engine instance"""
    db_manager = DatabaseManager()
    return db_manager.get_engine()
