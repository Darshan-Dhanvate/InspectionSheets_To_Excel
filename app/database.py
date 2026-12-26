"""SQLModel database engine, initialization, and session management.

Defaults to a local SQLite database at `app/data.db`.
"""

from __future__ import annotations

from collections.abc import Generator, Iterator
from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import Engine, event
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, SQLModel, create_engine

DEFAULT_DB_PATH = Path(__file__).resolve().parent / "data.db"
DEFAULT_DATABASE_URL = f"sqlite:///{DEFAULT_DB_PATH.as_posix()}"

_engine: Engine | None = None
_engine_url: str | None = None


def _is_in_memory_sqlite(database_url: str) -> bool:
    return database_url in {"sqlite://", "sqlite:///:memory:"} or ":memory:" in database_url


def create_db_engine(database_url: str = DEFAULT_DATABASE_URL, *, echo: bool = False) -> Engine:
    """Create a SQLAlchemy engine configured for SQLite (file or in-memory)."""
    is_sqlite = database_url.startswith("sqlite")
    is_memory = is_sqlite and _is_in_memory_sqlite(database_url)

    kwargs: dict[str, object] = {"echo": echo}
    if is_sqlite:
        kwargs["connect_args"] = {"check_same_thread": False}
    if is_memory:
        kwargs["poolclass"] = StaticPool

    engine = create_engine(database_url, **kwargs)

    if is_sqlite:
        @event.listens_for(engine, "connect")
        def _set_sqlite_pragmas(dbapi_connection, _connection_record) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON;")
            if not is_memory:
                cursor.execute("PRAGMA journal_mode=WAL;")
            cursor.close()

    return engine


def init_engine(database_url: str = DEFAULT_DATABASE_URL, *, echo: bool = False) -> Engine:
    """Initialize (or replace) the module-level SQLModel engine."""
    global _engine, _engine_url
    if _engine is not None and _engine_url != database_url:
        _engine.dispose()
        _engine = None
    if _engine is None:
        _engine = create_db_engine(database_url, echo=echo)
        _engine_url = database_url
    return _engine


def get_engine() -> Engine:
    """Return the initialized engine, raising if `init_engine` has not run."""
    if _engine is None:
        raise RuntimeError("Database engine is not initialized. Call init_engine() first.")
    return _engine


def init_db(database_url: str | None = DEFAULT_DATABASE_URL, *, echo: bool = False) -> Engine:
    """Create all SQLModel tables for the target database and return its engine."""
    # Import models so metadata tables and audit listeners are registered.
    from app import models  # noqa: F401

    engine = init_engine(database_url, echo=echo) if database_url else get_engine()
    SQLModel.metadata.create_all(engine)
    return engine


def get_session() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a scoped SQLModel session."""
    with Session(get_engine()) as session:
        yield session


@contextmanager
def session_scope() -> Iterator[Session]:
    """Context manager for non-request database transactions."""
    with Session(get_engine()) as session:
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
