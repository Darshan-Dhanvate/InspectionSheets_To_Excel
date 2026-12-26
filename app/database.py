"""SQLModel database engine, initialization, and session management."""

from __future__ import annotations

from collections.abc import Generator, Iterator
from contextlib import contextmanager

from sqlalchemy import Engine, event
from sqlmodel import Session, SQLModel, create_engine

_engine: Engine | None = None
_engine_url: str | None = None


def create_db_engine(database_url: str, *, echo: bool = False) -> Engine:
    """Create a SQLAlchemy engine configured appropriately for SQLite."""
    connect_args: dict[str, object] = {}
    if database_url.startswith("sqlite"):
        connect_args["check_same_thread"] = False

    engine = create_engine(database_url, echo=echo, connect_args=connect_args)

    if database_url.startswith("sqlite"):
        @event.listens_for(engine, "connect")
        def _set_sqlite_pragmas(dbapi_connection, _connection_record) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON;")
            cursor.execute("PRAGMA journal_mode=WAL;")
            cursor.close()

    return engine


def init_engine(database_url: str, *, echo: bool = False) -> Engine:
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


def init_db(database_url: str | None = None, *, echo: bool = False) -> Engine:
    """Ensure SQLModel metadata tables exist for the configured database."""
    # Import models so SQLModel registers table metadata before create_all.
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
