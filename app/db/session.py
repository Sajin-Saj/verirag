"""Async database connection layer.

Everything that talks to PostgreSQL goes through the `engine` and `SessionLocal`
defined here. FastAPI routes use `get_session` as a dependency.
"""

from collections.abc import AsyncGenerator

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.config import get_settings

settings = get_settings()

engine = create_async_engine(
    settings.database_url,
    echo=False,
    pool_pre_ping=True,
)

SessionLocal = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


async def get_session() -> AsyncGenerator[AsyncSession, None]:
    """Yield one DB session per request and close it automatically when done."""
    async with SessionLocal() as session:
        yield session
