"""FastAPI backend and data providers for Topic Discovery & Emerging Trend Detection."""

from src.api.app import app, create_app
from src.api.data_provider import (
    CompositeDataProvider,
    DataProvider,
    InMemoryDataProvider,
    JsonSnapshotDataProvider,
    RepositoryDataProvider,
    create_data_provider,
)

__all__ = [
    "app",
    "create_app",
    "DataProvider",
    "InMemoryDataProvider",
    "JsonSnapshotDataProvider",
    "RepositoryDataProvider",
    "CompositeDataProvider",
    "create_data_provider",
]
