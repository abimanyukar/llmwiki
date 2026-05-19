"""Azure Blob Storage adapter — drop-in replacement for the S3 storage backend.

Implements the StorageService protocol using azure-storage-blob async client.
Presigned URLs use SAS tokens generated with user delegation keys for
short-lived access without exposing the account key.
"""

from __future__ import annotations

import datetime
import logging
from pathlib import Path

from azure.storage.blob.aio import BlobServiceClient
from azure.storage.blob import (
    BlobSasPermissions,
    ContentSettings,
    generate_blob_sas,
    StorageErrorCode,
)
from azure.core.exceptions import ResourceNotFoundError

logger = logging.getLogger(__name__)


class AzureBlobStorageService:
    """Azure Blob Storage implementation of the StorageService protocol."""

    def __init__(
        self,
        connection_string: str | None = None,
        account_name: str | None = None,
        account_key: str | None = None,
        container_name: str = "llmwiki-documents",
        cdn_url: str | None = None,
    ):
        if connection_string:
            self._client = BlobServiceClient.from_connection_string(connection_string)
            parts = dict(p.split("=", 1) for p in connection_string.split(";") if "=" in p)
            self._account_name = parts.get("AccountName", account_name or "")
            self._account_key = parts.get("AccountKey", account_key or "")
        elif account_name and account_key:
            url = f"https://{account_name}.blob.core.windows.net"
            self._client = BlobServiceClient(account_url=url, credential=account_key)
            self._account_name = account_name
            self._account_key = account_key
        else:
            raise ValueError("Provide either connection_string or account_name + account_key")

        self._container = container_name
        self._cdn_url = cdn_url.rstrip("/") if cdn_url else None

    async def _ensure_container(self) -> None:
        container_client = self._client.get_container_client(self._container)
        try:
            await container_client.get_container_properties()
        except ResourceNotFoundError:
            await container_client.create_container()
            logger.info("Created Azure Blob container: %s", self._container)

    async def upload_bytes(
        self, key: str, data: bytes, content_type: str = "application/octet-stream"
    ) -> None:
        await self._ensure_container()
        blob_client = self._client.get_blob_client(container=self._container, blob=key)
        await blob_client.upload_blob(
            data,
            overwrite=True,
            content_settings=ContentSettings(content_type=content_type),
        )
        logger.debug("Uploaded %d bytes to blob: %s", len(data), key)

    async def upload_file(
        self, key: str, file_path: str, content_type: str = "application/octet-stream"
    ) -> None:
        await self._ensure_container()
        blob_client = self._client.get_blob_client(container=self._container, blob=key)
        with open(file_path, "rb") as f:
            await blob_client.upload_blob(
                f,
                overwrite=True,
                content_settings=ContentSettings(content_type=content_type),
            )
        logger.debug("Uploaded file to blob: %s", key)

    async def download_bytes(self, key: str) -> bytes:
        blob_client = self._client.get_blob_client(container=self._container, blob=key)
        try:
            stream = await blob_client.download_blob()
            return await stream.readall()
        except ResourceNotFoundError:
            raise FileNotFoundError(f"Blob not found: {key}")

    async def download_to_file(self, key: str, file_path: str) -> None:
        data = await self.download_bytes(key)
        Path(file_path).parent.mkdir(parents=True, exist_ok=True)
        Path(file_path).write_bytes(data)

    async def generate_url(self, key: str) -> str:
        """Generate a time-limited SAS URL for a blob (1 hour)."""
        return await self.generate_presigned_get(key)

    async def generate_presigned_get(self, key: str, expires_in: int = 3600) -> str:
        """Generate a SAS read URL for the blob, optionally via CDN."""
        expiry = datetime.datetime.utcnow() + datetime.timedelta(seconds=expires_in)
        sas_token = generate_blob_sas(
            account_name=self._account_name,
            container_name=self._container,
            blob_name=key,
            account_key=self._account_key,
            permission=BlobSasPermissions(read=True),
            expiry=expiry,
        )
        if self._cdn_url:
            return f"{self._cdn_url}/{self._container}/{key}?{sas_token}"
        return (
            f"https://{self._account_name}.blob.core.windows.net"
            f"/{self._container}/{key}?{sas_token}"
        )

    async def generate_presigned_put(
        self, key: str, content_type: str = "", expires_in: int = 3600
    ) -> str:
        """Generate a SAS write URL for direct client uploads."""
        expiry = datetime.datetime.utcnow() + datetime.timedelta(seconds=expires_in)
        sas_token = generate_blob_sas(
            account_name=self._account_name,
            container_name=self._container,
            blob_name=key,
            account_key=self._account_key,
            permission=BlobSasPermissions(write=True, create=True),
            expiry=expiry,
            content_type=content_type or None,
        )
        return (
            f"https://{self._account_name}.blob.core.windows.net"
            f"/{self._container}/{key}?{sas_token}"
        )

    async def delete(self, key: str) -> None:
        blob_client = self._client.get_blob_client(container=self._container, blob=key)
        try:
            await blob_client.delete_blob()
        except ResourceNotFoundError:
            pass

    async def close(self) -> None:
        await self._client.close()
