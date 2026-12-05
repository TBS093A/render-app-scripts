"""I/O: file transfer over presigned URLs (download with GET, upload with a presigned POST form)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Protocol

import httpx

from xgpu_agent.protocol import UploadTarget

logger = logging.getLogger(__name__)


class Transfer(Protocol):
    async def download(self, url: str, dest: Path) -> None: ...

    async def upload(self, target: UploadTarget, key: str, source: Path) -> None: ...

    async def put(self, url: str, source: Path) -> None: ...


def upload_form_fields(target: UploadTarget, key: str) -> dict[str, str]:
    """Policy fields plus the object key. ``key`` always wins over a ``${filename}`` template."""
    fields = {str(k): str(v) for k, v in target.fields.items()}
    fields["key"] = key
    return fields


class HttpTransfer:
    def __init__(self, timeout: float = 600.0, retries: int = 3) -> None:
        self._http = httpx.AsyncClient(timeout=httpx.Timeout(timeout, connect=30.0), follow_redirects=True)
        self.retries = retries

    async def aclose(self) -> None:
        await self._http.aclose()

    async def download(self, url: str, dest: Path) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        partial = dest.with_name(dest.name + ".part")
        for attempt in range(1, self.retries + 1):
            try:
                async with self._http.stream("GET", url) as response:
                    response.raise_for_status()
                    with partial.open("wb") as handle:
                        async for chunk in response.aiter_bytes(1 << 20):
                            handle.write(chunk)
                partial.replace(dest)
                return
            except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                if attempt == self.retries or (
                    isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code < 500
                ):
                    raise RuntimeError(f"download of {dest.name} failed: {exc}") from exc
                logger.warning("download of %s failed (%s), retrying", dest.name, exc)

    async def upload(self, target: UploadTarget, key: str, source: Path) -> None:
        fields = upload_form_fields(target, key)

        async def send() -> httpx.Response:
            with source.open("rb") as handle:
                # S3/MinIO require the file to be the last form part; httpx puts files after data.
                return await self._http.post(target.url, data=fields, files={"file": (source.name, handle)})

        await self._send_with_retry(send, key)

    async def put(self, url: str, source: Path) -> None:
        """Upload one file to a presigned PUT URL."""

        async def send() -> httpx.Response:
            return await self._http.put(url, content=source.read_bytes())

        await self._send_with_retry(send, source.name)

    async def _send_with_retry(self, send, what: str) -> None:
        for attempt in range(1, self.retries + 1):
            try:
                response = await send()
                response.raise_for_status()
                return
            except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                if attempt == self.retries or (
                    isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code < 500
                ):
                    raise RuntimeError(f"upload of {what} failed: {exc}") from exc
                logger.warning("upload of %s failed (%s), retrying", what, exc)
