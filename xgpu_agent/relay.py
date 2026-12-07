"""The requests of an inference endpoint into a replica container, and its answers back.

The container has no network. While it runs, the agent long-polls the backend for the endpoint's
requests and writes each one into the requests folder as ``<id>.json`` (written to a temporary
name, then renamed, so the container never reads half a file). The container answers with
``<id>.json`` in the responses folder (``{"output": ...}`` or ``{"error": "..."}``), which the
agent sends back and deletes. At most ``limit`` requests wait in the folder at a time, so the
other replicas of a busy endpoint get the rest.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from pathlib import Path
from typing import Any

import httpx

from xgpu_agent.protocol import AgentClient, AuthError, ProtocolError

logger = logging.getLogger(__name__)

RETRYABLE = (httpx.TransportError, ProtocolError)
REQUEST_ID = re.compile(r"^[0-9a-f-]{36}$")  # backend ids are UUIDs: safe as file names
MAX_ANSWERS = 64  # per call, as the backend accepts
MAX_ERROR = 10_000


class Relay:
    def __init__(
        self,
        client: AgentClient,
        attempt_id: int,
        requests_dir: Path,
        responses_dir: Path,
        *,
        limit: int = 4,
        wait_seconds: float = 20.0,
        poll_seconds: float = 0.05,
        retry_seconds: float = 1.0,
    ) -> None:
        self.client = client
        self.attempt_id = attempt_id
        self.requests_dir = requests_dir
        self.responses_dir = responses_dir
        self.limit = limit
        self.wait_seconds = wait_seconds
        self.poll_seconds = poll_seconds
        self.retry_seconds = retry_seconds

    def prepare(self) -> None:
        """Both folders exist before the container starts (handed over with the workspace)."""
        self.requests_dir.mkdir(parents=True, exist_ok=True)
        self.responses_dir.mkdir(parents=True, exist_ok=True)

    async def run(self) -> None:
        """Until cancelled (the container ended); a backend saying stop ends the claiming only."""
        await asyncio.gather(self._claim(), self._answer())

    # --- requests in ------------------------------------------------------------------------

    def waiting(self) -> int:
        return sum(1 for p in self.requests_dir.iterdir() if p.suffix == ".json" and not p.name.startswith("."))

    def write_request(self, request: dict[str, Any]) -> bool:
        request_id = str(request.get("id", ""))
        if not REQUEST_ID.match(request_id):
            logger.warning("attempt %s: request id %r ignored", self.attempt_id, request_id)
            return False
        partial = self.requests_dir / f".{request_id}.tmp"
        partial.write_text(json.dumps(request.get("input")), encoding="utf-8")
        os.replace(partial, self.requests_dir / f"{request_id}.json")
        return True

    async def _claim(self) -> None:
        while True:
            room = self.limit - self.waiting()
            if room <= 0:
                await asyncio.sleep(self.poll_seconds)
                continue
            try:
                response = await self.client.claim_requests(self.attempt_id, room, self.wait_seconds)
            except AuthError:
                raise
            except RETRYABLE as exc:
                logger.warning("attempt %s: claiming requests failed (%s)", self.attempt_id, exc)
                await asyncio.sleep(self.retry_seconds)
                continue
            for request in response.requests:
                self.write_request(request)
            if response.stop:
                return

    # --- answers out ------------------------------------------------------------------------

    def ready_answers(self) -> list[tuple[Path, dict[str, Any]]]:
        """Complete answer files (the container renames them into place), oldest name first."""
        found = []
        for path in sorted(self.responses_dir.glob("*.json"))[:MAX_ANSWERS]:
            if path.name.startswith(".") or not REQUEST_ID.match(path.stem):
                continue
            try:
                body = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                body = {"error": f"unreadable answer: {exc}"}
            if not isinstance(body, dict):
                body = {"error": "the answer is not a JSON object"}
            if body.get("error") is not None:
                answer = {"id": path.stem, "error": str(body["error"])[:MAX_ERROR]}
            else:
                answer = {"id": path.stem, "output": body.get("output")}
            found.append((path, answer))
        return found

    async def _answer(self) -> None:
        while True:
            ready = self.ready_answers()
            if not ready:
                await asyncio.sleep(self.poll_seconds)
                continue
            if await self._send([answer for _, answer in ready]):
                for path, _ in ready:
                    path.unlink(missing_ok=True)
            else:
                await asyncio.sleep(self.retry_seconds)

    async def _send(self, answers: list[dict[str, Any]]) -> bool:
        """True when the backend took the answers (or refused them for good: they are then sent
        as errors, e.g. an output larger than it takes, rather than sent forever)."""
        try:
            await self.client.send_answers(self.attempt_id, answers)
            return True
        except AuthError:
            raise
        except ProtocolError as exc:
            if exc.status_code is None or not 400 <= exc.status_code < 500 or exc.status_code == 429:
                logger.warning("attempt %s: sending answers failed (%s)", self.attempt_id, exc)
                return False
            logger.warning("attempt %s: answers rejected (%s)", self.attempt_id, exc)
            if all("error" in a and a["error"].startswith("answer rejected") for a in answers):
                return True  # even the errors were refused: give up on these
            return await self._send([{"id": a["id"], "error": f"answer rejected ({exc.status_code})"} for a in answers])
        except httpx.TransportError as exc:
            logger.warning("attempt %s: sending answers failed (%s)", self.attempt_id, exc)
            return False
