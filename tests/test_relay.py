"""Relay: an endpoint's requests into the replica's folder and its answers back."""

import asyncio
import json

from fakes import FakeClient
from xgpu_agent.protocol import ClaimResponse, ProtocolError
from xgpu_agent.relay import Relay

IDS = [f"00000000-0000-0000-0000-00000000000{n}" for n in range(6)]


def relay_in(tmp_path, client, **kwargs):
    relay = Relay(client, 7, tmp_path / "in" / "requests", tmp_path / "out" / "responses", poll_seconds=0.01, retry_seconds=0.01, **kwargs)
    relay.prepare()
    return relay


async def echo_container(relay: Relay, until: int) -> None:
    """A replica: answers every request with its input, the way serve.py does."""
    answered = 0
    while answered < until:
        for path in sorted(relay.requests_dir.glob("*.json")):
            body = json.loads(path.read_text())
            (relay.responses_dir / f".{path.name}.tmp").write_text(json.dumps({"output": body}))
            (relay.responses_dir / f".{path.name}.tmp").replace(relay.responses_dir / path.name)
            path.unlink()
            answered += 1
        await asyncio.sleep(0.01)


def test_requests_go_in_and_answers_come_back(tmp_path):
    client = FakeClient()
    client.queued = [{"id": i, "input": {"prompt": f"p{n}"}} for n, i in enumerate(IDS[:5])]
    relay = relay_in(tmp_path, client, limit=2)

    async def scenario():
        task = asyncio.create_task(relay.run())
        await asyncio.wait_for(echo_container(relay, 5), 5)
        while len(client.answers) < 5:
            await asyncio.sleep(0.01)
        task.cancel()

    asyncio.run(scenario())
    assert sorted((a["id"], a["output"]["prompt"]) for a in client.answers) == [(i, f"p{n}") for n, i in enumerate(IDS[:5])]
    assert list(relay.responses_dir.iterdir()) == [] and list(relay.requests_dir.iterdir()) == []


def test_no_more_than_limit_requests_wait_in_the_folder(tmp_path):
    client = FakeClient()
    client.queued = [{"id": i, "input": {}} for i in IDS]
    relay = relay_in(tmp_path, client, limit=2)

    async def scenario():
        task = asyncio.create_task(relay.run())
        await asyncio.sleep(0.1)  # nobody answers
        task.cancel()

    asyncio.run(scenario())
    assert relay.waiting() == 2 and len(client.queued) == 4


def test_unsafe_request_ids_are_never_file_names(tmp_path):
    relay = relay_in(tmp_path, FakeClient())
    assert not relay.write_request({"id": "../../etc/passwd", "input": {}})
    assert relay.waiting() == 0


def test_error_and_broken_answers_are_sent_as_errors(tmp_path):
    relay = relay_in(tmp_path, FakeClient())
    (relay.responses_dir / f"{IDS[0]}.json").write_text(json.dumps({"error": "CUDA out of memory"}))
    (relay.responses_dir / f"{IDS[1]}.json").write_text("{not json")
    (relay.responses_dir / f".{IDS[2]}.json.tmp").write_text("half")  # still being written
    ready = [answer for _, answer in relay.ready_answers()]
    assert ready[0] == {"id": IDS[0], "error": "CUDA out of memory"}
    assert ready[1]["id"] == IDS[1] and ready[1]["error"].startswith("unreadable answer")
    assert len(ready) == 2


def test_answers_the_backend_refuses_are_sent_as_errors_once(tmp_path):
    class Refusing(FakeClient):
        async def send_answers(self, attempt_id, answers):
            if "output" in answers[0]:
                raise ProtocolError("too large", 422)
            return await super().send_answers(attempt_id, answers)

    client = Refusing()
    relay = relay_in(tmp_path, client)
    assert asyncio.run(relay._send([{"id": IDS[0], "output": "x" * 10}]))
    assert client.answers == [{"id": IDS[0], "error": "answer rejected (422)"}]


def test_claiming_stops_when_the_backend_says_the_attempt_ended(tmp_path):
    class Ended(FakeClient):
        async def claim_requests(self, attempt_id, limit, wait_seconds):
            return ClaimResponse(requests=[], stop=True)

    relay = relay_in(tmp_path, Ended())
    asyncio.run(asyncio.wait_for(relay._claim(), 1))  # returns
