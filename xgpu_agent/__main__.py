"""Entry point (composition root): ``python -m xgpu_agent`` or the ``xgpu-agent`` script."""

from __future__ import annotations

import asyncio
import logging
import os
import signal
import sys

from xgpu_agent import sysinfo
from xgpu_agent.agent import Agent
from xgpu_agent.config import Config, ConfigError
from xgpu_agent.container import build_policy
from xgpu_agent.protocol import AgentClient, AuthError
from xgpu_agent.runner import DockerRunner
from xgpu_agent.transfer import HttpTransfer

logger = logging.getLogger("xgpu_agent")


async def _main(config: Config) -> int:
    policy = build_policy(config, sysinfo.host_facts())
    logger.info(
        "containers: user=%s gpus=%s network=%s read-only=%s; host %s CPUs / %s MiB split between tasks_limit slots",
        policy.user, policy.gpus or "none", policy.network, policy.read_only, policy.host_cpus, policy.host_memory_mb,
    )  # fmt: skip
    config.work_dir.mkdir(parents=True, exist_ok=True)
    client = AgentClient(config.backend_url, config.server_token)
    transfer = HttpTransfer()
    agent = Agent(config, client=client, runner=DockerRunner(policy, config.docker), transfer=transfer)
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)
    try:
        await agent.run(stop)
        return 0
    except AuthError as exc:
        logger.error("%s: check XGPU_SERVER_TOKEN", exc)
        return 2
    finally:
        await client.aclose()
        await transfer.aclose()


def main() -> None:
    logging.basicConfig(
        level=os.getenv("XGPU_LOG_LEVEL", "INFO").upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    try:
        config = Config.from_env()
        sys.exit(asyncio.run(_main(config)))
    except ConfigError as exc:  # also PolicyError from build_policy
        print(f"xgpu-agent: {exc}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
