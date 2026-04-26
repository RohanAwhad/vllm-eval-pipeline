"""vLLM server lifecycle management."""
from __future__ import annotations

import atexit
import asyncio
import os
import signal
import subprocess
from types import TracebackType

import httpx

from src.config import ServerConfig
from src.logging import get_logger

logger = get_logger(__name__)

_active_processes: list[subprocess.Popen] = []


def _cleanup_all() -> None:
    for proc in _active_processes:
        try:
            proc.kill()
            proc.wait(timeout=5)
        except Exception:
            pass
    _active_processes.clear()


atexit.register(_cleanup_all)


class VLLMServer:
    """Async context manager for vLLM server lifecycle.

    Handles server startup, health checks, warmup, and graceful shutdown.
    """

    def __init__(self, config: ServerConfig, model: str, port: int = 8000):
        """Initialize vLLM server manager.

        Args:
            config: Server configuration.
            model: Model identifier.
            port: Server port.
        """
        self.config = config
        self.model = model
        self.port = port
        self.process: subprocess.Popen | None = None
        self.base_url = f"http://localhost:{port}"

    async def __aenter__(self) -> VLLMServer:
        """Start vLLM server and wait for health check."""
        logger.info("starting_vllm_server", model=self.model, port=self.port)

        # Build command
        cmd = self._build_command()
        logger.debug("vllm_command", cmd=" ".join(cmd))

        env = os.environ.copy()

        self.process = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        _active_processes.append(self.process)

        await self.wait_for_health(timeout=300)

        # Send warmup request
        await self._send_warmup_request()

        logger.info("vllm_server_ready", model=self.model, port=self.port)
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Shutdown vLLM server and all child processes."""
        if self.process is None:
            return

        logger.info("stopping_vllm_server", model=self.model, port=self.port)
        self._force_kill()
        logger.info("vllm_server_stopped", model=self.model, port=self.port)

    def _force_kill(self) -> None:
        """Kill the server process group, ensuring no orphaned children."""
        if self.process is None:
            return

        pgid = None
        try:
            pgid = os.getpgid(self.process.pid)
        except OSError:
            pass

        try:
            if pgid:
                os.killpg(pgid, signal.SIGTERM)
            else:
                self.process.send_signal(signal.SIGTERM)
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            logger.warning("vllm_server_timeout", action="sending_sigkill")
            try:
                if pgid:
                    os.killpg(pgid, signal.SIGKILL)
                else:
                    self.process.kill()
                self.process.wait(timeout=5)
            except Exception:
                pass
        except OSError:
            pass

        if self.process in _active_processes:
            _active_processes.remove(self.process)

    async def wait_for_health(self, timeout: int = 120) -> None:
        """Poll /health endpoint with exponential backoff, then verify model.

        Args:
            timeout: Maximum time to wait in seconds.

        Raises:
            TimeoutError: If server doesn't become healthy within timeout.
            RuntimeError: If a stale server on the port is serving a different model.
        """
        start_time = asyncio.get_event_loop().time()
        backoff = 2.0
        max_backoff = 30.0

        async with httpx.AsyncClient() as client:
            while asyncio.get_event_loop().time() - start_time < timeout:
                try:
                    response = await client.get(f"{self.base_url}/health", timeout=5.0)
                    if response.status_code == 200:
                        logger.info("vllm_health_check_passed")
                        await self._verify_model(client)
                        return
                except (httpx.RequestError, httpx.HTTPStatusError):
                    pass

                logger.debug("waiting_for_health", backoff=backoff)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 1.5, max_backoff)

        raise TimeoutError(f"vLLM server failed to become healthy within {timeout}s")

    async def _verify_model(self, client: httpx.AsyncClient) -> None:
        """Verify the server is serving the expected model via /v1/models."""
        try:
            response = await client.get(f"{self.base_url}/v1/models", timeout=5.0)
            response.raise_for_status()
            data = response.json()
            served_models = [m["id"] for m in data.get("data", [])]
            if self.model not in served_models:
                raise RuntimeError(
                    f"Port {self.port} is occupied by a server serving {served_models}, "
                    f"not the expected model '{self.model}'. "
                    f"Kill the stale process or use a different port."
                )
            logger.info("model_verified", model=self.model)
        except httpx.HTTPError as e:
            logger.warning("model_verification_failed", error=str(e))

    async def _send_warmup_request(self) -> None:
        """Send warmup request to verify server is ready."""
        async with httpx.AsyncClient() as client:
            try:
                response = await client.post(
                    f"{self.base_url}/v1/completions",
                    json={
                        "model": self.model,
                        "prompt": "Hello, world!",
                        "max_tokens": 10,
                        "temperature": 0.0,
                    },
                    timeout=30.0,
                )
                response.raise_for_status()
                logger.info("warmup_request_successful")
            except Exception as e:
                logger.warning("warmup_request_failed", error=str(e))

    def _build_command(self) -> list[str]:
        """Build vllm serve command from config.

        Returns:
            Command as list of strings.
        """
        cmd = [
            "vllm",
            "serve",
            self.model,
            "--port",
            str(self.port),
            "--tensor-parallel-size",
            str(self.config.tensor_parallel_size),
            "--max-num-seqs",
            str(self.config.max_num_seqs),
            "--gpu-memory-utilization",
            str(self.config.gpu_memory_utilization),
        ]

        if self.config.enforce_eager:
            cmd.append("--enforce-eager")

        if self.config.enable_chunked_prefill:
            cmd.append("--enable-chunked-prefill")

        if self.config.max_model_len is not None:
            cmd.extend(["--max-model-len", str(self.config.max_model_len)])

        if self.config.quantization is not None:
            cmd.extend(["--quantization", self.config.quantization])

        return cmd
