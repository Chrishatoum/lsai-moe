"""Start a TP4 server or four isolated TP1 servers inside one Slurm step."""
import os
import asyncio
import signal
import subprocess
import time
from contextlib import asynccontextmanager

from .common import MODEL, ROOT


@asynccontextmanager
async def servers(label, replicas, flags):
    import aiohttp
    gpus = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3").split(",")
    if len(gpus) != 4 or replicas not in (1, 4):
        raise RuntimeError(f"Expected four visible GPUs, got {gpus}")
    children, urls = [], []
    try:
        for i in range(replicas):
            port = 8300 + i
            urls.append(f"http://127.0.0.1:{port}")
            cmd = ["vllm", "serve", MODEL, "--host", "127.0.0.1", "--port", str(port),
                   "--tensor-parallel-size", str(4 // replicas), *flags]
            env = os.environ.copy()
            if replicas == 4:
                env["CUDA_VISIBLE_DEVICES"] = gpus[i]
            with (ROOT / "logs" / f"{label}-r{i}.server").open("w") as log:
                print(env.get("CUDA_VISIBLE_DEVICES"), *cmd, file=log, flush=True)
                children.append(subprocess.Popen(cmd, env=env, start_new_session=True,
                                                 stdout=log, stderr=subprocess.STDOUT))
        async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0),
                headers={"Content-Type": "application/json"},
                timeout=aiohttp.ClientTimeout(total=300)) as client:
            deadline = time.monotonic() + 1200
            for url in urls:
                while True:
                    if any(p.poll() is not None for p in children) or time.monotonic() > deadline:
                        raise RuntimeError(f"Startup failed, inspect {label} server logs")
                    try:
                        async with client.get(url + "/health", timeout=3) as response:
                            if response.status == 200:
                                break
                    except (aiohttp.ClientError, asyncio.TimeoutError):
                        pass
                    await asyncio.sleep(3)
            print(label, "ready", flush=True)
            yield client, [u + "/v1/completions" for u in urls]
    finally:
        for p in children:
            if p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        for p in children:
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()
