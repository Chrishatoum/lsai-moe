"""Run the stock benchmark and delimit dispatch counts with its metrics snapshots."""
import os
from collections import Counter
from pathlib import Path

from vllm.benchmarks import serve
from vllm.entrypoints.cli.main import main


if __name__ == "__main__":
    trace = Path(os.environ["GRAPH_TRACE"])
    offsets = []
    fetch = serve.fetch_spec_decode_metrics

    async def snapshot(*args, **kwargs):
        offsets.append(trace.stat().st_size)
        return await fetch(*args, **kwargs)

    # vLLM calls this twice even without a drafter, after warmup and after drain.
    serve.fetch_spec_decode_metrics = snapshot
    main()
    start, end = offsets
    with trace.open("rb") as f:
        f.seek(start)
        counts = Counter(f.read(end - start).decode().splitlines())
    if not counts:
        raise RuntimeError("Missing target-model dispatch trace")
    print()
    for row, count in sorted(counts.items()):
        print("DISPATCH", row, count)
