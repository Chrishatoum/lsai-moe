import asyncio
import unittest
from types import SimpleNamespace

from . import routing as r


class RoutingTest(unittest.TestCase):
    def test_paired_traces(self):
        ids = list(range(780000))
        for hot in (True, False):
            a = r.trace(ids, 1, hot)
            self.assertEqual(a, r.trace(ids, 1, hot))
            self.assertTrue(all(len(t) == r.INPUT for k, t in a))
            self.assertEqual(len({t[-1] for k, t in a}), r.WARM+r.COUNT)
            if hot:
                self.assertEqual(sum(k == 0 for k, t in a[r.WARM:]), r.COUNT*35//100)
        self.assertEqual(r.cases(1, "replicas"), r.cases(2, "replicas")[::-1])

    def test_hot_spot(self):
        for policy, peak in (("roundrobin", 64), ("least", 64), ("hash", 256), ("bounded", 70)):
            active = [0]*4
            for i in range(256):
                active[r.choose(policy, i, 0, active)] += 1
            self.assertEqual(max(active), peak)

    def test_timing(self):
        class Response:
            status = 200

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                pass

            async def json(self):
                return dict(usage=dict(prompt_tokens=1024, completion_tokens=512,
                                       prompt_tokens_details=dict(cached_tokens=768)),
                            metrics=dict(queue_time_ms=1, time_to_first_token_ms=3, mean_itl_ms=7))

        client = SimpleNamespace(post=lambda *a, **kw: Response())
        rows = asyncio.run(r.run_phase(client, list(range(4)), "hash", [(2, b"")]*r.COUNT))
        summary = r.summarize(rows, 1, "hash", "hot")
        self.assertEqual(summary["p99_ttft_ms"], 4)
        self.assertEqual(summary["hit_pct"], 75)
        self.assertEqual(summary["max_count_over_mean"], 4)
        with self.assertRaises(ValueError):
            r.summarize(rows[:-1], 1, "hash", "hot")
