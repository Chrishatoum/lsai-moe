import json
import unittest
from unittest.mock import patch

from . import mixed as m


class MixedTest(unittest.TestCase):
    def test_paired_arrivals(self):
        previous = set()
        ids = list(range(780000))
        ref = list(m.trace(ids, 1, 0))
        for mix in m.MIXES:
            sample = list(m.trace(ids, 1, mix))
            long = {i for i, (_, tokens) in enumerate(sample) if len(tokens) == m.LONG}
            self.assertTrue(previous <= long)
            previous = long
            self.assertEqual(len(long), m.COUNT*mix//100)
            self.assertEqual([(t, tok[:m.SHORT]) for t, tok in sample], ref)
            self.assertAlmostEqual(sample[-1][0], (m.COUNT-1)/m.RATE)

    def test_class_percentiles(self):
        with patch.object(m, "COUNT", 4):
            rows = [dict(index=i, arrival_s=i, end_s=1, length=m.LONG if i == 0 else m.SHORT,
                         lag_ms=0, ttft_ms=20, gaps_us=[1000*(i+1)]*(m.OUTPUT-1)) for i in range(4)]
            short, long = m.summarize(rows, 1, 2048, 25)
            self.assertEqual(short["p99_itl_ms"], 4)
            self.assertEqual(short["bundled_gaps"], 0)
            self.assertEqual(short["p99_event_gap_ms"], short["p99_itl_ms"])
            self.assertEqual(long["p99_itl_ms"], 1)
            self.assertEqual(short["class_tok_s_gpu"] + long["class_tok_s_gpu"],
                             short["total_tok_s_gpu"])
            with self.assertRaises(ValueError):
                list(m.summarize(rows, 1, 2048, 10))


class StreamTest(unittest.IsolatedAsyncioTestCase):
    async def test_stream(self):
        from aiohttp import ClientSession, web
        from aiohttp.test_utils import TestServer

        async def generate(request):
            body = await request.json()
            tokens = body["max_tokens"]
            parts = [{"choices": [{"token_ids": [1]}]} for _ in range(tokens)]
            if body["prompt"][0] == 2:
                parts[4:7] = [{"choices": [{"token_ids": [1, 2, 3]}]}]
                parts[:2] = [{"choices": [{"token_ids": [4, 5]}]}]
            elif body["prompt"][0] == 3:
                parts.pop()
            elif body["prompt"][0] == 4:
                parts[0] = {"choices": [{"token_ids": [1, 2]}]}
            parts.append({"usage": {"prompt_tokens": len(body["prompt"]), "completion_tokens": tokens}})
            stream = "".join("data: " + json.dumps(p) + "\n\n" for p in parts)
            if body["prompt"][0]:
                stream += "data: [DONE]\n\n"
            return web.Response(text=stream, content_type="text/event-stream")

        app = web.Application()
        app.router.add_post("/", generate)
        async with TestServer(app) as server, ClientSession() as client:
            for i in (1, 2, 0, 3, 4):
                item = [(0., m.SHORT, m.body([i]*m.SHORT))]
                if i in (1, 2):
                    rows = await m.replay(client, server.make_url("/"), item)
                    self.assertEqual(len(rows[0]["gaps_us"]), m.OUTPUT-1)
                    self.assertEqual(rows[0]["bundles"], [(0, 2), (4, 3)] if i == 2 else [])
                    if i == 2:
                        self.assertEqual([rows[0]["gaps_us"][j] for j in (0, 4, 5)], [0, 0, 0])
                        with patch.object(m, "COUNT", 1):
                            summary, = m.summarize(rows, 2, 32768, 0)
                            self.assertEqual(summary["bundled_gaps"], 3)
                else:
                    with self.assertRaises(ValueError):
                        await m.replay(client, server.make_url("/"), item)
