"""Record target-model dispatch on one TP rank in the Clariden vLLM 26.08 image."""
import os

from vllm.v1.worker.gpu_worker import Worker


class GraphWorker(Worker):
    def load_model(self, **kwargs):
        super().load_model(**kwargs)
        if self.rank != 0:
            return

        runner = self.model_runner
        decide = runner._determine_batch_execution_and_padding
        trace = open(os.environ["GRAPH_TRACE"], "a", buffering=1)
        width = runner.uniform_decode_query_len

        def traced(*args, **kwargs):
            decision = decide(*args, **kwargs)
            # The real execute_model call uses keywords. Skip dummy/capture calls.
            if "num_encoder_reqs" in kwargs:
                tokens = kwargs["num_tokens"]
                requests = kwargs["num_reqs"]
                uniform = runner._is_uniform_decode(
                    kwargs["max_num_scheduled_tokens"], width, tokens, requests)
                mode, batch = decision[:2]
                trace.write(f"{int(uniform)} {requests} {tokens} {batch.num_tokens} {mode.name}\n")
            return decision

        runner._determine_batch_execution_and_padding = traced
