# GPUs per model copy on Clariden

Mean generated tokens per second over two repeats, with one model copy, 1,024 input tokens, 512 output tokens and 256 concurrent requests. TP4 reuses the matched distinct-prefix, cache-off controls from jobs 4091735 and 4091842. [Per-repeat results](tp-4106640-a0.csv)

| Model | GPUs per copy | Tokens/s per copy | Tokens/s per active GPU |
|---|---:|---:|---:|
| Qwen3-30B-A3B | 1 | 5,511 | 5,511 |
| Qwen3-30B-A3B | 2 | 10,432 | 5,216 |
| Qwen3-30B-A3B | 4 | 15,611 | 3,903 |
| Mixtral-8x7B | 1 | N/A | N/A |
| Mixtral-8x7B | 2 | 5,250 | 2,625 |
| Mixtral-8x7B | 4 | 9,330 | 2,332 |

Slurm preempted job 4106640 during Mixtral TP1 startup. A targeted retry (4138087) loaded the model using 87.0 GiB and reported a KV-cache memory budget of −2.32 GiB. vLLM could not allocate cache blocks under the tested settings. The server failed its readiness check before either repeat could produce a throughput measurement. [Retry server log](logs/tp-4138087-a0-mixtral-1-r1.server) · [Retry job-step log](logs/tp-4138087-a0-mixtral-1.log)
