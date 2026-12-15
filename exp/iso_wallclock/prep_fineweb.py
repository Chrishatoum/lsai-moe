"""Fast multiprocess FineWeb-Edu parquet -> Megatron uint16 IndexedDataset (.bin/.idx).

Uses cached tiktoken GPT-2 BPE (r50k_base, vocab=50257, EOD=50256) so training jobs can
read the resulting binary shards directly with `--tokenizer-type NullTokenizer --vocab-size 50256`.
"""

import argparse
import glob
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import tiktoken

MEGATRON = os.environ.get("MEGATRON", "/iopsstor/scratch/cscs/course_00628/Megatron-LM")
if MEGATRON not in sys.path:
    sys.path.insert(0, MEGATRON)

from megatron.core.datasets.indexed_dataset import IndexedDatasetBuilder

_ENC = None
EOD_ID = 50256


def _init_encoding(cache_dir: str):
    global _ENC
    if cache_dir:
        os.environ["TIKTOKEN_CACHE_DIR"] = cache_dir
    _ENC = tiktoken.get_encoding("gpt2")
    assert _ENC.eot_token == EOD_ID
    print(f"[prep] loaded tiktoken 'gpt2' from {cache_dir} (n_vocab={_ENC.n_vocab}, eot={_ENC.eot_token})", flush=True)


def _encode_batch(texts):
    out = []
    for t in texts:
        if not t:
            continue
        ids = _ENC.encode_ordinary(t)
        ids.append(EOD_ID)
        out.append(np.asarray(ids, dtype=np.uint16))
    return out


def build_split(parquet_files, out_prefix: Path, max_tokens: int, workers: int):
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    bin_path = str(out_prefix) + ".bin"
    idx_path = str(out_prefix) + ".idx"
    builder = IndexedDatasetBuilder(bin_path, dtype=np.uint16)

    t0 = time.time()
    total_tokens = 0
    total_docs = 0

    with mp.Pool(workers) as pool:
        for pf in parquet_files:
            if total_tokens >= max_tokens:
                break
            pq_file = pq.ParquetFile(pf)
            print(f"[prep] reading {pf} ({pq_file.metadata.num_rows} rows)...", flush=True)
            batch_iter = (
                b.column("text").to_pylist()
                for b in pq_file.iter_batches(batch_size=2048, columns=["text"])
            )
            for encoded_docs in pool.imap(_encode_batch, batch_iter, chunksize=2):
                for arr in encoded_docs:
                    builder.add_document(arr, [len(arr)])
                    total_tokens += len(arr)
                    total_docs += 1
                    if total_tokens >= max_tokens:
                        break
                if total_docs % 200000 < 2048:
                    dt = time.time() - t0
                    print(
                        f"[prep] {out_prefix.name}: {total_docs:,} docs, "
                        f"{total_tokens/1e9:.3f}B tok ({total_tokens/dt/1e6:.1f}M tok/s)",
                        flush=True,
                    )
                if total_tokens >= max_tokens:
                    break

    builder.finalize(idx_path)
    dt = time.time() - t0
    print(
        f"[prep] DONE {out_prefix}: {total_docs:,} docs, {total_tokens/1e9:.3f}B tokens "
        f"in {dt:.1f}s ({total_tokens/dt/1e6:.1f}M tok/s)",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--src",
        default="/capstor/store/cscs/ethz/lsaiews26/huggingface/fineweb-edu-sample-100BT/sample/100BT",
    )
    ap.add_argument(
        "--out-dir",
        default="/iopsstor/scratch/cscs/course_00628/data/fineweb_edu",
    )
    ap.add_argument(
        "--tiktoken-cache",
        default="/capstor/store/cscs/ethz/lsaiews26/tiktoken",
    )
    ap.add_argument("--train-tokens", type=int, default=6_000_000_000)
    ap.add_argument("--valid-tokens", type=int, default=50_000_000)
    ap.add_argument("--workers", type=int, default=64)
    args = ap.parse_args()

    shards = sorted(glob.glob(os.path.join(args.src, "*.parquet")))
    assert len(shards) >= 11, f"Expected >=11 parquet shards in {args.src}, found {len(shards)}"
    train_shards = [s for s in shards if os.path.basename(s).startswith("000_")]
    valid_shards = [s for s in shards if os.path.basename(s).startswith("001_")][:2]

    _init_encoding(args.tiktoken_cache)
    out = Path(args.out_dir)
    build_split(valid_shards, out / "valid_text_document", args.valid_tokens, args.workers)
    build_split(train_shards, out / "train_text_document", args.train_tokens, args.workers)


if __name__ == "__main__":
    main()
