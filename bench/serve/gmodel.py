import json, os, shutil, sys
from huggingface_hub import hf_hub_download

# Writes a vLLM model directory for the training granularity models g1..g16 (bench/train/models.sh):
# hidden 2048, 16 layers, 16 heads, 8g experts of width 8192/g, g per token. Weights are random (--load-format dummy).
# python3 bench/serve/gmodel.py g4 OUTDIR
name, out = sys.argv[1], sys.argv[2]
g = int(name[1:])
BASE = "Qwen/Qwen3-30B-A3B"  # same architecture family; its tokenizer and config fields are reused
os.makedirs(out, exist_ok=True)
for f in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "generation_config.json"):
    shutil.copy(hf_hub_download(BASE, f), os.path.join(out, f))
cfg = json.load(open(hf_hub_download(BASE, "config.json")))
cfg.update(hidden_size=2048, num_hidden_layers=16, num_attention_heads=16, num_key_value_heads=16, head_dim=128,
           num_experts=8 * g, num_experts_per_tok=g, moe_intermediate_size=8192 // g, decoder_sparse_step=1, mlp_only_layers=[])
json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=1)
print("wrote", out, {k: cfg[k] for k in ("num_experts", "num_experts_per_tok", "moe_intermediate_size", "num_hidden_layers")})
