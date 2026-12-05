# prompts.py TEXT MODEL IN OUT.jsonl: cut TEXT into prompts of IN tokens (MODEL's tokenizer) for `vllm bench serve --dataset-name custom`
import json, sys
from transformers import AutoTokenizer

text, model, n, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
tok = AutoTokenizer.from_pretrained(model)
ids = tok(open(text, encoding="utf-8-sig").read(), add_special_tokens=False).input_ids
with open(out, "w") as f:
    for i in range(0, len(ids) - n + 1, n):
        f.write(json.dumps({"prompt": tok.decode(ids[i:i + n])}) + "\n")
print("%s: %d prompts of %d tokens" % (out, len(ids) // n, n))
