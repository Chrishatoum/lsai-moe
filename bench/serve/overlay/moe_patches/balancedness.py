# bal: per-layer balancedness (mean GPU load / busiest GPU, per layer); v0.27.1 reduces over layers instead (fixed on vLLM main).
# MOE_LOAD_DUMP=<file.jsonl> appends the per-layer, per-expert load at each logging step. Needs --enable-eplb.
import json
import logging
import os
import time

log = logging.getLogger("vllm.moe_patches")


def stats(load, num_ranks: int):
    """load: (layers, physical experts), rank-contiguous slots. Returns fixed, v0.27.1, per-layer."""
    per_rank = load.reshape(load.shape[0], num_ranks, -1).sum(dim=-1).float()
    mx = per_rank.max(dim=1).values
    fixed = (per_rank.mean(dim=1).sum() / mx.sum().clamp(min=1)).item()
    legacy_max = per_rank.max(dim=0).values.sum().clamp(min=1)
    legacy = (per_rank.mean(dim=0).sum() / legacy_max).item()
    per_layer = (per_rank.mean(dim=1) / mx.clamp(min=1)).tolist()
    return fixed, legacy, per_layer, per_rank


def apply(mod) -> None:
    cls = mod.EplbState
    orig = cls._sync_load_pass
    dump = os.environ.get("MOE_LOAD_DUMP")

    def _sync_load_pass(self):
        loads = orig(self)
        try:
            group = mod.get_ep_group().device_group
            if group.rank() != 0:
                return loads
            for load, state in zip(loads, self.model_states.values()):
                fixed, legacy, per_layer, per_rank = stats(load, group.size())
                log.info(
                    "EPLB[fixed] step %d model %s: balancedness=%.4f (v0.27.1 formula %.4f), "
                    "worst layer %d=%.4f",
                    self.expert_rearrangement_step, state.model_name, fixed, legacy,
                    min(range(len(per_layer)), key=per_layer.__getitem__), min(per_layer),
                )
                if dump:
                    rec = {
                        "t": time.time(),
                        "step": self.expert_rearrangement_step,
                        "model": state.model_name,
                        "ranks": group.size(),
                        "balancedness": fixed,
                        "per_layer": per_layer,
                        "rank_load": per_rank.long().tolist(),
                        "load": load.long().tolist(),
                        "physical_to_logical": state.physical_to_logical_map.tolist(),
                    }
                    with open(dump, "a") as f:
                        f.write(json.dumps(rec) + "\n")
        except Exception:
            log.exception("moe_patches.balancedness failed, continuing")
        return loads

    cls._sync_load_pass = _sync_load_pass
