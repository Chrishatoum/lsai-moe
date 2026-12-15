# place: expert-to-GPU assignment from MOE_EXPERT_MAP ({"ep_size": 4, "layers": [[owner GPU per expert], ...]}), for one-node TP+EP without EPLB.
# v0.27.1 only knows linear placement here (round_robin falls back to linear for models without expert groups).
import inspect
import json
import logging
import os
import re
import sys

import torch

log = logging.getLogger("vllm.moe_patches")
_cur = {"layer": None}
_count = {"n": 0}


def _layer_from_stack() -> int | None:
    f = sys._getframe(2)
    while f is not None:
        if f.f_code.co_name == "FusedMoEFactory":
            m = re.search(r"layers\.(\d+)\.", str(f.f_locals.get("prefix", "")))
            return int(m.group(1)) if m else None
        f = f.f_back
    return None


def owners_for(spec: dict, layer: int | None, num_experts: int, ep_size: int) -> list[int] | None:
    layers = spec["layers"]
    if spec.get("ep_size", ep_size) != ep_size:
        raise ValueError(f"expert map is for ep_size={spec.get('ep_size')}, server has {ep_size}")
    if len(layers) == 1:
        owners = layers[0]
    elif layer is not None and layer < len(layers):
        owners = layers[layer]
    else:
        raise ValueError(f"expert map has {len(layers)} layers, cannot resolve MoE layer {layer}")
    if len(owners) != num_experts or not all(0 <= r < ep_size for r in owners):
        raise ValueError(f"layer {layer}: need {num_experts} owner ranks in [0, {ep_size})")
    if min(owners.count(r) for r in range(ep_size)) == 0:
        raise ValueError(f"layer {layer}: a rank owns no expert")
    return owners


def build_map(owners: list[int], ep_rank: int) -> tuple[int, torch.Tensor]:
    """Same convention as round_robin: local ids ascend with the global id."""
    mine = (torch.tensor(owners) == ep_rank).nonzero().flatten()
    expert_map = torch.full((len(owners),), -1, dtype=torch.int32)
    expert_map[mine] = torch.arange(len(mine), dtype=torch.int32)
    return len(mine), expert_map


def apply(mod) -> None:
    path = os.environ["MOE_EXPERT_MAP"]
    with open(path) as f:
        spec = json.load(f)
    orig = mod.determine_expert_map
    sig = inspect.signature(orig)
    mgr = mod.ExpertMapManager
    orig_calc = mgr._calculate_expert_maps

    def _calculate_expert_maps(self):
        if not hasattr(self, "_moe_patch_layer"):
            layer = _layer_from_stack()
            self._moe_patch_layer = _count["n"] if layer is None else layer
            _count["n"] += 1
        cfg = self.moe_parallel_config
        usable = cfg.use_ep and not cfg.use_all2all_kernels and not cfg.enable_eplb
        if cfg.use_ep and not usable:
            log.warning("MOE_EXPERT_MAP ignored: needs dp_size == 1 and EPLB off")
        _cur["layer"] = self._moe_patch_layer if usable else None
        try:
            return orig_calc(self)
        finally:
            _cur["layer"] = None

    def determine_expert_map(*args, **kwargs):
        a = sig.bind(*args, **kwargs)
        a.apply_defaults()
        a = a.arguments
        if (
            _cur["layer"] is None
            or a["ep_size"] == 1
            or a.get("num_fused_shared_experts", 0)
            or a.get("return_expert_mask", False)
        ):
            return orig(*args, **kwargs)
        owners = owners_for(spec, _cur["layer"], a["global_num_experts"], a["ep_size"])
        n_local, expert_map = build_map(owners, a["ep_rank"])
        if _cur["layer"] in (0, 1):
            log.warning(
                "MOE_PATCH place: layer %s rank %d/%d owns %d experts from %s: %s...",
                _cur["layer"], a["ep_rank"], a["ep_size"], n_local, path,
                (expert_map >= 0).nonzero().flatten()[:8].tolist(),
            )
        return n_local, expert_map, None

    mod.determine_expert_map = determine_expert_map
    mgr._calculate_expert_maps = _calculate_expert_maps
