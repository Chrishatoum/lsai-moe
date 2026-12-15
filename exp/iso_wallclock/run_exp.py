"""Unified Megatron-LM launcher for iso-wall-clock MoE granularity experiments.

Supports:
  DISPATCH=flat | hier_bf16 | hier_fp8
  TOPO_COEFF=0.0 (soft mutual-information node-entropy regularizer weight)
  TOPO_NUM_NODES=8 (node group count for soft_topo + fan-out logging)
"""

import os
import runpy
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
for p in (os.path.join(REPO_ROOT, "proto", "hier_a2a"), os.path.dirname(os.path.abspath(__file__))):
    if p not in sys.path:
        sys.path.insert(0, p)

import megatron.core.transformer.moe.moe_layer as moe_layer_mod
import megatron.core.transformer.moe.token_dispatcher as td_mod

from soft_topo import install_soft_topo_hook


def main():
    dispatch = os.environ.get("DISPATCH", "flat")
    topo_coeff = float(os.environ.get("TOPO_COEFF", "0.0"))
    num_nodes = int(os.environ.get("TOPO_NUM_NODES", os.environ.get("SLURM_NNODES", "1")))

    if dispatch in ("hier_bf16", "hier_fp8"):
        os.environ["HIER_FP8_DISPATCH"] = "1" if dispatch == "hier_fp8" else "0"
        from run_megatron_hier import MegatronHierarchicalTokenDispatcher

        moe_layer_mod.MoEAlltoAllTokenDispatcher = MegatronHierarchicalTokenDispatcher
        td_mod.MoEAlltoAllTokenDispatcher = MegatronHierarchicalTokenDispatcher
    elif dispatch != "flat":
        raise ValueError(f"Unknown DISPATCH={dispatch}")

    if num_nodes > 1:
        install_soft_topo_hook(num_nodes=num_nodes, topo_coeff=topo_coeff, log_fanout=True)
        if int(os.environ.get("RANK", "0")) == 0:
            print(
                f"[ISO-EXP] dispatch={dispatch} num_nodes={num_nodes} topo_coeff={topo_coeff}",
                flush=True,
            )

    megatron_dir = os.environ["MEGATRON"]
    pretrain_script = os.path.join(megatron_dir, "pretrain_gpt.py")
    sys.argv = [pretrain_script, *sys.argv[1:]]
    runpy.run_path(pretrain_script, run_name="__main__")


if __name__ == "__main__":
    main()
