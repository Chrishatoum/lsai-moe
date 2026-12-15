"""Standalone Megatron-LM launcher that monkey-patches MoEAlltoAllTokenDispatcher
with our pure-NCCL two-stage hierarchical NVLink + Slingshot dispatcher WITHOUT
modifying the shared Megatron-LM checkout.

Usage:
  HIER_FP8_DISPATCH=0 python proto/hier_a2a/run_megatron_hier.py [pretrain_gpt.py args...]
"""

import os
import runpy
import sys
from typing import Dict, List, Optional

import torch

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from hier_dispatcher import HierarchicalTokenDispatcher, ProcessGroupHierarchy

import megatron.core.transformer.moe.moe_layer as moe_layer_mod
import megatron.core.transformer.moe.token_dispatcher as td_mod
from megatron.core.transformer.moe.moe_utils import ModelCommProcessGroups
from megatron.core.transformer.moe.token_dispatcher import MoETokenDispatcher
from megatron.core.transformer.transformer_config import TransformerConfig


_HIERARCHY_CACHE: Dict[int, ProcessGroupHierarchy] = {}
_LOGGED_BANNER = False


def _get_hierarchy(ep_group, gpus_per_node: int = 4) -> ProcessGroupHierarchy:
    key = id(ep_group)
    h = _HIERARCHY_CACHE.get(key)
    if h is None:
        h = ProcessGroupHierarchy(ep_group=ep_group, gpus_per_node=gpus_per_node)
        _HIERARCHY_CACHE[key] = h
    return h


class MegatronHierarchicalTokenDispatcher(MoETokenDispatcher):
    """Drop-in replacement for MoEAlltoAllTokenDispatcher using two-stage NVLink + Slingshot."""

    def __init__(
        self,
        num_local_experts: int,
        local_expert_indices: List[int],
        config: TransformerConfig,
        model_comm_pgs: Optional[ModelCommProcessGroups] = None,
    ) -> None:
        super().__init__(config=config, model_comm_pgs=model_comm_pgs)
        assert self.tp_size == 1, "MegatronHierarchicalTokenDispatcher prototype requires ETP=1"
        assert not config.moe_pad_expert_input_to_capacity, "drop_and_pad not supported in prototype"

        self.num_local_experts = num_local_experts
        self.local_expert_indices = local_expert_indices
        self.num_experts = config.num_moe_experts

        gpus_per_node = int(os.environ.get("HIER_GPUS_PER_NODE", "4"))
        fp8_dispatch = os.environ.get("HIER_FP8_DISPATCH", "0") == "1"

        self.hierarchy = _get_hierarchy(self.ep_group, gpus_per_node=gpus_per_node)
        self._hier = HierarchicalTokenDispatcher(
            self.hierarchy,
            num_experts=self.num_experts,
            fp8_dispatch=fp8_dispatch,
        )

        global _LOGGED_BANNER
        if not _LOGGED_BANNER and self.hierarchy.ep_rank == 0:
            _LOGGED_BANNER = True
            print(
                f"[HIER-A2A] Active MegatronHierarchicalTokenDispatcher: "
                f"nodes={self.hierarchy.num_nodes} gpus_per_node={self.hierarchy.gpus_per_node} "
                f"ep={self.ep_size} E={self.num_experts} fp8_dispatch={fp8_dispatch}",
                flush=True,
            )

    def dispatch_preprocess(
        self, hidden_states: torch.Tensor, routing_map: torch.Tensor, probs: torch.Tensor
    ):
        self.hidden_shape = hidden_states.shape
        hidden_states = hidden_states.view(-1, self.hidden_shape[-1])
        self._routing_map = routing_map
        return hidden_states, probs

    def token_dispatch(self, hidden_states: torch.Tensor, probs: torch.Tensor):
        x_exp, tokens_per_expert, p_exp = self._hier.dispatch(
            hidden_states, self._routing_map, probs
        )
        self._tokens_per_expert = tokens_per_expert.cpu()
        return x_exp, p_exp

    def dispatch_postprocess(self, hidden_states: torch.Tensor, probs: torch.Tensor):
        tpe = self._tokens_per_expert
        self._tokens_per_expert = None
        return hidden_states, tpe, probs

    def combine_preprocess(self, hidden_states: torch.Tensor):
        return hidden_states

    def token_combine(
        self,
        hidden_states: torch.Tensor,
        async_finish: bool = True,
        allocate_on_comm_stream: bool = True,
    ):
        return self._hier.combine(hidden_states)

    def combine_postprocess(self, hidden_states: torch.Tensor):
        return hidden_states.view(self.hidden_shape)


def main():
    moe_layer_mod.MoEAlltoAllTokenDispatcher = MegatronHierarchicalTokenDispatcher
    td_mod.MoEAlltoAllTokenDispatcher = MegatronHierarchicalTokenDispatcher

    megatron_dir = os.environ["MEGATRON"]
    pretrain_script = os.path.join(megatron_dir, "pretrain_gpt.py")
    sys.argv = [pretrain_script, *sys.argv[1:]]
    runpy.run_path(pretrain_script, run_name="__main__")


if __name__ == "__main__":
    main()
