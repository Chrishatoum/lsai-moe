"""Soft topology-aware routing loss (mutual-information node-locality regularizer).

Minimizes per-token conditional entropy over compute nodes:
    s_{t,n} = sum_{e in node n} softmax(logits_t)_e
    H(s_t)  = -sum_{n=1}^N s_{t,n} log(s_{t,n} + eps)
    L_net   = lambda_topo * mean_t H(s_t)

Paired with standard load-balancing aux loss (which maximizes marginal node entropy
H(E_t[s_t]) -> log N), this maximizes mutual information I(token; node) = H(E[s]) - E[H(s)]:
easy tokens concentrate onto 1 node (eliminating Slingshot traffic under hierarchical
deduplicating dispatch), while hard tokens may still pay the penalty to span 2+ nodes.

Also logs `topo_unique_nodes` (empirical mean unique nodes visited per token across layers)
to Megatron's aux loss tracker for direct Pareto tracking.
"""

import torch
import torch.nn.functional as F

from megatron.core.transformer.moe.moe_utils import (
    MoEAuxLossAutoScaler,
    save_to_aux_losses_tracker,
)
from megatron.core.transformer.moe.router import TopKRouter


def install_soft_topo_hook(
    num_nodes: int,
    topo_coeff: float = 0.0,
    log_fanout: bool = True,
) -> None:
    """Monkey-patch TopKRouter.routing to optionally apply soft node-entropy loss and log node fan-out."""
    orig_routing = TopKRouter.routing

    def wrapped_routing(self, logits: torch.Tensor):
        probs, routing_map = orig_routing(self, logits)
        T, E = routing_map.shape
        if num_nodes > 1 and E % num_nodes == 0:
            experts_per_node = E // num_nodes
            num_layers = self.config.num_layers

            if log_fanout and self.training:
                with torch.no_grad():
                    # Mean number of distinct nodes visited per token (1.0 = completely node-local, up to min(k, N))
                    node_hit = routing_map.view(T, num_nodes, experts_per_node).any(dim=2)
                    avg_nodes = node_hit.float().sum(dim=1).mean()
                    save_to_aux_losses_tracker(
                        "topo_unique_nodes",
                        avg_nodes,
                        self.layer_number,
                        num_layers,
                    )

            if topo_coeff > 0.0 and self.training and torch.is_grad_enabled():
                flat_logits = logits.view(T, E).float()
                full_p = F.softmax(flat_logits, dim=-1)  # [T, E]
                node_p = full_p.view(T, num_nodes, experts_per_node).sum(dim=2)  # [T, N]
                # Normalized conditional entropy in [0, 1] (divided by log(N)) so coeff is scale-invariant
                norm = float(torch.log(torch.tensor(float(num_nodes))).item())
                entropy = -(node_p * torch.log(node_p.clamp_min(1e-8))).sum(dim=-1).mean() / norm
                scaled_loss = entropy * topo_coeff
                save_to_aux_losses_tracker(
                    "topo_entropy_loss",
                    entropy.detach(),
                    self.layer_number,
                    num_layers,
                )
                if self.calculate_per_token_loss:
                    probs = MoEAuxLossAutoScaler.apply(probs, scaled_loss * T)
                else:
                    probs = MoEAuxLossAutoScaler.apply(probs, scaled_loss)

        return probs, routing_map

    TopKRouter.routing = wrapped_routing
