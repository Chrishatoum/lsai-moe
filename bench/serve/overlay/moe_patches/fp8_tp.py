# fp8tp: block-FP8 MoE weights under TP when a shard is not block aligned (Qwen3-30B-A3B-FP8: 768/4 = 192, blocks of 128).
# Backport of vLLM main's refined block grid: 128x128 scales become 64x64, losslessly. Needs --moe-backend triton.
import logging
import math

log = logging.getLogger("vllm.moe_patches")
MIN_BLOCK = 32
_logged = []  # log the refinement once per process, not once per layer


def refine(block: list[int], per_partition: int, hidden: int, tp_size: int) -> tuple[list[int], tuple[int, int]] | None:
    bn, bk = block
    if per_partition % bn == 0 and (tp_size == 1 or per_partition % bk == 0):
        return None
    g = math.gcd(bn, bk, per_partition, hidden)
    if g < MIN_BLOCK:
        return None
    return [g, g], (bn // g, bk // g)


def apply_method(fp8_mod) -> None:
    method = fp8_mod.Fp8MoEMethod
    orig_create = method.create_weights

    def create_weights(self, layer, num_experts, hidden_size, intermediate_size_per_partition, params_dtype, **kw):
        if getattr(self, "block_quant", False) and getattr(self, "weight_scale_refine", None) is None:
            r = refine(list(self.weight_block_size), intermediate_size_per_partition, hidden_size, self.moe.tp_size)
            if r is not None:
                kernel = getattr(self.experts_cls, "__name__", "")
                if kernel != "TritonExperts":
                    raise ValueError(
                        f"FP8 TP block refinement needs the Triton MoE kernel, got {kernel!r}: "
                        "start the server with --moe-backend triton"
                    )
                self.weight_block_size, self.weight_scale_refine = r
                if not _logged:
                    _logged.append(1)
                    log.warning(
                        "MOE_PATCH fp8tp: %d per TP shard, block scales refined to %s (x%s)",
                        intermediate_size_per_partition, self.weight_block_size, self.weight_scale_refine,
                    )
        return orig_create(
            self, layer, num_experts, hidden_size, intermediate_size_per_partition, params_dtype, **kw
        )

    method.create_weights = create_weights


def apply_loader(routed_mod) -> None:
    experts = routed_mod.RoutedExperts
    orig_loader = experts.weight_loader
    block = routed_mod.FusedMoeWeightScaleSupported.BLOCK.value

    def weight_loader(self, param, loaded_weight, weight_name, shard_id, expert_id, return_success=False):
        r = getattr(self.quant_method, "weight_scale_refine", None)
        if (
            r is not None
            and "scale" in weight_name
            and getattr(param, "quant_method", None) == block
            and loaded_weight.ndim >= 2
        ):
            loaded_weight = loaded_weight.repeat_interleave(r[0], dim=-2).repeat_interleave(r[1], dim=-1)
        return orig_loader(self, param, loaded_weight, weight_name, shard_id, expert_id, return_success)

    experts.weight_loader = weight_loader
