"""Two-stage hierarchical NVLink + Slingshot MoE token dispatcher (pure NCCL).

Implements:
  - ProcessGroupHierarchy: rail-aligned inter-node (Slingshot) and intra-node (NVLink) groups
  - FlatAllToAllDispatcher: Megatron-equivalent flat EP all-to-all baseline
  - HierarchicalTokenDispatcher: 3-level deduplicating dispatcher
      Stage 1 (Slingshot, rail_group): <=1 copy per (token, remote_node), BF16 or FP8 e4m3
      Stage 2 (NVLink, node_group):    <=1 copy per (token, local_gpu), BF16
      Stage 3 (HBM, local GPU):        expand to per-expert contiguous layout for GroupedMLP
    Combine reverses the hierarchy using atomic-free Triton gather-reduction with FP32
    accumulation inside each GPU (HBM) and inside each destination node (NVLink) before
    crossing Slingshot (<=1 BF16 vector per (token, remote_node)).

Key engineering optimizations:
  1. Zero-sync boolean compaction via cumsum+scatter: reduces total host-device syncs across
     dispatch+combine+backward to the theoretical minimum of 2 (Stage-1 and Stage-2 splits).
  2. Native 4096-byte aligned NCCL all_to_all_single for hidden states (no extra HBM pack
     copies, no unaligned uint8 strides); async-pipelined metadata/scale/probs transfers.
  3. Atomic-free Triton gather-reduce kernel with FP32 accumulation shared identically by
     both FlatAllToAllDispatcher and HierarchicalTokenDispatcher for apples-to-apples speed.
"""

import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.distributed as dist

os.environ.setdefault("TRITON_CACHE_DIR", f"/tmp/triton_cache_{os.getpid()}")
try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False


_BIT_MASKS_CACHE: Dict[torch.device, Tuple[torch.Tensor, torch.Tensor]] = {}


def _get_bit_masks(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    masks = _BIT_MASKS_CACHE.get(device)
    if masks is None:
        m_u8 = torch.tensor([1, 2, 4, 8, 16, 32, 64, 128], dtype=torch.uint8, device=device)
        m_i16 = m_u8.to(torch.int16)
        masks = (m_u8, m_i16)
        _BIT_MASKS_CACHE[device] = masks
    return masks


def pack_bool_mask(mask: torch.Tensor, n_bytes: int) -> torch.Tensor:
    """Pack [M, B] bool tensor into [M, n_bytes] uint8."""
    M, B = mask.shape
    if M == 0:
        return torch.empty((0, n_bytes), dtype=torch.uint8, device=mask.device)
    total_bits = n_bytes * 8
    if total_bits > B:
        pad = torch.zeros((M, total_bits - B), dtype=torch.bool, device=mask.device)
        mask = torch.cat([mask, pad], dim=1)
    _, m_i16 = _get_bit_masks(mask.device)
    bits = mask.reshape(M, n_bytes, 8).to(torch.int16)
    return (bits * m_i16).sum(dim=-1).to(torch.uint8)


def unpack_bool_mask(packed: torch.Tensor, B: int) -> torch.Tensor:
    """Unpack [M, n_bytes] uint8 tensor into [M, B] bool."""
    M, n_bytes = packed.shape
    if M == 0:
        return torch.empty((0, B), dtype=torch.bool, device=packed.device)
    m_u8, _ = _get_bit_masks(packed.device)
    bits = (packed.unsqueeze(-1) & m_u8) != 0
    return bits.view(M, n_bytes * 8)[:, :B].contiguous()


def _nonzero_known_count(mask_1d: torch.Tensor, count: int) -> torch.Tensor:
    """Exact equivalent of mask_1d.nonzero().squeeze(-1) with ZERO CUDA stream syncs."""
    if count == 0:
        return torch.empty((0,), dtype=torch.long, device=mask_1d.device)
    L = mask_1d.numel()
    dst = torch.where(mask_1d, mask_1d.cumsum(0) - 1, count)
    out = torch.empty((count + 1,), dtype=torch.long, device=mask_1d.device)
    out.scatter_(0, dst, torch.arange(L, dtype=torch.long, device=mask_1d.device))
    return out[:count]


if _HAS_TRITON:

    @triton.jit
    def _table_gather_reduce_kernel(
        src_ptr,
        table_ptr,
        out_ptr,
        H,
        K: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1)
        h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        h_mask = h_offs < H

        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        t_base = pid_m * K
        for j in range(K):
            row = tl.load(table_ptr + t_base + j)
            if row >= 0:
                val = tl.load(src_ptr + row.to(tl.int64) * H + h_offs, mask=h_mask, other=0.0)
                acc += val.to(tl.float32)

        tl.store(out_ptr + pid_m * H + h_offs, acc.to(out_ptr.dtype.element_ty), mask=h_mask)


class _TableGatherReduce(torch.autograd.Function):
    """Atomic-free gather-reduce with FP32 accumulation: out[m] = sum_{j: table[m,j]>=0} src[table[m,j]]."""

    @staticmethod
    def forward(
        ctx, src: torch.Tensor, table: torch.Tensor, src_to_dst: torch.Tensor
    ) -> torch.Tensor:
        ctx.save_for_backward(src_to_dst)
        M_dst, K = table.shape
        H = src.shape[1]
        if M_dst == 0 or src.shape[0] == 0 or K == 0:
            return torch.zeros((M_dst, H), dtype=src.dtype, device=src.device)
        out = torch.empty((M_dst, H), dtype=src.dtype, device=src.device)
        if _HAS_TRITON and src.is_cuda:
            BLOCK_H = min(512, triton.next_power_of_2(H))
            grid = (M_dst, triton.cdiv(H, BLOCK_H))
            _table_gather_reduce_kernel[grid](
                src.contiguous(), table.contiguous(), out, H, K=K, BLOCK_H=BLOCK_H
            )
        else:
            out.zero_()
            out.index_add_(0, src_to_dst, src)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (src_to_dst,) = ctx.saved_tensors
        grad_src = grad_out.index_select(0, src_to_dst)
        return grad_src, None, None


class _AllToAllSingle(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        out_splits: List[int],
        in_splits: List[int],
        group: dist.ProcessGroup,
    ) -> torch.Tensor:
        ctx.out_splits = out_splits
        ctx.in_splits = in_splits
        ctx.group = group
        out = torch.empty((sum(out_splits), *x.shape[1:]), dtype=x.dtype, device=x.device)
        dist.all_to_all_single(out, x.contiguous(), out_splits, in_splits, group=group)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        grad_in = torch.empty(
            (sum(ctx.in_splits), *grad_out.shape[1:]),
            dtype=grad_out.dtype,
            device=grad_out.device,
        )
        dist.all_to_all_single(
            grad_in, grad_out.contiguous(), ctx.in_splits, ctx.out_splits, group=ctx.group
        )
        return grad_in, None, None, None


class _AllToAllSingleWithMeta(torch.autograd.Function):
    """Native aligned hidden-state all_to_all_single pipelined with mask + probs all_to_all_single.

    Forward:
      - If fp8=False: native BF16/FP32 x + uint8 mask + probs launched async back-to-back on group.
      - If fp8=True:  2048B-aligned FP8 e4m3 x + fp32 per-token scale + uint8 mask + probs.
    Backward:
      - Sends only grad_x (native dtype) and grad_probs back on group.
    """

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        probs: torch.Tensor,
        mask_packed: torch.Tensor,
        tok_out: List[int],
        tok_in: List[int],
        p_out: List[int],
        p_in: List[int],
        group: dist.ProcessGroup,
        fp8: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ctx.tok_out = tok_out
        ctx.tok_in = tok_in
        ctx.p_out = p_out
        ctx.p_in = p_in
        ctx.group = group
        ctx.H = x.shape[1]

        M, H = x.shape
        M_out = sum(tok_out)
        P_out = sum(p_out)
        mask_bytes = mask_packed.shape[1]
        out_dtype = x.dtype

        mask_recv = torch.empty((M_out, mask_bytes), dtype=torch.uint8, device=x.device)
        p_recv = torch.empty((P_out,), dtype=probs.dtype, device=probs.device)

        if fp8:
            if M > 0:
                amax = x.abs().amax(dim=-1, keepdim=True).float().clamp(min=1e-12)
                scale_send = amax * (1.0 / 448.0)  # [M, 1] fp32
                x_fp8_u8 = (
                    (x.float() * (448.0 / amax))
                    .clamp(-448.0, 448.0)
                    .to(torch.float8_e4m3fn)
                    .view(torch.uint8)
                )
            else:
                scale_send = torch.empty((0, 1), dtype=torch.float32, device=x.device)
                x_fp8_u8 = torch.empty((0, H), dtype=torch.uint8, device=x.device)

            x_fp8_recv_u8 = torch.empty((M_out, H), dtype=torch.uint8, device=x.device)
            scale_recv = torch.empty((M_out, 1), dtype=torch.float32, device=x.device)

            r1 = dist.all_to_all_single(
                x_fp8_recv_u8, x_fp8_u8, tok_out, tok_in, group=group, async_op=True
            )
            r2 = dist.all_to_all_single(
                scale_recv, scale_send, tok_out, tok_in, group=group, async_op=True
            )
            r3 = dist.all_to_all_single(
                mask_recv, mask_packed.contiguous(), tok_out, tok_in, group=group, async_op=True
            )
            r4 = dist.all_to_all_single(
                p_recv, probs.contiguous(), p_out, p_in, group=group, async_op=True
            )
            r1.wait()
            r2.wait()
            r3.wait()
            r4.wait()

            if M_out > 0:
                x_recv = (x_fp8_recv_u8.view(torch.float8_e4m3fn).float() * scale_recv).to(out_dtype)
            else:
                x_recv = torch.empty((0, H), dtype=out_dtype, device=x.device)
        else:
            x_recv = torch.empty((M_out, H), dtype=out_dtype, device=x.device)
            r1 = dist.all_to_all_single(
                x_recv, x.contiguous(), tok_out, tok_in, group=group, async_op=True
            )
            r2 = dist.all_to_all_single(
                mask_recv, mask_packed.contiguous(), tok_out, tok_in, group=group, async_op=True
            )
            r3 = dist.all_to_all_single(
                p_recv, probs.contiguous(), p_out, p_in, group=group, async_op=True
            )
            r1.wait()
            r2.wait()
            r3.wait()

        ctx.mark_non_differentiable(mask_recv)
        return x_recv, p_recv, mask_recv

    @staticmethod
    def backward(ctx, grad_x_recv: torch.Tensor, grad_p_recv: torch.Tensor, _grad_mask):
        grad_x_in = torch.empty(
            (sum(ctx.tok_in), ctx.H),
            dtype=grad_x_recv.dtype,
            device=grad_x_recv.device,
        )
        r1 = dist.all_to_all_single(
            grad_x_in, grad_x_recv.contiguous(), ctx.tok_in, ctx.tok_out, group=ctx.group, async_op=True
        )
        grad_p_in = None
        r2 = None
        if grad_p_recv is not None:
            grad_p_in = torch.empty(
                (sum(ctx.p_in),),
                dtype=grad_p_recv.dtype,
                device=grad_p_recv.device,
            )
            r2 = dist.all_to_all_single(
                grad_p_in, grad_p_recv.contiguous(), ctx.p_in, ctx.p_out, group=ctx.group, async_op=True
            )
        r1.wait()
        if r2 is not None:
            r2.wait()
        return grad_x_in, grad_p_in, None, None, None, None, None, None, None


class ProcessGroupHierarchy:
    """Manages EP, rail-aligned inter-node (Slingshot), and intra-node (NVLink) NCCL groups."""

    def __init__(
        self,
        ep_group: Optional[dist.ProcessGroup] = None,
        gpus_per_node: int = 4,
    ):
        self.ep_group = ep_group if ep_group is not None else dist.group.WORLD
        self.ep_size = dist.get_world_size(self.ep_group)
        self.ep_rank = dist.get_rank(self.ep_group)
        self.gpus_per_node = min(gpus_per_node, self.ep_size)
        assert self.ep_size % self.gpus_per_node == 0, (
            f"ep_size={self.ep_size} must be divisible by gpus_per_node={self.gpus_per_node}"
        )
        self.num_nodes = self.ep_size // self.gpus_per_node
        self.node_id = self.ep_rank // self.gpus_per_node
        self.local_rank = self.ep_rank % self.gpus_per_node

        ep_global_ranks = dist.get_process_group_ranks(self.ep_group)

        # Intra-node NVLink groups: node_group[n] = [rank(n, 0), ..., rank(n, G-1)]
        self.node_group = None
        for n in range(self.num_nodes):
            ranks = [ep_global_ranks[n * self.gpus_per_node + l] for l in range(self.gpus_per_node)]
            pg = dist.new_group(ranks=ranks)
            if n == self.node_id:
                self.node_group = pg

        # Rail-aligned inter-node Slingshot groups: rail_group[l] = [rank(0, l), ..., rank(N-1, l)]
        self.rail_group = None
        for l in range(self.gpus_per_node):
            ranks = [ep_global_ranks[n * self.gpus_per_node + l] for n in range(self.num_nodes)]
            pg = dist.new_group(ranks=ranks)
            if l == self.local_rank:
                self.rail_group = pg


@dataclass
class DispatchStats:
    slingshot_dispatch_bytes: int = 0
    slingshot_combine_bytes: int = 0
    nvlink_dispatch_bytes: int = 0
    nvlink_combine_bytes: int = 0
    s1_remote_tokens_sent: int = 0
    s2_remote_tokens_sent: int = 0


def _build_chunk_sort_indices_gpu(counts_WE: torch.Tensor, total_recv: int) -> torch.Tensor:
    """Vectorized GPU gather index reordering [W, E_loc] chunks into [E_loc, W] order."""
    W, E_loc = counts_WE.shape
    device = counts_WE.device
    sizes_src = counts_WE.ravel()
    offsets_src = sizes_src.cumsum(0) - sizes_src
    order = (
        torch.arange(W * E_loc, dtype=torch.long, device=device)
        .view(W, E_loc)
        .transpose(0, 1)
        .ravel()
    )
    sizes_dst = sizes_src.index_select(0, order)
    offsets_dst_in_src = offsets_src.index_select(0, order)
    offsets_dst = sizes_dst.cumsum(0) - sizes_dst
    base_src = torch.repeat_interleave(offsets_dst_in_src, sizes_dst, output_size=total_recv)
    base_dst = torch.repeat_interleave(offsets_dst, sizes_dst, output_size=total_recv)
    return base_src + (torch.arange(total_recv, dtype=torch.long, device=device) - base_dst)


class FlatAllToAllDispatcher:
    """Megatron-equivalent flat EP all-to-all token dispatcher (per-expert token expansion).

    Uses the exact same zero-sync compaction and Triton gather-reduce kernel as
    HierarchicalTokenDispatcher so comparisons purely measure communication architecture.
    """

    def __init__(self, hierarchy: ProcessGroupHierarchy, num_experts: int):
        self.h = hierarchy
        self.num_experts = num_experts
        assert num_experts % hierarchy.ep_size == 0
        self.num_local_experts = num_experts // hierarchy.ep_size
        self.last_stats = DispatchStats()

    def dispatch(
        self,
        x: torch.Tensor,
        routing_map: torch.Tensor,
        probs: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (x_expert [M_exp, H], tokens_per_expert [E_local], p_expert [M_exp])."""
        T, H = x.shape
        W = self.h.ep_size
        E = self.num_experts
        E_loc = self.num_local_experts
        device = x.device

        rm_T = routing_map.transpose(0, 1).contiguous()  # [E, T]
        num_local_per_expert = rm_T.sum(dim=1)  # [E]
        in_splits_gpu = num_local_per_expert.view(W, E_loc).sum(dim=1)  # [W]
        k_max_gpu = routing_map.sum(dim=1).max().view(1)

        global_counts = torch.empty((W, E), dtype=torch.long, device=device)
        dist.all_gather_into_tensor(global_counts, num_local_per_expert, group=self.h.ep_group)
        e0 = self.h.ep_rank * E_loc
        recv_per_rank_expert = global_counts[:, e0 : e0 + E_loc].contiguous()
        out_splits_gpu = recv_per_rank_expert.sum(dim=1)  # [W]
        tokens_per_expert = recv_per_rank_expert.sum(dim=0)  # [E_local]

        # Single DtoH sync
        meta_cpu = torch.cat([in_splits_gpu, out_splits_gpu, k_max_gpu]).cpu()
        in_splits = meta_cpu[:W].tolist()
        out_splits = meta_cpu[W : 2 * W].tolist()
        k_max = int(meta_cpu[2 * W].item())
        total_send = sum(in_splits)
        total_recv = sum(out_splits)

        # Zero-sync gather of tokens & probs sorted by (dest_rank, e_loc, token)
        flat_idx = _nonzero_known_count(rm_T.reshape(-1), total_send)
        src_tok_idx = flat_idx % T
        x_perm = x.index_select(0, src_tok_idx)
        p_perm = probs.transpose(0, 1).reshape(-1).index_select(0, flat_idx)

        # Build [T, k_max] gather-reduce table for combine (zero syncs)
        if k_max > 0 and total_send > 0:
            pos_ET = torch.full((E * T,), -1, dtype=torch.int32, device=device)
            pos_ET.scatter_(0, flat_idx, torch.arange(total_send, dtype=torch.int32, device=device))
            pos_TE = pos_ET.view(E, T).transpose(0, 1).contiguous()  # [T, E]
            col_slot = torch.where(routing_map, routing_map.cumsum(dim=1) - 1, k_max)
            reduce_table = torch.full((T, k_max + 1), -1, dtype=torch.int32, device=device)
            reduce_table.scatter_(1, col_slot, pos_TE)
            reduce_table = reduce_table[:, :k_max].contiguous()
        else:
            reduce_table = torch.full((T, max(k_max, 0)), -1, dtype=torch.int32, device=device)

        # Flat EP all-to-all (tokens + probs)
        x_recv = _AllToAllSingle.apply(x_perm, out_splits, in_splits, self.h.ep_group)
        p_recv = _AllToAllSingle.apply(p_perm, out_splits, in_splits, self.h.ep_group)

        # Permute 2: vectorized GPU chunk sort from [W, E_local] to [E_local, W]
        if E_loc > 1:
            if total_recv > 0:
                sort_idx = _build_chunk_sort_indices_gpu(recv_per_rank_expert, total_recv)
                x_expert = x_recv.index_select(0, sort_idx)
                p_expert = p_recv.index_select(0, sort_idx)
            else:
                sort_idx = torch.empty((0,), dtype=torch.long, device=device)
                x_expert = x_recv
                p_expert = p_recv
        else:
            sort_idx = None
            x_expert = x_recv
            p_expert = p_recv

        self._state = (in_splits, out_splits, src_tok_idx, reduce_table, sort_idx)

        G = self.h.gpus_per_node
        my_node = self.h.node_id
        remote_send = sum(in_splits[r] for r in range(W) if (r // G) != my_node)
        remote_recv = sum(out_splits[r] for r in range(W) if (r // G) != my_node)
        nvlink_send = sum(in_splits[r] for r in range(W) if (r // G) == my_node and r != self.h.ep_rank)
        nvlink_recv = sum(out_splits[r] for r in range(W) if (r // G) == my_node and r != self.h.ep_rank)
        elem_b = x.element_size()
        prob_b = probs.element_size()
        self.last_stats = DispatchStats(
            slingshot_dispatch_bytes=remote_send * (H * elem_b + prob_b),
            slingshot_combine_bytes=remote_recv * (H * elem_b),
            nvlink_dispatch_bytes=nvlink_send * (H * elem_b + prob_b),
            nvlink_combine_bytes=nvlink_recv * (H * elem_b),
            s1_remote_tokens_sent=remote_send,
            s2_remote_tokens_sent=nvlink_send,
        )
        return x_expert, tokens_per_expert, p_expert

    def combine(self, y_expert: torch.Tensor) -> torch.Tensor:
        in_splits, out_splits, src_tok_idx, reduce_table, sort_idx = self._state

        if sort_idx is not None:
            y_unsorted = torch.empty_like(y_expert).index_copy(0, sort_idx, y_expert)
        else:
            y_unsorted = y_expert

        y_back = _AllToAllSingle.apply(y_unsorted, in_splits, out_splits, self.h.ep_group)
        return _TableGatherReduce.apply(y_back, reduce_table, src_tok_idx)


class HierarchicalTokenDispatcher:
    """Two-stage NVLink + Slingshot MoE token dispatcher (pure NCCL).

    Dispatch:
      Stage 1 (Inter-node Slingshot over rail_group):
        Deduplicate tokens per destination node -> <=1 copy per (token, remote_node).
        Optional FP8 e4m3 + per-token FP32 scale quantization for Stage 1 inter-node payload.
      Stage 2 (Intra-node NVLink over node_group):
        Deduplicate tokens per destination local GPU -> <=1 copy per (token, local_gpu).
      Stage 3 (Intra-GPU HBM):
        Expand to per-expert contiguous layout sorted by local expert 0..E_local-1.

    Combine (exact reverse):
      Stage 1 (Intra-GPU HBM):
        Atomic-free FP32-accumulated reduction per unique (token, relay_gpu).
      Stage 2 (Intra-node NVLink over node_group):
        Return partial sums to relay GPU (n', l_src), then reduce across all G local GPUs
        into 1 combined BF16 vector per unique (token, origin_gpu) BEFORE crossing Slingshot.
      Stage 3 (Inter-node Slingshot over rail_group):
        Return <=1 combined BF16 vector per (token, remote_node) to origin GPU, then reduce.
    """

    def __init__(
        self,
        hierarchy: ProcessGroupHierarchy,
        num_experts: int,
        fp8_dispatch: bool = False,
    ):
        self.h = hierarchy
        self.num_experts = num_experts
        assert num_experts % hierarchy.ep_size == 0
        self.num_local_experts = num_experts // hierarchy.ep_size
        self.num_node_experts = self.num_local_experts * hierarchy.gpus_per_node
        self.fp8_dispatch = fp8_dispatch
        self.s1_mask_bytes = (self.num_node_experts + 7) // 8
        self.s2_mask_bytes = (self.num_local_experts + 7) // 8
        self.last_stats = DispatchStats()

    def dispatch(
        self,
        x: torch.Tensor,
        routing_map: torch.Tensor,
        probs: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (x_expert [M_exp, H], tokens_per_expert [E_local], p_expert [M_exp])."""
        T, H = x.shape
        N = self.h.num_nodes
        G = self.h.gpus_per_node
        E_loc = self.num_local_experts
        E_node = self.num_node_experts
        my_node = self.h.node_id
        device = x.device

        # [N, T, G, E_loc]
        rm_NTGE = routing_map.view(T, N, G, E_loc).transpose(0, 1).contiguous()
        probs_NTGE = probs.view(T, N, G, E_loc).transpose(0, 1)

        node_mask_NT = rm_NTGE.any(dim=(2, 3))  # [N, T]
        loc_tok_mask = node_mask_NT[my_node]  # [T]
        rm_loc = rm_NTGE[my_node]  # [T, G, E_loc]

        # ---- Stage 1: Inter-node Slingshot (rail_group), 1 sync total ----
        if N > 1:
            rem_node_mask_NT = node_mask_NT.clone()
            rem_node_mask_NT[my_node] = False
            s1_tok_in_gpu = rem_node_mask_NT.sum(dim=1)  # [N], 0 at my_node

            rm_rem_NTGE = rm_NTGE.clone()
            rm_rem_NTGE[my_node] = False
            s1_p_in_gpu = rm_rem_NTGE.sum(dim=(1, 2, 3))  # [N], 0 at my_node

            s1_meta_in = torch.stack([s1_tok_in_gpu, s1_p_in_gpu], dim=1).contiguous()
            s1_meta_out = torch.empty_like(s1_meta_in)
            dist.all_to_all_single(s1_meta_out, s1_meta_in, group=self.h.rail_group)

            loc_counts = torch.stack([loc_tok_mask.sum(), rm_loc.sum()])  # [2]
            s1_cpu = torch.cat([s1_meta_in.ravel(), s1_meta_out.ravel(), loc_counts]).cpu().tolist()
            s1_tok_in = s1_cpu[0 : 2 * N : 2]
            s1_p_in = s1_cpu[1 : 2 * N : 2]
            s1_tok_out = s1_cpu[2 * N : 4 * N : 2]
            s1_p_out = s1_cpu[2 * N + 1 : 4 * N : 2]
            M_loc, P_loc = s1_cpu[4 * N], s1_cpu[4 * N + 1]
            M_rem_send = sum(s1_tok_in)
            P_rem_send = sum(s1_p_in)

            # Local-node tokens (zero sync)
            loc_tok_idx = _nonzero_known_count(loc_tok_mask, M_loc)
            loc_p_flat = _nonzero_known_count(rm_loc.reshape(-1), P_loc)
            x_loc = x.index_select(0, loc_tok_idx)
            mask_loc = rm_loc.index_select(0, loc_tok_idx)
            p_loc = probs_NTGE[my_node].reshape(-1).index_select(0, loc_p_flat)

            # Remote-node tokens (zero sync)
            rem_nt_flat = _nonzero_known_count(rem_node_mask_NT.reshape(-1), M_rem_send)
            rem_tok_idx = rem_nt_flat % T
            rem_p_flat = _nonzero_known_count(rm_rem_NTGE.reshape(-1), P_rem_send)
            x_rem_send = x.index_select(0, rem_tok_idx)
            mask_rem_send = rm_rem_NTGE.reshape(N * T, E_node).index_select(0, rem_nt_flat)
            mask_rem_packed = pack_bool_mask(mask_rem_send, self.s1_mask_bytes)
            p_rem_send = probs_NTGE.reshape(-1).index_select(0, rem_p_flat)

            # Build [T, N] gather-reduce table for final combine over [y_loc, y_rem_recv]
            s1_rev_NT = torch.full((N * T,), -1, dtype=torch.int32, device=device)
            if M_loc > 0:
                s1_rev_NT.scatter_(
                    0,
                    my_node * T + loc_tok_idx,
                    torch.arange(M_loc, dtype=torch.int32, device=device),
                )
            if M_rem_send > 0:
                s1_rev_NT.scatter_(
                    0,
                    rem_nt_flat,
                    torch.arange(M_loc, M_loc + M_rem_send, dtype=torch.int32, device=device),
                )
            s1_reduce_table = s1_rev_NT.view(N, T).transpose(0, 1).contiguous()  # [T, N]
            s1_all_tok_idx = torch.cat([loc_tok_idx, rem_tok_idx], dim=0)

            # Native aligned Slingshot all-to-all (pipelined async with mask & probs)
            x_rem_recv, p_rem_recv, mask_rem_recv_packed = _AllToAllSingleWithMeta.apply(
                x_rem_send,
                p_rem_send,
                mask_rem_packed,
                s1_tok_out,
                s1_tok_in,
                s1_p_out,
                s1_p_in,
                self.h.rail_group,
                self.fp8_dispatch,
            )
            mask_rem_recv = unpack_bool_mask(mask_rem_recv_packed, E_node).view(-1, G, E_loc)

            x_s1 = torch.cat([x_loc, x_rem_recv], dim=0)
            mask_s1 = torch.cat([mask_loc, mask_rem_recv], dim=0)
            p_s1 = torch.cat([p_loc, p_rem_recv], dim=0)
            s1_rem_sent = M_rem_send
            s1_rem_recv = sum(s1_tok_out)
            s1_p_rem_sent = P_rem_send
        else:
            loc_counts = torch.stack([loc_tok_mask.sum(), rm_loc.sum()]).cpu().tolist()
            M_loc, P_loc = loc_counts[0], loc_counts[1]
            loc_tok_idx = _nonzero_known_count(loc_tok_mask, M_loc)
            loc_p_flat = _nonzero_known_count(rm_loc.reshape(-1), P_loc)
            x_s1 = x.index_select(0, loc_tok_idx)
            mask_s1 = rm_loc.index_select(0, loc_tok_idx)
            p_s1 = probs_NTGE[my_node].reshape(-1).index_select(0, loc_p_flat)
            s1_rev = torch.full((T,), -1, dtype=torch.int32, device=device)
            if M_loc > 0:
                s1_rev.scatter_(0, loc_tok_idx, torch.arange(M_loc, dtype=torch.int32, device=device))
            s1_reduce_table = s1_rev.view(T, 1)
            s1_all_tok_idx = loc_tok_idx
            s1_tok_in = s1_tok_out = [0]
            s1_rem_sent = s1_rem_recv = s1_p_rem_sent = 0

        M_s1 = x_s1.shape[0]

        # ---- Stage 2: Intra-node NVLink (node_group), dedup per local GPU, 1 sync total ----
        if G > 1:
            mask_s1_T = mask_s1.transpose(0, 1).contiguous()  # [G, M_s1, E_loc]
            gpu_mask_T = mask_s1_T.any(dim=2)  # [G, M_s1]
            s2_tok_in_gpu = gpu_mask_T.sum(dim=1)  # [G]
            s2_p_in_gpu = mask_s1_T.sum(dim=(1, 2))  # [G]

            s2_meta_in = torch.stack([s2_tok_in_gpu, s2_p_in_gpu], dim=1).contiguous()
            s2_meta_out = torch.empty_like(s2_meta_in)
            dist.all_to_all_single(s2_meta_out, s2_meta_in, group=self.h.node_group)
            s2_cpu = torch.cat([s2_meta_in.ravel(), s2_meta_out.ravel()]).cpu().tolist()
            s2_tok_in = s2_cpu[0 : 2 * G : 2]
            s2_p_in = s2_cpu[1 : 2 * G : 2]
            s2_tok_out = s2_cpu[2 * G : 4 * G : 2]
            s2_p_out = s2_cpu[2 * G + 1 : 4 * G : 2]
            M_s2_send = sum(s2_tok_in)
            P_s1 = sum(s2_p_in)
            M_exp = sum(s2_p_out)

            # Zero-sync gather for NVLink dispatch
            s2_gm_flat = _nonzero_known_count(gpu_mask_T.reshape(-1), M_s2_send)
            s2_src_u_idx = s2_gm_flat % M_s1 if M_s1 > 0 else torch.empty((0,), dtype=torch.long, device=device)
            x_s2_send = x_s1.index_select(0, s2_src_u_idx)
            mask_s2_send = mask_s1_T.reshape(G * M_s1, E_loc).index_select(0, s2_gm_flat)
            mask_s2_packed = pack_bool_mask(mask_s2_send, self.s2_mask_bytes)

            # Build [M_s1, G] gather-reduce table for Stage 2 combine (zero sync)
            s2_rev_GM = torch.full((G * M_s1,), -1, dtype=torch.int32, device=device)
            if M_s2_send > 0:
                s2_rev_GM.scatter_(
                    0, s2_gm_flat, torch.arange(M_s2_send, dtype=torch.int32, device=device)
                )
            s2_reduce_table = s2_rev_GM.view(G, M_s1).transpose(0, 1).contiguous()  # [M_s1, G]

            # Zero-sync reorder p_s1 from (u, g, e) to (g, u, e)
            if P_s1 > 0:
                s1_p_flat = _nonzero_known_count(mask_s1.reshape(-1), P_s1)
                idx_grid = torch.empty((M_s1 * G * E_loc,), dtype=torch.long, device=device)
                idx_grid.scatter_(0, s1_p_flat, torch.arange(P_s1, device=device))
                s1_p_T_flat = _nonzero_known_count(mask_s1_T.reshape(-1), P_s1)
                p_s1_to_s2_perm = (
                    idx_grid.view(M_s1, G, E_loc)
                    .transpose(0, 1)
                    .reshape(-1)
                    .index_select(0, s1_p_T_flat)
                )
                p_s2_send = p_s1.index_select(0, p_s1_to_s2_perm)
            else:
                p_s2_send = p_s1

            # Native aligned NVLink all-to-all (always BF16/FP32)
            x_s2_recv, p_s2_recv, mask_s2_recv_packed = _AllToAllSingleWithMeta.apply(
                x_s2_send,
                p_s2_send,
                mask_s2_packed,
                s2_tok_out,
                s2_tok_in,
                s2_p_out,
                s2_p_in,
                self.h.node_group,
                False,
            )
            mask_s2_recv = unpack_bool_mask(mask_s2_recv_packed, E_loc)
            s2_rem_sent = sum(s2_tok_in[l] for l in range(G) if l != self.h.local_rank)
            s2_rem_recv = sum(s2_tok_out[l] for l in range(G) if l != self.h.local_rank)
            s2_p_rem_sent = sum(s2_p_in[l] for l in range(G) if l != self.h.local_rank)
        else:
            s2_src_u_idx = None
            s2_reduce_table = None
            s2_tok_in = s2_tok_out = [M_s1]
            x_s2_recv = x_s1
            mask_s2_recv = mask_s1.squeeze(1)
            p_s2_recv = p_s1
            M_exp = p_s2_recv.numel()
            s2_rem_sent = s2_rem_recv = s2_p_rem_sent = 0

        M_s2_recv = x_s2_recv.shape[0]

        # ---- Stage 3: Intra-GPU HBM expand to per-expert contiguous layout (ZERO syncs!) ----
        mask_s2_T = mask_s2_recv.transpose(0, 1).contiguous()  # [E_loc, M_s2_recv]
        tokens_per_expert = mask_s2_T.sum(dim=1)  # [E_loc]
        s3_flat = _nonzero_known_count(mask_s2_T.reshape(-1), M_exp)
        s3_src_v_idx = (
            s3_flat % M_s2_recv if M_s2_recv > 0 else torch.empty((0,), dtype=torch.long, device=device)
        )
        x_expert = x_s2_recv.index_select(0, s3_src_v_idx)

        # Build [M_s2_recv, E_loc] gather-reduce table for Stage 1 combine (zero sync)
        s3_rev_EM = torch.full((E_loc * M_s2_recv,), -1, dtype=torch.int32, device=device)
        if M_exp > 0:
            s3_rev_EM.scatter_(0, s3_flat, torch.arange(M_exp, dtype=torch.int32, device=device))
        s3_reduce_table = s3_rev_EM.view(E_loc, M_s2_recv).transpose(0, 1).contiguous()

        if M_exp > 0:
            s2_p_flat = _nonzero_known_count(mask_s2_recv.reshape(-1), M_exp)
            idx_grid2 = torch.empty((M_s2_recv * E_loc,), dtype=torch.long, device=device)
            idx_grid2.scatter_(0, s2_p_flat, torch.arange(M_exp, device=device))
            p_s2_to_s3_perm = (
                idx_grid2.view(M_s2_recv, E_loc)
                .transpose(0, 1)
                .reshape(-1)
                .index_select(0, s3_flat)
            )
            p_expert = p_s2_recv.index_select(0, p_s2_to_s3_perm)
        else:
            p_expert = p_s2_recv

        self._state = (
            M_loc,
            s1_tok_in,
            s1_tok_out,
            s1_reduce_table,
            s1_all_tok_idx,
            s2_tok_in,
            s2_tok_out,
            s2_reduce_table,
            s2_src_u_idx,
            s3_reduce_table,
            s3_src_v_idx,
        )

        # Traffic accounting
        elem_b = x.element_size()
        prob_b = probs.element_size()
        s1_row_b = (H + 4 + self.s1_mask_bytes) if self.fp8_dispatch else (H * elem_b + self.s1_mask_bytes)
        s2_row_b = H * elem_b + self.s2_mask_bytes
        self.last_stats = DispatchStats(
            slingshot_dispatch_bytes=s1_rem_sent * s1_row_b + s1_p_rem_sent * prob_b,
            slingshot_combine_bytes=s1_rem_recv * (H * elem_b),
            nvlink_dispatch_bytes=s2_rem_sent * s2_row_b + s2_p_rem_sent * prob_b,
            nvlink_combine_bytes=s2_rem_recv * (H * elem_b),
            s1_remote_tokens_sent=s1_rem_sent,
            s2_remote_tokens_sent=s2_rem_sent,
        )
        return x_expert, tokens_per_expert, p_expert

    def combine(self, y_expert: torch.Tensor) -> torch.Tensor:
        (
            M_loc,
            s1_tok_in,
            s1_tok_out,
            s1_reduce_table,
            s1_all_tok_idx,
            s2_tok_in,
            s2_tok_out,
            s2_reduce_table,
            s2_src_u_idx,
            s3_reduce_table,
            s3_src_v_idx,
        ) = self._state

        # Stage 1 (Intra-GPU HBM): atomic-free reduction per unique (token, relay_gpu)
        y_s2_send = _TableGatherReduce.apply(y_expert, s3_reduce_table, s3_src_v_idx)

        # Stage 2 (Intra-node NVLink): return to relay GPU and reduce per (token, origin_gpu)
        if self.h.gpus_per_node > 1:
            y_s2_recv = _AllToAllSingle.apply(
                y_s2_send, s2_tok_in, s2_tok_out, self.h.node_group
            )
            y_s1 = _TableGatherReduce.apply(y_s2_recv, s2_reduce_table, s2_src_u_idx)
        else:
            y_s1 = y_s2_send

        # Stage 3 (Inter-node Slingshot): return <=1 combined vector per (token, remote_node)
        y_loc = y_s1[:M_loc]
        if self.h.num_nodes > 1:
            y_rem_send = y_s1[M_loc:]
            y_rem_recv = _AllToAllSingle.apply(
                y_rem_send, s1_tok_in, s1_tok_out, self.h.rail_group
            )
            y_all = torch.cat([y_loc, y_rem_recv], dim=0)
        else:
            y_all = y_loc

        return _TableGatherReduce.apply(y_all, s1_reduce_table, s1_all_tok_idx)


def make_routing(
    T: int,
    E: int,
    k: int,
    num_nodes: int,
    group_topk: Optional[int],
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate uniform random routing (matching Megatron --moe-router-force-load-balancing),
    supporting both unrestricted top-k and Megatron's exact group_limited_topk.
    """
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    logits = torch.randn((T, E), generator=gen, device=device, dtype=torch.float32)
    scores = torch.softmax(logits, dim=-1)

    if group_topk is None:
        top_probs, top_idx = torch.topk(scores, k=k, dim=-1)
    else:
        num_groups = num_nodes
        group_scores = (
            scores.view(T, num_groups, -1).topk(k // group_topk, dim=-1)[0].sum(dim=-1)
        )
        group_idx = torch.topk(group_scores, k=group_topk, dim=-1, sorted=False)[1]
        group_mask = torch.zeros_like(group_scores).scatter_(1, group_idx, 1.0)
        score_mask = (
            group_mask.unsqueeze(-1).expand(T, num_groups, E // num_groups).reshape(T, E).bool()
        )
        masked_scores = scores.masked_fill(~score_mask, float("-inf"))
        top_probs, top_idx = torch.topk(masked_scores, k=k, dim=-1)

    top_probs = top_probs / top_probs.sum(dim=-1, keepdim=True)
    routing_map = torch.zeros((T, E), dtype=torch.bool, device=device)
    routing_map.scatter_(1, top_idx, True)
    probs = torch.zeros((T, E), dtype=dtype, device=device)
    probs.scatter_(1, top_idx, top_probs.to(dtype))
    return routing_map, probs
