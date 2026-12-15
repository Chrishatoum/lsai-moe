"""Correctness verification and performance benchmark for Flat vs Hierarchical MoE dispatchers."""

import os
import time
from typing import Optional

import torch
import torch.distributed as dist
import torch.nn as nn

from hier_dispatcher import (
    FlatAllToAllDispatcher,
    HierarchicalTokenDispatcher,
    ProcessGroupHierarchy,
    make_routing,
)


class LocalExperts(nn.Module):
    """Differentiable per-expert 2-layer FFN (weights per local expert) for gradient verification."""

    def __init__(self, num_local_experts: int, H: int, D: int, dtype: torch.dtype, device: torch.device):
        super().__init__()
        self.num_local_experts = num_local_experts
        self.w1 = nn.Parameter(
            torch.randn((num_local_experts, H, D), dtype=dtype, device=device) * (H ** -0.5)
        )
        self.w2 = nn.Parameter(
            torch.randn((num_local_experts, D, H), dtype=dtype, device=device) * (D ** -0.5)
        )

    def forward(
        self,
        x_expert: torch.Tensor,
        tokens_per_expert: torch.Tensor,
        p_expert: torch.Tensor,
    ) -> torch.Tensor:
        counts = tokens_per_expert.tolist()
        chunks_x = torch.split(x_expert, counts, dim=0)
        chunks_p = torch.split(p_expert, counts, dim=0)
        outs = []
        for e in range(self.num_local_experts):
            xe = chunks_x[e]
            pe = chunks_p[e].unsqueeze(-1).to(xe.dtype)
            if xe.shape[0] == 0:
                # Keep gradient graph attached to weights even with 0 tokens
                outs.append((xe @ self.w1[e]) @ self.w2[e])
            else:
                h = torch.nn.functional.silu(xe @ self.w1[e]) * pe
                outs.append(h @ self.w2[e])
        return torch.cat(outs, dim=0)


def verify_correctness(h: ProcessGroupHierarchy):
    """Verify forward & backward numerical equivalence of Flat vs Hierarchical dispatchers."""
    device = torch.device("cuda", h.local_rank)
    rank = h.ep_rank
    T, H, D = 256, 128, 64
    E, k = 64, 8  # Ensures partial selection per GPU and per node on both 2n and 4n

    if rank == 0:
        print("=" * 95)
        print(f"CORRECTNESS VERIFICATION (nodes={h.num_nodes}, ep={h.ep_size}, T={T}, H={H}, E={E}, k={k})")
        print("=" * 95)

    for dtype_name, dtype, fp8 in [
        ("FP32 exact", torch.float32, False),
        ("BF16 exact", torch.bfloat16, False),
        ("BF16 + FP8-S1", torch.bfloat16, True),
    ]:
        for routing_name, gtopk in [("unrestricted", None), ("GTOPK=1", 1)]:
            torch.manual_seed(1000 + rank)
            x_base = torch.randn((T, H), dtype=dtype, device=device)
            routing_map, probs_base = make_routing(
                T, E, k, h.num_nodes, gtopk, device, dtype=torch.float32, seed=2000 + rank
            )
            dy = torch.randn((T, H), dtype=dtype, device=device)

            E_loc = E // h.ep_size
            torch.manual_seed(3000 + rank)
            exp_flat = LocalExperts(E_loc, H, D, dtype, device)
            exp_hier = LocalExperts(E_loc, H, D, dtype, device)
            exp_hier.load_state_dict(exp_flat.state_dict())

            # Flat forward + backward
            x_f = x_base.clone().detach().requires_grad_(True)
            p_f = probs_base.clone().detach().requires_grad_(True)
            flat = FlatAllToAllDispatcher(h, E)
            xf_e, tpe_f, pf_e = flat.dispatch(x_f, routing_map, p_f)
            yf_e = exp_flat(xf_e, tpe_f, pf_e)
            y_f = flat.combine(yf_e)
            (y_f * dy).sum().backward()

            # Hierarchical forward + backward
            x_h = x_base.clone().detach().requires_grad_(True)
            p_h = probs_base.clone().detach().requires_grad_(True)
            hier = HierarchicalTokenDispatcher(h, E, fp8_dispatch=fp8)
            xh_e, tpe_h, ph_e = hier.dispatch(x_h, routing_map, p_h)
            yh_e = exp_hier(xh_e, tpe_h, ph_e)
            y_h = hier.combine(yh_e)
            (y_h * dy).sum().backward()

            # Compute global max abs diff and cosine similarity across all ranks
            def metrics(a, b):
                af, bf = a.detach().float(), b.detach().float()
                max_abs = (af - bf).abs().max()
                rel = (af - bf).norm() / bf.norm().clamp(min=1e-12)
                dist.all_reduce(max_abs, op=dist.ReduceOp.MAX)
                dist.all_reduce(rel, op=dist.ReduceOp.MAX)
                return max_abs.item(), rel.item()

            tpe_match = torch.equal(tpe_f, tpe_h)
            y_abs, y_rel = metrics(y_h, y_f)
            dx_abs, dx_rel = metrics(x_h.grad, x_f.grad)
            dp_abs, dp_rel = metrics(p_h.grad, p_f.grad)
            dw1_abs, dw1_rel = metrics(exp_hier.w1.grad, exp_flat.w1.grad)
            dw2_abs, dw2_rel = metrics(exp_hier.w2.grad, exp_flat.w2.grad)

            if rank == 0:
                print(
                    f"[{dtype_name:13s} | {routing_name:12s}] tpe_eq={str(tpe_match):5s} "
                    f"y(abs={y_abs:.2e},rel={y_rel:.2e}) "
                    f"dx(abs={dx_abs:.2e},rel={dx_rel:.2e}) "
                    f"dp(abs={dp_abs:.2e},rel={dp_rel:.2e}) "
                    f"dw1(rel={dw1_rel:.2e}) dw2(rel={dw2_rel:.2e})",
                    flush=True,
                )

            if dtype == torch.float32 and not fp8:
                assert tpe_match, "tokens_per_expert mismatch!"
                assert y_abs < 1e-4, f"FP32 forward mismatch: {y_abs}"
                assert dx_abs < 1e-4, f"FP32 dx mismatch: {dx_abs}"
                assert dp_abs < 1e-4, f"FP32 dp mismatch: {dp_abs}"
                assert dw1_abs < 1e-4, f"FP32 dw1 mismatch: {dw1_abs}"
                assert dw2_abs < 1e-4, f"FP32 dw2 mismatch: {dw2_abs}"


def bench_one(
    dispatcher,
    x: torch.Tensor,
    routing_map: torch.Tensor,
    probs: torch.Tensor,
    dy: torch.Tensor,
    warmup: int = 10,
    iters: int = 30,
):
    """Benchmark fwd-only (dispatch, combine, total) and full fwd+bwd (with lightweight scaling)."""
    # 1) Forward-only timing (dispatch & combine separated via CUDA events, median over iters)
    with torch.no_grad():
        for _ in range(warmup):
            xe, _, pe = dispatcher.dispatch(x, routing_map, probs)
            ye = xe * pe.unsqueeze(-1).to(xe.dtype)
            _ = dispatcher.combine(ye)
        torch.cuda.synchronize()
        dist.barrier()

        ev_start = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        ev_mid = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        ev_end = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]

        for i in range(iters):
            ev_start[i].record()
            xe, _, pe = dispatcher.dispatch(x, routing_map, probs)
            ev_mid[i].record()
            ye = xe * pe.unsqueeze(-1).to(xe.dtype)
            _ = dispatcher.combine(ye)
            ev_end[i].record()
        torch.cuda.synchronize()

        disp_list = sorted(ev_start[i].elapsed_time(ev_mid[i]) for i in range(iters))
        comb_list = sorted(ev_mid[i].elapsed_time(ev_end[i]) for i in range(iters))
        fwd_list = sorted(ev_start[i].elapsed_time(ev_end[i]) for i in range(iters))
        disp_ms = disp_list[iters // 2]
        comb_ms = comb_list[iters // 2]
        wall_fwd_ms = fwd_list[iters // 2]

    # Capture traffic stats from last forward call
    stats = dispatcher.last_stats
    stat_vec = torch.tensor(
        [
            stats.slingshot_dispatch_bytes,
            stats.slingshot_combine_bytes,
            stats.nvlink_dispatch_bytes,
            stats.nvlink_combine_bytes,
        ],
        dtype=torch.float64,
        device=x.device,
    )
    dist.all_reduce(stat_vec, op=dist.ReduceOp.AVG)
    ss_disp_mb = stat_vec[0].item() / (1024 ** 2)
    ss_comb_mb = stat_vec[1].item() / (1024 ** 2)
    nv_disp_mb = stat_vec[2].item() / (1024 ** 2)

    # 2) Full forward + backward timing (dispatch + prob-scale + combine + backward, median)
    for _ in range(warmup):
        x_in = x.detach().requires_grad_(True)
        p_in = probs.detach().requires_grad_(True)
        xe, _, pe = dispatcher.dispatch(x_in, routing_map, p_in)
        ye = xe * pe.unsqueeze(-1).to(xe.dtype)
        y = dispatcher.combine(ye)
        y.backward(dy)
    torch.cuda.synchronize()
    dist.barrier()

    ev_fb0 = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ev_fb1 = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        x_in = x.detach().requires_grad_(True)
        p_in = probs.detach().requires_grad_(True)
        ev_fb0[i].record()
        xe, _, pe = dispatcher.dispatch(x_in, routing_map, p_in)
        ye = xe * pe.unsqueeze(-1).to(xe.dtype)
        y = dispatcher.combine(ye)
        y.backward(dy)
        ev_fb1[i].record()
    torch.cuda.synchronize()
    fb_list = sorted(ev_fb0[i].elapsed_time(ev_fb1[i]) for i in range(iters))
    wall_fwdbwd_ms = fb_list[iters // 2]

    # Max across ranks for conservative synchronized latency
    t_vec = torch.tensor([disp_ms, comb_ms, wall_fwd_ms, wall_fwdbwd_ms], device=x.device)
    dist.all_reduce(t_vec, op=dist.ReduceOp.MAX)
    return (
        t_vec[0].item(),
        t_vec[1].item(),
        t_vec[2].item(),
        t_vec[3].item(),
        ss_disp_mb,
        ss_comb_mb,
        nv_disp_mb,
    )


def run_benchmarks(h: ProcessGroupHierarchy):
    device = torch.device("cuda", h.local_rank)
    rank = h.ep_rank
    T, H = 4096, 2048

    models = [
        ("g4", 32, 4),
        ("g8", 64, 8),
        ("g16", 128, 16),
    ]
    routings = [
        ("unrestricted", None),
        ("GTOPK=1", 1),
    ]

    torch.manual_seed(1234 + rank)
    x = torch.randn((T, H), dtype=torch.bfloat16, device=device)
    dy = torch.randn((T, H), dtype=torch.bfloat16, device=device)

    if rank == 0:
        print("\n" + "=" * 120)
        print(
            f"PERFORMANCE BENCHMARK (nodes={h.num_nodes}, ep={h.ep_size}, T={T}, H={H}, BF16)"
        )
        print("=" * 120)
        header = (
            f"{'Model':5s} {'Routing':12s} {'Dispatcher':13s} | "
            f"{'Disp(ms)':>8s} {'Comb(ms)':>8s} {'Fwd(ms)':>8s} {'F+B(ms)':>8s} | "
            f"{'SS_D(MB)':>8s} {'SS_C(MB)':>8s} {'NV_D(MB)':>8s} | "
            f"{'FwdSpd':>6s} {'F+BSpd':>6s} {'SS_Red':>6s}"
        )
        print(header)
        print("-" * len(header))

    for m_name, E, k in models:
        for r_name, gtopk in routings:
            routing_map, probs = make_routing(
                T, E, k, h.num_nodes, gtopk, device, dtype=torch.float32, seed=5000 + rank
            )
            flat_disp = FlatAllToAllDispatcher(h, E)
            hier_bf16 = HierarchicalTokenDispatcher(h, E, fp8_dispatch=False)
            hier_fp8 = HierarchicalTokenDispatcher(h, E, fp8_dispatch=True)

            base_fwd = base_fwdbwd = base_ss = None
            for d_name, disp in [
                ("Flat-BF16", flat_disp),
                ("Hier-BF16", hier_bf16),
                ("Hier-FP8-S1", hier_fp8),
            ]:
                disp_ms, comb_ms, fwd_ms, fwdbwd_ms, ss_d, ss_c, nv_d = bench_one(
                    disp, x, routing_map, probs, dy
                )
                ss_tot = ss_d + ss_c
                if d_name == "Flat-BF16":
                    base_fwd, base_fwdbwd, base_ss = fwd_ms, fwdbwd_ms, ss_tot
                fwd_spd = base_fwd / fwd_ms
                fb_spd = base_fwdbwd / fwdbwd_ms
                ss_red = base_ss / max(ss_tot, 1e-9)

                if rank == 0:
                    print(
                        f"{m_name:5s} {r_name:12s} {d_name:13s} | "
                        f"{disp_ms:8.3f} {comb_ms:8.3f} {fwd_ms:8.3f} {fwdbwd_ms:8.3f} | "
                        f"{ss_d:8.2f} {ss_c:8.2f} {nv_d:8.2f} | "
                        f"{fwd_spd:5.2f}x {fb_spd:5.2f}x {ss_red:5.2f}x",
                        flush=True,
                    )
            if rank == 0:
                print("-" * 120, flush=True)


def main():
    rank = int(os.environ["SLURM_PROCID"])
    world = int(os.environ["SLURM_NTASKS"])
    local_rank = int(os.environ["SLURM_LOCALID"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", rank=rank, world_size=world)

    h = ProcessGroupHierarchy(gpus_per_node=4)
    verify_correctness(h)
    run_benchmarks(h)

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
