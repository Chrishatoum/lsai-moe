# LEVER is a comma-separated list, e.g. "grouped_gemm,fusion,fp8"; "baseline" adds nothing.
LEVER_ARGS=(--moe-token-dispatcher-type alltoall)
CDMC=1
for l in ${LEVER//,/ }; do
  case $l in
    baseline) ;;
    grouped_gemm) LEVER_ARGS+=(--moe-grouped-gemm) ;;
    fusion) LEVER_ARGS+=(--moe-permute-fusion) ;;  # --moe-router-fusion needs TE >= 2.7; container has 2.4
    overlap_a2a) LEVER_ARGS+=(--overlap-moe-expert-parallel-comm --delay-wgrad-compute); CDMC=32 ;;
    # --delay-wgrad-compute + distopt (--overlap-grad-reduce) needs TE >= 2.7; container has 2.4
    overlap_a2a_nodw) LEVER_ARGS+=(--overlap-moe-expert-parallel-comm); CDMC=32 ;;
    fp8) LEVER_ARGS+=(--fp8-format e4m3 --fp8-recipe blockwise --moe-router-padding-for-fp8) ;;
    distopt) LEVER_ARGS+=(--use-distributed-optimizer --overlap-grad-reduce --overlap-param-gather) ;;
    recompute) LEVER_ARGS+=(--recompute-granularity selective) ;;
    recompute_moe) LEVER_ARGS+=(--recompute-granularity selective --recompute-modules core_attn moe_act layernorm) ;;
    deepep) LEVER_ARGS+=(--moe-token-dispatcher-type flex --moe-enable-deepep) ;;
    grouplimit) LEVER_ARGS+=(--moe-router-num-groups ${NGROUPS:-$SLURM_NNODES} --moe-router-group-topk ${GTOPK:-1}) ;;
    *) echo "unknown lever $l"; exit 1 ;;
  esac
done
