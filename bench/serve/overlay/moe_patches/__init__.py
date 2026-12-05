# vLLM general plugin: MOE_PATCHES=bal,place,fp8tp patches the named vLLM modules when they are first imported, in every server process.
import importlib
import importlib.abc
import logging
import os
import sys

log = logging.getLogger("vllm.moe_patches")  # child of the vllm logger, same handlers

# patch name -> [(module whose import triggers it, "module:function" called with that module)]
# Each hook only touches the module that was just imported, so no hook imports vLLM itself.
_FM = "vllm.model_executor.layers.fused_moe"
PATCHES = {
    "bal": [("vllm.distributed.eplb.eplb_state", "moe_patches.balancedness:apply")],
    "place": [(f"{_FM}.expert_map_manager", "moe_patches.placement:apply")],
    "fp8tp": [
        ("vllm.model_executor.layers.quantization.fp8", "moe_patches.fp8_tp:apply_method"),
        (f"{_FM}.routed_experts", "moe_patches.fp8_tp:apply_loader"),
    ],
}
_pending: dict[str, list[tuple[str, str]]] = {}  # target module -> [(patch name, hook)]
_applied: set[tuple[str, str]] = set()


def _apply(target: str, module) -> None:
    for name, hook in _pending.pop(target, []):
        if (name, hook) in _applied:
            continue
        try:
            mod, func = hook.split(":")
            getattr(importlib.import_module(mod), func)(module)
            _applied.add((name, hook))
            log.warning("MOE_PATCH applied: %s on %s (pid %d, file %s)", name, target, os.getpid(), module.__file__)
        except Exception:
            log.exception("MOE_PATCH FAILED: %s on %s", name, target)
            if os.environ.get("MOE_PATCHES_STRICT", "1") == "1":
                raise


class _PostImportFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname not in _pending:
            return None
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(fullname, path, target)
            if spec is None or spec.loader is None:
                continue
            orig_exec = spec.loader.exec_module

            def exec_module(module, _orig=orig_exec, _name=fullname):
                _orig(module)
                _apply(_name, module)

            spec.loader.exec_module = exec_module
            return spec
        return None


def register() -> None:
    names = [n for n in os.environ.get("MOE_PATCHES", "").split(",") if n]
    unknown = [n for n in names if n not in PATCHES]
    if unknown:
        raise ValueError(f"MOE_PATCHES: unknown patch {unknown}, known: {sorted(PATCHES)}")
    for name in names:
        for target, hook in PATCHES[name]:
            if (name, hook) not in _applied and (name, hook) not in _pending.setdefault(target, []):
                _pending[target].append((name, hook))
    if not any(isinstance(f, _PostImportFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _PostImportFinder())
    for target in list(_pending):
        if target in sys.modules:
            _apply(target, sys.modules[target])
