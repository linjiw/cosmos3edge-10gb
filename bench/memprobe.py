"""Peak-GPU-memory probe wrapper around cosmos_framework.scripts.inference.

Runs the stock inference CLI unchanged, then (atexit) dumps CUDA memory peaks to
$MEMPROBE_OUT as JSON. Two peaks are reported when the model-load boundary can
be observed:
  * load_peak  — allocator peak up to the end of model creation (bf16
    materialization; for quantized runs this is the load transient)
  * run_peak   — allocator peak across the whole process (load + sampling)
Plus max_memory_reserved (allocator pool, closer to what nvidia-smi shows) and
the final nvidia-smi process RSS for cross-checking.

Usage: MEMPROBE_OUT=/path/mem.json python -m bench.memprobe <inference CLI args…>
(or python bench/memprobe.py …). Single-process only (our latency preset).
"""

import atexit
import json
import os
import subprocess
import sys


def _gib(x: int) -> float:
    return round(x / 2**30, 3)


_probe: dict = {"argv": sys.argv[1:]}


def _snapshot_nvidia_smi_self() -> int | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        ).stdout
        me = os.getpid()
        for line in out.strip().splitlines():
            pid, mem = line.split(",")
            if int(pid) == me:
                return int(mem)
    except Exception:
        pass
    return None


def _dump():
    out_path = os.environ.get("MEMPROBE_OUT")
    if not out_path:
        return
    try:
        import torch

        if torch.cuda.is_available():
            _probe["run_peak_allocated_gib"] = _gib(torch.cuda.max_memory_allocated())
            _probe["run_peak_reserved_gib"] = _gib(torch.cuda.max_memory_reserved())
            _probe["end_allocated_gib"] = _gib(torch.cuda.memory_allocated())
    except Exception as e:  # never break the run
        _probe["error"] = repr(e)
    smi = _snapshot_nvidia_smi_self()
    if smi is not None:
        _probe["nvidia_smi_self_mib"] = smi
    with open(out_path, "w") as f:
        json.dump(_probe, f, indent=1)
    print(f"[memprobe] wrote {out_path}: {json.dumps(_probe)[:300]}", file=sys.stderr)


def _install_load_boundary_hook():
    """Record the allocator peak at the end of model creation.

    Wraps Cosmos3OmniInference.create (classmethod on the pipeline base) so we
    can separate the load transient from the sampling peak. Best-effort: if the
    import path shifts, the probe still reports run_peak.
    """
    try:
        from cosmos_framework.inference.common import inference as _inf
        import torch

        target = _inf.Inference
        orig = target.create.__func__

        def create(cls, *a, **k):
            obj = orig(cls, *a, **k)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                _probe["load_peak_allocated_gib"] = _gib(torch.cuda.max_memory_allocated())
                _probe["load_peak_reserved_gib"] = _gib(torch.cuda.max_memory_reserved())
                _probe["post_load_allocated_gib"] = _gib(torch.cuda.memory_allocated())
                # Reset so run_peak-after-load is measurable independently.
                torch.cuda.reset_peak_memory_stats()
                _probe["peak_reset_after_load"] = True
            return obj

        target.create = classmethod(create)
    except Exception as e:
        _probe["load_hook_error"] = repr(e)


def main():
    atexit.register(_dump)
    # Import the CLI module FIRST: its module-level init_script() raises if
    # `imaginaire` was already imported via another cosmos_framework path.
    from cosmos_framework.scripts.inference import main as cli_main

    _install_load_boundary_hook()
    cli_main()


if __name__ == "__main__":
    main()
