# Microbenchmark: int8 weight-only (torchao 0.16 v1 vs v2) under per-module
# torch.compile on A10G, mimicking cosmos-framework's per-block compile
# (fullgraph=True, dynamic=True, quantize_ after compile-wrap).
# Small footprint (<1 GiB) -- box is shared, do not disturb other jobs.
import argparse
import time

import torch
import torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--variant", required=True,
               choices=["bf16_eager", "bf16_c", "v2_eager", "v2_c_dyn", "v2_c_static",
                        "v2_c_dyn_ma", "v1_c_dyn", "v1_c_dyn_fuse", "v2_c_dyn_fuse",
                        "v2_q_then_c_dyn", "v1_q_then_c_dyn", "v2_q_then_c_dyn_ma",
                        "v1_q_then_c_dyn_ma", "v2_c_dyn_nopat", "v2_c_dyn_ma_nopat",
                        "w8a8_c_dyn", "w8a8_c_dyn_fuse"])
p.add_argument("--M", type=int, default=12288)
p.add_argument("--K", type=int, default=2048)
args = p.parse_args()

torch.manual_seed(0)
M, K = args.M, args.K
dev = "cuda"


class Block(torch.nn.Module):
    """FFN-ish block: two linears + gelu, like one DiT MLP."""

    def __init__(self):
        super().__init__()
        self.l1 = torch.nn.Linear(K, 4 * K, bias=True, dtype=torch.bfloat16)
        self.l2 = torch.nn.Linear(4 * K, K, bias=True, dtype=torch.bfloat16)

    def forward(self, x):
        return self.l2(F.gelu(self.l1(x)))


def bench(fn, iters=30, warmup=8):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e3


m = Block().to(dev)
x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)

variant = args.variant

if variant.startswith(("v1", "v2", "w8a8")):
    from torchao.quantization import Int8WeightOnlyConfig, quantize_
    version = 1 if variant.startswith("v1") else 2
    if "fuse" in variant:
        torch._inductor.config.force_fuse_int_mm_with_mul = True
        torch._inductor.config.coordinate_descent_tuning = True
    if "nopat" in variant:
        # disable the inductor woq pattern -> falls back to unfused dequant+mm
        torch._inductor.config.pattern_matcher = False

if variant == "bf16_eager":
    pass
elif variant == "bf16_c":
    m = torch.compile(m, fullgraph=True, dynamic=True)
elif variant == "v2_eager":
    quantize_(m, Int8WeightOnlyConfig(version=2, set_inductor_config=False))
elif variant in ("v2_c_dyn", "v1_c_dyn", "v1_c_dyn_fuse", "v2_c_dyn_fuse"):
    # mimic cosmos order: compile-wrap FIRST, then quantize_
    m = torch.compile(m, fullgraph=True, dynamic=True)
    quantize_(m, Int8WeightOnlyConfig(version=version, set_inductor_config=False))
elif variant == "v2_c_static":
    m = torch.compile(m, fullgraph=True, dynamic=False)
    quantize_(m, Int8WeightOnlyConfig(version=2, set_inductor_config=False))
elif variant == "v2_c_dyn_ma":
    m = torch.compile(m, fullgraph=True, dynamic=True, mode="max-autotune")
    quantize_(m, Int8WeightOnlyConfig(version=2, set_inductor_config=False))
elif variant in ("v2_q_then_c_dyn", "v1_q_then_c_dyn"):
    # reverse order: quantize FIRST, then compile
    quantize_(m, Int8WeightOnlyConfig(version=version, set_inductor_config=False))
    m = torch.compile(m, fullgraph=True, dynamic=True)
elif variant in ("v2_q_then_c_dyn_ma", "v1_q_then_c_dyn_ma"):
    quantize_(m, Int8WeightOnlyConfig(version=version, set_inductor_config=False))
    m = torch.compile(m, fullgraph=True, dynamic=True, mode="max-autotune")
elif variant == "v2_c_dyn_nopat":
    m = torch.compile(m, fullgraph=True, dynamic=True)
    quantize_(m, Int8WeightOnlyConfig(version=2, set_inductor_config=False))
elif variant == "v2_c_dyn_ma_nopat":
    m = torch.compile(m, fullgraph=True, dynamic=True, mode="max-autotune")
    quantize_(m, Int8WeightOnlyConfig(version=2, set_inductor_config=False))
elif variant in ("w8a8_c_dyn", "w8a8_c_dyn_fuse"):
    from torchao.quantization import Int8DynamicActivationInt8WeightConfig
    m = torch.compile(m, fullgraph=True, dynamic=True)
    quantize_(m, Int8DynamicActivationInt8WeightConfig(version=2,
                                                       set_inductor_config=False))

with torch.inference_mode():
    ms = bench(lambda: m(x))
alloc = torch.cuda.max_memory_allocated() / 2**20
print(f"RESULT {variant} M={M} K={K}: {ms:.3f} ms/iter  peak={alloc:.0f} MiB")
