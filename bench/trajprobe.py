"""Tier-1 quality probe: record the per-step velocity/latent trajectory.

Wraps cosmos_framework.scripts.inference like bench/memprobe.py, but also
monkeypatches UniPCSampler.forward to intercept every velocity_fn call and
record, per sampling step:
  * ||v||_2 (velocity norm)
  * the full step-0 velocity tensor and the final latent (saved to .pt)

Rationale: at step 0 the (noise, timestep) inputs are bit-identical across
runs (deterministic arch-invariant numpy noise, same seed), so the step-0
velocity difference between a bf16 run and a quantized run is the DIRECT
quantization error of one model forward — the gateable quantity. Later-step
divergence compounds through the sampler and is diagnostic only.

Usage:
  TRAJPROBE_OUT=/path/prefix python bench/trajprobe.py <inference CLI args…>
writes <prefix>.json (norms) and <prefix>.pt (step-0 velocity, final latent).

Compare two runs:
  python bench/trajprobe.py --compare <prefix_a> <prefix_b>
"""

import json
import os
import sys

import torch


def _install_probe(out_prefix: str):
    from cosmos_framework.model.generator.diffusion.samplers import unipc

    orig_forward = unipc.UniPCSampler.forward.__wrapped__  # under @torch.no_grad

    record = {"step_vnorm": [], "timesteps": []}

    @torch.no_grad()
    def forward(self, velocity_fn, noise, num_steps=35, shift=None, seed=None):
        step = [0]

        def wrapped_velocity(latent, timestep, *a, **k):
            v = velocity_fn(latent, timestep, *a, **k)
            vt = v[0] if isinstance(v, list) else v
            record["step_vnorm"].append(float(vt.float().norm().item()))
            record["timesteps"].append(float(timestep.reshape(-1)[0].item()))
            if step[0] == 0:
                torch.save(
                    {"step0_velocity": vt.detach().to(torch.float32).cpu()},
                    out_prefix + ".pt",
                )
            step[0] += 1
            return v

        latent = orig_forward(self, wrapped_velocity, noise, num_steps=num_steps, shift=shift, seed=seed)
        lt = latent[0] if isinstance(latent, list) else latent
        d = torch.load(out_prefix + ".pt")
        d["final_latent"] = lt.detach().to(torch.float32).cpu()
        torch.save(d, out_prefix + ".pt")
        with open(out_prefix + ".json", "w") as f:
            json.dump(record, f, indent=1)
        print(f"[trajprobe] wrote {out_prefix}.json/.pt ({step[0]} steps)", file=sys.stderr)
        return latent

    unipc.UniPCSampler.forward = forward


def _compare(pa: str, pb: str):
    da, db = torch.load(pa + ".pt"), torch.load(pb + ".pt")
    ja, jb = json.load(open(pa + ".json")), json.load(open(pb + ".json"))
    va, vb = da["step0_velocity"], db["step0_velocity"]
    rel = (va - vb).norm() / va.norm()
    print(f"step-0 velocity relative L2: {rel.item():.5f}  (gate: <0.02)")
    la, lb = da["final_latent"], db["final_latent"]
    lrel = (la - lb).norm() / la.norm()
    print(f"final latent relative L2:    {lrel.item():.5f}  (diagnostic only)")
    n = min(len(ja["step_vnorm"]), len(jb["step_vnorm"]))
    drift = [abs(a - b) / max(abs(a), 1e-9) for a, b in zip(ja["step_vnorm"][:n], jb["step_vnorm"][:n])]
    print("per-step |Δ||v|||/||v|| (first 10):", [round(x, 4) for x in drift[:10]])


def main():
    if len(sys.argv) >= 4 and sys.argv[1] == "--compare":
        _compare(sys.argv[2], sys.argv[3])
        return
    out_prefix = os.environ.get("TRAJPROBE_OUT")
    if not out_prefix:
        print("TRAJPROBE_OUT must be set", file=sys.stderr)
        sys.exit(2)
    _install_probe(out_prefix)
    from cosmos_framework.scripts.inference import main as cli_main

    cli_main()


if __name__ == "__main__":
    main()
