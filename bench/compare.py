"""Quality comparison between two battery runs.

  python bench/compare.py <ref_tag> <test_tag>

For each mode: PSNR + LPIPS (AlexNet) on images / per-frame video means vs the
reference outputs, plus text diff for the reasoner. Numbers are printed as a
table; interpret with care — with identical seeds, quantization deltas amplify
through the sampling trajectory, so a low PSNR means "diverged", not "bad".
LPIPS is the more meaningful perceptual signal; final judgement needs a
side-by-side look at the videos.
"""

import json
import sys
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import torch

ROOT = Path("/home/ec2-user/work/cosmos3edge/outputs")


def _load_lpips():
    import lpips

    return lpips.LPIPS(net="alex", verbose=False).eval()


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 20 * np.log10(255.0) - 10 * np.log10(mse)


@torch.no_grad()
def lpips_pair(model, a: np.ndarray, b: np.ndarray) -> float:
    def t(x):
        x = torch.from_numpy(x.astype(np.float32) / 127.5 - 1.0)
        return x.permute(2, 0, 1).unsqueeze(0)

    return float(model(t(a), t(b)).item())


def compare_media(model, ref: Path, test: Path) -> dict:
    if ref.suffix == ".mp4":
        fa = iio.imread(ref, plugin="pyav")
        fb = iio.imread(test, plugin="pyav")
        n = min(len(fa), len(fb))
        idx = list(range(0, n, max(1, n // 16)))  # ~16 sampled frames
        psnrs = [psnr(fa[i], fb[i]) for i in range(n)]
        lp = [lpips_pair(model, fa[i], fb[i]) for i in idx]
        finite = [p for p in psnrs if np.isfinite(p)]
        return {
            "frames": n,
            "identical_frames": sum(1 for p in psnrs if not np.isfinite(p)),
            "psnr_mean_finite": round(float(np.mean(finite)), 2) if finite else None,
            "psnr_min": round(float(np.min(psnrs)), 2),
            "lpips_mean": round(float(np.mean(lp)), 4),
            "lpips_max": round(float(np.max(lp)), 4),
        }
    a, b = iio.imread(ref), iio.imread(test)
    return {"psnr": round(psnr(a, b), 2), "lpips": round(lpips_pair(model, a, b), 4)}


def main():
    ref_tag, test_tag = sys.argv[1], sys.argv[2]
    ref_root, test_root = ROOT / f"bench_{ref_tag}", ROOT / f"bench_{test_tag}"
    model = _load_lpips()
    report = {}

    for mode_dir in sorted(ref_root.iterdir()):
        if not mode_dir.is_dir():
            continue
        mode = mode_dir.name
        for media in sorted(mode_dir.rglob("vision.*")):
            if media.suffix not in (".mp4", ".jpg", ".png") or "inputs" in media.parts:
                continue
            rel = media.relative_to(ref_root)
            test_media = test_root / rel
            if not test_media.exists():
                report[mode] = {"error": f"missing {test_media}"}
                continue
            report[mode] = compare_media(model, media, test_media)
        for txt in sorted(mode_dir.rglob("reasoner_text.txt")):
            rel = txt.relative_to(ref_root)
            t2 = test_root / rel
            if t2.exists():
                a, b = txt.read_text(), t2.read_text()
                report[mode] = {"exact_match": a == b, "ref_chars": len(a), "test_chars": len(b)}

    print(f"\n=== {ref_tag} (ref) vs {test_tag} ===")
    for mode, r in report.items():
        print(f"  {mode:12s} {json.dumps(r)}")
    out = test_root / f"compare_vs_{ref_tag}.json"
    out.write_text(json.dumps(report, indent=1))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
