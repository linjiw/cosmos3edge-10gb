#!/usr/bin/env bash
# Fixed benchmark battery for the <10GB work.
#   bench/run_battery.sh <tag> [extra inference flags…]
# Runs t2i, i2v-256p, i2v-480p, reasoner with seed 0 into outputs/bench_<tag>/,
# recording per-mode peak memory (bench/memprobe.py) and stage timings
# (--benchmark). Refuses to start if co-tenants hold too much VRAM (peaks would
# not be comparable).
set -euo pipefail
ROOT=/home/ec2-user/work/cosmos3edge
source "$ROOT/env.sh"

TAG="${1:?usage: bench/run_battery.sh <tag> [extra flags…]}"
shift

# --- free-VRAM guard --------------------------------------------------------
# max_memory_allocated is a per-process counter, so co-tenants cannot distort
# the memory gates — they only threaten OOM (and timing). Guard on FREE VRAM.
# Timing/nvidia-smi numbers should additionally be taken from idle windows.
FREE_MIB=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
MIN_FREE_MIB="${BENCH_MIN_FREE_MIB:-16000}"
if (( FREE_MIB < MIN_FREE_MIB )); then
  echo "REFUSING to run battery: only ${FREE_MIB} MiB free (< ${MIN_FREE_MIB})." >&2
  echo "Risk of OOM mid-battery. Override with BENCH_MIN_FREE_MIB." >&2
  exit 2
fi
echo "[battery] free VRAM: ${FREE_MIB} MiB (ok)"

OUTROOT="$ROOT/outputs/bench_$TAG"
mkdir -p "$OUTROOT"
cd "$ROOT/cosmos-framework"

run_mode() {
  local name="$1"; local input="$2"; shift 2
  echo "[battery] === $name ==="
  MEMPROBE_OUT="$OUTROOT/$name.memory.json" \
  python "$ROOT/bench/memprobe.py" \
      --parallelism-preset=latency \
      -i "$input" \
      -o "$OUTROOT/$name" \
      --checkpoint-path Cosmos3-Edge \
      --no-guardrails \
      --seed 0 \
      --benchmark \
      "$@" 2>&1 | tee "$OUTROOT/$name.log" | tail -5
}

EXTRA=("$@")

# All sampler-relevant args pinned explicitly (matching the bf16_ref resolved
# values) so a framework-default change can never silently alter the battery.
# Prompt upsampling pinned off (it is the default, but it must not flip).
# shift pinned to the resolved values (i2v defaults JSON hardcodes 10.0, which
# overrides the per-resolution table — 256p is thus off-recipe vs training
# shift 3, but identical in both A/B arms; keep it frozen for comparability).
run_mode t2i        "$ROOT/t2i_edge.json"      --num-steps 50 --guidance 4.0 --shift 3.0 \
                    --prompt-upsampling False "${EXTRA[@]}"
run_mode i2v_256    "$ROOT/i2v_edge.json"      --resolution 256 --num-frames 189 \
                    --num-steps 20 --guidance 6.0 --shift 10.0 --prompt-upsampling False "${EXTRA[@]}"
run_mode i2v_480    "$ROOT/i2v_edge.json"      --resolution 480 --num-frames 189 \
                    --num-steps 50 --guidance 6.0 --shift 10.0 --prompt-upsampling False "${EXTRA[@]}"
run_mode reasoner   "$ROOT/reasoner_edge.json" "${EXTRA[@]}"

echo "[battery] done. Summary:"
python3 - "$OUTROOT" <<'EOF'
import json, sys, glob, os
for f in sorted(glob.glob(os.path.join(sys.argv[1], "*.memory.json"))):
    d = json.load(open(f))
    print(f"  {os.path.basename(f):24s} load_peak={d.get('load_peak_allocated_gib','?'):>7} "
          f"run_peak={d.get('run_peak_allocated_gib','?'):>7} reserved={d.get('run_peak_reserved_gib','?'):>7} GiB")
EOF
