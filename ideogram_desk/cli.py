import argparse
import json
from .pipeline import QuantProfile, build_inference_plan


def main() -> int:
    ap = argparse.ArgumentParser(description="Ideogram 4.6 Dev local desktop profiler")
    ap.add_argument("--quant", choices=["bf16", "fp8", "nf4"], default="fp8")
    ap.add_argument("--vram-gb", type=int, default=24)
    ap.add_argument("--edit-steps", type=int, default=24)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    plan = build_inference_plan(
        QuantProfile(
            quant=args.quant,
            vram_gb=args.vram_gb,
            edit_steps=args.edit_steps,
        )
    )
    print(json.dumps(plan, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
