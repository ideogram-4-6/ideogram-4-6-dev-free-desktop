from dataclasses import dataclass, asdict

QUANT_VRAM_GB = {
    "bf16": 21.5,
    "fp8": 12.2,
    "nf4": 8.4,
}


@dataclass(frozen=True)
class QuantProfile:
    quant: str = "fp8"
    vram_gb: int = 24
    edit_steps: int = 24
    aspect_ratio: str = "4:5"


def build_inference_plan(profile: QuantProfile) -> dict:
    if profile.quant not in QUANT_VRAM_GB:
        raise ValueError(f"Unsupported quantization mode: {profile.quant}")
    if not (8 <= profile.edit_steps <= 50):
        raise ValueError("edit_steps must be between 8 and 50")
    need = QUANT_VRAM_GB[profile.quant]
    cpu_offload = profile.vram_gb < int(need + 3)
    return {
        "model": "ideogram-ai/Ideogram-4.6-dev",
        "parameters_b": 9.3,
        "profile": asdict(profile),
        "estimated_vram_gb": need,
        "cpu_offload_required": cpu_offload,
    }
