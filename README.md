# ideogram-4-6-dev-free-desktop

Local desktop launcher and **ComfyUI** workflow planner for **Ideogram 4.6 Dev** (`9.3B` flow-matching transformer open weights)—supporting multi-turn natural-language image edits, typographic layout control, reference-image conditioning, and `FP8`/`NF4` quantization sizing for `24 GB` GPUs.

<p align="center">
<img width="282" height="179" alt="image" src="https://github.com/user-attachments/assets/3ffd5a1b-ab51-4c4d-ac61-9f68394c45c7" />
<img width="394" height="128" alt="image" src="https://github.com/user-attachments/assets/006c2ecf-e90c-4ec6-b88d-3a6fb93754c6" />


## Local Flow-Matching Inference (Python)

- **VRAM & Quantization Planner (`ideogram_desk/pipeline.py`)** — estimates transformer, text encoder, and VAE footprint across `bf16`, `fp8_e4m3fn`, and `nf4` modes before launching a ComfyUI worker.
- **Edit Turn Schema (`ideogram_desk/cli.py`)** — builds reproducible edit job payloads with aspect ratios, seed locking, and strict multi-turn reference tracking.

```bash
python -m ideogram_desk.cli --quant fp8 --vram-gb 24 --edit-steps 24 --json
```

<img width="362" height="138" alt="image" src="https://github.com/user-attachments/assets/ab9e63dd-9b30-428e-873c-0b6e027772fb" />

<img width="632" height="316" alt="image" src="https://github.com/user-attachments/assets/58aa651c-1f38-4c4a-8945-1206a865e2e5" />


## FP8 & NF4 Quantization Matrix

| Precision Mode | Weight Footprint | Target VRAM | Recommended Batch |
| --- | --- | --- | --- |
| `nf4` | `~6.1 GB` | `16 GB – 24 GB` | `1` image per turn |
| `fp8_e4m3fn` | `~9.8 GB` | `24 GB+` | `1–2` images per turn |
| `bf16` | `~18.6 GB` | `32 GB – 48 GB` | `2–4` images per turn |

<p align="center">
<img width="764" height="401" alt="image" src="https://github.com/user-attachments/assets/21643629-1a9f-4f29-bbfa-a76eec8dfc73" />

