# Model files

The program runs without them, but then it cannot find objects, so the object clean-ups, per-object sliders and
outlining are off. They are not part of this repository. `get-models.ps1` downloads them after showing this, and
checks that each file is the expected one.

| File | Size | From |
|---|---|---|
| `models/room-eomt-large/model.safetensors`, `config.json` | 1.26 GB | [tue-mps/ade20k_semantic_eomt_large_512](https://huggingface.co/tue-mps/ade20k_semantic_eomt_large_512) |
| `models/mask-tracer/mobile_sam-tiny-vitt.safetensors` | 41 MB | [lmz/candle-sam](https://huggingface.co/lmz/candle-sam) |

## Licences

- **Room model (EoMT-L):** its page is marked MIT, and it builds on DINOv2 (Meta). It was trained on ADE20K, whose
  pictures are offered for **non-commercial research and education only**. Whether that reaches a model trained on
  them is not settled. This is not legal advice: decide for yourself before commercial use.
- **Outline model (MobileSAM):** Apache-2.0 at its source. The converted copy's page states no licence.

A SegFormer model in `models/room-segmenter` also works, but NVIDIA's licence for it forbids commercial use, so it is
not fetched.

## Optional image model for balcony furniture (not fetched)

Only the "redraw the balcony furniture" box uses it; everything else works without it. `get-models.ps1` does not
download it. To try it, read the licence on each file's own page, then put these in `models/flux`:

- `flux-2-klein-4b-Q4_K_M.gguf` (FLUX.2 klein 4B)
- `qwen_3_4b_unpacked_bf16.safetensors` (the Qwen3 4B text encoder as plain BF16; the runner cannot read the
  `fp4` packed file some pages offer)
- `flux2-vae.safetensors`
- `runner/sd-cli.exe` from [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) (Vulkan build)

The files are about 11 GB and a drawing takes about a minute on the RTX 2060.
