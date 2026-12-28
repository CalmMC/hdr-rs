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
