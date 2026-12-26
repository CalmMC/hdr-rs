# Model files

The program runs without them, but then it cannot find objects, so the object clean-ups, per-object sliders and
outlining are off. They are not part of this repository; download them yourself and accept their licences.

```
models/
  room-segmenter/
    config.json
    model.safetensors
  mask-tracer/
    mobile_sam-tiny-vitt.safetensors
```

In PowerShell, from the top of the repository:

```powershell
mkdir models\room-segmenter, models\mask-tracer
$seg = "https://huggingface.co/nvidia/segformer-b2-finetuned-ade-512-512/resolve"
curl.exe -L -o models\room-segmenter\config.json "$seg/main/config.json"
curl.exe -L -o models\room-segmenter\model.safetensors "$seg/refs%2Fpr%2F2/model.safetensors"
curl.exe -L -o models\mask-tracer\mobile_sam-tiny-vitt.safetensors https://huggingface.co/lmz/candle-sam/resolve/main/mobile_sam-tiny-vitt.safetensors
```

| File | Size in bytes |
|---|---|
| `room-segmenter/model.safetensors` | 109,899,280 |
| `room-segmenter/config.json` | 6,885 |
| `mask-tracer/mobile_sam-tiny-vitt.safetensors` | 40,613,024 |

The safetensors copy of the room model is a conversion proposed on the model's page (pull request 2) and not yet
merged there.

## Licences

- **Room model (SegFormer-B2):** NVIDIA's licence allows research and evaluation only, **not commercial use**.
  Making photos for a property listing you earn from is likely commercial use. Read
  [the licence](https://github.com/NVlabs/SegFormer/blob/master/LICENSE) before relying on it.
- **Outline model (MobileSAM):** Apache-2.0.
