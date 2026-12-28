# Downloads the two model files hdr-rs uses, after showing whose they are. Run it from the hdr-rs folder.
$ErrorActionPreference = 'Stop'
$root = Join-Path $PSScriptRoot 'models'

$eomt = 'https://huggingface.co/tue-mps/ade20k_semantic_eomt_large_512/resolve/aeb262f5a0bc609236d27f1277c3173ce57aeb27'
$sam = 'https://huggingface.co/lmz/candle-sam/resolve/8b4cb7c743f3b3cb8afd212a86ae15b1bbfdac97'
$files = @(
    @{ Path = 'room-eomt-large\config.json'; Url = "$eomt/config.json"; Sha = '5b11b6c2cc74bfbe1c31871e107d90cf161015818a1bc96dc4db5f1f003e55af' }
    @{ Path = 'room-eomt-large\model.safetensors'; Url = "$eomt/model.safetensors"; Sha = '715f374b2bc9f2329caa99c9c3d425dcb072f2d0751a960534b4bfd35fe5930c' }
    @{ Path = 'mask-tracer\mobile_sam-tiny-vitt.safetensors'; Url = "$sam/mobile_sam-tiny-vitt.safetensors"; Sha = '5ad43a841b57cc798e2837e251c15aa9f602868a1780d195459383d117784cf7' }
)

Write-Host @'
hdr-rs needs two model files (about 1.3 GB together):

  Room model: EoMT-L (TU/e Mobile Perception Systems), marked MIT on its page, on a DINOv2 backbone (Meta).
    https://huggingface.co/tue-mps/ade20k_semantic_eomt_large_512
    It was trained on ADE20K, whose pictures are offered for non-commercial research and education only.
    Whether that reaches a model trained on them is not settled. Decide for yourself before commercial use.

  Outline model: MobileSAM (Chaoning Zhang et al.), Apache-2.0, in a copy converted for Candle.
    https://github.com/ChaoningZhang/MobileSAM
    https://huggingface.co/lmz/candle-sam   (this page states no licence of its own)

'@
if ((Read-Host 'Download them? (y/n)') -ne 'y') { Write-Host 'Nothing downloaded.'; exit 1 }

foreach ($f in $files) {
    $to = Join-Path $root $f.Path
    if ((Test-Path $to) -and (Get-FileHash $to -Algorithm SHA256).Hash -eq $f.Sha) { Write-Host "have $($f.Path)"; continue }
    New-Item -ItemType Directory -Force (Split-Path $to) | Out-Null
    Write-Host "getting $($f.Path)"
    curl.exe -L --fail -o "$to.part" $f.Url
    if ($LASTEXITCODE -ne 0) { throw "download failed: $($f.Url)" }
    if ((Get-FileHash "$to.part" -Algorithm SHA256).Hash -ne $f.Sha) { Remove-Item "$to.part"; throw "the file that arrived is not the expected one: $($f.Path)" }
    Move-Item -Force "$to.part" $to
}
Write-Host 'Models are in place.'
