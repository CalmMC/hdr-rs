# hdr-rs

Turns bracketed interior photos into finished real-estate pictures, automatically, on your own computer. It merges the
exposures, keeps the view through the windows, straightens the lens and the verticals, cleans colour casts, and then
lets you adjust the whole photo or single objects. Nothing is uploaded anywhere.

> **This project is not maintained.** I cannot develop it any further, I do not plan to enhance it or work on issues,
> and I do not have the knowledge or the resources to do so. It is shared as it is. Please fork it if you want to fix or
> improve something.

## Why I made it

Not thrilled about it, but sometimes a client lowballs you and there's no other offer on the table.

So I vibe coded this over a weekend. It's basically a mashup of free tools and models that turns bracketed interior
shots into finished photos on your own PC. It also speaks MCP, so you can connect the AI of your choice and have it help
out.

What it can do:

- Find the brackets in a folder and merge them automatically, a whole set at a time
- Keep the view through the windows
- Correct lens distortion and straighten verticals
- Clean up colour casts and light fittings
- Let you adjust the whole photo or single objects (walls, furniture and so on)
- Apply looks and LUTs
- Export full-size JPEGs, or PSDs if you want to finish in Photoshop
- Run fully on your computer, so your photos aren't uploaded by the app

If your client wants same-day turnaround and doesn't care much about HDR quality or how you balance inside and outside
exposures, this might be useful to you.

## New in 0.2.0

- **Window view from the darkest exposure.** Each exposure of a bracket is a layer of its own, with its own sliders and
  opacity, laid into the windows. A plain window pull is one click (`as shot`).
- **Less halo** on dark curtains beside bright windows. Faint streaks can remain.
- **Patch smoothing** on stained walls and ceilings, and sofa repair.
- **Single photos** (phone pictures, JPEGs without EXIF) are processed too.
- **Optional, experimental: redraw balcony furniture** with a local image model that you download yourself (see
  [MODELS.md](MODELS.md)). The model invents what it draws, so check it against the real thing before you publish.

## Sample photos

The sample photos show it still misses a bunch of things, but you can have an AI remask and reapply adjustments, or do it
yourself. These were made with an earlier room model than the one you download now, with some adjustments by hand and by
AI, so expect your first results to differ. They are resized for this page.

![Living room with tall windows](samples/living-room-1.jpg)
![Living room with dining table](samples/living-room-2.jpg)
![Bedroom](samples/bedroom.jpg)
![Studio with bed and kitchen](samples/studio.jpg)
![Kitchen](samples/kitchen.jpg)

The photos in `samples` are not covered by the MIT licence. All rights reserved.

## Read this first: one camera, one lens, one computer

hdr-rs was made and tried on one setup only:

| | |
|---|---|
| Camera | Sony A7 III |
| Lens | Samyang AF 16mm F2.8 FE |
| Graphics card | NVIDIA GeForce RTX 2060, 6 GB |
| Processor | Intel Core i5-10300H |
| Memory | 16 GB |
| System | Windows 11 |

**We have no other cameras, lenses, graphics cards or processors to test on.** Another setup may work, or may not.
If yours does not, please fork the project and fix it there.

## What you need

- Windows 10 or 11, 64-bit.
- A processor with AVX2 (most made since about 2014).
- A graphics card with Vulkan or DirectX 12, ideally 6 GB or more.
- Memory: about 6 GB free for each 24-megapixel photo worked on at once.
- About 1.3 GB of downloads for the models, and several GB for the build tools if you do not have them.
- Photos: exposure brackets as Sony ARW or JPEG. A new bracket starts when an exposure value repeats or the aperture
  or focal length changes.
- Single photos work too (phone pictures, for example): a folder of single pictures is processed one by one. A JPEG
  with no EXIF data is accepted. There is less to recover than from brackets, above all in bright windows. HEIC is not
  read: convert it to JPEG first.

## Download

No building needed: get the zip from the [latest release](https://github.com/CalmMC/hdr-rs/releases/latest), unzip it,
run `get-models.cmd` once, then `hdr-rs.exe`. Windows may warn that the program is from an unknown publisher, because it
is not signed. To build it yourself instead, see Install.

## Install

Download or clone this folder, then double-click `setup.cmd`. It offers to install Rust and the C++ Build Tools if
they are missing, builds the program, and runs `get-models.ps1`, which shows the model licences and asks before it
downloads them.

By hand:

```powershell
cargo build --release
```
```powershell
powershell -ExecutionPolicy Bypass -File get-models.ps1
```

The program looks for `config` and `models` beside itself and in the folders above it, so it runs from
`target\release` as it is.

## Use

Double-click `target\release\hdr-rs.exe`. A page opens in your browser; it is served by the program to your computer
only. Leave the program's window open while you work.

1. **Photos:** choose the folder of originals and a folder for the results. The originals are only read.
2. **Choose sets:** every bracket found, with a thumbnail. Untick duplicates and test shots.
3. **Settings:** light fittings, PSD files, how many photos at once, and optionally the look.
4. **Process:** progress, the newest step as a picture, and a Stop button.
5. **Adjust:** every finished photo, with notes where one may need a look. Click one to change it: sliders for the
   whole photo and for single objects, outline corrections, before and after.
6. **Export:** full-size JPEGs with your adjustments, into any folder.

Work is saved as you go. The start page lists recent sets, and a `.hdrproj` file lists every set below its folder.
To open such a file by double-clicking it, choose *Open with* in Windows and point it at `hdr-rs.exe`.

In the adjusting page: click to select an object, drag a box to outline one that was missed, middle-click to zoom,
hold the right button to see the picture without your changes.

## Command line

```
hdr-rs                               the step-by-step page
hdr-rs open <folder or .hdrproj>     the page, listing that project's sets
hdr-rs <originals> <results>         process without a page
hdr-rs live <originals> <results>    only the adjusting page
hdr-rs mcp  <originals> <results>    the adjusting tools over MCP, for an AI assistant
hdr-rs project <folder>              write or update a project file
```

To have an AI assistant run a whole set, see [CONNECT_AI.md](CONNECT_AI.md).

Options for processing: `--only a,b`, `--jobs n`, `--lamps clean|original|off`, `--config dir`, `--fresh`, `--psd`,
`--draft`, `--watch`.

## Limits

This is a working tool, not a finished product.

- Windows only, and ARW or JPEG only.
- The included lens profile is for one 16 mm lens. It is used only for photos taken at 16 mm, so another 16 mm lens
  would be corrected wrongly: remove or replace `config/lens_profile.json`. Other focal lengths are left uncorrected.
- Results have been judged on a few shoots from one camera. Expect faults, mostly in mirrors, at the edges of window
  masks, in strongly tinted bathrooms and on some patterned surfaces. Look at each photo before you publish it.
- The room model is new in this version. It was compared with the earlier one on ten photos of one apartment, and
  several clean-up thresholds were tuned with the earlier one.
- Known faults, seen in full runs on test photos: a small pink appliance (a toaster) was washed out to nearly white,
  and a bathroom mirror and shower glass kept a yellow tint. Retuning the clean-ups for the new room model may help,
  but that has not been tried.
- Finding objects takes several seconds a photo, more without a capable graphics card.
- The room model was trained on pictures offered for non-commercial research only (see [MODELS.md](MODELS.md)).

## If you want to take it further

Fork it and make it yours; the MIT licence allows that. Some things it lacks: other cameras and lenses (RAW formats,
lens profiles), AMD and Intel graphics, macOS and Linux, faster object finding, and fixes for the
faults in your own rooms. Issues and pull requests here are not likely to be answered.

## Tests

```powershell
cargo test --release
```

The tests use pictures they draw themselves. Some need a graphics card.

## Credits

Written with [Claude](https://claude.com/claude-code), by Anthropic. What it stands on:

- [Candle](https://github.com/huggingface/candle) (Hugging Face) runs the models, with the shaders of this project on
  the graphics card.
- [EoMT](https://github.com/tue-mps/eomt) (TU/e) and [DINOv2](https://github.com/facebookresearch/dinov2) (Meta): the
  room model. `src/eomt.rs` is a new Rust version of the network's steps.
- [MobileSAM](https://github.com/ChaoningZhang/MobileSAM), from Meta's Segment Anything: outlining.
- [ADE20K](https://ade20k.csail.mit.edu/) (MIT CSAIL): the pictures the room model learned from.
- [rawler](https://github.com/dnglab/dnglab): reading RAW files.
- [OpenCV](https://opencv.org): several filters are written to behave as OpenCV's do.
- [ArtyomZemlyak/wall-recolor](https://github.com/ArtyomZemlyak/wall-recolor) (MIT): the idea behind repainting walls
  while keeping their light and shade. No code was taken.
- [Pico CSS](https://picocss.com): the page styling.
- [Clipabay](https://clipabay.com): the three filters in `config/styles` (CC0).

The adjusting page is laid out in the manner of Adobe Lightroom Classic and reads its preset files. It contains
nothing from Adobe and is not connected with Adobe.

Every library is listed in [THIRD_PARTY.md](THIRD_PARTY.md).

## Licence

[MIT](LICENSE) for this repository's own code. The libraries and models keep their own licences.
