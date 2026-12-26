# hdr-rs

Turns bracketed interior photos into finished real-estate pictures, automatically, on your own computer. It merges the
exposures, keeps the view through the windows, straightens the lens and the verticals, cleans colour casts, and then
lets you adjust the whole photo or single objects. Nothing is uploaded anywhere.

## What you need

- Windows 10 or 11, 64-bit.
- A graphics card with Vulkan or DirectX 12. Developed on an RTX 2060 with 6 GB.
- Memory: about 6 GB free for each 24-megapixel photo worked on at once. Developed with 16 GB.
- Photos: exposure brackets as Sony ARW or JPEG. A new bracket starts when an exposure value repeats or the aperture
  or focal length changes.
- To build: [Rust](https://rustup.rs) 1.90 or newer and the
  [Visual Studio C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/).

## Install

```powershell
cargo build --release
```

Then fetch the model files as described in [MODELS.md](MODELS.md). Build it on the computer that will run it: the
build is tuned to that computer's processor (see `.cargo/config.toml` to change this).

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

Options for processing: `--only a,b`, `--jobs n`, `--lamps clean|original|off`, `--config dir`, `--fresh`, `--psd`,
`--draft`, `--watch`.

## Limits

This is a working tool, not a finished product.

- Windows only, and ARW or JPEG only.
- The included lens profile is for one 16 mm lens. Other focal lengths are left uncorrected.
- Results have been judged on a few shoots from one camera. Expect faults, mostly in mirrors, at the edges of window
  masks, in strongly tinted bathrooms and on some patterned surfaces. Look at each photo before you publish it.
- The room model's licence forbids commercial use (see [MODELS.md](MODELS.md)).

## Tests

```powershell
cargo test --release
```

The tests use pictures they draw themselves. Some need a graphics card.

## Credits

Written with [Claude](https://claude.com/claude-code), by Anthropic. Built on the libraries and models listed in
[THIRD_PARTY.md](THIRD_PARTY.md).

## Licence

[MIT](LICENSE) for this repository's own code. The libraries and models keep their own licences.
