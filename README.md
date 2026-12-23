# Unwrap Variations

> Generate ten UV unwraps instead of one, score them all, and pick the winner.

A Blender add-on for anyone who has ever unwrapped a mesh, squinted at it, changed the angle limit,
unwrapped again, and lost track of which attempt was better.

![Blender with the UnwrapVar panel open beside Suzanne the monkey: ten scored candidates, the best one marked with a star](docs/images/candidate-grid.png)

*Ten candidates for one mesh. The scores in the pictures show how the panel looks. They are not a
result: [measured scores](#does-it-actually-help) are lower.*

**[Download the latest release](https://github.com/eric-rolph/unwrap-variations/releases/latest)** ·
[Install](#install) · [Quick start](#quick-start) · [What the numbers mean](docs/GUIDE.md)

[![License: GPL-3.0-or-later](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)
[![Blender 4.5.4 LTS | 5.1.2](https://img.shields.io/badge/Blender-4.5.4%20LTS%20%7C%205.1.2-orange.svg)](https://www.blender.org/download/)

- **It tries several ways to unwrap** by changing the method, the seams, the angle limits and the
  margins.
- **It measures each result:** stretch, angle and area distortion, islands, seam length, packing,
  overlaps and flipped faces.
- **It ranks them,** and you click to preview any of them on your mesh.
- **More Like This** makes ten more around the one you liked.

Your own UV maps stay as they are until you press **Apply**. Previews use a separate scratch UV map.

The unwrapping itself is done by Blender's own solvers. This add-on adds the search, the measuring and
the ranking. It is version 0.1.0, alpha.

## Install

Verified on Blender **4.5.4 LTS** and **5.1.2**, on Windows. Other versions may work but are untested:
see [compatibility](#requirements-and-compatibility).

**Blender 4.2 and newer**

1. Download `unwrap_variations-<version>.zip` from the
   [latest release](https://github.com/eric-rolph/unwrap-variations/releases/latest).
2. Drag it into a Blender window, or use **Edit > Preferences > Add-ons > dropdown > Install from
   Disk**.
3. Enable **Unwrap Variations**.

**Blender before 4.2:** download the archive that ends in `-legacy.zip` and install it through
**Edit > Preferences > Add-ons > Install**. Its files sit in the top-level folder that the old
installer expects.

There is nothing to `pip install`. Blender already ships the only dependency, numpy.

## Quick start

1. Select a **mesh** object in the 3D Viewport.
2. Press <kbd>N</kbd> to open the sidebar and pick the **UnwrapVar** tab.
3. Press **Generate Grid**. It makes 10 candidates, with a progress bar. Press <kbd>Esc</kbd> to stop
   early and keep whatever finished.
4. Click any slot in the **Candidates** grid to preview it. <kbd>Alt</kbd>+<kbd>[</kbd> and
   <kbd>Alt</kbd>+<kbd>]</kbd> step through the slots.
5. Read the **Metrics** panel. **A full bar is always good**, whether the number itself should be high
   or low.
6. Found one you like? Press **More Like This**. Turn **Variation** down for near-siblings, up for
   wilder jumps.
7. Press **Apply To UV Map**. By default it makes a new UV map called `UVMap_Variation`. You can choose
   to overwrite an existing one instead.

**Reading the grid**

| Icon | Meaning |
| --- | --- |
| Star | Top-ranked under the current **Optimise For** preset |
| Filled diamond | A strong trade-off: nothing in the grid beats it on distortion, seams *and* packing at once |
| Hollow diamond | Beaten by something else in the grid |
| Crossed circle | Blender or the add-on refused this recipe. The message says why |
| `!` before a score | The layout has overlaps or flipped faces. Look before you use it |

## Choose what matters

**Optimise For** sets what the score rewards. Changing it re-ranks the grid at once, without
generating again.

| Use it when | Preset |
| --- | --- |
| You have no strong opinion yet | **Balanced**, the default |
| Distortion would show in the normal map, as on hero and character assets | **Low Distortion** |
| Every visible cut costs you a fix-up, as in hard-surface work | **Few Seams** |
| Texture memory is scarce, as in atlases and lightmaps | **Tight Packing** |
| You are shipping the asset. It punishes overlaps and flips hard, and values even texel density | **Game Ready** |

## What the numbers mean

| Number | What it tells you | Good |
| --- | --- | --- |
| **Score** | Everything below in one number, using the preset's weights | Higher, up to 100 |
| **Stretch L2** | Average stretching over the whole mesh | 1.00–1.05. You will see it above 1.5 |
| **Stretch Linf** | The same for the worst single triangle | Near 1 |
| **Angle** | Average corner error in degrees. High values look like shearing | Near 0 |
| **Area** | Uneven texture space. At 1.0 the average triangle gets twice or half its share | Near 0 |
| **Few Seams** | Length of the cuts, relative to the model's size | Low |
| **Packing** | How much of the space around the islands is used | 60–80% is normal |
| **Texel Even** | How even the texture resolution is | Near 0 |

**Overlaps and flipped faces are defects**, so they get a red warning. Overlapping UVs make bakes bleed,
and painting one area silently paints another. Flipped faces come out inverted in a normal-map bake.

The [guide](docs/GUIDE.md) explains each number and how the add-on decides where to cut.

## Seeing what you picked

The same panel is in the UV Editor sidebar, next to the islands:

![The UnwrapVar panel in the UV Editor, showing UV islands alongside the candidate grid](docs/images/uv-editor-panel.png)

The **Overlay** panel colours the mesh in the 3D view. **Stretch** shades each face by how much it is
distorted:

![Suzanne shaded green in the 3D view, with small blue patches where the stretch differs](docs/images/overlay-stretch.png)

**Checker** projects a pattern through the UVs. Squares that are not square are stretched. Squares that
change size mean uneven texel density:

![Suzanne covered in a grey and white checker pattern](docs/images/overlay-checker.png)

**Angle** shades faces by shearing. **Show Texel Density** uses a real checker material instead, for
when you want it in a render or a screenshot. Your original materials are saved, and the same button
restores them.

## Does it actually help?

On seven simple test meshes, the best of ten was compared with Blender's own one-pass unwrappers. Every
figure is the median of five runs, scored by the same code.

**Record: 6 wins, 1 tie, 0 losses.** The verdicts are the same on Blender 4.5.4 and 5.1.2.

- **Biggest win: Suzanne**, 50.0 out of 100, which is 40.5 points over the better Blender result. It has
  no overlaps and 7 islands. It is still not a *good* unwrap in absolute terms.
- **Not a win: the cone**, at +0.9. A result needs more than 1.0 point to count.

Read these before you quote it:

- On a sphere, torus or icosphere, one of the two Blender baselines finds no sharp edges to cut. It fails,
  reports success, and leaves the mesh's stock UV map in place.
- Scores are not comparable across builds, because the scoring weights change as the project develops.
- **This is not a better solver than xatlas or RizomUV**, and it is not trying to be. On the four meshes
  compared, an earlier build scored higher than xatlas 0.0.11, and had less distortion on Suzanne (L2 1.0164
  against 1.5190). But xatlas builds lightmap atlases, where many small charts are the right answer, and
  these weights charge for that.
- An earlier version of this README claimed the opposite about xatlas, from a figure that turned out not to
  be reproducible. The [correction and the evidence](docs/BENCHMARKS.md#5-competitive-context-measured-not-quoted)
  are published.

[Benchmarks](docs/BENCHMARKS.md) has the full table, the method and how to run it again.
[Organic meshes](docs/ORGANIC.md) has the harder shapes.

## Blender does not unwrap the same way twice

**Running the same Blender UV operator twice on the same mesh does not produce the same UVs.** Five runs of
`smart_project` on an identical sphere gave five layouts, about 3% apart. Angle-based `unwrap` and
`cube_project` also varied, at the 1e-6 level.

So pressing **Generate Grid** twice with the same seed gives slightly different candidates and scores. The
seed is not broken. It repeats the same *recipes*, but Blender's solvers don't return the same *result*.
It also means you don't know which layout you got until you measure it.
[How this was measured](docs/BENCHMARKS.md#3-blenders-uv-operators-are-not-deterministic).

## Limitations and known issues

Listed because you will hit them, not because they are theoretical.

**Quality**

- **Organic meshes are much better, not finished.** Suzanne went from 23.2 to **50.0**. What remains is a
  trade-off: fewer seams mean more angle distortion. The worst organic test mesh is `hand`, with five
  fingers and a thumb nearly touching, at 35.97 with 27 islands. That is four times the island count of any
  other test mesh.
- **Blender can report success when an unwrap failed.** The add-on spots unchanged and degenerate results
  and marks the candidate failed, but this is inference, not a reliable signal from Blender.

**Speed**

- **Refinement is several times slower than a bare unwrap.** Ten candidates on Suzanne take about 34s,
  against 6s before. It can never return a worse layout than it was given. Turn off **Advanced > Refine
  Layouts** for the old speed.
- **Time varies by orders of magnitude** between meshes of similar size. Blender's packer dominates it, and
  a layout with a few large islands is the slowest to pack.
- **Overlap detection is the slowest measurement.** Turn off **Advanced > Detect Overlaps** on dense meshes.
  The overlap warnings go with it.

**Your file**

- **A mesh can hold at most 8 UV maps.** This is Blender's limit. If yours is full, **Apply** refuses and
  offers to reuse the preview's slot.
- **Candidates are stored in the .blend by default**, up to 64 MB. You can change the budget or switch it off
  in the add-on preferences. Past the budget only metadata is kept, and you are told.
- **Editing the mesh discards the candidates** if its loop count changes. You are told. Generate again.

**Scripts:** `uv.pack_islands` returns `CANCELLED` in headless Blender 4.5 but `FINISHED` in 5.1. Everything
that depends on packing tolerates it.

## Requirements and compatibility

| | |
| --- | --- |
| **Verified on** | Blender **4.5.4 LTS** and **5.1.2**, on **Windows** |
| **Also run in CI** | The headless tests, on Blender 4.5.4 for Linux |
| **Not verified** | Normal use on macOS or Linux, and Blender 4.2, 4.3 and 4.4 |
| **Manifest minimum** | Blender 4.2.0, the first release with extension support |
| **Dependencies** | None. numpy ships inside Blender |
| **Optional** | An external [xatlas](https://github.com/jpcy/xatlas), as an extra backend |

The add-on is pure Python with no compiled parts, and the manifest deliberately declares no platform
restriction. If you run it somewhere else, a report either way is genuinely useful.

xatlas is off unless you configure it. The add-on finds it as an importable `xatlas` Python module, or as an
external binary named by the `UVVAR_XATLAS_BIN` environment variable or the add-on preference. It tells you
which one it found, or exactly what to set if it found neither.

## Contributing and internals

| I want to | Read |
| --- | --- |
| Understand the numbers and the seam choices | [Guide](docs/GUIDE.md) |
| Run the tests, or edit the source live in Blender | [Development](docs/DEVELOPMENT.md) |
| See the module contract, and Blender API behaviour we tested | [Architecture](docs/ARCHITECTURE.md) |
| Check or repeat a performance or quality number | [Benchmarks](docs/BENCHMARKS.md) |

Most of the logic does not need Blender, so it runs and is tested in plain Python:

```bash
python -m pip install pytest numpy ruff
python -m pytest tests/ -v
ruff check .
```

To build both archives into `dist/`:

```bash
python tools/build_extension.py
```

If it finds Blender on `PATH`, in `$BLENDER` or in a standard location, it uses Blender's own builder and
validates the result. Pass `--python-only` to build without Blender, or `--blender <path>` to point at a
specific one.

Interfaces in `docs/ARCHITECTURE.md` are contract. Everything else may move.

## License

**GPL-3.0-or-later.** See [LICENSE](LICENSE).

This is not a preference. A Blender add-on links against Blender's Python API at runtime, and Blender is GPL,
so any add-on distributed for it must be GPL-compatible. Every derivative of this code carries the same
obligation: ship the source.

Copyright (C) 2026 Eric Rolph.
