# Guide to the numbers and the seams

How to read what Unwrap Variations measures, and how it decides where to cut. For installing it and
the first steps, see the [README](../README.md).

- [Why this exists](#why-this-exists)
- [What the numbers mean](#what-the-numbers-mean)
- [Seam strategies](#seam-strategies)

## Why this exists

Unwrapping is a search problem that Blender makes you run in your head. The
solver is deterministic, but the *inputs* -- where to cut, which method, what
angle limit, how much margin -- are a large space, and the only way to compare
two points in it is to unwrap twice and look at a checker texture. So most
people try one or two and move on.

This add-on runs the search for you and, more importantly, **measures** the
results instead of asking you to eyeball them. That measurement is the part
that catches the failures you would otherwise ship: overlapping islands that
corrupt a normal-map bake, mirrored faces, one island stretched forty times
more than its neighbours.

It does not contain a new unwrapping algorithm. The solvers are Blender's own.
The contribution is search, measurement and ranking -- see
[what is and is not claimed](BENCHMARKS.md#1-what-is-actually-being-claimed).

## What the numbers mean

Every candidate carries the same measurements. Here is what each one is, in
terms of what it does to your texture.

### Stretch L2 -- the headline number

The Sander et al. (SIGGRAPH 2001) L2 stretch norm. It measures how much the
unwrap has to squash or stretch the surface to lay it flat, averaged over the
whole mesh and weighted by area.

**It is always at least 1.0, and 1.0 means perfect.** That is worth
understanding, because a number that can only go one direction is easy to
misread. The metric is normalised so that a perfect unfolding -- one where every
triangle keeps its exact shape and size, like unrolling a cylinder -- scores
exactly 1.0. Any curved surface has to be distorted somewhere to flatten it,
and the way the average is constructed, stretching one triangle can never be
cancelled out by squashing another. So the number starts at 1.0 and goes up
from there. **A value below 1.0 is always a bug**, never a great unwrap.

In practice: 1.00-1.05 is good, 1.05-1.2 is workable, above 1.5 you will see
it. The measured examples in [BENCHMARKS.md](BENCHMARKS.md) include a
genuine catastrophe at 30.6.

### Stretch Linf

The same normalisation applied to the *worst single triangle* instead of the
average. A layout can have a fine L2 and a terrible Linf: that is one small
region ruining an otherwise good unwrap, and it is exactly the kind of thing an
average hides.

### Angle

Average corner-angle error, in degrees, between the 3D mesh and the flattened
one. Zero means angles are preserved perfectly (a *conformal* map). High angle
distortion shows up as shearing -- checker squares turning into parallelograms.

### Area

How unevenly the UV area is distributed relative to the real surface area,
measured as a mean absolute base-2 logarithm. **1.0 means the average triangle
gets twice (or half) the texture space it should**; 2.0 means a factor of four.
Zero means relative areas are preserved exactly.

### Islands, Seam len, Few Seams

The number of separate UV pieces, the total length of the cuts in world units,
and a scale-free version of that length. Fewer, shorter seams means less
visible texture discontinuity and less cleanup work -- but seams are also what
*relieves* distortion, so this trades directly against stretch. That trade-off
is the whole reason for the scoring presets below.

The scale-free version divides seam length by the square root of total surface
area, so a model imported in centimetres compares fairly against the same model
in metres.

### Packing, Coverage

**Packing** is how much of the space your islands occupy is actually used, as
opposed to wasted gaps between them. **Coverage** is how much of the 0-1 UV
square is used at all. Both are texture memory: low numbers mean you are paying
for pixels that contain nothing. Real packers land in the 0.6-0.8 range, and
the score is tuned accordingly -- 70% is not treated as a disaster.

### Texel Even

How consistent the texture resolution is across the model. Zero means every
part of the mesh gets the same number of pixels per centimetre. High values mean
some areas will look sharp and others blurry with the same texture.

### Overlap area and flipped faces

These are not "a number that is a bit high". They are **defects**, and the UI
gives them their own red warning box:

- **Overlapping UVs** mean two parts of the model share the same texels. Bakes
  bleed, and painting one area silently paints another.
- **Flipped faces** are mirrored in UV space. Normal-map bakes come out
  inverted on those faces.

Both carry a hard penalty in the score: a layout with any overlap at all ranks
below an otherwise-equal clean one, regardless of how good everything else
looks. This matters in practice -- Blender's own `smart_project` leaves 42
overlapping triangle pairs on Suzanne at its defaults.

### Score

All of the above collapsed into one 0-100 number, higher better, using the
weights of the selected preset. It is `100 * exp(-penalty)`, which is bounded
and provably monotonic: improving any single metric can never lower the score.

**Optimise For** picks the weighting:

| Preset | Use it when |
| --- | --- |
| **Balanced** | You do not have a strong opinion yet. The default |
| **Low Distortion** | Hero and character assets, where distortion shows up in the normal map |
| **Few Seams** | Hard-surface work, where every visible cut costs you a fix-up |
| **Tight Packing** | Atlases and lightmaps, where texture memory is the scarce resource |
| **Game Ready** | Shipping assets: overlaps and flips punished hard, even texel density valued |

Changing the preset re-ranks the existing grid instantly. You do not have to
regenerate to see what a different priority would have chosen.

## Seam strategies

Every seam-driven solver (ABF, LSCM, minimum-stretch) is only as good as the
cut it is handed. Blender provides the solvers; deciding where to cut is what
this add-on varies.

| Strategy | What it cuts |
| --- | --- |
| `NONE` | Nothing. Unwrap the whole thing as one sheet -- the control case |
| `EXISTING` | Exactly the seams you already marked, and nothing else |
| `SHARP` | Your seams **plus** every edge sharper than the angle threshold |
| `ANGLE` | Sharp edges only, ignoring what you marked |
| `CURVATURE` | Discrete mean curvature over a threshold, normalised to be scale-invariant. Unlike a plain angle test it also responds to element size, so a finely tessellated smooth curve stays uncut while the same shape tessellated coarsely reads as faceted and gets seamed |
| `DUAL_GRAPH` | See below |
| `CONCAVE` | The shortest cuts that open the surface, routed down the valleys where an artist would hide a seam |
| `SMART` | Nothing -- `smart_project` finds its own charts internally |

Boundary edges and loose edges are never seams under any strategy (there is
nothing on the other side to cut). Non-manifold edges -- three or more faces
meeting -- are always cut by the geometric strategies, because such an edge
cannot sit inside a flat chart.

### DUAL_GRAPH, explained

This is the interesting one, and it is worth understanding because it behaves
differently from every "mark edges over N degrees" tool you have used.

Think of the mesh as a graph where **each face is a node**, and two nodes are
joined whenever their faces share an edge. That is the *face dual graph*. Now
weight each connection by how **flat** the join is -- two coplanar faces get a
high weight, a sharp crease gets a low one.

(Internally the mesh is triangulated, so a quad arrives as two triangles
sharing a diagonal that does not exist as a real edge. Those pairs are merged
into a single node up front, which is why this strategy will never try to cut
a quad down its diagonal -- there is no such edge for Blender to mark.)

Then:

1. **Build a maximum spanning forest.** Walk the connections from flattest to
   sharpest, keeping each one unless its two faces are already connected
   through others. What you end up with is a skeleton that holds the mesh
   together using the *flattest possible* set of joins.
2. **Cut the complement.** Every connection that was *not* kept becomes a seam.
   Because the forest greedily took the flat joins, the leftovers are the
   creases. The cut lands on the sharp edges without ever testing an angle
   threshold.
3. **Prune the dangling ends.** Step 2 leaves long dead-end chains wandering
   across flat regions -- confetti that costs seam length and buys nothing. Any
   seam edge whose endpoint has only one seam attached, and which is not on an
   opening of the surface, gets stripped, repeatedly, until nothing more can go.

What survives is clean, closed-ish cuts. A flat grid loses its cut entirely (a
disk needs no seam). A tube collapses to the single line joining its two rims. A
torus collapses to the two loops that actually reduce its genus.

Two guards stop the pruning from doing harm. A dangling edge that follows a real
crease is kept, because a cut along a crease relieves distortion even when it
dead-ends -- that is what the **Curvature Threshold** knob controls for this
strategy (low protects more, high prunes harder), and it is why a cube keeps
its seven-edge cross net no matter how aggressive you set it. And if pruning
would empty a *closed* component entirely, its original cut is restored: a
closed surface with no cut has no valid flat parameterisation at all.

The practical consequence: **DUAL_GRAPH cannot leave a component that is
impossible to unwrap.** Threshold-based seam marking can, and does. On a
cylinder, selecting sharp edges at 30 degrees marks 64 seams -- all 64 of them
horizontal rim circles, none lengthwise. The caps come off and the side is left
as a closed tube, which cannot be flattened. Blender's unwrap reports success
and returns a layout with a stretch of 30.6 and 12 flipped triangles. See
[the full write-up](BENCHMARKS.md#43-the-most-instructive-row-the-cylinder-that-cannot-be-unwrapped);
it is the single clearest argument for measuring your unwraps.

The strategy also uses the **Seed** to break ties between equally flat joins,
so on a symmetric mesh different seeds give you genuinely different but equally
valid cuts. On a cube every join ties, so each seed produces a different one of
the classic cube unfoldings.

### When a recipe cannot work, it gets rewritten

Some recipes are provably dead on a given mesh before any solver runs -- most
often "no seams at all" on a closed surface, which leaves the solver no disk to
flatten. Blender reports success anyway, so the slot would otherwise be wasted
on a layout that silently never changed. On a UV sphere that was six slots in
ten.

The engine detects those cases and escalates them to an automatic **chart cut**
instead of spending the slot: cluster the polygon normals into compact charts,
cut along the cluster boundaries (which are closed loops, so the cut is short),
then bisect any chart that is not topologically a disk until it is. Disk-ness
is decided exactly, by Euler characteristic, not estimated -- which is what
stops the solver being handed an annulus and folding it over itself.

You do not select this; it happens when a recipe would otherwise be wasted, and
the substitution is reported in the candidate's message. Different recipes
escalating in the same run derive their cluster count from their own signature,
so they produce genuinely different charts rather than collapsing onto one
layout.
