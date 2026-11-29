# ZeroPoint visual identity

ZeroPoint is an engineering tool: it runs on a CPU, ships its model inside the
package and gives the same answer to the same input. Its image says the same.
Where the rest of the category shows glowing orbs, gradients and starfields,
ZeroPoint shows a physical object, a matte sphere with its own shadow, and one
point of colour. This guide governs everything produced for the project: the
README, the documentation, charts, diagrams, slides and anything else. The
masters live in [`assets/brand`](assets/brand).

## The idea: the zero point

The floor is zero, the level that stands for *none of these*. An option that
fits no better than zero rests on it, and ZeroPoint answers *none*. The
identity draws that floor twice, at two scales.

**The image: the spheres.** The README header shows four matte spheres above
a floor; how high one floats is how well an option fits, and the fourth almost
touches the floor. The image is used as it is: never redrawn, recoloured,
marked, given a glow or a gradient background.

**The mark: the levels.** The logo is the same idea seen from above, as a
contour map, drawn by hand. The orange core is the floor at energy zero. The
rings around it are the levels above it, and the outline of the mark is the
highest one. Nothing in it is regular: the outline leans, the rings follow the
core without repeating it, and the spacing between them changes a little, as
the contour lines of real terrain do. That is what keeps a simple sign from
looking trivial, and why it never reads as a target or a record. The ground
carries a soft light from the left, from `stone-dark` to `graphite`, the same
light as on the spheres; the core is flat signal, and the rings are a warm
ivory, `#F0EEE0`.

The masters are `assets/brand/zeropoint-mark.svg`, with six rings, and
`zeropoint-mark-small.svg`, with two thicker rings for 48 px and below, so the
orange stays visible in a favicon. They are never redrawn, simplified,
stretched, outlined, given a shadow or set on the signal colour;
`assets/brand/mark.py` only rasterises them. Next to the name, the mark is
1 em high and sits 0.28 em before the Z.

## Colour

| Token | Light | Dark | Use |
|---|---|---|---|
| `ink` | `#1C1C1E` | `#F0EEE9` | Text, outlines, the header bar |
| `graphite` | `#6B6964` | `#B9B5AD` | Secondary text, captions, ticks (5.5:1 on white) |
| `stone-dark` | `#8E8A83` | `#8E8A83` | Axes and rules that carry meaning |
| `stone` | `#B9B5AD` | `#5E5C57` | The other systems in a chart |
| `sand` | `#D8D4CC` | `#3A3936` | Fills, hairlines, the lighter series |
| `ivory` | `#F0EEE9` | `#26262A` | Raised surfaces, code blocks, shaded regions |
| `paper` | `#FFFFFF` | `#1C1C1E` | Background |
| `signal` | `#FF5A1F` | `#FF5A1F` | The zero point, ZeroPoint in a chart, the answer *none* |
| `signal-deep` | `#C43D0B` | `#FF7A47` | The signal as text or a thin line (5.2:1 on white) |

The greys are warm because the sphere is. The signal is a dark, red-leaning
orange, the colour of aerospace and safety equipment: it marks what ZeroPoint
itself contributes, and nothing else.

Rules for the signal:

1. It appears in small amounts and always with the same meaning: the zero
   point in the mark, ZeroPoint's own point or bar in a chart, the answer
   *none* in a diagram.
2. As a fill it carries `ink` text (5.5:1), never white (3.1:1). As text or a
   line thinner than 2 px it is `signal-deep`.
3. It is never a gradient, never a glow and never a background for a whole
   section; the only soft gradient in the identity is the light on the grey
   ground of the mark. Clef, Cloudflare's model, uses a glossy orange orb; ZeroPoint's
   orange is flat and small.
4. It is never used for errors or warnings. A failure measure, such as silent
   mistakes, is drawn on the ink scale.

There is no red, blue or green in the identity. Blue is Laya's and Google's,
orange gradients are Cloudflare's, iridescent gradients are Jev's.

## Type

| Role | Face | Weight |
|---|---|---|
| Headings, the name, chart titles and labels | Jost | 500, 600 for emphasis |
| Reading text | Helvetica Neue, Liberation Sans as fallback | 400, 700 |
| Code and every number that gets compared | IBM Plex Mono | 400, 500 |

Jost is a geometric face in the Bauhaus tradition: its O is a circle, like the
sphere. The fonts are in `assets/brand/fonts` with their licences (OFL).

## Charts

`assets/brand/zp_style.py` sets the defaults; every figure imports it.

1. White background, no top or right spine, horizontal grid in `sand`.
2. The title says the finding in plain words; one subtitle line in `graphite`
   says what was measured and on how many cases.
3. ZeroPoint is drawn in the `signal` (its point ringed, its bar filled) and
   named in `signal-deep`. Every other system is `stone` or `graphite`, named
   in `graphite`, labelled directly at the mark.
4. Ticks and numbers in IBM Plex Mono or Jost, `graphite`. Export at 150 dpi
   on white.

## Diagrams

Lines in `ink`, fills in `ivory`, labels in Jost. The sphere is the real
sphere, pasted from the master, never a drawn circle. The answer *none* is the
one element in the `signal`.

## Tables

No vertical rules, no zebra. Rows separated by `sand`, the header in Jost 600
over a `stone-dark` rule. Figures in mono, right-aligned. The ZeroPoint row or
column in bold.

## Badges

One style for the row, from shields.io: `style=flat-square`, label
`#1C1C1E`, value `#D8D4CC`, white logos. A badge that carries a state (tests)
keeps its state colour.

## Documentation site

mkdocs-material with `docs/assets/extra.css`: an `ink` header bar, links and
the active page in `signal-deep`, Jost headings, Helvetica Neue text, code in
the grey scale on `ivory`, tables and notes as above. Light and dark follow the
token table.

## Voice

Plain sentences that a developer reads in seconds. The measured figure
replaces the adjective: "42 ms on a CPU", not "blazing fast". No slogans, no
claims without a number behind them, and never the word "honest".
