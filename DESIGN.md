# Design System

## Direction

Ruled paper, measured type, and one red pen. The report is a strict, separate reader: an
exercise-book margin runs down the report, and the pen marks each answer there with a tick, a
question mark, a cross, or a dash. The website and the report share this look, so the site can
show the report itself instead of a picture of it.

The pen is the signature. It marks, circles, and underlines; it never decorates. Every mark has
a text name, so color is never the only sign.

The canonical tokens live in [`website/tokens.css`](website/tokens.css). Every colour and font in
`website/styles.css` references one by name. The report carries its own copy of the colors in
`simple_backtest/report/assets/report.css`, because it must stand alone; change both together.

## Color

All authored colors use OKLCH. Neutrals are tinted warm toward the accent hue; neither paper nor
ink is a pure extreme.

| Role | Token | Value | Use |
| --- | --- | --- | --- |
| Paper | `--color-paper` | `oklch(0.978 0.006 75)` | Page field |
| Paper 2 | `--color-paper-2` | `oklch(0.955 0.008 72)` | Command and code surfaces |
| Paper 3 | `--color-paper-3` | `oklch(0.922 0.01 72)` | Reserved third elevation |
| Ink | `--color-ink` | `oklch(0.215 0.014 55)` | Primary copy, heavy rules |
| Ink 2 | `--color-ink-2` | `oklch(0.395 0.013 55)` | Secondary copy |
| Muted | `--color-muted` | `oklch(0.53 0.012 58)` | Captions, notes, control boundaries |
| Rule | `--color-rule` | `oklch(0.845 0.01 68)` | Hairline dividers |
| Rule 2 | `--color-rule-2` | `oklch(0.912 0.008 70)` | Chart grid |
| Accent | `--color-accent` | `oklch(0.505 0.185 32)` | The pen: marks, rings, one underline, links |
| Accent ink | `--color-accent-ink` | `oklch(0.985 0.006 75)` | Text on any future accent fill (verified 6.05:1) |
| Focus | `--color-focus` | `oklch(0.5 0.19 32)` | `:focus-visible` rings only |

Contrast is verified numerically, not by eye. Ink on paper 16.5:1, ink-2 on paper 8.9:1, muted on
paper 4.97:1, muted on paper-2 4.64:1, accent on paper 6.05:1, focus on paper 6.19:1. Every value
sits in the sRGB gamut.

The accent is a signal, not a surface. It occupies well under 5% of any viewport and is never used
as a large fill. Color is never the only carrier of meaning — the scope band is labelled in words.

## Typography

Two families. The display voice and the code voice are the same face, which is the point: the page
speaks in the language of the tool.

- Display and code: JetBrains Mono, self-hosted, variable 400–800. Headings set at 700.
- Prose and UI: Familjen Grotesk, self-hosted, variable 400–700. Body set at 400.
- Both are OFL-licensed, subset to latin, and served as local `woff2` with `font-display: swap`.
  No third-party font CDN.
- Scale is a 1.25 major third from a 16px body. Display clamps to a 3.25rem ceiling; the hero
  headline is three short lines, none longer than 15 characters.
- Headings are always roman. Tracking is tight on display, loose on uppercase labels.
- Tabular figures on the ledger and in every table.

## Layout

- Content width: `78rem` maximum with a fluid `--page-gutter`.
- Spacing is a 4-point-derived scale, nine steps, named by role.
- Website: a claim, the first part of the real report, how often the verdict is right, one code
  example, speed, and scope. `verdict.html` holds the whole table of that study.
- Report: one column beside the margin. Reading text stays near 70 characters; charts and wide
  tables may use the full sheet. Wide tables scroll inside their own box on phones.
- Grouping relies on rules and alignment. There are no cards and no card nesting.

## Components

- Brand mark: one pen tick, the same stroke as a passed question.
- What would have to be true (report): one lead sentence, then one track per missing thing. The ink
  shows how much there is and the end of the track is what it takes.
- Report preview: `report-top.html`, the first part of the real report without its own fonts, in a
  frame that cannot be focused, with a link to the whole report. The script writes both files.
- Tally: one bar for each case. Ink is right, grey is not sure, the pen is wrong. The numbers stand
  beside it, so color is never alone.
- Pen marks: tick, question mark, cross, dash. Pen ring: the lowest point and the chosen version.
- Charts: ink for the strategy, thin gray for holding. Plain SVG stretched to the box, labels in HTML
  so they keep their size on a phone. The account chart can be read with a pointer or arrow keys.
- Heat map: eight steps of ink, ranked, so one extreme value cannot hide the rest.
- Calendar: gains in ink tints, losses in red tints, and always the number with its sign.
- Ledger: monospaced money, a heavy line above the total and a double line below, like a bill.
- Code surface: a typographic frame — label row, hairline, `<pre>` — never a drawn window chrome.
- Command: the install line and its copy control; the control drops to its own full-width row
  below `26rem` so the command is never clipped.
- Footer: a monospace colophon that closes the page as a record, not a sitemap.

## Motion

Almost none. Hover and press states change color. The report does not move at all.
`prefers-reduced-motion: reduce` removes the transitions.

## Responsive Behavior

- Mobile-first; `min-width` queries only. Breakpoints at 26, 40, 60, and 90 rem.
- Verified at 320, 375, 414, 768, 1280, and 1920 px: no horizontal scroll, nothing overflowing the
  viewport, no clickable label wrapping to two lines.
- `overflow-x: clip` on both `html` and `body` — never `hidden`, which would break sticky and trap
  focus.
- Touch targets are at least 44px on coarse pointers.
- Code and commands scroll rather than shrinking below a readable size.

## Accessibility

- WCAG 2.1 AA is the minimum target, verified by computation for every text pair.
- Every interactive element ships default, hover, focus-visible, active, and disabled styling.
- Focus rings appear instantly and are never transitioned.
- Every chart has a text description, and its numbers are also in the text or a table.
- Decorative SVG and glyphs are `aria-hidden`; the copy control reports through a polite live
  region.

## Notes

`tokens.css` is the only export this project needs — the site is vanilla HTML with no Tailwind,
shadcn, or DTCG consumer. Add other formats when something actually consumes them.
