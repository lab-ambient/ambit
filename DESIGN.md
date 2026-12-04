---
name: Ambit
description: Many signals, one native path; porcelain, graphite and slate with explicit contracts.
colors:
  paper: "#f8f8f5"
  ink: "#222a30"
  muted: "#616b73"
  line: "#d8dde0"
  accent: "#43596b"
  accent-hover: "#2d4151"
  result: "#a3483d"
  surface: "#edf0f2"
  surface-deep: "#232e38"
  thread-muted: "#95a3ae"
  thread-accent: "#9b655c"
  export-paper: "#f4f5f2"
  on-accent: "#ffffff"
  code-text: "#e8edf1"
  code-muted: "#bccbd6"
  missing-surface: "#f2e9e6"
  missing-ink: "#8f4038"
typography:
  display:
    fontFamily: "Manrope, sans-serif"
    fontSize: "clamp(46px, 5.2vw, 74px)"
    fontWeight: 500
    lineHeight: 1.1
    letterSpacing: "-0.04em"
  headline:
    fontFamily: "Manrope, sans-serif"
    fontSize: "clamp(32px, 3.4vw, 48px)"
    fontWeight: 500
    lineHeight: 1.15
    letterSpacing: "-0.035em"
  title:
    fontFamily: "Manrope, sans-serif"
    fontSize: "24px"
    fontWeight: 500
    lineHeight: 1.3
    letterSpacing: "-0.025em"
  body:
    fontFamily: "Manrope, sans-serif"
    fontSize: "16px"
    fontWeight: 400
    lineHeight: 1.7
  label:
    fontFamily: "Manrope, sans-serif"
    fontSize: "14px"
    fontWeight: 400
  code:
    fontFamily: "ui-monospace, SFMono-Regular, Consolas, monospace"
    fontSize: "12px"
    lineHeight: 1.9
  export:
    fontFamily: "Arial, Helvetica, sans-serif"
    fontSize: "90px"
    letterSpacing: "-3.6px"
rounded:
  control: "4px"
  note: "6px"
  reading-code: "8px"
  container: "12px"
  export: "16px"
spacing:
  desktop-gutter: "60px"
  intermediate-gutter: "32px"
  mobile-gutter: "22px"
  section: "94px"
  mobile-section: "60px"
  control-block: "15px"
  control-inline: "21px"
  demo: "32px"
components:
  button-primary:
    backgroundColor: "{colors.accent}"
    textColor: "{colors.on-accent}"
    rounded: "{rounded.control}"
    padding: "15px 21px"
  button-primary-hover:
    backgroundColor: "{colors.accent-hover}"
    textColor: "{colors.on-accent}"
  button-motion:
    backgroundColor: "transparent"
    textColor: "{colors.accent}"
    rounded: "{rounded.control}"
    padding: "8px 12px"
  button-present:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.accent}"
    rounded: "{rounded.control}"
  button-missing:
    backgroundColor: "{colors.missing-surface}"
    textColor: "{colors.missing-ink}"
    rounded: "{rounded.control}"
  package:
    backgroundColor: "{colors.surface}"
    rounded: "{rounded.container}"
    padding: "28px 34px"
  contract:
    backgroundColor: "{colors.paper}"
    rounded: "{rounded.container}"
    padding: "32px"
  terminal:
    backgroundColor: "{colors.surface-deep}"
    textColor: "{colors.code-text}"
    rounded: "{rounded.container}"
  tab-selected:
    backgroundColor: "{colors.accent}"
    textColor: "{colors.on-accent}"
    rounded: "{rounded.control}"
    padding: "8px 14px"
---

# Design System: Ambit

## Overview

**Creative North Star: "Many signals, one native path"**

Ambit extends the established Kerneloom family: quiet porcelain surfaces, graphite text, low-saturation slate controls and restrained warm-red emphasis. The shared palette and typographic character establish the relationship; Ambit's signal junction, package boundaries and native execution paths give it a distinct identity. The direction is code-led, as recorded in `artifacts/ambit-visual-direction.md`.

The visual language makes a technical handoff legible. Thin routes converge on a contained Runtime, while generous whitespace separates explanation from executable examples. Website typography is self-hosted Manrope. GitHub illustrations use portable Arial/Helvetica text and the sibling banner's export-paper surface. The homepage is an introduction; documentation and README prioritize reading. Product capability and limitation claims belong in `PRODUCT.md` and source documentation, not in decorative evidence.

**Key Characteristics:**
- Shared porcelain, graphite and slate family with restrained warm-red emphasis.
- A signal-junction mark and explicit input → Runtime → output geometry.
- Broad horizontal compositions that become readable vertical flows on mobile.
- Flat surfaces, thin dividers, small control corners and generous section spacing.
- Accessible, pausable concept motion with textual states and usable code examples.

This root file documents visual design. `docs/design.md` remains the software architecture document. The implementation sources are `docs/site.css`, `docs/site.js`, the four public HTML pages, `README.md` and `docs/assets/ambit-*.svg`.

## Colors

The palette is cool and low-saturation, with warm red used sparingly for emphasis and focus. The first eleven frontmatter colors preserve the exact Kerneloom family values. The CSS variable for `surface-deep` is `--deep`; the thread colors also appear as literal SVG/CSS values.

### Primary
- **Slate** (`accent`): primary actions, selected tabs, identity strokes and diagram labels.
- **Deep slate** (`accent-hover`): interactive hover feedback.

### Secondary
- **Warm result red** (`result`): output endpoints, all-empty unavailable status, focus outlines and selected contract details. It does not imply measured performance.
- **Muted warm thread** (`thread-accent`): one input family in README illustrations.
- **Missing-state paper and ink** (`missing-surface`, `missing-ink`): the Missing toggle state, paired with a changed label and dashed connection.

### Neutral
- **Porcelain** (`paper`): page canvas and inset contract demonstration.
- **Graphite** (`ink`): headings and primary text.
- **Readable gray** (`muted`): descriptions, captions and supporting labels.
- **Divider gray** (`line`): thin boundaries between sections and evidence rows.
- **Pale slate** (`surface`): package containers, documentation code and broad contract field.
- **Terminal slate** (`surface-deep`): native Runtime core and integration terminal.
- **Thread gray** (`thread-muted`): route geometry and supporting signal lines.
- **Export paper** (`export-paper`): standalone README/banner SVG canvas, matching the sibling export treatment.
- **On-accent white, code text and code muted**: readable text on actions and dark terminal surfaces.

**The Explicit State Rule.** Color accompanies readable labels, validity masks or route changes; it never carries input availability or output validity alone.

## Typography

**Display and body font:** self-hosted Manrope, with sans-serif fallback. `docs/assets/fonts/manrope.ttf` declares a variable weight range (200–800); the page primarily uses regular body and medium headings. Headings use balanced wrapping, sentence case and tracking no tighter than the display role.

**Code font:** system monospace from the frontmatter, reserved for commands, filenames, masks and code. Inline code is scaled to its surrounding text (0.88em).

### Hierarchy
- **Display:** broad homepage proposition with the second line in slate. Mobile becomes `clamp(43px, 8vw, 58px)`, then 40px at the narrowest breakpoint.
- **Headline:** section introductions. Reading-page h1 uses `clamp(36px, 4.6vw, 62px)`; reading h2 is 28px, then 26px on mobile.
- **Title:** grouped explanations, package summaries and workflow steps.
- **Body:** comfortable reading rhythm; general paragraphs are capped at 72ch. Hero support is 18px/1.75 and 40ch, reducing to 16px on intermediate screens.
- **Label:** navigation and primary controls; supporting captions generally use 11–13px.
- **Code:** terminal code uses the frontmatter role; reading-page code uses 13px/1.9 and decreases to 12px on mobile.

The README banner is a separate export surface (1440 × 430): a 90px product name, 27px proposition and 18px supporting line, with 15px uppercase workflow labels. It uses Arial/Helvetica rather than depending on website font loading. There is no top eyebrow. The contract SVG is 1440 × 380 with the same export font and paper.

## Layout

The homepage, header and footer have a 1440px outer maximum including 60px side padding, yielding a 1320px content basis. The quiet header is 96px high. The hero has a broad heading and supporting explanation/action in a 1.35:1 grid with a 70px gap; the signal illustration spans a full row beneath them. It is not a two-column text-and-art hero. Hero top/bottom padding is 76px/40px, and the figure starts 44px below the heading row.

Major sections alternate open paper, thin full-width boundaries and a pale slate contract field. Workflow and interfaces use 94px vertical padding; contract and evidence sections use 88px. The development/package handoff is asymmetric (1.1:1 with an 85px gap). Integration gives more width to the terminal (0.75:1.25). Evidence is aligned text rows, not a metric-card grid.

The current homepage sequence is proposition and signal flow, compact definition, development/package handoff, availability-mask demonstration, native integration examples, engineering evidence, Kerneloom relationship and quick-start close. This sequence describes the current surface rather than prescribing every future page.

At 1050px, gutters reduce to 32px and gaps tighten. At 720px, gutters become 22px, the header is 80px, primary sections use 60px vertical padding, and split content stacks. A dedicated vertical SVG replaces the desktop horizontal illustration; it has a 390px maximum height and retains readable labels. At 380px, headings, controls and evidence rows compact further.

Reading pages use a 940px maximum outer width with 40px side padding and a 65px top margin. Mobile uses 22px gutters and a 40px top margin. Tables retain a 620px minimum width inside a local horizontal scroll region. Code also scrolls locally; never shrink technical content to fit the viewport.

Canonical routes share the header, footer and stylesheet:
- `https://lab-ambient.github.io/ambit/` — homepage (`docs/index.html`).
- `https://lab-ambient.github.io/ambit/guide.html` — quick start and native execution guide.
- `https://lab-ambient.github.io/ambit/compare.html` — Approach, scope and tradeoffs.
- `https://lab-ambient.github.io/ambit/faq.html` — contract and capability questions.

README is GitHub-rendered Markdown with linked banner and contract SVGs, standard tables, details and code blocks. Its host controls body typography and layout; the exported art carries the shared visual identity.

## Elevation & Depth

There are no box shadows, glossy treatments or decorative gradients. Depth comes from paper against pale slate, a nested dark Runtime core, thin boundaries and overlapping package sheets. The missing-input line uses a repeating linear gradient only to render a functional dashed line.

**The Flat Surface Rule.** Use tonal nesting and thin dividers to separate content; do not add floating-card shadows to this visual world.

## Shapes

Controls have small corners; package, contract and terminal containers have broader corners. Reading code and boundary notes use the intermediate radii in the frontmatter. Thin routes and rounded line caps connect to small circular endpoints; package sheets use restrained diamond-like outlines.

The signal-junction mark is the binding identity asset (`docs/assets/ambit-mark.svg`): two curved crossing routes and a straight middle route meet a paper-filled central circle. It uses a 64 × 64 viewBox, 3-unit slate strokes and rounded joins. It appears without a colored tile in the header (29px desktop, 25px mobile). `ambit-favicon.svg` adapts the same identity; README repeats the same junction beside the wordmark. Preserve the actual asset geometry rather than replacing it with a generic neural-network or woven-hourglass symbol.

## Components

### Buttons and links

Primary actions are quiet slate rectangles with white text, small corners and an inline arrow. Hover deepens the slate without changing geometry, using a 200ms background transition. Text links are underlined, medium-weight and paired with the same arrow. All interactive links, buttons and tabindex targets use a 2px warm-red focus outline with a 5px offset. The skip link becomes visible on focus.

The motion control is an outlined, transparent button with 8px/12px padding and a 36px minimum height. Hover adds pale slate. No text-entry fields or filter-chip component exist on the current public site.

### Navigation

The wordmark and junction sit on the left; Docs, Approach and FAQ links and a GitHub source link occupy the right. Header links use 14px text and no underline. At 720px, only the first header navigation link (Docs) remains; at 380px, that group is hidden, leaving brand and GitHub. All canonical destinations remain available in the footer, including Approach and FAQ. Preserve those footer links when changing mobile navigation.

### Package and contract containers

The package container uses pale slate, 28px/34px padding, a small metadata row, layered contract illustration and divided file rows. It nests within open whitespace instead of a repeated card grid. The contract section reverses this relationship: pale slate field around a porcelain demo, with 32px padding (24px mobile; 20px at the narrowest breakpoint).

### Input availability demonstration

Two buttons independently toggle Input A and Input B. Present uses pale slate; Missing uses warm paper, a changed text label, a dashed line and hollow endpoint. Buttons expose `aria-pressed` and updated accessible names, with an 88px minimum width and 44px minimum height. The visible mask changes with the buttons. If either input is present, the illustrated status is `valid`; when both are missing, it becomes `unavailable` with `valid: false` and warm-red emphasis. The status region is polite live text. This is a contract illustration, not browser inference or an accuracy measurement.

### Integration terminal

The dark container holds CLI, C++ and HTTP tabs, a Copy code action, a scrollable example and a contextual footer. Selected tabs have slate fill and white text; unselected tabs use muted light text on transparent backgrounds. The code-header border is a subdued slate divider. Desktop tab panels reserve at least 260px, mobile 250px. Tabs implement `aria-selected`, panel relationships, roving tabindex, Left/Right arrows and Home/End navigation. Copy reports success through a status region and provides manual-copy guidance if clipboard access fails. Full working behavior lives in `docs/site.js`; sidecar previews are static component specimens.

### Signal flow and motion

The desktop diagram routes prealigned input groups into a package-bound native Runtime and then to output tensors and explicit status. Mobile uses the dedicated top-to-bottom composition. Both are labeled concept illustrations. Input packets follow the route paths with a 5-second linear loop; desktop output packets use 4 seconds. Motion changes stroke dash offsets, not layout.

The Pause signals control preserves the user's pause choice. IntersectionObserver and document visibility suspend motion when the figure is outside the viewport or the tab is hidden. Reduced-motion preferences remove animations and transitions, hide packets, disable smooth scrolling and show a disabled Reduced motion control. Static routes, labels and all interactions remain available. No perpetual JavaScript animation loop is used.

**The Honest Diagram Rule.** Keep the concept label and caller-prealigned input language visible; animation must not suggest automatic synchronization, live inference or measured performance.

### Evidence and reading surfaces

Engineering evidence uses divided rows with linked provenance and an adjacent alpha-boundary note. Do not turn synthetic conformance checks into real-data accuracy or speed claims. Reading pages use ordinary headings, lists, code and scrollable tables with the shared palette. The README banner and contract illustration preserve the same restrained palette, signal geometry and native execution emphasis at export scale.

## Do's and Don'ts

### Do:
- **Do** preserve the exact shared family palette and self-hosted Manrope on the website.
- **Do** use Ambit's junction, explicit package boundaries and native execution routes to express its identity.
- **Do** retain readable mobile labels, local code/table scrolling and access to every canonical route.
- **Do** pair every availability state with text and preserve keyboard, focus and reduced-motion behavior.
- **Do** keep concept illustrations and engineering evidence visibly scoped to what they demonstrate.
- **Do** preserve the intentional Arial/Helvetica and export-paper treatment in portable README SVGs.

### Don't:
- **Don't** copy Kerneloom's split text-and-art hero, woven hourglass or benchmark atlas into Ambit.
- **Don't** add neon accents, glossy surfaces, decorative gradients, shadows or magazine imagery.
- **Don't** present the mask demo or moving packets as actual inference, clock alignment or accuracy evidence.
- **Don't** remove the footer's Approach, FAQ and documentation links when simplifying mobile navigation.
- **Don't** confuse this root visual specification with the architecture in `docs/design.md`.
