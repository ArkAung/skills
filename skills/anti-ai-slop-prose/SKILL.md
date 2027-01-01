---
name: anti-ai-slop-prose
description: >-
  Writes, rewrites, and audits technical explainers, blog posts, interactive
  web UIs, READMEs, and documentation to eliminate tell-tale AI writing
  patterns ("AI slop") and produce plain, grounded human educator prose. Use
  whenever drafting, editing, or reviewing user-facing prose, UI labels,
  captions, headings, glossary entries, or docs.
---

# Anti-AI-Slop Technical Prose

Write clear, calm, concrete prose modeled on Bartosz Ciechanowski, Distill.pub,
and Interactive MSA. Trust the reader to follow direct cause and effect. Let
mechanisms, measurements, and interactive controls carry the weight.

## Bundled Scanner

- [scripts/audit_prose.py](./scripts/audit_prose.py): Stdlib-only Python 3
  scanner that inspects `.md`, `.mdx`, `.txt`, `.tsx`, `.jsx`, `.ts`, and
  `.html` files for structural AI-slop patterns while ignoring code syntax,
  imports, comments, and JavaScript negation operators.

Run it on every prose or UI file you touch:

```bash
python3 <skill_dir>/scripts/audit_prose.py path/to/file_or_dir --strict
```

Useful flags:
- `--strict`: Exit with code `1` if any `ERROR`-level violation is found.
- `--warnings-as-errors`: Also fail on `WARN`-level items (such as trailing
  `-ing` padding clauses).

Lines containing `audit:ignore` (or blocks wrapped in `audit:ignore-start` /
`audit:ignore-end` comments) and Markdown fenced code blocks are skipped so
documentation can quote negative examples cleanly.

## Nine Structural Tells of AI Slop

Removing cliché words alone leaves the underlying robotic cadence intact.
Eliminate all nine structural patterns below.

### 1. Negative Parallelism and Binary Contrast Crutches

Formulaic contrasts try to sound insightful by rejecting an unstated strawman.
State the actual mechanism or trade-off directly as a positive statement.

```text
Avoid: Heatmaps show where a model looks, not what it depends on.
Avoid: Looping reuses weights in memory, not operations in time.
Avoid: It is not a deeper network; it is a more patient one.
Use:   Heatmaps show high-activation regions; causal occlusion tests dependency.
Use:   Weight tying cuts parameters from 2.92M to 0.81M while keeping 8 passes.
```

### 2. Promotional Framing and Defensive "Real" Modifiers

Drop brochure copy, sales language, and repeated assurances that data or models
are "real". Name the concrete artifact, dataset, or measurement once.

```text
Avoid: An open, reproducible field guide opening up real trained weights
       directly in your hands.
Avoid: Real Photo / Real Trained Weights / Real GPU Gradients
Use:   Interactive explainer built from Tesla T4 PyTorch checkpoints on
       Imagenette (128x128).
Use:   Imagenette photo / Trained weights / Gradient ERF |dh/dx|
```

### 3. Cheerleader Coaching, Exclamation Marks, and Quiz-Host Feedback

Keep exclamation marks out of technical prose and UI labels. Replace nagging
imperatives and patronizing quiz prefixes with neutral labels that report data.

```text
Avoid: Close second! / Already connected! / Growing fast! / Click Reveal!
Avoid: Try this / Peek at the math / Watch both models / Notice that...
Avoid: Right intuition: / Interesting guess:
Use:   Presets / Show equations / Observation / Prediction
Use:   Matches data: / Measured result:
```

### 4. Meta-Pedagogy and Throat-Clearing

Skip commentary describing how the reader should experience the page. Begin
with the claim, the constraint, or the measurement.

```text
Avoid: Start Here / Learn how neural networks trade...
Avoid: Before peeking at the answer, draw your guess below.
Avoid: Use this quick reference table to match each goal to...
Avoid: Transparency note: / What you are seeing:
Use:   01 · Shared Weights
Use:   Sketch a curve for passes 9 to 24, then reveal the validation run.
Use:   Scope: the 1-channel loop uses grayscale tanh updates; Section 05 runs
       the 192-channel ONNX graph.
```

### 5. Gimmick Titles, Thriller Framing, and Anthropomorphism

Do not give neural networks human feelings, intentions, or dramatic metaphors.
Name controls, tabs, and sections after the mathematical object or operation.

```text
Avoid: How do models change their minds? / Thinking time
Avoid: Reminding the block / Does not forget walls / Leaning on class X
Avoid: Memory Tug-of-War / Mind-Change Calipers / Trap Switchboard
Avoid: Forensic X-Ray: Why Relative Plots Fool You / Three Hidden Traps
Avoid: Shock memory (self-healing) / Break the Model Live
Use:   Prediction Flips Between Passes / Compute steps (passes run)
Use:   Input Recall (alpha) / Residual Scale (gamma) / Patch Logits
Use:   State Norm vs. Input Share / Relative Residual vs. Raw State Norm
Use:   Training Ablations / Perturb state h_t / Live Interventions
```

### 6. Rule-of-Three Padding, Question-Spam Headings, and Choppy Cadence

Vary paragraph and sentence lengths so the text reads smoothly aloud. Mix
declarative section titles with occasional direct questions, and list only the
items needed for the argument rather than padding to three.

```text
Avoid: A fast, flexible, and reliable architecture for edges, textures, and
       object boundaries.
Use:   A 5x5 depthwise kernel that runs locally on each channel.
```

### 7. Superficial Trailing "-ing" Commentary

Do not bolt vague participial clauses onto the end of sentences to explain why
the sentence matters. Split into two concrete sentences when a second claim is
warranted.

```text
Avoid: ...mixing channels with 1x1 projections, keeping filters easy to inspect.
Avoid: ...putting 7.6% in the stem, leaving far more headroom for looping.
Use:   Channel mixing happens afterward in 1x1 projections.
Use:   The ViT places 7.6% of its parameters in the patch embedding, so 91.9%
       sit inside the shared block.
```

### 8. Lexical Clichés, Mood Adverbs, Pivots, and Filler Intensifiers

Eliminate stock LLM vocabulary, ominous transition pivots, and redundant
intensifiers:

- Stock clichés: `delve`, `tapestry`, `unlock`, `seamless`, `leverage`,
  `harness`, `pivotal`, `game-changer`, `testament`, `groundbreaking`,
  `non-negotiable`, `realm`, `underscore`, `showcase`.
- Mood-inflating adverbs: `quietly`, `silently`, `subtly`, `remarkably`.
- Faux-foreshadowing pivots: `Here is the catch`, `The trouble starts`,
  `That is where things get tricky`, `Enter <concept>`.
- Filler intensifiers: `exact same` (write `same`), `every single` (`every`),
  `directly below`, `strictly up to` (`up to`), `all the way to` (`to`),
  `from start to finish`, `in real time`, `straight onto`, `barely above`,
  `completely`, `actually`, `simply`.

### 9. Punctuation and Hidden Aphorisms

- Never use em dashes or en dashes in prose or UI strings. Use commas, periods,
  colons, or parentheses. (Keep the mathematical minus sign `-` or `−` and
  arrows `->` or `→`.)
- Avoid quotable, mic-drop closing sentences. End paragraphs on a concrete
  observation, limitation, or transition to the next measurement.

## Four-Step Writing and Editing Workflow

1. **Lead with the mechanism.** Define unfamiliar terms right where they first
   appear, explain cause and effect in plain sentences, and anchor claims to
   measured numbers.
2. **Use neutral UI copy and consistent terms.** Pick one name per concept
   (for example, `Input Recall (alpha)` and `Residual Scale (gamma)`) and use
   it identically across headings, glossary entries, tabs, sliders, and SVG
   labels.
3. **Run the scanner.** Execute `scripts/audit_prose.py --strict` against all
   modified prose and UI files, and rewrite every flagged line in place rather
   than suppressing legitimate hits.
4. **Read aloud for structure.** Check that consecutive headings vary in form,
   no paragraph collapses into a slogan, and every number matches the source
   data or artifact.
