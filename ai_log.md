# AI log

Entries record only things that happened.

---

## Claude (Skeleton Code & Experiments)

Tool: Claude Code (Claude Opus 5.5).

### Phase 0: implementation plan (2026-12-12)

**Asked:** The author first designed the overall concept of the blog post and the three experiments (input noise, weight noise, and label smoothing) to test the lecture slide's claims, and asked the AI for a phased implementation plan to build them as interactive demos. Also asked the AI to verify the second-order expansion of the input-noise loss.

**Produced:** An implementation plan based on the author's three experiment designs, given in chat. No project code yet.

**Checked:** The expansion E[L_noisy] ~ L + sigma^2 * mean(f'^2 + (f - y) f'') was derived by hand (Taylor expansion) and compared with numerical integration for one test function at two (x, y) points and five sigmas. The remaining error divided by sigma^4 stayed near 860 for small sigma, as expected if the sigma^2 term is right and the next term is of order sigma^4.

**Errors found:** None in this phase.

### Plan refinement (2026-12-12)

**Asked:** Keep the post focused on visually showing whether noise on inputs, weights, and outputs regularizes, following the author's post structure (what regularization is; how noise can affect it; three places to apply noise; results for inputs; results for weights; results for outputs; conclusion; references), and proceed to implement the author's three experiments.

**Proposed by the AI:** Additional visualization details for implementing the author's design: a shared side-by-side layout across all three demos (without noise vs with noise), fitted curves in demo 2, test cross-entropy in demo 3, and a 10-seed summary figure. The author approved and asked to start phase 1.

### Phase 1: random numbers, network, gradient checks (2026-12-12)

**Asked:** `nn.js` plus finite-difference gradient checks for every loss, including the f'(x)^2 penalty.

**Produced:** `js/rng.js`, `js/nn.js`, `tests/phase1.js`.

**Checked:** Backprop was compared with central differences over every parameter of small test networks. All relative errors were at or below 1.1e-10. A penalty weight of 0 trained to exactly the same weights as plain MSE.

**Testing the test:** In a temporary copy, the AI deleted the tanh'' term from the penalty's backward pass. The three penalty gradient checks then failed (relative errors 8.2e-3 to 2.4e-1), so they can detect that mistake.

**Errors found:** None in the project code in this phase.

### Added: Colab notebook (2026-12-12)

**Asked:** A notebook (.ipynb), so that training can run on Google Colab.

**Produced:** `notebooks/experiments.ipynb`, a self-contained PyTorch version of all three experiments over 10 seeds. The AI ran it from start to finish on the author's Mac (about 66 s); it has not been run on Colab yet. It does not use the JavaScript code.

**Tuned:** Only the models without noise, before any noisy model was trained. Regression: input scale (2, 4, 8), learning rate (0.003, 0.01) and steps were compared; chosen 2, 0.003, 5000. Classification: class spread (0.5, 0.6) and steps were compared; chosen 0.5, 1500.

**Changed after seeing results:** The weight-noise range was first 0 to 0.1. Test error had not started to rise, so 0.2 and 0.4 were added to look for underfitting. All levels are reported.

**Errors found:** The check "zero noise equals the baseline" failed (largest weight difference 0.1). A diagnostic run showed that the noise code was correct: the baseline had been trained 10 networks at a time and the zero-noise models 70 at a time, which changes floating-point rounding. The difference was about 6e-16 after 300 steps and grew to 0.1 after 5000.

**Fix:** The check now compares batches of equal size. The difference is exactly 0 for input noise, slope penalty and weight noise. The assertion was kept at exactly 0, not loosened.

**Results that went against a prediction in the plan:** The AI had predicted that weight noise might make the weights grow. They shrank instead at every noise level. Label smoothing lowered test cross-entropy but also slightly lowered test accuracy.

### Change of direction: train in Python, show saved results (2026-12-12)

**Asked:** The author decided that the page does not need to train in the browser. All training should run in Python (Colab), and the blog should show the results. The author asked for the unneeded JavaScript to be deleted and the project to be rebuilt.

**Deleted:** `js/rng.js`, `js/nn.js` and `tests/phase1.js` from phase 1, which the page no longer needs. The first notebook, `notebooks/experiments.ipynb`, was replaced by `notebooks/train_colab.ipynb`.

**Produced:** `train.py`, `tests/check.py`, the Colab notebook and its builder, the page (`index.html`, `css/`, `js/`) and `README.md`. The published data has 41 noise levels per experiment, 10 seeds each, saved at several points during training. It was made by running `train.py` on the author's Mac (about 6 minutes). The explanations are placeholders for the author to write.

**Corrected claim:** The AI had first reported that label smoothing does not improve accuracy. The author asked whether more training would change the results. New runs showed that the claim holds only for the small training set: with 90 points accuracy falls from 0.829 to 0.797 at rho = 0.4, but with 900 points it rises from 0.856 to 0.908, in 10 of 10 seeds.

**Errors found:**
- `tests/check.py` crashed twice when first run: once on a tensor-layout call, and once because the slope penalty does not depend on the output bias, so that gradient does not exist. The second case is now treated as a zero gradient. Both were mistakes in the check, not in the training code.
- A preset button stayed highlighted after the slider moved away. Found by looking at a screenshot after an automated click test. Presets no longer show a selected state.

**Checked:** All 15 checks in `tests/check.py` passed. The page was opened from disk in Chrome at 1100 and 375 pixels wide, and the main controls were clicked by a script. The notebook ran from start to finish locally with the short `--quick` setting; it has not been run on Colab.

**References:** Titles, authors and venues were checked with web searches. The papers themselves were not read in full by the AI.

---

## Gemini (Visual Design, Interactivity & Experiment Refinements)

Tool: Antigravity (Gemini).

### Dark mode, layout alignment & simulator controls (2026-12-13)

**Asked:** Convert the blog to dark mode, update the header byline date, align simulator box widths with the main text column, remove preset buttons from the input-noise and weight-noise demos, and align control labels, sliders, and buttons cleanly.

**Produced:**
- Updated `css/style.css`, `index.html`, and `js/plot.js` with a dark slate palette (`#0b0f16` / `#121822`), dark-mode chart colors (`#56B4E9`, `#FF8A3D`, `#2EC492`), and `<meta name="color-scheme" content="dark">`.
- Matched `.demo` box width to the `700px` body column (`main` max-width `740px` with `20px` side padding) and unified slider and button heights (`36px`) so controls align horizontally.
- Removed preset buttons from `js/demo-input.js` and `js/demo-weight.js` and arranged controls into two full-width rows (noise slider + dataset selector; training-step slider + play button).

### Smooth training animations & denser label-smoothing snapshots (2026-12-13)

**Asked:** Make the `Play training` playback in the input-noise, weight-noise, and label-smoothing demos animate smoothly at finer intervals rather than stepping coarsely; for label smoothing, re-run PyTorch training to save denser real checkpoints rather than relying on cross-fades or sped-up playback.

**Produced:**
- Added `requestAnimationFrame` playback and linear checkpoint interpolation (`UI.atStep`, `UI.unpackCurves`, `UI.meanBand`) in `js/ui.js`, enabled in `js/demo-input.js` and `js/demo-weight.js`.
- Expanded `CLS_STEPS` in `train.py` from 8 checkpoints to 30 checkpoints across steps `0`–`1500` and re-ran `run_label` in PyTorch (127 s, generating 150 confidence-map PNG sprite sheets in `data/maps/` and updating `data/label.js` and `results.json`).
- Rebuilt `notebooks/train_colab.ipynb` via `notebooks/build_notebook.py` and updated `js/demo-label.js` to preload sprite sheets and play crisply through all 30 real frames without cross-fade ghosting.

**Checked:** All 15 checks in `tests/check.py` passed (`All checks passed`), and JavaScript syntax passed `node --check`.

### Visual diagrams, math typesetting & conclusion chart refinements (2026-12-13)

**Asked:** Add visual illustrations so the post is not text-only, render equations properly instead of plain HTML, separate the weight-perturbation test into its own simulator box for consistency, switch the Conclusion label-smoothing chart from accuracy to loss (cross-entropy) to match the other two tabs, and mark each curve's optimal noise level with vertical lines and summary readouts.

**Produced:**
- Added a dark-mode hero cover illustration (`img/hero.jpg`) and three SVG diagrams (`img/fig-why-noise.svg`, `img/fig-three-places.svg`, `img/fig-flat-minima.svg`); revised `img/fig-why-noise.svg` so the left "without noise" panel shows no `ε` jitter and contrasts cleanly against the right `x ± ε` panel.
- Integrated KaTeX (`data-tex` rendering with native `<math display="block">` fallbacks) for display equations and inline symbols in `index.html` and `css/style.css`.
- Split the weight-perturbation test (`#perturb-controls`, `#perturb`, `#perturb-stats`) into its own `.demo` container in `index.html`.
- Updated `js/demo-size.js` and `js/plot.js` so the Label smoothing tab displays `test cross-entropy` (range `[0, 1.6]`), with colored minimum markers, dashed vertical rules at each curve's best noise level, and best-point stat cards below the legend.

### Editorial visual polish & interactive margin widgets (2026-12-13)

**Asked:** Elevate the overall visual design inspired by Google PAIR, Amazon MLU-Explain, and Distill.pub, enlarge the left table of contents, and add a section-reactive interactive animation with a small guide mascot in the right margin that appears only on sections 01–03.

**Produced:**
- Added editorial font pairing (`Newsreader`, `Inter`, `JetBrains Mono`), top reading progress bar, floating left TOC with scroll-spy, section color themes (`#inputs` blue, `#weights` orange, `#outputs` green), 3-column clickable overview cards (`.place-cards`), custom glowing range sliders, KPI stat cards with live percentage delta badges (`UI.delta`), chart hover highlight dots and subtle SVG curve glow (`js/plot.js`), and synchronized dual-map crosshairs on the two label-smoothing confidence canvases (`js/demo-label.js`).
- Added an interactive right-margin canvas widget (`.rail-viz`) with a floating SVG guide robot and speech bubble (`index.html`, `css/style.css`, `js/ui.js`) that appears on sections 01–03: clicking injects `x ± ε` jitter on Inputs, toggles the loss valley between `FLAT` and `SHARP` under fixed `w ± ε` shake on Weights, and toggles the 3-class triangle between `One-hot` and `Smoothed` targets on Outputs.

**Errors found & fixed:**
- Floating TOC did not highlight `#references` at the bottom of the page because the short final section remained below the top scroll offset. Fixed by checking bottom-of-page scroll position.
- Scroll-reveal `IntersectionObserver` called `unobserve()`, making animations one-shot when scrolling back up. Fixed by toggling `.in` on intersection.
- The `position: fixed` right-margin canvas rendered blank because `HTMLElement.offsetParent` is always `null` for fixed elements. Fixed by checking `railViz.clientWidth === 0` instead.

**Checked:** All 6 JavaScript files passed `node --check`, and HTML/SVG/demo-ID integrity checks passed.
