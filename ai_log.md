# AI log

Tool: Claude Code (Claude Opus 5.5). Entries record only things that happened.

## Phase 0: plan (2026-12-12)

**Asked:** A phased plan for a blog post with three in-browser demos (input noise, weight noise, label smoothing) that test the lecture slide's claims. Also asked the AI to check the second-order expansion of the input-noise loss itself.

**Produced:** A plan, given in chat. No project code yet.

**Checked:** The expansion E[L_noisy] ~ L + sigma^2 * mean(f'^2 + (f - y) f'') was derived by hand (Taylor expansion) and compared with numerical integration for one test function at two (x, y) points and five sigmas. The remaining error divided by sigma^4 stayed near 860 for small sigma, as expected if the sigma^2 term is right and the next term is of order sigma^4.

**Errors found:** None in this phase.

## Plan revision (2026-12-12)

**Asked:** Aim the post at showing visually whether noise on inputs, weights and outputs regularizes. The author set this post structure: what regularization is; how noise can affect it; three places to apply noise (brief introductions); results for inputs; results for weights; results for outputs; conclusion; references.

**Proposed by the AI:** The same layout in all three demos (without noise vs with noise), fitted curves in demo 2, test cross-entropy in demo 3, and a 10-seed summary figure. The author approved and asked to start phase 1.

## Phase 1: random numbers, network, gradient checks (2026-12-12)

**Asked:** `nn.js` plus finite-difference gradient checks for every loss, including the f'(x)^2 penalty.

**Produced:** `js/rng.js`, `js/nn.js`, `tests/phase1.js`.

**Checked:** Backprop was compared with central differences over every parameter of small test networks. All relative errors were at or below 1.1e-10. A penalty weight of 0 trained to exactly the same weights as plain MSE.

**Testing the test:** In a temporary copy, the AI deleted the tanh'' term from the penalty's backward pass. The three penalty gradient checks then failed (relative errors 8.2e-3 to 2.4e-1), so they can detect that mistake.

**Errors found:** None in the project code in this phase.

## Added: Colab notebook (2026-12-12)

**Asked:** A notebook (.ipynb), so that training can run on Google Colab.

**Produced:** `notebooks/experiments.ipynb`, a self-contained PyTorch version of all three experiments over 10 seeds. The AI ran it from start to finish on the author's Mac (about 66 s); it has not been run on Colab yet. It does not use the JavaScript code.

**Tuned:** Only the models without noise, before any noisy model was trained. Regression: input scale (2, 4, 8), learning rate (0.003, 0.01) and steps were compared; chosen 2, 0.003, 5000. Classification: class spread (0.5, 0.6) and steps were compared; chosen 0.5, 1500.

**Changed after seeing results:** The weight-noise range was first 0 to 0.1. Test error had not started to rise, so 0.2 and 0.4 were added to look for underfitting. All levels are reported.

**Errors found:** The check "zero noise equals the baseline" failed (largest weight difference 0.1). A diagnostic run showed that the noise code was correct: the baseline had been trained 10 networks at a time and the zero-noise models 70 at a time, which changes floating-point rounding. The difference was about 6e-16 after 300 steps and grew to 0.1 after 5000.

**Fix:** The check now compares batches of equal size. The difference is exactly 0 for input noise, slope penalty and weight noise. The assertion was kept at exactly 0, not loosened.

**Results that went against a prediction in the plan:** The AI had predicted that weight noise might make the weights grow. They shrank instead at every noise level. Label smoothing lowered test cross-entropy but also slightly lowered test accuracy.

## Change of direction: train in Python, show saved results (2026-12-12)

**Asked:** The author decided that the page does not need to train in the browser. All training should run in Python (Colab), and the blog should show the results. The author asked for the unneeded JavaScript to be deleted and the project to be rebuilt.

**Deleted:** `js/rng.js`, `js/nn.js` and `tests/phase1.js` from phase 1, which the page no longer needs. The first notebook, `notebooks/experiments.ipynb`, was replaced by `notebooks/train_colab.ipynb`.

**Produced:** `train.py`, `tests/check.py`, the Colab notebook and its builder, the page (`index.html`, `css/`, `js/`) and `README.md`. The published data has 41 noise levels per experiment, 10 seeds each, saved at several points during training. It was made by running `train.py` on the author's Mac (about 6 minutes). The explanations are placeholders for the author to write.

**Corrected claim:** The AI had first reported that label smoothing does not improve accuracy. The author asked whether more training would change the results. New runs showed that the claim holds only for the small training set: with 90 points accuracy falls from 0.829 to 0.797 at rho = 0.4, but with 900 points it rises from 0.856 to 0.908, in 10 of 10 seeds.

**Errors found:**
- `tests/check.py` crashed twice when first run: once on a tensor-layout call, and once because the slope penalty does not depend on the output bias, so that gradient does not exist. The second case is now treated as a zero gradient. Both were mistakes in the check, not in the training code.
- A preset button stayed highlighted after the slider moved away. Found by looking at a screenshot after an automated click test. Presets no longer show a selected state.

**Checked:** All 15 checks in `tests/check.py` passed. The page was opened from disk in Chrome at 1100 and 375 pixels wide, and the main controls were clicked by a script. The notebook ran from start to finish locally with the short `--quick` setting; it has not been run on Colab.

**References:** Titles, authors and venues were checked with web searches. The papers themselves were not read in full by the AI.
