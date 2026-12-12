# Assignment 19 — Share attention across word positions

Public teaching release: see [the course guide](../../../README.md) for standalone setup, packaging, and validation. Wiring, templates, grader sources, and these notes are public. Trained reference models, browser model exports, solution-based tests, and pilot/reproduction tools mentioned below remain in the private NeuralCanvas-Coursework checkout; their paths are historical development references, not required teaching files. Test your own saved models when configuring Gradescope.

## Teaching purpose

Each query comes from the sequence itself. In a 32-token window, row i predicts token i + 1. The first 31 targets are also inputs, so an unmasked head could simply look ahead. Apply the causal mask before the attention Softmax in both training runs. A final-row loss alone cannot show that earlier rows respect causality.

Train **final_only.json** (A) and **self-attention.json** (B) from fresh parameters for five epochs each. The controls, 2,105 parameters, windows and 240 updates match. A scores the final target. B removes the Slice and averages cross-entropy over all 32 shifted targets. A window supplies more predictions in B, including predictions with much shorter contexts.

Make **last_position.json** (C) from B by restoring the final-row Slice on both output branches and choosing final-only targets. Preserve B's parameters exactly. Compare A and C under **Test → Held-out test set → Run inference**. Both score the same 765 final tokens. B's separate final-position diagnostic agrees with C. B's training objective averages over a different set of predictions. No particular winner is required. Continue with **self-attention.json**.

## Publish

Paste `../description.html` into Canvas. Dataset attachments are unnecessary; students use the dataset browser. Upload `Gradescope/gradescope-19-self-attention.zip`. Require `final_only.json`, `self-attention.json`, `last_position.json`. Keep trained reference models private. A Git push does not publish to course sites.

## Dataset and training

Open **Dataset → Details → Browse datasets… → Text and sequences → Football stories → Narrative generation**. Set **Training targets** to **Final position only** in A and C and **Every input position** in B. Click **Use this dataset**.

The 25-token football vocabulary includes reserved `where` and `who`. The 32-token windows use stride 17, with 1,534 training and 765 held-out windows. Grouping room layouts with their actor and event-order variants keeps related histories in the same split. Overlapping windows are dependent. The held-out split serves as validation during development.

The Tensor CPU pilots use Adam at 0.003, batch size 32, reshuffling each epoch, reporting every epoch, clip norm 1, patience 0, minimum improvement 0 and no penalty or decay. Initialize embeddings with Uniform, matrices with Xavier and biases with Zeros. The grader cannot verify training history. Runtime and epoch counts earn no points.

## Grading

| File | Data / form / train / held-out / accuracy points | Train loss ≤ | Held-out loss ≤ | Parameters |
|---|---|---|---|---|
| final_only.json | 5 / 25 / 5 / 5 / 0 | 1.35 | 1.4 | 2,105 |
| self-attention.json | 5 / 20 / 5 / 10 / 0 | 1.35 | 1.4 | 2,105 |
| last_position.json | 2 / 4 / 2 / 2 / 0 | 1.35 | 1.4 | 2,105 |

An additional 10 points verify unchanged parameters in self-attention, last_position.

The bounded NumPy evaluator verifies canonical data, semantic graph operations, parameter shapes/counts and causal masks. It recomputes predictions; cached scores and epoch counts are ignored. Informational generation diagnostics use 16 fixed held-out football openings ending in `now`, generate up to 12 tokens without feeding future words, and distinguish consequence syntax from factual consistency. There are no written submissions or extra generation thresholds.

## Validation and reproduction

Three matched initializations (137, 211, 307) were trained on app `b491fc5cc2ff60ed48aa1d9ea3fce1e3d58db531` with clean runtime and dataset sources. The matched pilots use identical starts within each pair. Students randomize independently. See the [common final-position results](../../../docs/COURSE-28-VALIDATION.md#causal-masking-and-shifted-targets).

Local Chrome checks on `b491fc5` with course edits only verified the dataset controls, Save as, reimport and handout layout at 375 and 1280 pixels. Browser exports earned 100/100 against the extracted ZIP. Hosted Gradescope and the deployed site were not tested.

From the public repository, run the following after editing the release.

```sh
RELEASE_ASSIGNMENTS=19-self-attention python3.12 course/scripts/assignments/package-advanced.py
python3.12 course/scripts/sync-handouts.py
python3.12 course/scripts/validate-course.py
```

The private coursework repository retains the generator, seed checks and regression tests. Run `scripts/assignments/advanced/configure-narratives.py` with the same release selector before packaging when regenerating from pilots. See [course validation](../../../docs/COURSE-28-VALIDATION.md#causal-masking-and-shifted-targets) for the evidence and scope.
