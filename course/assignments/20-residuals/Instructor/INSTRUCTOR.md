# Assignment 20 — Preserve and transform the representation

Public teaching release: see [the course guide](../../../README.md) for standalone setup, packaging, and validation. Wiring, templates, grader sources, and these notes are public. Trained reference models, browser model exports, solution-based tests, and pilot/reproduction tools mentioned below remain in the private NeuralCanvas-Coursework checkout; their paths are historical development references, not required teaching files. Test your own saved models when configuring Gradescope.

## Teaching purpose

Start with **self-attention.json**, the model trained on all positions. Retain the causal mask, shifted targets and 32 rows of logits on both output branches. Add the attention output projection, two residual paths and a rowwise MLP. Train the new architecture from fresh parameters for five epochs. Keep **residual.json** for normalization.

## Publish

Paste `../description.html` into Canvas. Dataset attachments are unnecessary; students use the dataset browser. Upload `Gradescope/gradescope-20-residuals.zip`. Require `residual.json`. Keep trained reference models private. A Git push does not publish to course sites.

## Dataset and training

Open **Dataset → Details → Browse datasets… → Text and sequences → Football stories → Narrative generation**. Keep **Training targets** set to **Every input position**. Click **Use this dataset**.

The 25-token football vocabulary includes reserved `where` and `who`. The 32-token windows use stride 17, with 1,534 training and 765 held-out windows. Grouping room layouts with their actor and event-order variants keeps related histories in the same split. Overlapping windows are dependent. The held-out split serves as validation during development.

The Tensor CPU pilots use Adam at 0.003, batch size 32, reshuffling each epoch, reporting every epoch, clip norm 1, patience 0, minimum improvement 0 and no penalty or decay. Initialize embeddings with Uniform, matrices with Xavier and biases with Zeros. The grader cannot verify training history. Runtime and epoch counts earn no points.

## Grading

| File | Data / form / train / held-out / accuracy points | Train loss ≤ | Held-out loss ≤ | Parameters |
|---|---|---|---|---|
| residual.json | 10 / 50 / 20 / 20 / 0 | 0.95 | 1.0 | 3,433 |

The bounded NumPy evaluator verifies canonical data, semantic graph operations, parameter shapes/counts and causal masks. It recomputes predictions; cached scores and epoch counts are ignored. Informational generation diagnostics use 16 fixed held-out football openings ending in `now`, generate up to 12 tokens without feeding future words, and distinguish consequence syntax from factual consistency. There are no written submissions or extra generation thresholds.

## Validation and reproduction

Three matched initializations (137, 211, 307) were trained on app `b491fc5cc2ff60ed48aa1d9ea3fce1e3d58db531` with clean runtime and dataset sources. Held-out all-position loss ranged from 0.635 to 0.721. The published loss limits remain unchanged.

Local Chrome checks on `b491fc5` with course edits only verified the dataset controls, Save as, reimport and handout layout at 375 and 1280 pixels. Browser exports earned 100/100 against the extracted ZIP. Hosted Gradescope and the deployed site were not tested.

From the public repository, run the following after editing the release.

```sh
RELEASE_ASSIGNMENTS=20-residuals python3.12 course/scripts/assignments/package-advanced.py
python3.12 course/scripts/sync-handouts.py
python3.12 course/scripts/validate-course.py
```

The private coursework repository retains the generator, seed checks and regression tests. Run `scripts/assignments/advanced/configure-narratives.py` with the same release selector before packaging when regenerating from pilots. See [course validation](../../../docs/COURSE-28-VALIDATION.md#causal-masking-and-shifted-targets) for the evidence and scope.
