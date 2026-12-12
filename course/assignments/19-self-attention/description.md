<!-- Generated from description.html; run course/scripts/sync-handouts.py after editing. -->

# Assignment 19: Share attention across word positions

**Your starting point and handoff**

| Step | What to use |
| --- | --- |
| Start with | A copy of **context.json**. Keep the cross-attention model **attention.json** nearby as a reference. |
| Modify | Replace the flattened MLP with causal self-attention. Compare training on the final row with training on every row. |
| Save and keep | **final\_only.json**, **self-attention.json** and **last\_position.json**. Use the all-position model **self-attention.json** next. |

In the cross-attention model a separate question supplied the query. Here each token supplies its own query, and keys and values come from the same sequence. A causal mask lets each row predict the next word without seeing it. Does training on all 32 rows improve the last prediction?

Use **Narrative generation** throughout. Both settings use the same stories, vocabulary, 32-token windows and split. The held-out split is validation data. Choose **Final position only** targets in Parts A/C and **Every input position** in Part B.

For Part A and evaluation copy C: Select your Dataset block and open **Details → Browse datasets…**. Choose **Text and sequences** → **Football stories**. Choose the **Narrative generation** preset. Set **Training targets** to **Final position only**. Click **Use this dataset**. Keep the supplied data and split unchanged.

For Part B: Select your Dataset block and open **Details → Browse datasets…**. Choose **Text and sequences** → **Football stories**. Choose the **Narrative generation** preset. Set **Training targets** to **Every input position**. Click **Use this dataset**. Keep the supplied data and split unchanged.

**Prepared dataset properties**

| Dataset property | Parts A and C: last | Part B: all |
| --- | --- | --- |
| Vocabulary entries | 25, including unknown and padding | 25, including unknown and padding |
| Input token IDs | 32 | 32 |
| Position IDs | 32 | 32 |
| Next-token target IDs | 1 | 32 |
| Training windows | 1534 | 1534 |
| Held-out windows | 765 | 765 |

## Part A — Build a final-position baseline

Start with **Final position only**. Keep the token embedding table from the context model and remove the flattening and hidden MLP. Add learned position embeddings. Use separate **Embedding** blocks for the token and position IDs, each with width **16**. Work out the two table shapes. Call the sum X. Use independent **16 × 16** matrices to project X to Q, K and V.

Compute **QK<sup>T</sup>/4**. Insert **Build → Sequences and attention → Causal mask** before the rowwise Softmax. Row i may attend only to positions 0 through i. Multiply the resulting attention weights by V. Use one shared vocabulary matrix and bias to produce 25 logits at each of the 32 positions.

Use **Slice** to send only the final row of logits to both cross-entropy and the separate output Softmax. Determine the bounds from the context length. Connect the Dataset targets to the loss. Randomize the completed model, train for **5 epochs** and use **File → Save as…** to save **final\_only.json**.

## Part B — Train on shifted next-token targets

In a copy of Part A, switch **Training targets** to **Every input position** in the dataset browser. The same input t<sub>0</sub> … t<sub>31</sub> now has targets t<sub>1</sub> … t<sub>32</sub>. For example, in “liam entered garden .” the row for “liam” predicts “entered” and the row for “entered” predicts “garden”. The final row predicts the token just beyond the window.

Keep the causal mask. Without it, each of the first 31 rows could look ahead at its own target. Remove the final-logits Slice. Send all **32 × 25** raw logits to cross-entropy and to the separate output Softmax. The loss averages 32 next-token predictions per window. They can be computed together during training. Generation still chooses one token at a time.

Keep the same architecture and settings. Randomize again and train from fresh parameters for **5 epochs**. Save **self-attention.json** and keep it for the next assignment.

## Part C — Compare the same held-out prediction

Make an evaluation copy of **self-attention.json**. Switch back to **Final position only** and restore the final-row Slice for both the loss and output Softmax. **Do not randomize or train this copy.** Use **File → Save as…** to save **last\_position.json** with the exact learned parameters from Part B.

For **final\_only.json** and **last\_position.json**, use **Test → Held-out test set → Run inference**. Compare the losses in **Reporting**. Both now score the same final target in each of the 765 held-out windows. Part B’s average over all rows includes shorter contexts and measures a different task. Both training runs use the same windows and number of updates. Random initialization can affect the result, and neither model has to win.

## Parameter-count hint

Your completed models should have the following counts. Count individual learned numbers, including embedding tables and biases, and count each shared Param only once.

- **final\_only.json:** **2,105** trainable parameters.
- **self-attention.json:** **2,105** trainable parameters.
- **last\_position.json:** **2,105** trainable parameters.

## Train and save — Parts A and B only

First set **Training execution** to **Tensor engine · minibatches** to show the Tensor controls. Then follow the Train tab from top to bottom:

**Training settings — Train tab**

| Control | Value |
| --- | --- |
| Epochs per run | 5 |
| Report loss every | 1 |
| Examples per update | 32 |
| Reshuffle training examples each epoch | Checked |
| Exact learning rate | 0.003 |
| Training execution | Tensor engine · minibatches |
| Backend | Tensor CPU |
| Optimizer | Adam |
| Gradient norm limit (0 = off) | 1 |
| Early stopping patience (0 = off) | 0 |

**Loss block → Details → Parameter regularization**

| Control | Value |
| --- | --- |
| Penalty | None |

Tensor CPU is the validated backend. Auto or WebGL may be used; speed depends on the computer and browser. Use the same backend for timed comparisons.

**Param → Initialize choices**

| Param block | Initialize |
| --- | --- |
| Word and position tables | uniform |
| Other matrices | Xavier · matrices |
| Bias vectors | zeros |

Apply changed shapes, check the saved Initialize choices, then use **Train → Randomize parameters**. Remove unused Params after an architecture change. Each changed architecture starts fresh; evaluation copies retain their trained values.

## Optional: generate a continuation

In **Dataset → Details → Continue the text**, paste this prompt and try **Most likely** or **Sample → Generate 40 tokens**:

> nora entered bedroom . liam entered kitchen . nora took football . nora entered hall . nora dropped football . now the football is in the hall . end nora entered bedroom . liam entered kitchen . nora took football . nora dropped football . nora entered hall . now

The prompt is longer than 32 tokens, so the app uses its last 32. Short prompts need padding and may behave differently. The sampling controls introduced earlier apply to every generator in this sequence. Use the same prompt to compare Most likely with Sample at temperatures 0.5, 1 and 2, keeping Top-k at 25. Sampling changes token selection without training. A fluent continuation can still misstate a person’s location, the football’s location or who holds it. This inspection is optional; the submitted model itself is the graded artifact.

## Submit and grading

Points below are dataset / model form / training loss / held-out loss. Loss limits are upper bounds. Performance credit requires the assigned architecture. The grader recomputes results from saved parameters; cached scores and declared epoch counts are ignored.

| File | Points | Training loss ≤ | Held-out loss ≤ |
| --- | --- | --- | --- |
| final\_only.json | 5 / 25 / 5 / 5 | 1.35 | 1.4 |
| self-attention.json | 5 / 20 / 5 / 10 | 1.35 | 1.4 |
| last\_position.json | 2 / 4 / 2 / 2 | 1.35 | 1.4 |

An additional **10 points** require identical learned parameters in self-attention.json, last\_position.json.

Loss limits apply to the selected targets in each file. Parts A and C score only the final row. Part B scores the mean over all rows. Its separately reported final-position loss should match Part C’s held-out loss.

Accuracy, parameter counts, the separate common final-position diagnostic and generated continuations are informational. No written answers or screenshots are required.

Assignment 19-self-attention.
