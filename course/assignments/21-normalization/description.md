<!-- Generated from description.html; run course/scripts/sync-handouts.py after editing. -->

# Assignment 21: Normalize the transformer block

**Your starting point and handoff**

| Step | What to use |
| --- | --- |
| Start with | A copy of **residual.json** |
| Modify | Add three Layer norms while keeping both shortcuts, the causal mask and all 32 predictions. |
| Save and keep | **all\_positions.json**. Keep this trained, normalized one-block model for stacking. |

Successive additions and learned transformations can change feature scales. **Layer norm** computes a mean and variance across the features of each token, then applies a learned scale and offset. This differs from fitting Dataset standardization across training examples.

Use the narrative configuration selected below in your Dataset block. It keeps the same football narratives, **25-token vocabulary**, **32-token input windows** and training/held-out split. The targets contain one next-token ID for each input position. Keep the supplied data and split unchanged. Held-out data is validation during development.

Continue using model width **16** and MLP hidden width **32** unless a step explicitly changes a head’s width.

Select your Dataset block and open **Details → Browse datasets…**. Choose **Text and sequences** → **Football stories**. Choose the **Narrative generation** preset. Set **Training targets** to **Every input position**. Click **Use this dataset**. Keep the supplied data and split unchanged.

**Prepared dataset properties**

| Dataset property | Supplied value |
| --- | --- |
| Vocabulary entries | 25, including unknown and padding |
| Input token IDs | 32 |
| Position IDs | 32 |
| Next-token target IDs | 32 |
| Training windows | 1534 |
| Held-out windows | 765 |

## Normalize features within each token

Add Layer norm before attention, before the shared MLP, and immediately before the vocabulary projection. Each normalization has independent learned scale and offset Params of shape **(16)**; initialize scale to **Ones** and offset to **Zeros**. Keep epsilon at **0.00001**.

Wire the graph to implement:

- **R = X + Attention(LN<sub>1</sub>(X))W<sub>O</sub>**
- **H = R + MLP(LN<sub>2</sub>(R))**
- **logits = LN<sub>final</sub>(H)W<sub>vocab</sub> + b<sub>vocab</sub>**

Keep X and R on the shortcuts. Determine which wires must move to normalize only the inputs to the learned branches. Retain the causal mask, shifted targets and all 32 rows of logits for the loss and the separate output Softmax.

Randomize the completed model and train from fresh parameters for **10 epochs in one run**. Save **all\_positions.json**. This trained, normalized one-block model is the starting point for stacking.

## Parameter-count hint

Your completed models should have the following counts. Count individual learned numbers, including embedding tables and biases, and count each shared Param only once.

- **all\_positions.json:** **3,529** trainable parameters.

## Train and save

First set **Training execution** to **Tensor engine · minibatches** to show the Tensor controls. Then follow the Train tab from top to bottom:

**Training settings — Train tab**

| Control | Value |
| --- | --- |
| Epochs per run | 10 |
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
| Layer norm scales | ones |
| Layer norm offsets | zeros |

Apply changed shapes, check the saved Initialize choices, then use **Train → Randomize parameters**. Remove unused Params after an architecture change. Each changed architecture starts fresh; evaluation copies retain their trained values.

## Optional: generate a continuation

In **Dataset → Details → Continue the text**, paste this prompt and try **Most likely** or **Sample → Generate 40 tokens**:

> nora entered bedroom . liam entered kitchen . nora took football . nora entered hall . nora dropped football . now the football is in the hall . end nora entered bedroom . liam entered kitchen . nora took football . nora dropped football . nora entered hall . now

The prompt is longer than 32 tokens, so the app uses its last 32. Short prompts need padding and may behave differently. The sampling controls introduced earlier apply to every generator in this sequence. Use the same prompt to compare Most likely with Sample at temperatures 0.5, 1 and 2, keeping Top-k at 25. Sampling changes token selection without training. A fluent continuation can still misstate a person’s location, the football’s location or who holds it. This inspection is optional; the submitted model itself is the graded artifact.

## Submit and grading

Points below are dataset / model form / training loss / held-out loss. Loss limits are upper bounds. Performance credit requires the assigned architecture. The grader recomputes results from saved parameters; cached scores and declared epoch counts are ignored.

| File | Points | Training loss ≤ | Held-out loss ≤ |
| --- | --- | --- | --- |
| all\_positions.json | 10 / 50 / 20 / 20 | 0.65 | 0.7 |

Accuracy, parameter counts, the separate common final-position diagnostic and generated continuations are informational. No written answers or screenshots are required.

Assignment 21-normalization.
