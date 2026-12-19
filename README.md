# EXCISE

**English** · [Čeština](README.cs.md)

**EXCISE makes a large language model smaller by removing whole experts that other experts can stand in for.**

It removes **64 of 256 experts in every layer** of Qwen3.5-35B-A3B (25 %, about 8 of its 35 billion parameters), and the mean benchmark accuracy drops by only **0.24 %**. Loading, measuring and choosing takes about **80 seconds** on one H200 GPU. The remaining experts are not changed at all.

EXCISE started as a rebuild of [RAZOR](https://arxiv.org/abs/2609.30465) and then replaced its selection step with one that beats it at 25 %.

## 1. What is a Mixture of Experts?

A language model is a program that receives text and guesses what comes next. It contains billions of numbers called **parameters**. Nobody wrote them by hand. They come from **training**: the model guessed the next words in a huge amount of text, and after each mistake the parameters were adjusted a little.

The computation runs in consecutive steps called **layers**. The output of one layer is the input of the next, like a pipeline. Qwen3.5-35B-A3B has 40 of them.

A Mixture of Experts (MoE) model has many small computations in each layer instead of one big one. They are called **experts**, and each has its own parameters. Only some of them run for each word. The **router** chooses them, much like a load balancer chooses servers, except that it decides by the content of the request.

![The router scores every expert, the best ones and the shared expert produce the output](docs/images/01_moe.en.svg)

The model writes text token by token (a token is a word or a piece of one). In the picture it already has “There sits a **cat**” and is working out what comes next.

In every layer, this happens to the token “cat”:

1. The **router** gives every expert a score.
2. Only the **experts with the best scores** run. Higher score, bigger say in the result.
3. The **shared expert** runs for every token.
4. Their outputs are **added together** and continue to the next layer.

The picture is simplified. Qwen3.5-35B-A3B picks the best **8 of 256** experts in each of its 40 layers, plus one shared expert.

**The problem:** only 8 experts run at a time, but all 256 have to be stored in memory. They hold about 32 of the model's 35 billion parameters.

## 2. How does the router choose the experts?

With one **matrix multiplication**:

![The router matrix multiplied by the token vector gives the score of every expert](docs/images/02_router.en.svg)

1. **The token is an array of 2048 numbers** (a vector). Every layer changes these numbers according to the preceding words, so "bank" by a river and "bank" with money end up with different numbers.
2. **The router is a matrix of 256 × 2048 parameters.** Each row belongs to one expert.
3. **Matrix × vector = 256 scores**, one for each expert. A softmax turns them into shares that add up to 100 %.
4. **The 8 experts with the highest scores run** (3 in the picture). Their shares are rescaled so that these 8 add up to 100 % again. These are the **weights** that say how much each expert's output counts.

The rest of the ranking matters too. The **9th best expert** is next in line, and EXCISE relies on that.

<details>
<summary>Will the same experts win for other tokens?</summary>

Not necessarily. Another token resembles other rows, so other experts win. Over a large amount of text some experts are chosen often, some rarely.

</details>

## 3. What do we remove?

**Whole experts.** With an expert go all its parameters and its row in the router matrix, so the router cannot choose it anymore:

![Removing whole experts deletes their parameters and their router rows](docs/images/03_experts.en.svg)

The parameters are really deleted, not filled with zeros. The result is an ordinary model of the same architecture, only with 192 instead of 256 experts per layer. It loads and runs with the same code as the original.

Nothing else changes: the remaining experts, the shared expert, the attention and the router rows that stay keep their exact values.

<details>
<summary>How does this differ from SHEAR?</summary>

SHEAR keeps every expert and makes each one narrower. EXCISE keeps the remaining experts whole and deletes the others. EXCISE is coarser, but the smaller model runs with standard kernels and needs no repair of the remaining weights.

</details>

<details>
<summary>Why 25 %?</summary>

It is the default, and you can change it. At 25 % the model stays close to the original. At 40 % the losses become clearly visible (see section 9).

</details>

<details>
<summary>Do all layers lose the same number of experts?</summary>

Yes, 64 in each of the 40 layers. Choosing a different number per layer is one of the ideas not tried yet.

</details>

## 4. What happens to tokens that used a removed expert?

The router still picks the 8 best experts, just from the ones that remain. **The next best expert steps in** and the weights are rescaled to 100 % again:

![When an expert is removed, the next best one steps in](docs/images/04_refill.en.svg)

This happens automatically in the pruned model, without any extra code. The selection has to account for it, because the result depends on how good the stand-in is.

**This is the most important detail of the whole method.** Without the stand-in, RAZOR's scores drop GSM8K (maths word problems) by 14.6 %. With it, GSM8K stays at the original level.

## 5. Which experts can be removed?

We let the model work and watch what it does. We run **texts and prompts from 8 areas** through it, which we call the **calibration data**. It works like a profiler: run the program on typical inputs and measure what it really uses.

For each expert we ask: **how much would the output of the layer change if the expert disappeared and the router used the next best one instead?**

- **Big change:** the expert does something nobody else does, so we keep it.
- **Small change:** other experts say nearly the same thing, so we remove it.

![Expert B says almost the same as expert A, expert C is unique](docs/images/05_replaceable.en.svg)

<details>
<summary>Which datasets do we use?</summary>

The same `extended` calibration set as SHEAR, cached on the `shear-cache` volume. EXCISE uses the first half of every area, 852,000 tokens in total.

| Area | Dataset |
|---|---|
| General text | WikiText-2 |
| Multilingual | Aya |
| Knowledge | MMLU auxiliary training set |
| Reasoning | GSM8K, MathQA |
| Mathematics | MATH |
| Code | MBPP |
| Science | SciQ |
| Dialogue | UltraChat 200k |

Calibration uses only training data. Quality is measured on separate test data.

</details>

<details>
<summary>Why not simply remove the least used experts?</summary>

We tried it. Removing the 64 least used experts per layer drops the mean accuracy by 9.5 % and GSM8K by 45 %. A rarely used expert can be the only one that handles certain tokens well.

</details>

## 6. How do we measure it fast?

Trying every removal and running the model again would take days. Instead, **one forward pass records everything needed to calculate the effect of any removal exactly**.

![One pass records how the outputs of the 16 best experts overlap](docs/images/06_statistics.en.svg)

For each token in each layer:

1. The router ranks the experts. We take the **16 best**: the 8 that really run and the 8 next in line.
2. All 16 experts run on the token, and we compute their outputs.
3. A custom Triton kernel computes the **Gram matrix** of these 16 outputs: 16 × 16 numbers saying how similar each pair of outputs is.
4. The same kernel also adds up the 8 real outputs, so the model keeps running exactly as before and the next layer sees the original values.

We store only the 16 expert numbers, their router shares and the Gram matrix, about 1 KiB per token and layer.

**Why is that enough?** The layer's output is a weighted sum of expert outputs. Any removal only changes the weights: the removed expert gets 0, the stand-in gets its share and everything is rescaled. The change of the output can therefore be calculated from the Gram matrix alone, without running any expert again.

<details>
<summary>The formula</summary>

For one token, let `o₁ … o₁₆` be the outputs of its 16 best experts and `w` the original weights (non-zero only for the first 8). The layer's expert output is `y = Σ wᵢ oᵢ`. After a removal the router produces new weights `w′`, and

```
‖y − y′‖² = ‖Σ (wᵢ − w′ᵢ) oᵢ‖² = (w − w′)ᵀ G (w − w′),   where G = O Oᵀ is the Gram matrix
```

This is exact, not an approximation. The relative error of a layer is the sum of `‖y − y′‖²` over all tokens divided by the sum of `‖y‖²`.

</details>

<details>
<summary>What makes the pass fast?</summary>

- The 16 experts of all tokens run as two grouped matrix multiplications (`torch._grouped_mm`): tokens are sorted by expert, and every expert processes its whole group at once.
- A Triton kernel computes the SwiGLU activation between the two multiplications.
- A second Triton kernel reads each token's 16 outputs once and produces both the Gram matrix and the normal layer output, in fp32.

The pass over 852,000 tokens takes **30 seconds** on an H200. Its peak memory use is 138 GiB, close to the GPU's limit.

</details>

<details>
<summary>Why 16 and not all 256 experts?</summary>

A token can only be affected by an expert in its top 8 and can only get a stand-in from just below. With 16 recorded experts, up to 8 of a token's experts can be removed before the list runs out. That is enough even at 40 %.

</details>

## 7. Which experts do we remove?

Here EXCISE differs from RAZOR.

**RAZOR** scores each expert on its own: how big the error would be if only this one expert were removed from the full model. Then it sorts the scores and removes the 64 lowest.

**EXCISE** removes experts **one at a time**. After each removal it calculates the scores again, given the experts that are already gone:

![RAZOR scores experts one by one, EXCISE removes them one at a time](docs/images/07_selection.en.svg)

Why it matters: two experts can be **twins** that say nearly the same thing. Each one alone looks replaceable, because the other covers for it. RAZOR therefore removes both, and their work is lost. EXCISE removes one, recalculates, sees that the other has become important and keeps it.

| | RAZOR | EXCISE |
|---|---|---|
| **What is scored** | Each expert alone, in the full model | The extra error of removing an expert, given those already removed |
| **How experts are chosen** | Score once, sort, remove the lowest 64 | Remove one at a time, recalculate after each |
| **Interactions between experts** | Ignored; the paper itself says the scores are not additive | Included exactly |
| **Stand-in expert** | Always the 9th best, even if it was removed itself | The best expert that is still kept, exactly as the pruned model routes |
| **Goal** | A ranking | Directly the smallest total output error on the calibration data |

<details>
<summary>Isn't recalculating after every removal slow?</summary>

No. Removing an expert only changes the tokens that had it among their 16 best, about 3 % of all tokens. Only those are recalculated. The whole selection for all 40 layers takes **5–8 seconds**.

</details>

### Rare and frequent experts

The total error favours removing experts that few tokens use: even if each of those tokens loses a lot, there are few of them. The parameter **α** decides how much such experts are protected:

![α decides how much rarely used experts are protected](docs/images/08_alpha.en.svg)

- **α = 0:** the total error counts. Rare experts go first.
- **α = 1:** the error per token counts. Rare but important experts are protected.
- **α = 0.25** was the best compromise in our experiments.

<details>
<summary>What else did we try?</summary>

We tried giving tokens different weights in the error, so that tokens with a small output count more:

- **Square root weighting:** about the same as equal weights (−0.76 % mean accuracy).
- **Relative weighting**, where each token's error is divided by its output size: GSM8K drops by 77 %. Equal weights for all tokens work best.

</details>

## 8. The whole process

![Load, measure, select, remove and evaluate](docs/images/09_steps.en.svg)

1. **Load** the model from the Modal volume (43 s).
2. **Measure:** one forward pass over the calibration data (30 s).
3. **Select:** choose 64 experts in each layer (6 s).
4. **Remove:** delete their parameters and router rows.
5. **Evaluate:** benchmarks and perplexity (about 7 minutes).

No step trains anything and no remaining weight is changed.

## 9. How good is the result?

We compared EXCISE with other ways of choosing experts, all removing 25 % of the experts from the same model with the same calibration data:

![Drop in mean accuracy after removing 25 % of the experts](docs/images/10_results.en.svg)

**Mean accuracy** is the average over 7 benchmarks: ARC-Challenge, ARC-Easy, PIQA, HellaSwag, WinoGrande, MMLU and GSM8K. **Perplexity** says how unsure the model is about the next word. Lower is better, so a small increase means a small loss of quality.

The best setting in detail:

![EXCISE with α = 0.25: accuracy change and perplexity increase](docs/images/11_benchmarks.en.svg)

<details>
<summary>All results at 25 %</summary>

Changes relative to the original model. "Layer error" is the relative error of the expert output on the calibration data, averaged over layers.

| Method | Mean accuracy | GSM8K | MMLU | Perplexity, general | Perplexity, multilingual | Layer error |
|---|---|---|---|---|---|---|
| Original model | 0.782 | 0.876 | 0.833 | 6.80 | 6.21 | — |
| REAP | −11.1 % | −59.4 % | −9.4 % | +12.7 % | +9.0 % | 0.093 |
| Usage frequency | −9.47 % | −45.2 % | −9.16 % | +5.8 % | +9.8 % | 0.062 |
| RAZOR without stand-in | −2.99 % | −14.6 % | −6.42 % | +6.7 % | +7.5 % | 0.069 |
| RAZOR (our rebuild) | −1.05 % | +0.5 % | −4.53 % | +6.9 % | +8.0 % | 0.071 |
| EXCISE, α = 0 | −0.78 % | +2.3 % | −5.37 % | +3.1 % | +8.6 % | 0.041 |
| EXCISE, α = 0.5 | −2.54 % | −11.0 % | **−3.26 %** | **+3.0 %** | +8.4 % | 0.044 |
| **EXCISE, α = 0.25** | **−0.24 %** | **+3.65 %** | −4.21 % | +3.2 % | **+8.0 %** | 0.042 |

</details>

- **At 25 % the model stays very close to the original.** ARC, PIQA, HellaSwag and WinoGrande are within about 1.6 %, and GSM8K is even slightly higher.
- **The remaining losses are MMLU** (−4.2 %) **and multilingual text** (+8 % perplexity). Every method loses most there.
- **REAP**, a widely used method, collapses on GSM8K (−59 %) already at 25 %.
- **Each setting trades reasoning against knowledge.** α = 0.5 loses the least on MMLU but 11 % on GSM8K.

### What about 40 %?

At 40 % (102 of 256 experts removed per layer) the losses grow with every method, and EXCISE no longer wins:

![40 % of the experts removed: RAZOR against EXCISE](docs/images/12_ratio40.en.svg)

EXCISE still matches each layer's original output much better (layer error 0.103 against RAZOR's 0.185) and has lower perplexity. Even so, RAZOR wins on the benchmarks because it keeps GSM8K. At this ratio, matching each layer's output on mostly plain text no longer tracks reasoning ability. MMLU drops by about 10 % or more with every method.

<details>
<summary>What could help at 40 % (not tried yet)</summary>

1. **Measure each layer on the already pruned model**, as SHEAR does, so that later layers can correct the errors of earlier ones instead of adding to them.
2. **Repair the remaining experts** with a closed-form fit, so that they take over the work of the removed ones.
3. **More reasoning and chat data in the calibration**, as in the RAZOR paper. The current set is mostly plain text.
4. **Briefly retrain only the router** ([Router KD](https://arxiv.org/abs/2603.02217) reports about 2 hours on a similar Qwen model).
5. **A different number of removed experts per layer.**

</details>

### Limitations

- **Tested on one model only**, Qwen3.5-35B-A3B. The RAZOR paper used Qwen3.6-35B-A3B, so its numbers are not directly comparable with ours.
- **One run per setting** with 500 questions per benchmark (250 for GSM8K, 20 per MMLU subject). Differences below about 1 % may be noise.
- **50 % was not tried.**

## 10. Run it

You need [uv](https://docs.astral.sh/uv/) and a [Modal](https://modal.com) account, where the GPU runs. EXCISE reads the model and the calibration data from the `shear-cache` volume, so prepare it first with SHEAR's `prefetch_assets`. Results go to the `excise-results` volume.

```sh
# 1. Check the statistics kernels against the original model
uv run modal run modal_app.py::verify

# 2. Choose experts for several settings in one pass, then evaluate each on its own GPU
uv run modal run modal_app.py::sweep --configurations '[
  {"method": "greedy", "ratio": 0.25, "alpha": 0.25},
  {"method": "razor", "ratio": 0.25}
]'

# 3. Prune and evaluate a single model, optionally save it
uv run modal run modal_app.py::prune_model --method greedy --ratio 0.25 --export
```

Available methods: `greedy` (EXCISE), `razor`, `loo` (RAZOR without stand-in), `reap` and `frequency`. The `greedy` method also accepts `alpha` and `weighting` (`uniform`, `sqrt` or `relative`). `prune_model` does not take `alpha` yet, so use `sweep` for α = 0.25.

The baseline of the original model is computed once and reused. The results above were measured with lm-eval; to repeat that exactly, pass the same task limits:

```sh
uv run modal run modal_app.py::sweep --configurations '[{"method": "greedy", "ratio": 0.25, "alpha": 0.25}]' \
  --limits '{"arc_challenge": 500, "arc_easy": 500, "piqa": 500, "hellaswag": 500, "winogrande": 500, "mmlu": 20, "gsm8k": 250}'
```

Without `--limits`, evaluation uses a faster path that scores pre-tokenised benchmark requests directly (`excise/benchmarks.py`, prepared once with `modal_app.py::prepare_benchmarks`). It has not been checked against lm-eval yet, so compare its results only with a baseline computed the same way.

Chosen experts are saved to `selections/`, scores to `evaluations/` and exported models to `models/` on the `excise-results` volume.
