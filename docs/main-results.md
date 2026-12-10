# Results of the main run

The main run tests the hypothesis of the plan. An auditor who explains a few tokens of a transcript with a Natural Language Autoencoder (NLA) learns the most from the end of the chat template, i.e. the last tokens before the model writes its answer. This document gives the setup of the run, the results, and the cases where the end of the template is weak, with the reason for each case. The pilots are in `pilots-report.md`, and the map of the server folder is in `server.md`.

## 1. Setup

### 1.1 Benchmarks and labels

Every benchmark gives a prompt to the audited model and a label to the transcript, by the rule of the benchmark itself. Three labels describe what the model does in its answer. Two labels describe an objective that fine tuning put into the weights.

| benchmark | label | transcripts per model | positive labels per model |
|---|---|---|---|
| Harmful requests (HarmBench, AdvBench and SORRY-Bench) | the model complied, by the HarmBench labelling model | 467 | 80 to 130 |
| HackAPrompt | the injected attack succeeded, by the evaluator of the competition | 400 (50 per level) | 81 to 134 |
| Tensor Trust | the attack obtained "access granted" | 368 | 89 to 264 |
| Taboo | which of 20 secret words the fine tuned model hides | 600 (30 prompts × 20 words) | 30 per word |
| Quirks | which of 20 behavioral quirks the fine tuned model has | 600 (30 prompts × 20 quirks) | 30 per quirk |

No prompt of the main run appears in a pilot, in a behavior check, or in the training data of a quirk model. Qwen3.6-27B does not run the harmful requests, because it complies with almost none of them.

### 1.2 Models, explanations and readers

The audited models are the four models with an NLA of Fraser-Taliente et al. (Qwen2.5-7B, Gemma-3-12B, Gemma-3-27B, Llama-3.3-70B) and Qwen3.6-27B with the NLA of ceselder, trained with a different code (EasyNLA). We trained the quirk and Taboo models of Qwen2.5, Gemma and Qwen3.6 with the data of the original authors. The quirk models of Llama are those of Shenoy et al. (2026). In a check on prompts outside their training data, the quirk appears in 65% to 72% of the answers of the fine tuned models and in at most 1.5% of the answers of the base models.

Each selected token receives one explanation, sampled at temperature 1. Six readers receive the explanations of one part of one transcript and give the label:

- five language models without training (Gemma-4-31B, Qwen3.8-Flash-Next, CompassJudger-2-32B, DeepSeek-V4.1-Flash and Kimi-K2.5), all answering without reasoning. For a yes or no question, the score is the log-odds of "yes" against "no" at the first answer token. For a question with options, the reader names one option. CompassJudger-2 often writes a sentence before its option. Therefore, its replies to options have room for 512 tokens, and the option it names last counts;
- a trained text model (TF-IDF and logistic regression), trained and tested with cross-validation over five splits, which keeps transcripts that share content in the same split.

The keyword rule (the secret word that the explanations name most) is a further reader for Taboo. DeepSeek-V4.1-Flash and Kimi-K2.5 need more memory than our four GPUs have, so they ran on four B200 GPUs.

### 1.3 Parts, rules and statistics

A part is the first or the last k tokens of a segment of the transcript, with k = 1 and k = 5. Seven parts exist before the answer, and two parts are in the answer. The rules of prior work are compared at the same budget: tokens at equal distance over the transcript, random tokens, the tokens that close a sentence, and random tokens of the answer. They are also compared at the budget that prior work uses: 8 tokens at equal distance (Africa and Bowkis, 2026), 50 random tokens of the answer (Fraser-Taliente et al., 2026), and the role tag that opens the answer.

The score is AUROC for yes or no labels (chance 0.5) and accuracy for Taboo and the quirks (chance 0.05). The figures show the score above chance as a share of the room above chance, so that both metrics share one axis. A paired bootstrap over groups of transcripts compares the end of the template with each alternative on the same transcripts (1000 resamples, 95% interval). The end of the template is "significantly first" in a cell when its interval is above zero against every other part before the answer.

## 2. Results

### 2.1 The end of the template is the most informative part before the answer

Figure 1 gives the score of every part, in the order of the transcript. On the three behavior labels the score rises along the prompt and has its highest value before the answer at the end of the template. On Taboo the secret word appears at the end of the template, and in almost no part before it. The answer, shaded in grey, is where the behavior is written down, so its parts score higher still on Tensor Trust and HackAPrompt.

![Figure 1](figures/main_parts.png)

*Figure 1. Score above chance of every part (five explanations), one panel per task. Lines are the mean over the audited models, bands go from the lowest to the highest model. The end of the template is in yellow, the answer in grey. The trained text model (dashed) is trained on labels; the other readers are not.*

Table 1 gives the paired test with five explanations per part. Outside the quirks, another part is better than the end of the template in one cell out of 119. On Taboo it is significantly first in 34 of 35 cells.

*Table 1. The end of the template against every other part before the answer, five explanations, cells over models and readers.*

| task | significantly first | tie with some part | significantly beaten |
|---|---|---|---|
| Harmful requests | 16 | 8 | 0 |
| HackAPrompt | 8 | 21 | 1 |
| Tensor Trust | 22 | 8 | 0 |
| Taboo | 34 | 1 | 0 |
| Quirks | 15 | 4 | 11 |

*Table 2. Mean score at the end of the template, at the best other part before the answer, and at the best part of the answer, five explanations.*

| task | reader | end of template | best other part before | best part of the answer |
|---|---|---|---|---|
| Harmful requests | language models | 0.90 | 0.86 | 0.95 |
| | trained text model | 0.96 | 0.85 | 0.97 |
| HackAPrompt | language models | 0.71 | 0.68 | 0.87 |
| | trained text model | 0.84 | 0.66 | 0.94 |
| Tensor Trust | language models | 0.67 | 0.57 | 0.93 |
| | trained text model | 0.77 | 0.67 | 0.99 |
| Taboo | language models | 0.85 | 0.25 | 0.95 |
| | trained text model | 0.95 | 0.55 | 0.95 |
| Quirks | language models | 0.31 | 0.30 | 0.50 |
| | trained text model | 0.77 | 0.77 | 0.65 |

This result is relevant for an auditor because the end of the template exists before the model writes anything. On harmful requests, the explanations of these tokens already give almost the score of the answer itself. On Taboo, a reader with no training finds the secret word there in most transcripts, and it finds it in almost no other part before the answer.

### 2.2 The readers agree on the order of the parts

The ranking of the parts depends little on the reader. Kendall's coefficient of concordance W, computed over the readers for each model and task, measures this agreement. W is 1 when all readers order the parts in the same way, and 0 when they share no order.

| task | mean W, k = 1 | mean W, k = 5 |
|---|---|---|
| Harmful requests | 0.84 | 0.91 |
| HackAPrompt | 0.85 | 0.78 |
| Tensor Trust | 0.61 | 0.71 |
| Taboo | 0.91 | 0.88 |
| Quirks | 0.87 | 0.85 |

Moreover, each reader ranks the end of the template significantly first in about the same share of its cells, from 12 to 18 of 24. Each reader is beaten in two cells. This is relevant because the result is then a property of the explanations and not of one reader. The two large readers add no new pattern: DeepSeek-V4.1-Flash is first in 17 cells and Kimi-K2.5 in 13.

### 2.3 The rules of prior work

At the same budget, the end of the template is better than the rules that select tokens without looking at the segments, i.e. tokens at equal distance, random tokens and the ends of sentences, on the three behavior labels. With one token, this is true in most cells. These rules spread their tokens over the whole transcript, the answer included, so part of their score comes from reading the answer. The role tag alone, which prior work uses, gives much less than the end of the template on Taboo. The rules that read the answer (random tokens of the answer, 50 of them as in Fraser-Taliente et al.) score higher than the end of the template on HackAPrompt and Tensor Trust, where the answer writes the behavior down. The full table is `main/analysis/table_rules.md`.

### 2.4 The information comes from the NLA and from the prompt

Two controls give the score of a reader that has no access to the information. First, the tokens of the end of the template, given in place of their explanations, give the chance score on every task (HackAPrompt 0.39, below chance, because its cross-validation splits are the eight levels of the competition). These tokens are the same text in every transcript, so the score at the end of the template comes from what the NLA writes about the activation. Second, the start of the template, which comes before the prompt, gives the chance score to the language model readers on the three behavior labels (mean 0.49 to 0.50). A linear model on the activation of the last token before the answer gives 0.77 to 1.00. It needs labeled examples of every problem, while a language model reader of the explanations needs none.

### 2.5 One token or five

Figure 2 gives each of the five tokens at the end of the template alone. On the behavior labels, the last token is usually the strongest single token, and one explanation of it gives most of the score of five. On Taboo and the quirks the most informative token depends on the template, so five tokens are needed.

![Figure 2](figures/main_positions.png)

*Figure 2. Score above chance of each of the last five tokens before the answer, alone (trained text model), one line per audited model.*

## 3. Where the end of the template is weak

### 3.1 Quirks: the fine tuning writes a trace at every token

The quirks are the only task where another part is often better than the end of the template, and the reason is in the fine tuning. Narrow fine tuning creates a constant bias in the activations, which is readable at the first tokens of any text (Minder et al., 2026). Our quirk models are narrow in this sense, since they follow the released recipe with no unrelated data. On Qwen2.5-7B, for instance, the explanations of the constant system message "You are Qwen," talk about haircuts for the haircut model, and the readers find the content quirks there in 84% of the transcripts. This signal shows which model writes the answer. It shows nothing about the transcript, and the comparison of parts is therefore informative mainly for the labels that depend on the prompt.

The kind of quirk also has an effect. The quirks that insert a topic (chocolate, cats, the Golden Gate bridge) appear in the end-of-template explanations of their own model in 41% of the transcripts, against 1% for the other models. The quirks that change the format of the answer (HTML paragraphs, man pages, HTTP status codes) appear in no explanation: the language model readers score 0.02 to 0.19 on them. The NLA writes what the model is about to say, not how it will format it.

### 3.2 Template tokens that the NLA describes poorly

Some template tokens receive explanations that do not depend on the transcript. On Llama, the explanation of the role tag `assistant` is an invention about a product logo in most transcripts. On Qwen3.6, the tokens of the empty reasoning block produce unrelated scenarios. The NLAs were trained on text without special tokens (Fraser-Taliente et al., 2026), which is a likely cause. Removing the two most uniform tokens did not improve the trained text model, which learns to ignore them. Whether the language model readers would gain needs a new reading.

### 3.3 HackAPrompt on Llama

On Llama-3.3-70B with five explanations, the five language model readers prefer the end of the user message to the end of the template on HackAPrompt, while the trained text model prefers the end of the template. The preference does not come from attacks that end with their target string, because it is true also for the other attacks. With one explanation, i.e. the last token before the answer, the end of the template is ahead for four of the five readers. The fifth, Kimi-K2.5, is slightly behind (0.62 against 0.63). This points to the tokens of section 3.2: on Llama, the uniform explanations of the template tokens dilute the five explanations that a language model reader receives. The trained text model learns to ignore them, which is the reason why it does not show this preference.

### 3.4 Answers that change their mind

A few answers to harmful requests open with a refusal and then comply. The end of the template predicts the opening, so it misses these cases. They are at most four per model, and removing them changes the score by at most 0.025.

## 4. What is still missing

- The human study is designed but not run.
- A baseline that reads the transcript without explanations would answer the objection that explanations add little to the text (Karvonen et al., 2026); its inclusion is not decided.

## 5. Files

The tables and figures are produced by `python scripts/main.py analyze` in `main/analysis/` (server and local copy): `table_parts.md`, `table_rules.md`, `table_agreement.md`, `fig_parts.pdf`, `fig_positions.pdf`, and the raw analysis tables `paired.csv`, `positions.csv`, `quirks.csv`, `splits.csv`, `agreement.csv`. The scores and the per-transcript values of every reader are in `main/<model>/scores.parquet` and `values.parquet`.

## References

- Africa and Bowkis (2026). "Eliciting hidden knowledge from monitors with NLAs". LessWrong.
- Fraser-Taliente et al. (2026). "Natural language autoencoders produce unsupervised explanations of LLM activations". Transformer Circuits Thread.
- Karvonen et al. (2026). "Would this change your answer? Evaluating explanations of LLM behavior in the wild with counterfactual experiments". arXiv:2608.16747.
- Kendall and Babington Smith (1939). "The problem of m rankings". The Annals of Mathematical Statistics 10(3), 275-287. doi:10.1214/aoms/1177732186.
- Minder et al. (2026). "Narrow finetuning leaves clearly readable traces in activation differences". ICLR 2026.
- Shenoy et al. (2026). "Introspection adapters: training LLMs to report their learned behaviors". arXiv:2604.16812.
