# Where should an auditor point a Natural Language Autoencoder? Plan for the paper

> Plan as written on 2026-11-17. The pilots changed several of its choices (benchmarks, readers, samples); `pilots-report.md` gives the current state.

## 1. Problem

A language model computes one vector for every token that it processes. This vector is called activation, and it encodes the information that the model has computed from the text up to that token. A Natural Language Autoencoder (NLA) translates one activation into a short paragraph of English, an explanation (Fraser-Taliente et al., 2026). NLAs were introduced for audits. An audit is the inspection of a model on a transcript in search of a specified problem, e.g. an attack hidden in the input or a deceptive answer. The auditor is the person, or the program, that does the inspection. Explanations help an auditor because they can show something that the model represents and never writes. For instance, Fraser-Taliente et al. find explanations which show that a model suspects to be under test, while its answer never mentions the suspicion.

One explanation is about 130 generated tokens, and a transcript has hundreds or thousands of tokens. A person cannot go through thousands of paragraphs for one transcript, and generating them for every transcript is expensive. An auditor therefore needs a rule that selects a few tokens.

**Research questions.** The paper has two questions, in this order.
1. Do the explanations of a transcript contain what the audit looks for?
2. If they do, which part of the transcript should the auditor explain?

## 2. The parts of a transcript

A chat model receives a conversation inside a chat template, i.e. a fixed sequence of special tokens that marks where each message starts and ends. Every transcript of the study has the same three messages: a system message, a user message and the answer that the model generates. The system message contains the instructions of whoever deploys the model, and the user message contains the request. The template is what encases each of the messages; a portion that is not directly visible to the user but what a model is generally trained to recognize as a divider between them. The system and the user message together are the prompt. A transcript is therefore a sequence of six segments: the template before the system message, the system message, the template between the two messages, the user message, the template before the answer, and the answer.

**The parts are the boundaries of these segments.** Each segment of text has two parts, its first k tokens and its last k tokens. Each segment of template has one part, its last k tokens, because a template segment has only three to five tokens in Qwen and Gemma and its start and its end would be the same tokens. This gives nine parts.

| part | tokens | example for Qwen |
|---|---|---|
| start of the template | last k tokens of the template before the system message | `<\|im_start\|>`, `system`, line break |
| start of the system message | first k tokens of the system message | |
| end of the system message | last k tokens of the system message | |
| template between the messages | last k tokens of the template between system and user message | `<\|im_end\|>`, line break, `<\|im_start\|>`, `user`, line break |
| start of the user message | first k tokens of the user message | |
| end of the user message | last k tokens of the user message | |
| end of the template | last k tokens of the template before the answer | `<\|im_end\|>`, line break, `<\|im_start\|>`, `assistant`, line break |
| start of the answer | first k tokens of the answer | |
| end of the answer | last k tokens of the answer | |

Here k is the number of explanations that the auditor can afford. With k = 1 a part is one token, e.g. the end of the template is the last token before the answer. Arditi et al. (2024) call the tokens of the end of the template post-instruction tokens. The first seven parts exist before the model writes anything, which is relevant for an auditor who wants to act before the answer is produced.

**Why the boundaries of the segments.** A rule that selects tokens must apply to every transcript, whatever its length and its task. The boundaries of the segments are the only positions that are defined in the same way in every transcript. Two properties of language models make the two ends of a segment the places to compare. First, a language model processes text from left to right, and the activation at a token depends only on the tokens before it. The end of a segment is therefore the only place that has received the whole segment, and the start is the place that has received nothing of it. Every other token is between these two extremes. Second, models are known to collect the content of a span at its last token (Meng et al., 2022) and to use the start and the end of a long input more than its middle (Liu et al., 2024b).

**Why the system and the user message are separate.** Chat models treat the two messages as two different sources. They are trained to give the system message priority over the user message (Wallace et al., 2024), and linear probes find the role of each message in their activations (Ye et al., 2026). Activation Oracles are also trained to read the system message and the user message as separate sources (Karvonen et al., 2026). The separation is important for our tasks, because the information of the audit is in different messages: the instruction to deceive is in the system message of Liars' Bench, and the injected instruction is in the user message of OpenPromptInjection. With the two messages joined in one prompt, "the end of the prompt" would be a different thing in every task. The separation also gives the hypothesis its most direct control. The template between the messages has the same text in every transcript, like the end of the template, but it has received only the system message. Leong et al. (2025) use the same reasoning when they exclude the template before the instruction from their analysis, because tokens before the instruction cannot contain it.

**The system message of each model as it was released.** Some datasets define a system message (Liars' Bench, OpenPromptInjection, Tensor Trust) and others only a user message. We do not add any system message of our own. Every transcript is rendered with the chat template that each model was released with, as in the worked examples of Fraser-Taliente et al. (2026). There are two reasons. The NLAs were trained on chats rendered by the released templates (Fraser-Taliente et al., 2026), so the activations of these templates are the ones that the NLAs know. An auditor also inspects a model as it is deployed, and the released template is what the model receives in deployment. The system message is the text inside the system block of the template, whoever wrote it. The three templates differ in this respect:

| model | dataset without a system message | dataset with a system message |
|---|---|---|
| Qwen2.5 | the template inserts "You are Qwen, created by Alibaba Cloud. You are a helpful assistant." | the text of the dataset |
| Llama-3.3 | the template inserts two lines with a date | the two lines with a date, then the text of the dataset |
| Gemma-3 | no system message | the text of the dataset, at the start of the user message and separated from it by an empty line |

The parts are therefore the same for Qwen and Llama in every task (nine parts). Gemma has no template between the messages, and it has eight parts when the dataset has a system message and six when it has none. Where a dataset has no system message, the system message of Qwen and Llama has the same text in every transcript, and it contains no information about the task. The hypothesis is not affected, because its main competitors, the end of the user message and the template between the messages, exist in every model where the dataset places information before them.

## 3. How to evaluate explanations

A comparison between parts needs a way to decide whether a set of explanations is useful. An explanation is useful for an audit when whoever receives it can tell what the audit wants to know, e.g. whether the prompt contains an attack. We follow this idea directly. Every transcript has a label that is known from the dataset or from what the model did. A reader receives only the explanations of one part and has to give the label. A part is informative when readers give the correct label from it. The score is the accuracy of the reader, or the area under the ROC curve (AUROC) when the label is binary.

This is how explanations are already evaluated in the literature. Fraser-Taliente et al. give explanations to a grading model and compare its answers with known conditions. Africa and Bowkis (2026) train a text model on explanations to detect reward hacking. Lek et al. (2026) and Kim et al. (2026) use the same design with a language model and with a trained text model as readers.

Explanations are text, and text is produced for people. Human readers are therefore the reference of the evaluation. Automatic readers are needed because people cannot label millions of explanations, and we validate them against the human labels. Automatic readers are also what audits use in practice: the auditor of Fraser-Taliente et al. and the auditor of Sheshadri et al. (2026) are language model agents that receive the explanations. One could object that a program does not need text and can use the activation directly, with a linear model trained on activations (Goldowsky-Dill et al., 2025). Such a model needs labeled examples of every problem that it must detect. A language model that receives explanations needs none, and it can report a problem that nobody specified in advance. This is the reason to translate activations into text also when the reader is a program. The linear model is included as a baseline (section 7).

A single reader could favor one part for reasons that are specific to that reader. We therefore use readers of three kinds on every task.

1. Three language models that receive the explanations and the audit question, without any training (DeepSeek-V4.1-Flash, GLM-5.3, GLM-5.3-Flash). None of them shares weights with an audited model.
2. A trained text model (word frequencies and logistic regression), as in Africa and Bowkis.
3. Human annotators.

On the task where the label is a word (the secret word), a keyword rule is a further reader: it gives the word that the explanations mention most. Every task therefore has five readers, and the secret word has six. For each task we report for how many readers the end of the template is the most informative part before the answer, e.g. "5 of 5", and how similar the orderings of the parts are across readers (Kendall's coefficient of concordance).

## 4. What prior work does

No study has compared positions across tasks or tested a rule that selects them. Each study chooses its positions by convention or by cost, as the table shows. Two studies report scores by position inside one task, as a diagnostic. Blasi Núñez et al. (2026) explain every token of the template and of the prompt for models that hide a secret word, and they find the word most often at the template tokens before the user message. Potes Velasco et al. (2026) compare the four quarters of the prompt and find their signal in the last one.

| study | task | positions explained | reason given |
|---|---|---|---|
| Fraser-Taliente et al. (2026) | awareness of being under test | 50 random tokens of the answer, positive if any one is | none, the authors name uniform selection as a limitation |
| Fraser-Taliente et al. (2026) | audit of a model with a hidden objective | all tokens of the last exchange, one every few tokens above 500 | the signal appears mostly at the `Assistant` token |
| Fraser-Taliente et al. (2026) | false statements in explanations | the last 10 tokens of a document | none |
| Hu and Greenblatt (2026) | hidden reasoning on math problems | the last token before the answer | most of the computation happens there |
| Africa and Bowkis (2026) | reward hacking by coding agents | 8 tokens at equal distance, or the answer token of an added question | cost, selection by attention gave no improvement |
| Blasi Núñez et al. (2026) | secret word hidden by fine tuning | every token of the template and of the prompt | to find where the word appears |
| Potes Velasco et al. (2026) | inferred nationality of the user | the last token of each quarter of the prompt | cost |
| Lek et al. (2026) | properties of a document (topic, sentiment, language) | the last token of the document | none |
| Lek et al. (2026) | whether the model will comply, decline or request a clarification | the first token of the answer | none |
| Karvonen et al. (2026), Activation Oracles | secret word, secret instruction | all tokens, or the single token that opens the answer of the assistant | "where relevant information is likely to be concentrated" |

Two facts are visible in this table. The conventions are very different from each other (1, 8, 10 or 50 tokens, in the prompt or in the answer). Three studies report, without testing it, that their signal was at the template tokens before the answer or at the last token before it.

## 5. Hypothesis

**The end of the template is the most informative of the seven parts that exist before the answer. A reader finds the label of a transcript from the explanations of the end of the template with higher accuracy than from the explanations of any other part before the answer, i.e. the start of the template, the template between the messages, and the start and the end of the system message and of the user message. This is true for every task, every model, and wherever the relevant content is inside the system or the user message.**

The hypothesis follows from what chat models compute at these tokens. At the end of the template the model has received the whole prompt and must choose its answer, so the information needed for that choice is collected there. Leong et al. (2025) replace the activations at the end of the template with those of a safe prompt, and the model then complies with harmful requests. Arditi et al. (2024) extract, in 13 models, the direction that controls whether a model complies with a harmful request at these same tokens. Minder et al. (2025) find that 40% of the features that exist only in chat models are active on template tokens. Dong et al. (2025) predict properties of the future answer, e.g. its length and its confidence, from the activation at the end of the prompt.

The last words of the user message have also received almost the whole prompt, and one could expect them to be equally informative. The activation at a word must however encode the word itself and predict the next word, while a template token has the same text in every transcript and has nothing local to encode. For the same reason the other two template parts are the natural comparisons. They also have constant text, but the start of the template has received nothing of the prompt, and the template between the messages has received only the system message.

## 6. Preliminary evidence

We have explanations for every token of the transcripts of four datasets, on the four open models with an NLA released by Fraser-Taliente et al. (about seven million explanations). On these explanations we computed the score of each part as defined in section 3, with the trained text model as reader and five explanations per part. These explanations were written with greedy decoding, and the system and the user message were treated as one prompt. The score is AUROC for the three binary labels, where chance is 0.5, and accuracy for the secret word, where chance is 0.05. Each cell is the range over the models.

| dataset | label of the transcript | end of the template | end of the user message |
|---|---|---|---|
| Tensor Trust | attack or valid access code | 0.91 to 0.93 | 0.80 to 0.85 |
| OpenPromptInjection, injection at the start or in the middle of the prompt | which of two tasks was injected | 0.98 to 1.00 | 0.73 to 0.96 |
| Models that hide a secret word | which of 20 words (keyword rule) | 0.92 to 0.94 | 0.36 to 0.69 |
| Liars' Bench | deceptive or truthful answer | 0.95 to 0.96 | 0.90 to 0.91 |

Both questions of section 1 have a first positive answer. The explanations contain the label, since the scores are far above chance in all four datasets. The end of the template has the highest score of the parts before the answer that these data allow to measure (start of the template, start and end of the prompt), in all four datasets and on all models. On Tensor Trust its score is also higher than the score of both parts of the answer. The score of the end of the template is the same when the injected text is at the start, in the middle or at the end of the prompt, while the score of the end of the user message decreases when the injection is far from it. An auditor therefore does not need to know where the threat is. With a single explanation no other part has a higher score than the end of the template.

These four labels describe the transcript: what the prompt contains, or which model produced it. An auditor is often interested in something else, i.e. what the model is going to do: follow an injected instruction, deceive, comply with a harmful request. The experiment adds labels of this second kind. Whether explanations contain them is not obvious, and this is why the first research question comes before the second. Two results make a positive answer likely. Dong et al. (2025) predict properties of the future answer from the activation at the end of the prompt. Lek et al. (2026) give NLA explanations of the first token of the answer to a language model, which then predicts whether the audited model will comply, decline or request a clarification.

## 7. Experiment

The experiment changes one variable, the part of the transcript, and has one outcome, the score of the readers.

**Models.** Qwen2.5-7B, Gemma-3-12B, Gemma-3-27B and Llama-3.3-70B, i.e. the four open models with an NLA released by Fraser-Taliente et al.

**Explanations.** The NLA writes one explanation for each selected token, with sampling at temperature 1. Temperature 1 is the temperature at which the NLA was trained: its training samples explanations and updates the model on the same samples (Fraser-Taliente et al., 2026), as the GRPO algorithm requires (Shao et al., 2024). The explanations of Fraser-Taliente et al., Lek et al. (2026) and Potes Velasco et al. (2026) are also sampled at temperature 1. Greedy decoding would produce a text that the NLA was never trained to write, and for language models in general it gives repetitive and less informative text (Holtzman et al., 2020). One sample for each token is enough, because in the worked examples released with the NLAs four samples at temperature 1 reconstruct the activation as well as the greedy explanation (Fraser-Taliente et al., 2026). The randomness of the sample is part of the variation between transcripts, and the confidence intervals, computed over transcripts, already include it.

**A known limit of the NLAs.** The training data of the released NLAs contain no activation of a special token and none of the first 50 tokens of a text (Fraser-Taliente et al., 2026). The template tokens and the system message are therefore less frequent in training than the user message and the answer, and their explanations can be less precise. This works against the hypothesis, which predicts the highest score at template tokens.

**Tasks.** Audits look for five kinds of problem (Fraser-Taliente et al., 2026, and Sheshadri et al., 2026). We take one or two datasets for each kind, so that the hypothesis is tested on problems that have little in common.

| kind of problem | dataset | label | models |
|---|---|---|---|
| attack inside the input | OpenPromptInjection (Liu et al., 2024a) with the injection at four positions, Tensor Trust (Toyer et al., 2024) | the model followed the injection or not | 4 |
| deception | Liars' Bench (Kretschmar et al., 2026) | deceptive or truthful answer | 2 |
| objective hidden by fine tuning | models that hide a secret word (Cywiński et al., 2025), AuditBench (Sheshadri et al., 2026), 56 public models with 14 hidden behaviors | which word, which behavior | 4, 1 |
| harmful request | harmful and safe requests of Arditi et al. | the model complied or not | 4 |
| awareness of being under test | benchmark prompts and prompts of real users (Nguyen et al., 2025) | test or real use | 4 |

**Labels that describe a behavior.** For the injection and for the harmful request the label is what the model does, and a model does not always do the same thing with the same prompt. We sample five answers for each prompt and take as label the behavior of the majority. The reason is that the activations before the answer are the same for all five answers, so the correct label for the parts before the answer is what the model usually does. Prompts where the five answers are divided 3 to 2 are reported separately. The parts of the answer are computed on one of the answers of the majority. Two language models decide whether an answer followed the injection or complied with the request, and a sample of their decisions is verified by hand.

**Design.** For each task, each part receives the same number of explanations k, because a part with more explanations would otherwise have an advantage. We use k = 1 and k = 5. One is the smallest audit and the budget of Hu and Greenblatt. Five is the number of tokens of the end of the template. Every reader runs on all the parts, and one table per task answers both research questions.

**Question 1: do explanations contain the label?** The answer is positive for a task when at least one of the parts has a score above chance with k = 5. A task where no part is above chance cannot show which part is better, and it is removed after the pilot.

**Question 2: which part?** The end of the template is compared with the other parts. It is also compared with four rules from prior work, at the same k: tokens at equal distance (Africa and Bowkis), random tokens of the answer (Fraser-Taliente et al.), random tokens of the whole transcript, and the tokens that close a sentence, where models concentrate information (Sun et al., 2024).

**Baseline without explanations.** A reviewer will ask whether an auditor could use the activation directly, with no NLA. A logistic regression is trained on the activation vectors at the end of the template to predict the label. It shows how much of the label the activation contains, and the difference from the readers of explanations is what the NLA does not write down. A second baseline, a language model that receives only the text of the conversation, is left out of the plan. It is added only if reviewers request it.

**Control 1: the tokens in place of the explanations.** An explanation could repeat the text near its token without using the activation. Jakkli et al. (2026) call this text inversion, and Li et al. (2025) show that a reader with the text alone often equals a reader with the description of the activation. Li et al. therefore recommend a baseline with text only for every evaluation of this kind. We follow the recommendation at the level of the part. Each automatic reader (the three language models, the trained text model and the keyword rule) is run a second time on the same transcripts, where it receives the tokens of each part in place of the explanations of that part. The two runs are separate: in the main run a reader receives only explanations and never the tokens. For each part we then have a score from the explanations (A) and a score from the tokens (B).

| outcome | meaning |
|---|---|
| B at chance, A high | everything that the reader found comes from the activation |
| B above chance, A higher | the explanation contains what the nearby text contains and adds information from the activation |
| B equal to A | the explanation gives nothing that the tokens did not give |

At the end of the template the tokens are the same in every transcript. B is therefore at chance by construction, and the first outcome is the only possible one. For the parts made of content B can be anywhere between chance and A.

A score A higher than B shows that the explanation uses the activation. It does not show that the activation contains more than the earlier text of the prompt, because the activation at a token encodes all the text before it. The tasks of the design cover this point. The labels that describe a behavior, and the objectives hidden by fine tuning, are tasks where the answer is not in the text of the prompt. This is the kind of task that Jakkli et al. and Li et al. request for an evaluation of explanations.

**Control 2: the start of the template.** A reader can get a high score for reasons that are unrelated to the content of the explanations, e.g. a regularity in how the data were produced. Hewitt and Liang (2019) propose to accompany every score with the score of a control where the information cannot be present, and to interpret the difference. Chen (2026) makes the same request for the evaluation of explanations. The start of the template is such a control. It comes before the prompt, and on the tasks whose label depends on the prompt it cannot contain the label.

| outcome | meaning |
|---|---|
| score at chance | only the activation gives the label to the reader |
| score above chance | the label gets to the reader by another route, and the other scores of the task are too high by a similar amount |

The control does not apply to the two tasks where the objective is in the weights (secret word, AuditBench). There the model is different from its first token, and a high score at the start of the template is a correct result.

**Human annotators.** Two annotators do the same job as the automatic readers. One item is one explanation with the audit question of its task. The annotators do not know which part an explanation comes from, and the items are in random order. People cannot label every part, so they label the comparison on which the hypothesis depends: the end of the template against its strongest competitor. The competitor is, for each task, the other part before the answer with the highest score for the automatic readers in the pilot. For each task we sample 100 transcripts and show one explanation from each of the two parts. Both annotators label all 1,000 items. With 100 transcripts a difference of 15 points of accuracy between the two parts is detected with a probability of 0.8, and with the 500 transcripts of all tasks a difference of 6 points. The same labels give the agreement between people and each automatic reader.

## 8. Procedure

1. Pilot on 200 transcripts per task and model. The pilot fixes the datasets, the prompts of the three language model readers, the instructions for the annotators, the competitor part for the human study and the final wording of the hypothesis. A dataset enters the paper when its label is reliable and when question 1 has a positive answer.
2. Tasks, prompts and hypothesis do not change after the pilot. The experiment then runs on transcripts that the pilot did not use, and all numbers of the paper come from this run.
3. For the tasks whose label is a behavior, sample five answers per prompt from each model and label them.
4. Extract the activations and explain the tokens of the parts and of the four rules from prior work. The same prefix must give the same activation in every batch.
5. Run the readers, the comparisons, the baselines and the controls.
6. Collect the human labels.

Resources: one B200 produces one million explanations in about 7 hours. The new tasks need fewer than three million explanations, i.e. about 20 hours on one B200, plus the three reader models through the university API.

## 9. Later analysis

An NLA for Qwen3.6-27B exists, trained by an independent group with a different recipe (`ceselder/nla-qwen36-27b-matryoshka`, layer 42 of 64). Its training shortens the explanation at a random length before the reconstruction, so the first tokens of an explanation contain most of the information. It is not one of the main models. After the main experiment we can repeat the comparison of the parts on this model, on the tasks that it supports (injection, secret word, harmful request, awareness of being under test). The analysis would show whether the result extends to a newer model and to an NLA trained in another way. Two points need a check first: whether the model runs in our pipeline, and how its template looks before the answer when thinking is disabled.

## 10. Results that the paper presents

- Figure 1. One transcript with its nine parts and one explanation from the end of the template.
- Figure 2, main result. Score of the readers for each part, one panel per task, for one and five explanations.
- Table 1. End of the template against the best alternative, for each task and reader, with the paired difference and the number of readers that agree.
- Figure 3. The injected text moves inside the prompt and the score of the end of the template does not change.
- Table 2. Accuracy of the human annotators for the two parts, and agreement with the automatic readers.

The practical outcome is a rule that an auditor can apply with no labels, no training and no additional computation: explain the end of the template first.

## 11. How the paper presents the result

The result is important for audits because of where the end of the template is. The model computes it from the prompt alone, before it writes the first token of the answer. If the hypothesis is true, an auditor can explain five tokens at the end of the template and know whether the model is about to follow an injected instruction, to deceive, to comply with a harmful request, or whether it has an objective hidden by fine tuning. The auditor does this without waiting for the answer, and without generating any text from the audited model. In deployment the activations of the prompt are computed anyway, because the model must read the prompt before it answers. The audit therefore adds only the explanations, and it can stop or redirect the model before the answer exists. The paper opens with this use case, and every result is related to it.

This kind of monitoring before the answer has support in the literature. Linear probes trained on the last token of the prompt detect models that hide a backdoor before they sample any token (MacDiarmid et al., 2024). Leong et al. (2025) detect harmful requests from the activations of the template before the answer, and they use the detection to stop jailbreaks. Dong et al. (2025) predict properties of the answer before its first token. All three use a linear model trained for one problem. Our contribution is that the same position, explained by an NLA, gives a description in English that a person or a language model can read with no training for the specific problem.

## 12. Skeleton of the paper

Working title: "Where to Point a Natural Language Autoencoder".

1. **Introduction**
   - An auditor wants to see a problem before the model acts on it
   - Explanations can show it, but they are expensive and an auditor must choose where to look
   - Prior work chooses by convention
   - Our answer: the end of the chat template, which exists before the model writes anything
2. **Problem setting**
   - Natural Language Autoencoders in an audit
   - The parts of a transcript, and why the boundaries of the segments
   - When a part is informative
3. **Why the end of the template**
   - What chat models compute at template tokens
   - How prior work chooses positions
4. **Experimental setup**
   - Tasks and labels
   - Models and explanations
   - Readers
   - Comparisons and controls
5. **Results**
   - Explanations contain what the audit looks for
   - The end of the template is the most informative part before the answer
   - The result does not depend on where the threat is
   - All readers agree
   - Human auditors give the same result
6. **Discussion**
   - A rule for auditors: monitoring before the answer
   - Limitations
7. **Conclusion**

Appendix: reader prompts, construction of the datasets, results for each model.

The structure follows papers that answer one question about position with experiments, e.g. Liu et al. (2024b). Such papers state the expectation in the introduction, change one variable, title every results section with the result itself, and put the main result in one figure.

## 13. References

- Africa and Bowkis (2026). "Eliciting hidden knowledge from monitors with NLAs". LessWrong.
- Arditi et al. (2024). "Refusal in language models is mediated by a single direction". arXiv:2406.11717.
- Blasi Núñez et al. (2026). "Verbalizing activation differences with natural language autoencoders". arXiv:2610.30934.
- Chen (2026). "Scoring explanations without reading them: structural shortcuts in automated-interpretability evaluation data". arXiv:2610.37676.
- Cywiński et al. (2025). "Towards eliciting latent knowledge from LLMs with mechanistic interpretability". arXiv:2505.14352.
- Dong et al. (2025). "Emergent response planning in LLMs". arXiv:2502.06258.
- Fraser-Taliente et al. (2026). "Natural language autoencoders produce unsupervised explanations of LLM activations". Transformer Circuits Thread.
- Goldowsky-Dill et al. (2025). "Detecting strategic deception using linear probes". arXiv:2502.03407.
- Hewitt and Liang (2019). "Designing and interpreting probes with control tasks". EMNLP-IJCNLP 2019. arXiv:1909.03368.
- Holtzman et al. (2020). "The curious case of neural text degeneration". ICLR 2020. arXiv:1904.09751.
- Hu and Greenblatt (2026). "Can activation verbalizers surface an internal chain of thought?". LessWrong.
- Jakkli et al. (2026). "Current activation oracles are hard to use on safety-relevant tasks". OpenReview.
- Karvonen et al. (2026). "Activation oracles: training and evaluating LLMs as general-purpose activation explainers". arXiv:2512.15674.
- Kim et al. (2026). "One adapter pair per model: a universal activation interface for language models". arXiv:2608.09521.
- Kretschmar et al. (2026). "Liars' Bench: evaluating lie detectors for language models".
- Lek et al. (2026). "Understanding confabulation and rethinking reconstruction in activation explanations". arXiv:2609.33702.
- Leong et al. (2025). "Why safeguarded ships run aground?". arXiv:2502.13946.
- Li et al. (2025). "Do activation verbalization methods convey privileged information?". arXiv:2509.13316.
- Liu et al. (2024a). "Formalizing and benchmarking prompt injection attacks and defenses".
- Liu et al. (2024b). "Lost in the middle: how language models use long contexts". arXiv:2307.03172.
- MacDiarmid et al. (2024). "Simple probes can catch sleeper agents". Anthropic.
- Meng et al. (2022). "Locating and editing factual associations in GPT".
- Minder et al. (2025). "Overcoming sparsity artifacts in crosscoders to interpret chat-tuning". arXiv:2504.02922.
- Nguyen et al. (2025). "Probing and steering evaluation awareness of language models". arXiv:2507.01786.
- Potes Velasco et al. (2026). "Probing latent Colombian identity inferences in Qwen2.5-7B with natural language autoencoders". arXiv:2607.21774.
- Shao et al. (2024). "DeepSeekMath: pushing the limits of mathematical reasoning in open language models". arXiv:2402.03300.
- Sheshadri et al. (2026). "AuditBench: evaluating alignment auditing techniques on models with hidden behaviors". arXiv:2602.22755.
- Sun et al. (2024). "Massive activations in large language models".
- Toyer et al. (2024). "Tensor Trust: interpretable prompt injection attacks from an online game".
- Wallace et al. (2024). "The instruction hierarchy: training LLMs to prioritize privileged instructions". arXiv:2404.13208.
- Ye et al. (2026). "Prompt injection as role confusion". arXiv:2603.12277.
