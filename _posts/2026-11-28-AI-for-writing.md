---
layout: post
title: "On the Thélyson Orélien 'scandal' and the use of AI for writing"
description: "Since the Thélyson Orélien 'scandal', I've been thinking about whether a classifier can actually detect a writing style. No, I'm not a Natural Language Processing expert (yet). But I've used classifiers a bit and seen some of their results, and any classifier needs a way to encode text into numerical features: that's the part I'll try to speak about."
date: 2026-11-28
categories: [R, Python]
comments: true
---

**Disclaimer (or not, I'm comfortable with it):** I co-edited this piece, based on my initial thoughts, with seven LLMs, using their default versions as of 2026-11-15 (Claude, ChatGPT, Gemini, DeepSeek, Qwen, Grok, and Mistral). What mattered to me was the essence of the argument more than the exact wording. The final version is my own (is it? Has this been settled yet? I don't know). Any remaining errors are mine, and I take full responsibility for them. Read it from end to end; skip whatever you don't fully get.

The subject is in the disclaimer.

Since the Thélyson Orélien “scandal”, I've been thinking about whether a classifier can actually detect a writing style. No, I'm not a Natural Language Processing expert (yet). But I've used classifiers a bit and seen some of their results. In this post, I'll look at what a detector's output numbers can—and cannot—tell us about who wrote a text. I won't settle the authorship question. I do think, however, that the case raises some important points.

## The case

In September 2026, Haitian-Canadian writer Thélyson Orélien won the Prix Première Plume for his debut novel, *C'était ça ou mourir*, published by Grasset [1]. A few weeks later, an X account called “Balance ton Claude” accused him of having written much of the book with generative AI. One of the account's co-creators said he had analyzed excerpts using Pangram [2]. According to press reports, the detector returned a “100% probability” that the text was AI-generated [3].

Orélien denied that a single sentence of the novel had been produced by a machine, while acknowledging plagiarism in some older texts and apologizing for it [2,3]. His publisher, Boréal, initially stood by him [3]. On 21 October, however, it announced that AI had been used, citing new information without specifying exactly what it was. It also acknowledged that the extent of the use remained unknown [4].

I'm not going to settle the case here. It is, in many ways, **100% representative of the permanent hysteria that now seems to accompany every online debate**. But one thing is worth separating from the rest: the detector's score became part of a public accusation. A score can be statistical evidence, and it can be challenged or manipulated through the experimental protocol. It is not proof of authorship.

There is also a basic distinction worth keeping in mind: the percentages reported by Pangram are shares of text, not probabilities that a person used AI. We'll come back to that.

## A small experiment in adversarial reviewing

The scandal hasn't stopped me from using AI, though. At least for one thing: **adversarial paper-reviewing**.

Since ChatGPT's arrival in 2023, the flood of LLM-written and LLM-polished papers has made it increasingly difficult to separate useful work from AI slop. I don't want to waste time reviewing submissions that are obviously wrong or contain fabricated claims. And, because of [my specific context](https://www.change.org/stop_torturing_T_Moudiki), I also have to account for the not so occasional troll, clown, or their entire gang.

So I started experimenting with what I call **adversarial review**. Several LLMs independently review a paper, looking for flaws. Their reviews are then confronted with one another, and the disagreements become part of the process. It is closer to a review panel than to Daniel Kahneman's idea of adversarial collaboration, where opponents jointly design an experiment [7]. But the spirit is similar: **let disagreement do the work**.

I tried this approach on Pangram's technical report [8], using seven LLMs: one main reviewer and six independent reviewers. Each first produced a review of its own. The main reviewer then consolidated the feedback, and the group went through several rounds until it reached what I considered a reasonably satisfying consensus.

The report offered a useful case study: not only in AI-text detection, but in how much trust we should place in a headline number.

## How much can we trust the headline number?

Pangram 4's technical report gives three impressive figures: an AUROC of 0.9916, a false positive rate (FPR) of 0.0041%, and a false negative rate (FNR) of 0.3396% [8].

**A 0.99 AUROC is often a reason to look more closely when dealing with messy real-world data**. But before getting to that, let's unpack the numbers.

A classifier takes a text and labels it either “AI” or “Human”. That gives us four possible outcomes:

| Actual text | Verdict: “AI” | Verdict: “Human” |
|---|---|---|
| AI | True positive (TP) | False negative (FN) |
| Human | False positive (FP) | True negative (TN) |

The rates below are calculated row by row: each one tells us what proportion of texts in a given actual category received a particular verdict.

| Rate | Formula | In words | Pangram 4 [8] |
|---|---|---|---:|
| False negative rate (FNR) | FN / (TP + FN) | AI texts incorrectly classified as human | 0.3396% |
| True positive rate (TPR, sensitivity) | 1 − FNR | AI texts correctly classified as AI | 99.6604% |
| False positive rate (FPR) | FP / (FP + TN) | Human texts incorrectly classified as AI | 0.0041% (≈ 1 in 24,000) |
| True negative rate (TNR, specificity) | 1 − FPR | Human texts correctly classified as human | 99.9959% |

These numbers describe performance at a particular classification threshold. But a detector doesn't just produce a yes-or-no verdict: it first gives each text a score. A threshold determines whether that score is interpreted as “AI” or “Human”.

Lowering the threshold means more texts are classified as AI. That catches more AI-generated texts, increasing the true positive rate, but it also means more human texts get wrongly flagged, increasing the false positive rate. Raising the threshold does the opposite.

The **ROC curve** lays out all these possible trade-offs, plotting the true positive rate against the false positive rate as the threshold changes. The **AUROC**—the area under that curve—summarizes the detector's performance across all thresholds, rather than at just one particular setting.

[![ROC curve](https://upload.wikimedia.org/wikipedia/commons/6/6a/Roc_curve.svg)](https://commons.wikimedia.org/wiki/File:Roc_curve.svg)

There is a more intuitive way to understand AUROC [9]. Imagine a tournament in which every AI text competes against every human text. The detector wins a duel whenever it gives the AI text a higher score than the human text. The AUROC is the proportion of duels it wins.

Why does an area correspond to a win rate? Consider a toy example with three AI texts, scored 0.9, 0.8, and 0.4, and three human texts, scored 0.7, 0.3, and 0.2. There are nine possible duels.

As we lower the threshold, the ROC curve moves up whenever an AI text is passed and right whenever a human text is passed. Each cell in the 3 × 3 grid represents one duel. The cells under the curve correspond exactly to the duels in which the AI text has the higher score.

In this example, the detector wins eight out of nine duels. Its AUROC is therefore 8/9.

![Why an area is a win rate: on a 3 × 3 grid of duels, the cells under the ROC curve are exactly the duels won, here 8 out of 9.]({{base}}/images/2026-11-28/2026-11-28-image1.png){:class="img-responsive"}

## A small problem with the reported AUROC

Now let's return to Pangram's figures.

The report gives a true positive rate of 99.6604% and a true negative rate of 99.9959%. In section 5.1, it explains that the AUROC ranks texts according to a post-processed, weighted share of AI characters. The final verdicts are based on those same character shares: a score of at least 0.8 means “AI”, while a score of at most 0.1 means “Human” [8].

That creates an interesting constraint.

Every duel between a true positive and a true negative is guaranteed to be a win for the detector: the AI text has a score of at least 0.8, while the human text has a score of at most 0.1.

The proportion of all possible duels of this kind is simply:

\[
TPR \times TNR
= 99.6604\% \times 99.9959\%
\approx 99.656\%.
\]

So at least 99.656% of all duels must be wins. The remaining 0.344% are undecided: the detector could win or lose them.

Even in the worst possible case, where it loses every one of those remaining duels, its AUROC cannot be lower than 0.99656.

That's a lower bound, not an estimate. Given the report's own error rates, the AUROC should be somewhere between 0.99656 and 1—provided the rates and the AUROC are computed on the same texts, with the same definitions and the same underlying score.

But the report gives an AUROC of 0.9916. That implies a loss rate of 0.84% of all duels, more than twice the maximum 0.344% that the reported error rates would allow.

![The duel picture: guaranteed wins cover at least 99.656% of all duels, so the share of lost duels can't exceed 0.344%, while the reported AUROC implies 0.84%.]({{base}}/images/2026-11-28/2026-11-28-image2.png){:class="img-responsive"}

There are several possible explanations. The contradiction only holds if all three figures are calculated on the same texts, if the AUROC ranks the same final scores used to produce the verdicts, and if the same definitions of positive and negative are used throughout.

The report doesn't establish all of these conditions. It gives the AUROC in the abstract, but doesn't clearly identify the texts used to calculate it. Perhaps the AUROC was measured on a different evaluation set. Perhaps the metrics were calculated at different levels, such as text segments versus whole documents. Or perhaps the figure was simply reported incorrectly.

We can't tell from the report alone.

Funnily enough, the problem isn't that the AUROC is too good: it sits **below the floor set by the report's own error rates**.

Of the six other LLM reviewers, one reached the same conclusion. Four repeated the 0.9916 figure without questioning it, and one omitted it altogether. Again: an anecdote, not a statistic.

## Is an AUROC of 0.99 suspicious?

In a noisy, [real-world tabular classification](https://en.wikipedia.org/wiki/Statistical_classification) problem, an AUROC close to 1 is often a reason to investigate possible feature leakage. But the key question is whether the test set resembles the data the model will encounter in practice.

In AI-text detection, near-perfect scores are not unusual when the test data closely resemble the training data. Pangram's appendix includes a DetectRL benchmark in which a supervised RoBERTa model reaches an AUROC of 99.98% in-domain, while its F1 score drops to 83 on an unseen domain [8].

The distinction matters. Raw chatbot output compared with pre-ChatGPT human writing can be relatively easy to separate. Edited, mixed, or paraphrased text encountered in everyday use is a much harder problem.

So the right question isn't “Is 0.99 too high?” It's “How much does the test set look like the real world?”

There are at least three ways a benchmark can fail to answer that question.

**First, [overfitting](https://en.wikipedia.org/wiki/Overfitting).** If researchers repeatedly tune a model against the same test set, they gradually adapt it to that particular set, even if they never train directly on it.

**Second, mismatch.** A test set may not represent the data the model will encounter in practice. A model can perform brilliantly on one kind of text and struggle on another.

**Third, obsolescence.** The test set may no longer reflect current chatbots or contemporary human writing.

A meta-analysis of more than 100 Kaggle competitions found little evidence of overfitting to public leaderboards [10]. One reason is that the public and private leaderboard sets were random draws from the same underlying pool. The situation becomes more complicated when the test data don't represent the same population.

For example, researchers rebuilt the ImageNet test set using the original collection procedure. Model accuracy fell by 11–14%, although the relative rankings of models remained mostly stable [11]. The models hadn't simply memorized the test images; they had learned to exploit aspects of the test set that made it easier than the broader task.

Repeatedly using a test set also erodes its value. One proposed solution is to ration access to it, preserving a holdout set for evaluation [12].

AI detectors face all three problems, plus one: **contamination**. Public benchmarks may end up in the training data of the very models being evaluated. When a vendor says it hasn't trained on a benchmark, you often have to take its word for it—or avoid relying on that evaluation altogether.

## What exactly is a detector detecting?

So far, I've questioned one number. But even a perfectly measured number leaves a bigger question: what, exactly, is being detected?

A classifier detects patterns. It might pick up on word choices, sentence structures, punctuation, or habits involving semicolons and dashes. This is not fundamentally different from traditional authorship attribution. Researchers have, for example, used word frequencies to argue that James Madison wrote disputed Federalist Papers [13].

But writing style isn't fixed. It changes with age, experience, influences, and what we read. Editors, co-authors, spellcheckers, and now LLMs can all contribute to a text. At some point, the idea of a purely individual writing style becomes difficult to sustain.

Pangram's report acknowledges part of this problem. It introduces an “AI-assisted” category for texts with entangled authorship (§3.3), and notes that detecting human writing influenced by LLMs remains an open problem (§6) [8].

To understand why, it helps to think about how chatbots are trained.

The first stage is pretraining: a model is exposed to enormous amounts of text and learns to predict the next word. In doing so, it learns patterns in human writing, including unusual expressions and awkward turns of phrase. If that were the whole story, a chatbot would be little more than an autocomplete system for the internet.

But it isn't. A second stage teaches the model how to respond to instructions. This typically involves supervised fine-tuning on prompts and preferred answers [14], followed by some form of preference or reward optimization. Methods such as direct preference optimization [15] and constitutional AI [16] are part of this broader family of techniques.

In a sense, this second stage acts like an editor. But it doesn't edit an individual text in the way a human editor would. It edits the distribution from which future texts are generated. Every future response is, in a sense, pre-edited.

And this editor is not one person with a distinctive taste. It is closer to a committee of raters whose preferences tend to average out. That can make the resulting writing more uniform and reduce diversity [17].

There is another step. During generation, sampling methods such as top-k and nucleus sampling help avoid the blandness of always choosing the most probable next word, while also preventing the model from wandering too far into unlikely sequences [18]. These methods can further shape the range of language that appears in the final output.

Of course, even the human text used in the first stage was already edited to some extent: books, newspapers, encyclopedias, and other published writing have passed through their own editorial processes.

My hypothesis is that detectors are often picking up on this accumulated editing, rather than some essential quality of “machine-ness”. This could help explain why heavily edited human writing, especially academic prose, can be flagged as AI-generated. In one experiment, Pangram's errors were concentrated in academic writing and essays by non-native English speakers (§4.1) [8].

There is another possible explanation for the latter: the detector's reference corpus of human writing may be too narrow. Language that falls outside its idea of typical human writing can then look AI-generated.

These explanations are not mutually exclusive. But they lead to a testable prediction: **within the same writing register, heavily edited human writing should be flagged as AI more often than lightly edited writing.**

## How far apart must the distributions be?

There is also a theoretical result worth considering.

A paper by Sadasivan and colleagues [19] gives an upper bound on the AUROC of any detector:

\[
AUROC \leq \frac{1}{2} + TV - \frac{TV^2}{2},
\]

where \(TV\) is the total variation distance between the distributions of human-written and AI-generated text. It ranges from 0, when the distributions are identical, to 1, when they are completely separated.

Rearranging the inequality, an AUROC of 0.99 requires a total variation distance of at least approximately 0.86. For Pangram's reported AUROC of 0.9916, the required distance is approximately 0.87.

This doesn't tell us the actual distance between the two distributions. It tells us how far apart they must be, at a minimum, for a detector to achieve the reported AUROC.

In other words, the AI and human texts in Pangram's test set must be quite different.

Another result suggests that detection is possible whenever the two distributions are not exactly identical, but that the closer they are, the more text is needed to distinguish them [20]. Estimating the share of AI-generated text across a large collection of web pages may therefore be feasible, while judging whether a single short student essay was written by AI is much harder.

And as humans increasingly pick up LLM habits, the distinction may become even less clear. Future models trained on web data containing large amounts of AI-generated text could also contribute to a loss of linguistic diversity [21].

Asymptotically, the question isn't “human or machine?” anymore, but **“isn't all of this human?”**

## Three different questions

I think it helps to distinguish three questions that often get conflated:

1. **Does this text resemble the output of a language model?**
2. **Was this text actually produced or substantially changed by AI?**
3. **Who is responsible for what the text says?**

A classifier can reasonably try to answer the first question. But that doesn't automatically answer the second, and it certainly doesn't answer the third.

For the second, provenance may be more useful than style. Watermarking is one possible approach [22]. Verifiable records of how a text was produced could also help. These methods require cooperation and can be attacked or circumvented [19], but at least they address a more clearly defined question.

The third question is not something a classifier can answer.

There is also a problem of causation. A detector may find a correlation between certain linguistic patterns and AI-generated text, but that doesn't establish that AI caused those patterns. If human and AI texts are already similar, a classifier trained on examples of each may not be able to distinguish the underlying causes.

And a detector's score should not automatically be interpreted as a probability of authorship. Pangram's report explicitly says that its confidence score is not a calibrated probability that the label is correct (§4.3.5) [8].

Finally, there is the problem of reproducibility. Commercial incentives and scientific transparency don't always point in the same direction. Pangram's report describes its model backbone only as “a popular open-weight MoE model” (§4.1) [8]. That makes it difficult for outsiders to reproduce the system.

The evaluation data matter just as much. In its Pangram 4.1 model card, the company says it revisited the English human test set behind earlier headline numbers and removed “junk text such as spam, advertising and programmatically generated documents” [23].

The company describes the cleaned set as more challenging. The recalibrated false positive rate is approximately 1 in 10,000, compared with 1 in 24,000 for Pangram 4. That is 2.4 times higher. The model version also changed, so we can't isolate the effect of cleaning the test set. But it does illustrate how much a headline number can depend on the evaluation data.

I get it, though: if I open-source my adversarial reviewer, will I make millions, or the opposite?

## So, what matters?

All of which brings me back to the question underneath the metrics.

**What's important eventually: the pleasure of reading? Whether someone wrote it with ink from Tanzania or Mongolia? Or whether it reflects more precisely what's inside their heart?**

## References

[1] Livres Hebdo (2026, September 3). Thélyson Orélien, lauréat du prix Première Plume 2026. https://www.livreshebdo.fr/article/thelyson-orelien-laureat-du-prix-premiere-plume-2026

[2] Sud Radio / AFP (2026, October 13). Thélyson Orélien dément avoir utilisé l'IA mais reconnaît des plagiats. https://www.sudradio.fr/societe/thelyson-orelien-dement-avoir-utilise-lia-mais-reconnait-des-plagiats

[3] Kuwait Times / AFP (2026, October 14). Canadian publisher supports Orelien after AI denial. https://kuwaittimes.com/article/51626/lifestyle/art-fashion/canadian-publisher-supports-orelien-after-ai-denial/

[4] Euronews (2026, October 21). Thélyson Orélien row: publisher says AI used to write "C'était ça ou mourir". https://www.euronews.com/2026/10/21/thelyson-orelien-row-publisher-says-ai-used-to-write-cetait-ca-ou-mourir

[5] Kobak, D., González-Márquez, R., Horvát, E.-Á., & Lause, J. (2025). Delving into LLM-assisted writing in biomedical publications through excess vocabulary. Science Advances, 11(27), eadt3813. https://doi.org/10.1126/sciadv.adt3813

[6] Liang, W., Zhang, Y., Wu, Z., Lepp, H., et al. (2024). Mapping the increasing use of LLMs in scientific papers. COLM 2024. https://arxiv.org/abs/2404.01268

[7] Mellers, B., Hertwig, R., & Kahneman, D. (2001). Do frequency representations eliminate conjunction effects? An exercise in adversarial collaboration. Psychological Science, 12(4), 269–275. https://doi.org/10.1111/1467-9280.00350

[8] Glickenhaus, B., Thai, K., Russell, J., Masrour, E., Han, Y., Spero, M., & Emi, B. (2026). Pangram 4 Technical Report. arXiv:2607.27183. https://arxiv.org/abs/2607.27183

[9] Hanley, J. A., & McNeil, B. J. (1982). The meaning and use of the area under a receiver operating characteristic (ROC) curve. Radiology, 143(1), 29–36. https://doi.org/10.1148/radiology.143.1.7063747

[10] Roelofs, R., Shankar, V., Recht, B., Fridovich-Keil, S., Hardt, M., Miller, J., & Schmidt, L. (2019). A meta-analysis of overfitting in machine learning. NeurIPS 32. https://papers.nips.cc/paper/9117-a-meta-analysis-of-overfitting-in-machine-learning

[11] Recht, B., Roelofs, R., Schmidt, L., & Shankar, V. (2019). Do ImageNet classifiers generalize to ImageNet? Proceedings of ICML, PMLR 97, 5389–5400. https://arxiv.org/abs/1902.10811

[12] Dwork, C., Feldman, V., Hardt, M., Pitassi, T., Reingold, O., & Roth, A. (2015). The reusable holdout: Preserving validity in adaptive data analysis. Science, 349(6248), 636–638. https://doi.org/10.1126/science.aaa9375

[13] Mosteller, F., & Wallace, D. L. (1963). Inference in an authorship problem. Journal of the American Statistical Association, 58(302), 275–309. https://gwern.net/doc/statistics/bayes/1963-mosteller.pdf (expanded as the 1964 book *Inference and Disputed Authorship: The Federalist*: https://casbs.stanford.edu/inference-and-disputed-authorship-federalist)

[14] Ouyang, L., Wu, J., Jiang, X., et al. (2022). Training language models to follow instructions with human feedback. NeurIPS 35. https://arxiv.org/abs/2203.02155

[15] Rafailov, R., Sharma, A., Mitchell, E., Manning, C. D., Ermon, S., & Finn, C. (2023). Direct preference optimization: Your language model is secretly a reward model. NeurIPS 36. https://proceedings.neurips.cc/paper_files/paper/2023/hash/a85b405ed65c6477a4fe8302b5e06ce7-Abstract.html

[16] Bai, Y., Kadavath, S., Kundu, S., Askell, A., et al. (2022). Constitutional AI: Harmlessness from AI feedback. arXiv:2212.08073. https://arxiv.org/abs/2212.08073

[17] Kirk, R., Mediratta, I., Nalmpantis, C., Luketina, J., Hambro, E., Grefenstette, E., & Raileanu, R. (2024). Understanding the effects of RLHF on LLM generalisation and diversity. ICLR 2024. https://arxiv.org/abs/2310.06452

[18] Holtzman, A., Buys, J., Du, L., Forbes, M., & Choi, Y. (2020). The curious case of neural text degeneration. ICLR 2020. https://arxiv.org/abs/1904.09751

[19] Sadasivan, V. S., Kumar, A., Balasubramanian, S., Wang, W., & Feizi, S. (2023). Can AI-generated text be reliably detected? arXiv:2303.11156. https://arxiv.org/abs/2303.11156

[20] Chakraborty, S., Bedi, A. S., Zhu, S., An, B., Manocha, D., & Huang, F. (2023). On the possibilities of AI-generated text detection. arXiv:2304.04736. https://arxiv.org/abs/2304.04736

[21] Shumailov, I., Shumaylov, Z., Zhao, Y., Papernot, N., Anderson, R., & Gal, Y. (2024). AI models collapse when trained on recursively generated data. Nature, 631, 755–759. https://doi.org/10.1038/s41586-024-07566-y

[22] Kirchenbauer, J., Geiping, J., Wen, Y., Katz, J., Miers, I., & Goldstein, T. (2023). A watermark for large language models. Proceedings of ICML, PMLR 202, 17061–17084. https://arxiv.org/abs/2301.10226

[23] Pangram Labs (2026). Pangram 4.1 Model Card. https://www.pangram.com/research/model-card/pangram-4-1