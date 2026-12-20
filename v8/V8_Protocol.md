# v8 protocol: five ways to improve the VLM

Written on 18 December 2026, before any v8 result exists. Nothing in this file is changed after results are seen; corrections are added at the end with a date and a reason.

## Question
Does any of five techniques from the recent literature make the fine-tuned vision–language model (VLM; Llama-3.2-11B-Vision with LoRA) better than the whole-image Swin model at naming the 32 types of meteorites from unseen falls?

## Fixed for every technique
- **Data.** Fall-disjoint split 1 (`splits/pairing_min50_seed0.csv` for the 32 types, `pairing_all_seed0.csv` where all types are needed), images with covered labels (`mask_all`), the v7 question: "What type of meteorite is shown in this thin section image? Reply with only the meteorite type name."
- **Reading out a VLM.** The 32-type likelihood scoring of v7 (`code/vlm/vlm_label_scores.py`): log P(type name + end of answer | image, question) for each of the 32 types. Probabilities: softmax of these scores divided by one temperature fitted on the validation images of the same model. No free answers are generated.
- **One answer per meteorite.** The type with the highest mean probability over its images; the broad group is the group of that type.
- **Criterion for every choice.** Macro-averaged F1 for types per meteorite on the validation falls of split 1. Ties: the candidate listed first.
- **Order.** Each choice is written to `choice.json` before any test image is scored. Test images are scored once. Every result is reported, whether or not it helps.
- **Reference systems** (v7, unchanged): the VLM of v7 with answers limited to the 32 types (`V_masked_B0_only32`), and the whole-image Swin model of split 1 (`S_resizeA_masked_B0`).

## T1. 32-type answers combined with Swin (no training)
Inputs: the v7 scores `V_masked_B0_only32_{val,test}` and the logits of `S_resizeA_masked_B0`. Temperatures T_VLM and T_Swin are fitted on the validation images.
Candidates, in this order:
1. Fusion: p = w · softmax(Swin / T_Swin) + (1 − w) · softmax(VLM / T_VLM), for w = 0, 0.1, …, 1 (w = 0 is the VLM alone, w = 1 is Swin alone).
2. Shortlist: the VLM probabilities renormalised over the k types with the highest Swin probability, for k = 2, 3, 5, 8.

## T2. Classifiers on the VLM's internal features
As the v7 probe (`code/vlm/vlm_feature_probe.py`: features `vision`, `L20`, `L30`, `L40`; k-nearest falls with k = 5 or 20; logistic regression with all images or with types and falls weighted equally), but with eight L2 penalties, 10⁻⁸, 10⁻⁷, …, 10⁻¹. Step 1 chooses the probe configuration by the criterion. Step 2 chooses a fusion weight w = 0, 0.1, …, 1 with the whole-image Swin model of the same split, as in T1 (w = 0 is the probe alone). Applied to: the original model (splits 1–3), the v7 fine-tuned model (split 1), and the chosen T3 and T5 models (split 1).

## T3. Lighter, balanced fine-tuning
From the original model, LoRA as in v7 (r 32, α 16, vision and language layers, learning rate 10⁻⁴, batches of 2 × 4, cosine schedule, 10 warm-up steps, seed 3407). Training images: the 4,290 training images of the 32 types. Each epoch draws 4,290 images with replacement: every type with the same probability, every fall within a type with the same probability, every image of a fall equally (`balanced_item_weights` of `code/swin/run_swin.py` with type and fall powers 0). Three epochs instead of ten; the adapter after each epoch is kept. The epoch is chosen by the criterion.

## T4. Look-alike types and type descriptions
**T4a.** The T3 recipe plus a two-choice question. Look-alike pairs: pairs of types A, B for which the whole-image Swin model of split 1 named B for images of A, or A for images of B, at least 5 times in total on the validation images. Whenever a training image of a type with look-alike partners is drawn, one extra example is added: "Is the meteorite in this thin section image A or B? Reply with only the meteorite type name.", where the partner is the one with the most confusions, A and B are put in random order (seed 3407), and the answer is the true type. The epoch is chosen as in T3.
**T4b.** The T3 recipe plus a second question for every drawn image: "Which meteorite type is shown in this thin section image, and what are its typical features?" answered with "<type>: <description>". The descriptions (one or two sentences per type, on features visible in thin section) are drafted from the classification literature and used only after O.U. has approved every one of them (`approved_by_OU` = yes in `Experiments/type_descriptions.csv`). The epoch is chosen as in T3.

## T5. Reinforcement fine-tuning with a taxonomic reward
Starting adapter: the v7 VLM or the chosen T3 model, whichever has the higher criterion on validation. Reward for an answer to an image of type y: 1 if the answer is y, 0.3 if it is another of the 32 types of the same broad group, 0 for any other answer. The objective is the expected reward of the model's answers, Σ_k P(type k + end | image, question) · R(y, k) over the 32 types; any other answer has reward 0. It is computed exactly, without sampling. Training: the 4,290 training images of the 32 types, one epoch in random order (seed 3407), batches of 8 images, AdamW, learning rate 10⁻⁵, no warm-up, constant rate; the adapter after 1/3, 2/3 and 3/3 of the epoch is kept and chosen by the criterion.

## Comparisons
New family J, split 1, Holm-corrected within family, unit and metric as in v7: each technique's chosen model against the VLM of v7 with 32-type answers and against the whole-image Swin model, for type and group, accuracy and macro-F1, per image and per meteorite. 10,000 bootstrap samples of falls.

## Confirmation on splits 2 and 3
The technique with the highest criterion on validation (among the chosen candidates of T1–T5) is repeated on fall-disjoint splits 2 and 3 with the same rules and compared with the whole-image Swin model of the same splits. Caveat stated in advance: 42–44% of the test images of each split are validation images of another split.

## Budget
About 18 A100 hours on split 1 and 7–22 hours for the confirmation, run on Google Colab.

## Notes added after results (dated; the rules above are unchanged)
**19 December 2026.**
1. *Hardware.* The v8 GPU jobs ran on a Google Colab A100 with 40 GB (v7: A100 80 GB), with the v7 software stack; a training step took about 5.4 s on both.
2. *T5.* Its starting model (the v7 VLM, chosen by the rule above) had already been trained for 10 epochs on the same training images. The expected reward was about 0.88 in the first training steps, which leaves little room for the reward to improve.
3. *Confirmation on splits 2 and 3.* When it was prepared, every technique except T4b had been run (T4b waits for O.U.'s approval of the descriptions). The highest criterion among the chosen candidates was T2 on the v7 fine-tuned model, fused with Swin (0.416). The v7 fine-tuned model exists only for split 1, so on splits 2 and 3 the v7 recipe (as `V_masked_B0`: all types, 10 epochs, no balancing) is trained first; the features, the probe and the Swin weight are then chosen on the validation falls of that split, and its test falls are scored once (queue phase `v8d`). Added before T4b is scored: if T4b's chosen model has a higher criterion than 0.416, T4b is also repeated on splits 2 and 3, and both confirmations are reported.
4. *Interrupted training, split 2.* The Colab machine running the split 2 training (`V_masked_B0_seed1`) stopped on 19 December after the epoch 8 checkpoint (saved 11:09 local time) and before epoch 9 was saved. The queue was restarted at 12:20 on a new A100 (80 GB) and continued from the epoch 8 checkpoint (adapter, optimizer and scheduler state), as the queue is designed to do; the features, the probe and the Swin weight of split 2 were computed on the new machine. No setting was changed.

**20 December 2026.**
5. *Statistics of the confirmation.* The rules above do not say how the confirmation is corrected for multiple tests. Family K was set as in family J (Holm within the family, per unit and metric): the chosen system against Swin on split 2 and on split 3, type and group, 4 comparisons each. It was set after the point estimates of splits 2 and 3 had been read from Drive, so a second correction that also includes the three-split average is reported beside it (`V8_Statistics_Confirmation.md`); the conclusion is the same under both.
