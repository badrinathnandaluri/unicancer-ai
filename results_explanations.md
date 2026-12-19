# Are the explanations faithful?

An explanation is faithful if the parts it highlights really drive the model's output. Removing them should change the output more than removing the same amount at random.

## E1. Ultrasound lesion map (CAM), deletion test

Held-out crops (each hospital scored by the model that never saw it), 60 per hospital, half malignant. The 16 of 64 map cells (25%) that most support the model's call are replaced by a heavy blur of the same image, and the image is re-scored. Number = how far the logit moved away from the call (larger = more evidence removed).

| Hospital | Blur top-16 cells | Blur 16 random cells (mean of 5) | Blur the 16 least supportive cells | Top > random in |
|---|---|---|---|---|
| breast | 0.22 | 0.01 | -0.24 | 75% of 60 crops |
| busbra | 0.21 | -0.12 | -0.48 | 78% of 60 crops |
| busi | 0.32 | -0.07 | -0.35 | 87% of 60 crops |
| all | 0.25 | -0.06 | -0.36 | 80% of 180 crops |

## E2. Lymph-node slides (attention MIL), deletion test

All 145 metastatic slides (micro or macro), app model (trained on all hospitals). The most-attended patches are removed from the bag, versus the same number of random patches (mean of 5). Number = drop in the logit (larger = more evidence removed).

| Patches removed | Top-attended removed: mean logit drop | Random removed | Slides where the score falls below 0.5 (top / random) |
|---|---|---|---|
| 1% | 4.33 | 0.00 | 48% / 0% |
| 5% | 5.96 | 0.03 | 63% / 1% |
| 10% | 6.50 | 0.05 | 69% / 1% |

Held out: the 145 metastatic slides of centres 0, 1, 2, 3, 4, each scored by the model trained on the other four centres.

| Patches removed | Top-attended removed | Random removed | Below 0.5 after removal (top / random) |
|---|---|---|---|
| 1% | 3.35 | 0.00 | 36% / 0% |
| 5% | 4.66 | 0.04 | 50% / 0% |
| 10% | 5.12 | 0.02 | 57% / 1% |

## E4. Does slide attention point at the tumour? (pathologists' outlines)

CAMELYON17 provides tumour outlines for 50 slides (10 per centre). The model was trained from slide labels only and never saw them. Tumour patch: any part of the 512-px patch inside an outline. Chance = share of the slide's patches that are tumour.

| Model | Slides with outlined tumour | Top patch is tumour | Tumour share of top 10 | Chance (tumour share of all patches) | Attention AUC, tumour vs other patches (median) |
|---|---|---|---|---|---|
| app model (all centres; slide labels only) | 48 | 65% | 51% | 4.9% | 0.789 |
| held-out (each centre scored by the model trained on the other four) | 48 | 58% | 48% | 4.9% | 0.779 |
| app model, itc slides only | 14 | 14% | 2% | 0.1% | 0.530 |
| app model, macro slides only | 17 | 100% | 99% | 13.2% | 0.879 |
| app model, micro slides only | 17 | 71% | 44% | 0.6% | 0.674 |
| held-out model, itc slides only | 14 | 7% | 1% | 0.1% | 0.561 |
| held-out model, macro slides only | 17 | 100% | 95% | 13.2% | 0.861 |
| held-out model, micro slides only | 17 | 59% | 41% | 0.6% | 0.721 |

Held out, by the model's own call: slides called positive 29, top patch tumour in 86%; slides called negative 19, top patch tumour in 16%.

## E3. Pointing tests (already reported in the module results)

| Explanation | Test set | Top region on the lesion | Chance |
|---|---|---|---|
| Ultrasound CAM, whole-image model (v1) | BUSI, held-out folds | 0.245 | 0.100 |
| Mammogram tile map (mean-pool LR) | DMID, held-out folds | 0.578 | 0.391 |
| Mammogram tile map | MIAS (external film), upload scale / matched 0.2 mm scale | 0.245 / 0.388 | 0.178 / 0.265 |
| Mammogram attention MIL | DMID, held-out folds | 0.461 | 0.391 |

## What this means

- The tissue-RNA gene contributions, the risk-factor contributions and the mammogram tile contributions are exact decompositions of linear models: faithful by construction. They are still only as meaningful as the model.
- The deletion tests above check the two image explanations that are not exact once pixels or patches are removed.
- E4 is the strongest test of a map: agreement with a pathologist's outline the model never saw.
- A map can be faithful to the model and still point at the wrong thing. That is the pointing tests' job (E3). The mammogram map points only weakly at the cancer on film (0.39 vs 0.27 at matched scale), where the model itself also fails.

Runtime 1517 s. Script: scripts/explain_faithfulness.py.

## Interpretation (written after the run)

- **Slide attention is faithful and points at the tumour, also on hospitals the model never saw.**
  - Removing the 1% most-attended patches drops the logit by 4.3 on average (app model) and pushes 48% of metastatic slides below 0.5. Removing 1% at random changes nothing (0.00, 0%).
  - Held out (each of the 5 hospitals scored by the model trained on the other four): drop 3.4, and 36% of slides fall below 0.5, against 0% at random.
  - Against the pathologists' outlines, which no model saw:
    - the top patch is tumour in 65% of slides with the app model and 58% with the held-out models, against 4.9% expected by chance;
    - macro-metastases: 100% of top patches with both (top 10: 99% / 95%);
    - micro-metastases: 71% / 59%, against 0.6% of patches being tumour;
    - isolated tumour cells (ITC, a few cells; clinically node-negative): attention does not find them (14% / 7%). The models also do not call those slides positive (1 of 16 outlined ITC slides called positive), which is the clinically correct call.
- **The map is a useful check on the call.** On held-out hospitals:
  - of the 29 outlined slides the model called positive, the top patch was tumour in 25 (86%), including all 17 macro-metastases;
  - the 4 exceptions were 3 micro-metastases and 1 ITC slide (called positive with 0.999 while the attention sat elsewhere);
  - of the 19 it called negative, the top patch was tumour in 3 (16%).

  So a positive call whose map does not sit on a convincing focus deserves a second look. The earlier statement, from hospital 4 alone, that the map found the tumour in every positive slide and in no negative one, does not hold across all five hospitals.
- **The ultrasound lesion map is faithful, moderately.**
  - Blurring the 25% of the crop the map marks as most supportive moves the logit 0.25 away from the call. Held-out logits have a median size of about 0.7, so this is roughly a third of the evidence.
  - Random blurring: −0.06. Blurring the least supportive cells *strengthens* the call (−0.36), as it should if those cells argued against it.
  - Top beats random in 80% of crops, and similarly in all three hospitals (75–87%).
- **Exact explanations:** the risk, gene and mammogram-tile contributions are exact decompositions of linear models, so they need no deletion test. The mammogram pointing test shows they point at cancer inside DMID (0.58 vs 0.39) and only weakly on external film (0.39 vs 0.27 at matched scale).
