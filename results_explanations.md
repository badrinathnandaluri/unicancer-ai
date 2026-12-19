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

Held out: the 30 metastatic slides of centre 4, scored by the model trained on the other four centres.

| Patches removed | Top-attended removed | Random removed | Below 0.5 after removal (top / random) |
|---|---|---|---|
| 1% | 2.15 | 0.00 | 17% / 0% |
| 5% | 4.12 | 0.01 | 33% / 0% |
| 10% | 4.98 | 0.02 | 47% / 0% |

## E4. Does slide attention point at the tumour? (pathologists' outlines)

CAMELYON17 provides tumour outlines for 50 slides (10 per centre). The model was trained from slide labels only and never saw them. Tumour patch: any part of the 512-px patch inside an outline. Chance = share of the slide's patches that are tumour.

| Model | Slides with outlined tumour | Top patch is tumour | Tumour share of top 10 | Chance (tumour share of all patches) | Attention AUC, tumour vs other patches (median) |
|---|---|---|---|---|---|
| app model (all centres; slide labels only) | 48 | 65% | 51% | 4.9% | 0.789 |
| held-out (centre 4, trained on the other four) | 10 | 40% | 40% | 7.8% | 0.773 |
| app model, itc slides only | 14 | 14% | 2% | 0.1% | 0.530 |
| app model, macro slides only | 17 | 100% | 99% | 13.2% | 0.879 |
| app model, micro slides only | 17 | 71% | 44% | 0.6% | 0.674 |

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

Runtime 790 s. Script: scripts/explain_faithfulness.py.

## Interpretation (written after the run)

- **Slide attention is faithful and points at the tumour.**
  - Removing the 1% most-attended patches drops the logit by 4.3 on average and pushes 48% of metastatic slides below 0.5. Removing 1% at random changes nothing (0.00, 0%).
  - Against the pathologists' outlines, which the model never saw, the top patch is tumour in 65% of slides vs 4.9% expected by chance.
  - Macro-metastases: 100% of top patches and 99% of the top 10 are tumour.
  - Micro-metastases: 71% and 44%, against 0.6% of patches being tumour.
  - Isolated tumour cells (ITC, a few cells; clinically node-negative): attention does not find them (14%). The model also does not call those slides positive, which is the clinically correct call.
- **On a hospital the model never saw (centre 4)**, the pattern holds where the model makes the call:
  - the 3 macro slides: top patch and top 10 all tumour (attention AUC 0.80–0.97);
  - the 1 micro slide it called positive: top patch tumour;
  - the micro slide it missed (score 0.09): attention elsewhere;
  - the 5 ITC slides: attention elsewhere.
  - So the map is trustworthy when the slide is called positive, and an uninformative map goes with a negative call.
- **The ultrasound lesion map is faithful, moderately.**
  - Blurring the 25% of the crop the map marks as most supportive moves the logit 0.25 away from the call; held-out logits have a median size of about 0.7, so roughly a third of the evidence.
  - Random blurring: −0.06. Blurring the least supportive cells *strengthens* the call (−0.36), as it should if those cells argued against it.
  - Top beats random in 80% of crops, and similarly in all three hospitals (75–87%).
- **Exact explanations:** the risk, gene and mammogram-tile contributions are exact decompositions of linear models, so they need no deletion test. The mammogram pointing test shows they point at cancer inside DMID (0.58 vs 0.39) and only weakly on external film (0.39 vs 0.27), where the model itself fails.
