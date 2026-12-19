# Ultrasound lesion-ROI: DINOv2 (self-supervised ViT-S/14) vs ImageNet ResNet50

Same crops and protocol as results_ultrasound_lodo_extra.md (B): leave-one-hospital-out, penalty chosen on the training hospitals only, patient-level AUC on the held-out hospital.

| Held-out hospital | ResNet50 GAP (2048) | DINOv2 patch-mean (384) | DINOv2 CLS (384) | DINOv2 CLS + patch-mean (768) |
|---|---|---|---|---|
| BUSI (Egypt) | 0.884 (0.854-0.910), alpha 10000 | 0.877 (0.845-0.907), alpha 1000 | 0.873 (0.840-0.905), alpha 1000 | 0.878 (0.842-0.909), alpha 1000 |
| BrEaST (Poland) | 0.778 (0.717-0.834), alpha 10000 | 0.821 (0.770-0.870), alpha 1000 | 0.824 (0.769-0.869), alpha 1000 | 0.832 (0.780-0.878), alpha 1000 |
| BUS-BRA (Brazil) | 0.795 (0.766-0.823), alpha 1000 | 0.798 (0.767-0.828), alpha 1000 | 0.792 (0.762-0.821), alpha 100 | 0.809 (0.780-0.838), alpha 1000 |

Mean over held-out hospitals: r50 0.819, mean 0.832, cls 0.830, both 0.840.

Runtime 1035 s. Script: scripts/us_roi_dino.py.

## Interpretation (written after the run)

- The self-supervised DINOv2 features are slightly better on average: patch-mean 0.832, CLS + patch-mean 0.840, against 0.819 for ResNet50.
- Almost all of the gain is on BrEaST (0.778 → 0.821–0.832). Its confidence intervals are about ±0.06 wide, and BUSI and BUS-BRA move by under 0.02. So the difference is within noise.
- **The app keeps ResNet50.** One backbone is shared by the ultrasound, mammogram and finding modules (memory on this machine is tight), and its CAM is exact.
- If a future version switches, use the DINOv2 patch-mean. It keeps an exact per-patch explanation (a linear head on the mean of patch tokens) on a finer 16×16 grid.
