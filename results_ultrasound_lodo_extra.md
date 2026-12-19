# Ultrasound lesion-ROI: cheap follow-ups (leave-one-hospital-out, patient-level AUC)

| Held-out hospital | Baseline (alpha 100) | A: per-hospital standardisation | B: alpha chosen on training hospitals | A + B |
|---|---|---|---|---|
| BUSI (Egypt) | 0.807 (0.771-0.840) | 0.823 (0.788-0.855) | 0.884 (0.854-0.910), alpha 10000 | 0.864 (0.832-0.892), alpha 1000 |
| BrEaST (Poland) | 0.755 (0.696-0.816) | 0.786 (0.725-0.843) | 0.778 (0.717-0.834), alpha 10000 | 0.796 (0.736-0.849), alpha 1000 |
| BUS-BRA (Brazil) | 0.752 (0.720-0.784) | 0.776 (0.745-0.806) | 0.795 (0.766-0.823), alpha 1000 | 0.799 (0.771-0.828), alpha 1000 |

App bundle rebuilt with B: per held-out hospital alpha {'busi': 10000, 'breast': 10000, 'busbra': 1000}; final model (all three hospitals) alpha 1000, chosen by leave-one-hospital-out over the three (1: 0.700, 10: 0.724, 100: 0.771, 1000: 0.815, 10000: 0.812).

Mean over held-out hospitals: base 0.771, A 0.795, B 0.819, AB 0.820.

Per-hospital standardisation uses the new hospital's own unlabeled images (transductive); in the app that would need a batch of images from the new site, so the app does not use it. The app uses B (penalty chosen only on training hospitals).

Script: scripts/us_lodo_extra.py.
