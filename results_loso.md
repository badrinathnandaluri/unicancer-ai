# Leave-one-site-out cancer vs non-cancer (Phikon features, LR)

Held-out site never used for fitting (z-site uses its unlabeled features for per-site standardisation). Non-cancer = benign tumor / normal / non-IDC tissue, not healthy donors.

- test BreakHis train BACH+IDC         raw    AUC 0.548  bal_acc 0.567
- test BreakHis train BACH+IDC         zsite  AUC 0.487  bal_acc 0.480
- test BACH     train BreakHis+IDC     raw    AUC 0.577  bal_acc 0.512 | vs Normal only: 0.590
- test BACH     train BreakHis+IDC     zsite  AUC 0.611  bal_acc 0.565 | vs Normal only: 0.630
- test IDC      train BreakHis+BACH    raw    AUC 0.575  bal_acc 0.546
- test IDC      train BreakHis+BACH    zsite  AUC 0.646  bal_acc 0.601

Mean held-out AUC: raw 0.567 | zsite 0.581  (0.5 = chance)
