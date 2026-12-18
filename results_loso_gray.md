# Leave-one-site-out cancer vs non-cancer [GRAYSCALE input] (Phikon features, LR)

Held-out site never used for fitting (z-site uses its unlabeled features for per-site standardisation). Non-cancer = benign tumor / normal / non-IDC tissue, not healthy donors.

- test BreakHis train BACH+IDC         raw    AUC 0.456  bal_acc 0.463
- test BreakHis train BACH+IDC         zsite  AUC 0.465  bal_acc 0.471
- test BACH     train BreakHis+IDC     raw    AUC 0.687  bal_acc 0.623 | vs Normal only: 0.669
- test BACH     train BreakHis+IDC     zsite  AUC 0.695  bal_acc 0.623 | vs Normal only: 0.674
- test IDC      train BreakHis+BACH    raw    AUC 0.423  bal_acc 0.496
- test IDC      train BreakHis+BACH    zsite  AUC 0.538  bal_acc 0.521

Mean held-out AUC: raw 0.522 | zsite 0.566  (0.5 = chance)
