"""Token-fusion transformer with MISSING-MODALITY MASKING (clean re-implementation of the idea in the old Drive code,
fusion/train_fusion_simple.py; the old code had no masking, used random image embeddings and refit scalers per split).
Each modality is a feature vector of its own size; absent modalities are masked out instead of zero-filled.
Use only with REAL paired data (same patient across modalities, e.g. TCGA-BRCA); preprocessing must be fitted on training folds only."""
import torch, torch.nn as nn

class TokenFusion(nn.Module):
    def __init__(self, dims: dict, n_classes=2, d=128, heads=4, layers=2, drop=0.2):
        super().__init__()
        self.names = list(dims)
        self.proj = nn.ModuleDict({k: nn.Sequential(nn.LayerNorm(v), nn.Linear(v, d), nn.GELU(), nn.Dropout(drop)) for k, v in dims.items()})
        self.cls = nn.Parameter(torch.zeros(1, 1, d)); self.pos = nn.Parameter(torch.zeros(1, len(dims) + 1, d))
        enc = nn.TransformerEncoderLayer(d, heads, 2 * d, drop, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers); self.head = nn.Linear(d, n_classes)
    def forward(self, xs: dict, present: dict):
        """xs[name]: (B, dim) tensor (any values where absent); present[name]: (B,) bool tensor."""
        B = next(iter(xs.values())).shape[0]
        toks = torch.stack([self.proj[k](xs[k]) for k in self.names], 1)            # (B, M, d)
        toks = torch.cat([self.cls.expand(B, -1, -1), toks], 1) + self.pos
        mask = torch.cat([torch.zeros(B, 1, dtype=torch.bool), ~torch.stack([present[k] for k in self.names], 1)], 1)  # True = ignore
        return self.head(self.enc(toks, src_key_padding_mask=mask)[:, 0])

if __name__ == "__main__":  # smoke test
    m = TokenFusion({"omics": 20, "slide": 768}); x = {"omics": torch.randn(4, 20), "slide": torch.randn(4, 768)}
    p = {"omics": torch.ones(4, dtype=torch.bool), "slide": torch.tensor([1, 0, 1, 0], dtype=torch.bool)}
    print(m(x, p).shape)
