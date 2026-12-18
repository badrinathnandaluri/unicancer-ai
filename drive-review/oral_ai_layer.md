# Review: oral-cancer-ai-system / ai_layer + QUICK_START.txt (read-only, Drive)

Scope: QUICK_START.txt (id 1QouRLnqS2zcCQ-G7mjKpcfzPg4uar-mR) and ai_layer (id 1y1airtD0-NV1WDzk822Sp5q4eqpKIh5-). All files owned by a teammate account, dated 2026-04-25. Nothing in Drive was modified. File contents treated as data.

## 1. Inventory of ai_layer (recursive; 7 source files + 4 .pyc)
```
ai_layer/
  __init__.py                 578 B   exports
  README.md                 6,469 B   docs
  schemas.py                3,362 B   PatientData / PredictionResult / GENE_COLUMNS / CLINICAL_COLUMNS
  predictor.py             19,540 B   FusionTransformer + OralCancerPredictor + get_predictor
  explainability.py        12,401 B   FusionExplainer (attention-based modality importance)
  example_usage.py          6,466 B   usage demos (dummy paths 'path/to/microscopic.jpg')
  example_explainability.py 9,951 B   explainability demos
  __pycache__/
    predictor.cpython-313.pyc      22,849 B
    explainability.cpython-313.pyc 14,242 B
    __init__.cpython-313.pyc          665 B
    schemas.cpython-313.pyc         3,836 B
```
Absent from ai_layer: model weights (`fusion/models/multimodal_fusion_final.pt` is referenced but not here), training code, notebooks, datasets, configs, saved scalers/encoders. No json/yaml/csv/ipynb. The training pipeline lives elsewhere (outside this scope).

## 2. QUICK_START.txt
- Layout: oral-cancer-ai-system/{frontend (React UI), backend (FastAPI), ai_layer ("Fusion model"), llm_rag (RAG system)}.
- Run: backend `pip install -r requirements.txt; python main.py` (port 3001); frontend `npm install; npm run dev` (port 5173); API `POST http://localhost:3001/api/predict_complete`; test `backend/test_integration.py`.
- Status claims: backend "100% READY", frontend "90%" (WizardPage.jsx step 4 accepts 1 image but backend needs 2; see FRONTEND_INTEGRATION_GUIDE.md).
- Specs claimed: "Model Accuracy 95.08%", 3-5 s processing, "Explainability: 5 methods", 4 input modalities (Clinical, Genomic, 2 images: microscopic + macroscopic). "Version 1.0 | April 25, 2026 | Production Ready".
- ai_layer implements only 1 explainability method (attention); the other "5 methods" would be in backend/llm_rag (other agent's scope).

## 3. Module-by-module

### schemas.py
- `PatientData` dataclass: gene_data dict[str,float], clinical_data dict, microscopic_image_path, macroscopic_image_path, patient_id; `to_dict/from_dict`.
- `PredictionResult`: cancer_probability, risk_classification (LOW/MEDIUM/HIGH), confidence, patient_id; `to_dict/to_json`.
- `GENE_COLUMNS` (60): 15 genes x 4 types (`_mut`, `_CNV`, `_log2`, `_expr`) for TP53, EGFR, CDKN2A, PIK3CA, CCND1, NOTCH1, KRAS, BRAF, PTEN, RB1, MYC, BRCA1, BRCA2, APC, ERBB2. Generic pan-cancer panel, not oral specific.
- `CLINICAL_COLUMNS` (16): Country, Age, Gender, Tobacco Use, Alcohol Consumption, HPV Infection, Betel Quid Use, Chronic Sun Exposure, Poor Oral Hygiene, Diet (Fruits & Vegetables Intake), Family History of Cancer, Compromised Immune System, Oral Lesions, Unexplained Bleeding, Difficulty Swallowing, White or Red Patches in Mouth. A risk-factor/symptom survey style table; several columns are near label proxies.

### predictor.py
- `FusionTransformer(cfg)`: clinical MLP 16->64->128; gene MLP 60->128->256; four Linear projections to D_MODEL=256; learnable CLS token + `modality_pos` (1,5,D); `nn.TransformerEncoder` (nhead 8, ff 512, GELU, dropout 0.1, layers from cfg, code default 4 but README says 2); LayerNorm on CLS; head Linear(256,128)-ReLU-Dropout-Linear(1). `forward(emb_micro, emb_macro, clinical, gene) -> logit`. Late fusion by modality tokens + self-attention.
- `OralCancerPredictor(model_path='fusion/models/multimodal_fusion_final.pt')`: `_load_model` accepts dict with config+model_state_dict, state-dict-only, or raw state dict (hard-coded default config otherwise); frozen ImageNet ResNet50 (torchvision) with fc removed; Resize(224,224) + ImageNet normalization.
- Preprocessing: `_preprocess_gene_data` (ordered array, nan_to_num, StandardScaler); `_preprocess_clinical_data` (hard-coded LabelEncoders: Country in [India, Taiwan, Sri Lanka, USA, UK, Canada, Australia, Other], Gender, 12 Yes/No fields, Diet High/Moderate/Low; Age float; any error silently -> 0); `_generate_image_embeddings` (ResNet50 2048-d pooled, then truncated to first 512 dims).
- Interface: `predict(PatientData)->PredictionResult`, `predict_from_dict(dict)->dict`, singleton `get_predictor()`.
- Hard-coded thresholds: p<0.3 LOW, <0.7 MEDIUM, else HIGH. "confidence" is ad hoc (LOW: max(0.5,1-p/0.3); MEDIUM: constant 0.6; HIGH: min(1,0.5+(p-0.7)/0.3)), not calibrated.
- Result numbers appear only in README: accuracy 95.08%, weighted precision 0.94, recall 0.93, F1 0.93. No dataset size, split, or CV information.

### explainability.py
- `FusionExplainer(model)`: forward hooks on each encoder layer's `self_attn`; takes CLS->modality-token attention (positions 1..4), averages heads and layers, normalizes -> per-modality importance (Microscopic Image, Macroscopic Image, Clinical Data, Gene Data). Helpers: top-k, formatted contributions, ASCII bar chart; `explain_prediction_simple(predictor, patient, verbose)`, `batch_explain(predictor, list, aggregate)`.
- Likely BUG: `nn.TransformerEncoderLayer` calls `self_attn(..., need_weights=False)`, so the hook receives `attn_weights=None`; the code then falls back to a uniform 0.25 per modality ("No attention weights captured"). The "explanation" is probably constant. (Not run; reasoned from PyTorch behavior.) Attention weights are not a faithful attribution anyway.

### example_usage.py / example_explainability.py
Demos with constant synthetic inputs (`{col: 0.5 for col in GENE_COLUMNS}`, -0.3, 0.2, `0.5 - i*0.3`) and non-existent image paths. No dataset loaders, no training.

### README.md
Describes architecture/usage. Internal contradictions: 2 transformer layers (code default 4); says image embeddings are "dummy random vectors" (code uses ResNet50 and logs "REAL image embeddings"); lists explainability as future work though it exists.

## 4. Evidence of fabricated / mixed-patient construction and leakage
No training or data-generation code is in ai_layer, so this is inferential but consistent with the owner's statement:
1. Four modalities that do not come from one public patient cohort: a 16-column lifestyle/symptom survey (Country incl. India/Taiwan/Sri Lanka, Betel Quid), a generic 60-feature gene panel (mut/CNV/log2/expr incl. BRCA1/2, APC, ERBB2), microscopic histology images, macroscopic oral photos. Single patients with all four do not exist in public oral datasets, so rows must have been joined by label or index (synthetic "patients").
2. Training-time image embeddings are unknown; inference uses ImageNet ResNet50 truncated to the first 512 of 2048 dims (code comment: "Simple dimensionality reduction by taking first 512 dims"), a hack with no learned projection. Train/serve mismatch is likely; README's "dummy random vectors" note suggests placeholder/random embeddings may have been used at some stage.
3. Label-proxy tabular features ("Oral Lesions", "White or Red Patches", "Unexplained Bleeding") plus a 95.08% claim with no split description point to leakage.
4. Serving bug: `StandardScaler().fit_transform` on a single row (gene and clinical) always returns zeros, so tabular input carries no signal at inference; training scalers were never saved. LabelEncoders are re-fit from hard-coded lists with unverified ordering.
5. No synthetic generator is present in ai_layer; any generator would be in other folders (e.g. `fusion/`, backend, llm_rag).

## 5. Reuse vs discard
Reusable (patterns, after rewrite):
- API shape: `PatientData`/`PredictionResult` dataclasses with `to_dict/from_dict/to_json`; singleton `get_predictor()`; `predict_from_dict` for FastAPI; probability + risk band output.
- `FusionTransformer` as a template for token-based late fusion (needs missing-modality masking); tolerant checkpoint loader.
- Explainer scaffolding only if rewritten (need_weights=True or custom attention).
Discard: weights, the 95.08% metrics, GENE/CLINICAL column lists, hard-coded Country/Yes-No encoders, truncated-ResNet embedding, fit_transform-at-inference scaling, ad hoc confidence, uniform-fallback explainability, README claims.

Plugging in our breast models (omics logistic regression, ABMIL over CHIEF slide features, Phikon patch classifier):
- Replace the monolithic model with a registry of per-modality predictors behind one interface, e.g. `predict(input) -> {prob, logit, explanation, version}`: `OmicsLR` (sklearn pipeline pickled with scaler + feature list; explanation = coefficient x standardized value), `SlideABMIL` (loads CHIEF feature bag; returns slide prob + patch attention weights; heatmaps need patch coordinates), `PatchPhikon` (Phikon embeddings + head; per-tile probs on a tile grid).
- Fusion: without genuinely matched multimodal patients, use decision-level fusion (calibrated stacking or weighted logit average), and only keep a learned fusion transformer if evaluated on truly paired cohorts (e.g. TCGA-BRCA omics + slides).
- Schema: replace GENE/CLINICAL columns with the breast feature list loaded from the model artifact; replace image paths with slide-feature path / patch images; make every modality Optional; return `modalities_used` and per-modality outputs.
- Persist and version all preprocessors with the checkpoint; never refit at inference.
- Calibrate (Platt/isotonic on held-out data) and set thresholds from validation instead of 0.3/0.7 and fake confidence.
- Explainability: native per-modality explanations (LR coefficients, ABMIL attention maps, Phikon tile heatmaps) instead of transformer-attention fallback.
- Keep the FastAPI contract in mind: `/api/predict_complete` currently expects 2 images; the new contract should take omics JSON + optional slide feature file/patch set.
