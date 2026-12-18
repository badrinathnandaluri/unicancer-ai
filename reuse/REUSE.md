# What we keep from the teammates' Drive code (folder "Quadradech") - and nothing else
Source reviews: ../drive-review/*.md. Everything else in Drive (weights, CSVs, metrics, heuristics, marketing copy, .env, dev.db) is discarded.
All kept items are **rewritten cleanly** here or are design patterns to rebuild; none of the old data or numbers is carried over.

| Keep | Old location (Drive file id) | Where it lives now | Change needed |
|---|---|---|---|
| Token-fusion transformer layout | fusion/train_fusion_simple.py (1Y6MSajDZfjcfX0DadlltCfhO40hX5QNE) | reuse/fusion_transformer.py | Added missing-modality masking; real paired inputs only; preprocessing in-fold |
| Leak-audit idea (shuffled labels, permutation importance, P(feature given label)) | fusion/models + training_files notebooks (clinical notebook cells) | reuse/leak_audit.py | Generic, group-aware CV, id-overlap and duplicate-id checks |
| API shape (PatientData/PredictionResult dataclasses, singleton, predict-from-dict) | oral-cancer-ai-system/ai_layer/predictor.py, schemas.py | reuse/predictor_interface.py | New contract: optional omics / slide / patch, versioned, explanations from real models |
| FastAPI skeleton (lifespan model loading, schemas, multipart upload, router) | backend/api/endpoints.py | rebuild when serving | Replace heuristics with real predictors; remove broken /predict; real auth |
| React wizard + results layout, router, auth context | frontend/ (7 pages, 8 components) | rebuild in UI phase | Env-based API URL, breast fields, honest copy, no fabricated stats |
| Express+Prisma auth pattern (bcrypt+JWT) | frontend/server/ | optional | Real secrets via env; do not copy placeholders |
| RAG report design (retrieve -> prompt -> strict JSON -> template fallback; OpenAI-compatible/Gemini adapters) | llm_rag/ | rebuild with breast corpus | New corpus, no pickle, fail closed, label output as non-diagnostic |
| Explainability recipes: Captum integrated gradients with train-mean baseline; SHAP reporting layout; Grad-CAM class (needs register_full_backward_hook) | Explainability/ notebooks, backend/gradcam.py | patterns only | For LR use shap.LinearExplainer; ABMIL attention over CHIEF tiles must be written fresh; Grad-CAM only for pixel-level CNNs |

Discard list (do not reuse): combined_dataset.csv and every model weight/.pt/.h5/.keras, all printed accuracies (95.08%, 97.3% sensitivity, 98.3% test, etc.), train_fusion_model.py as written, fake SHAP/Grad-CAM/attention generators, canned chat, hard-coded demo patients, 'ORAL CANCER DETECTED' / biopsy-urgency text, any C:\Anish\... paths.
