# Drive review: oral-cancer-ai-system / backend, frontend, llm_rag

Reviewed read-only via the Drive connector. Nothing in Drive was modified. Secrets were not copied. The `.env` files were NOT opened (only `.env.example` files, which hold placeholders).
Product name in the UI: "OncoVision AI" (hackathon project, "KR0468 / Krithoathon"; original author paths `C:/Anish/Hackathons/Krithoathon/...`).

## 1. Tree, counts, tech stack

### backend (id 1IgB99sq...), about 23 source files plus binaries
- Top level: `main.py` (FastAPI app), `app.py` (uvicorn launcher), `database.py` (SQLite), `check_model.py`, `test_integration.py`, `test_results.json` (53 KB, output of a run on solid red/blue dummy images), `requirements.txt`, `.env` (639 B, not opened), `.env.example`, `README.md`.
- `api/endpoints.py` (17.8 KB, all routes), `api/__init__.py`
- `utils/`: `complete_model_orchestrator.py` (28 KB, what is actually used), `model_loader.py` (mock/placeholder orchestrator), `preprocessing.py`, `auth.py`, `__init__.py`
- `models/`: `schemas.py` (Pydantic), `__init__.py`, `multimodal_fusion_final.pt` (6.0 MB torch checkpoint; weights INVALID per owner)
- `explainability_modules/`: `gradcam.py`, `shap_explainer.py`, `__init__.py`
- `data/` empty (SQLite file `data/patients.db` is created at import time)
- `venv/` (Scripts, Lib, pyvenv.cfg) and several `__pycache__/` (cpython-311 and 313 .pyc): not walked, junk.
- Stack: fastapi 0.109.0, uvicorn[standard] 0.27.0, pydantic 2.5.3, python-multipart 0.0.6, numpy 1.26.3, opencv-python 4.9.0.80, Pillow 10.2.0, PyJWT 2.8.0, python-jose 3.3.0, torch>=2.0, torchvision>=0.15, scikit-learn>=1.0, pandas>=1.3, shap>=0.41. `python-dotenv` is imported in app.py but not listed in requirements. No `ai_layer` package in the folder (see section 2).

### frontend (id 1Yuuoro8...), about 35 files plus node_modules
- Top: `package.json` (name "oncovision-ai"), `package-lock.json` (140 KB), `vite.config.js`, `tailwind.config.js`, `postcss.config.js`, `eslint.config.js`, `index.html`, `README.md` (stock Vite text), `.gitignore`.
- `src/`: `App.jsx`, `main.jsx`, `App.css`, `index.css`, `assets/` (react.svg, vite.svg, hero.png), `context/AuthContext.jsx`, `components/` (8 jsx), `pages/` (7 jsx). `public/` (favicon.svg, icons.svg).
- `server/` (second backend, Express): `index.js`, `package.json`, `package-lock.json`, `README.md`, `.env` (89 B, not opened), `.env.example`, `prisma/schema.prisma`, `prisma/dev.db` (32 KB SQLite, not opened).
- `node_modules/` present (hundreds of dirs; only the first page of 20 listed), ignored.
- Stack: React 19.2, react-router-dom 7.14, Vite 8, Tailwind 3.4, framer-motion 12, recharts 3.8, react-dropzone 15, lucide-react. Plain `fetch` (no axios), no TypeScript. Server: express 5.2, prisma 5.22 (README says PostgreSQL, schema says sqlite), bcryptjs, jsonwebtoken, cors.

### llm_rag (id 1BI_xcoM...), 5 code/doc files plus data
- `__init__.py`, `diagnosis_orchestrator.py` (13 KB), `adapters.py` (11.5 KB), `build_rag_database.py`, `README.md`.
- `knowledge_base/`: 3 PDFs (`161-170.pdf` 206 KB, `main.pdf` 665 KB, `cancers-16-03156-v2.pdf` 1.6 MB), `README.md`, `.gitkeep`.
- `rag_db/`: `rag_chunks.json` (393 KB), `tfidf_matrix.npz` (272 KB), `rag_meta.json`. `tfidf_vectorizer.pkl` is MISSING from the Drive copy.
- `__pycache__/` (junk).

## 2. Backend details

### Entry / wiring
- `main.py`: FastAPI; lifespan creates `CompleteModelOrchestrator()` and calls `load_models()`. Router mounted at both `/api/v1` and `/api`. CORS allows only localhost:5173 and :3000. `/` and `/health` health checks. Default port 3001 in `main.py` (and `.env.example`), 8000 in `app.py` (the README contradicts itself). The Express server in frontend/server ALSO uses 3001 (port clash).
- `complete_model_orchestrator.py` does `from ai_layer import get_predictor, explain_prediction_simple` and `from ai_layer.schemas import PatientData, GENE_COLUMNS, CLINICAL_COLUMNS`. `ai_layer` is NOT in backend/frontend/llm_rag; it was a sibling folder (the teammates' model code). The backend cannot start without it. The code also expects `llm_rag` from the parent dir but never imports it.

### Endpoints (api/endpoints.py)
| Route | Notes |
|---|---|
| POST /predict_complete | What the frontend uses. Multipart: `microscopic_image`, `macroscopic_image`, `patient_data` (JSON string with `profile`, `clinical`, `genomic`). Returns `prediction`, `explainability`, `diagnosis_report`, `patient_info`, `processing_time_ms`. No auth. |
| POST /predict | Older schema (`intraoral_image`, `histopathology_image`, `PredictionRequest`). Depends on `ModelOrchestrator` from model_loader.py, but `main.py` only creates `CompleteModelOrchestrator`, so `get_orchestrator()` returns the wrong type. Dead/broken. Auth line commented out. |
| POST /auth/login | PLACEHOLDER: accepts any email containing "@" and any password of 8+ chars, returns a JWT. |
| POST /auth/signup | Does not persist users. |
| GET/POST/PUT/GET{id}/DELETE /patients | SQLite via `database.py`. No auth on any of them. GET injects two hard-coded fake "demo" patients into every response. |
| GET /models/status | Reads cnn_loaded/vit_loaded flags (only exist on the mock class). |

### How models are loaded and called (the key finding)
- `load_models()` calls `get_predictor(model_path='models/multimodal_fusion_final.pt')` and stores it in `self.predictor`. **`self.predictor` is never used afterwards.** `predict_with_full_explainability` does NOT run the fusion network.
- The "prediction" is a hand-written heuristic ensemble, and the source comment says so: `# Weighted ensemble (disguised as fusion model output)`. Weights: micro 0.20, macro 0.40, clinical 0.25, gene 0.15.
  - `_calculate_image_prediction`: pure colour statistics (mean red > 150, pixel std > 60, red/blue ratio) with the comment "Cancer tissues often show higher red channel". Not a model.
  - `_calculate_clinical_prediction`: additive checklist (tobacco +0.20, alcohol +0.15, lymph nodes +0.12, ...) capped at 1.0.
  - `_calculate_gene_prediction`: gene weights (TP53 0.25, CDKN2A 0.20, ...) summed.
- "Fusion attention / modality importance" = those same heuristic scores times weights, normalised. Not attention.
- "SHAP" (`shap_explainer.py`): not SHAP. A fixed weight dictionary multiplied by the heuristic score ("SHAP-like"). The gene "SHAP" also uses hard-coded weights.
- "Grad-CAM" (`gradcam.py`): a real `GradCAM` class exists but is never called. `generate_gradcam_for_microscopic/macroscopic` draw a FAKE Gaussian heatmap (centre blob, or two fixed hot spots) over the image (`# Create dummy heatmap`, `TODO: Load actual model`). Users would see plausible-looking heatmaps unrelated to image content.
- `model_loader.py` (`ModelOrchestrator`): entirely mock: `np.random.randn` features, `np.random.uniform(0.3, 0.9)` score, random SHAP, fixed attention boxes, fixed modality contributions 0.35/0.30/0.20/0.15.
- A clamping comment "prevent 4000%+ display" shows earlier runs produced out-of-range scores.
- Integration test (`test_integration.py`, output `test_results.json`) ran on a solid red and a solid blue 224x224 image (result NON_CANCER, p about 0.003) and printed "INTEGRATION TEST PASSED ... ready for frontend integration" without checking correctness.

### Inputs / outputs
- Oral-specific patient fields: tobacco, alcohol, HPV, betel quid, sun exposure, oral hygiene, diet, family history, immune status, oral lesions, bleeding, dysphagia, white/red patches, lesion site/size/duration, pain, lymph nodes. Genes TP53, CDKN2A, PIK3CA, EGFR, NOTCH1, PTEN, HRAS, FAT1, CASP8 as Positive/Negative/Unknown (categorical status, not real omics). `Country: 'India'` default.
- Images: two uploads (micro = histopathology, macro = clinical photo). `ImagePreprocessor` resizes to 224 (intraoral) / 384 (histopathology) with ImageNet normalisation (only used by the dead /predict).
- Output: probability, CANCER/NON_CANCER at threshold 0.5, risk LOW/MEDIUM/HIGH (cut-offs 0.3 / 0.7), confidence, base64 PNG heatmaps (`data:image/png;base64,...`), SHAP bars `{features, values, base_value, colors}`, modality importance dict, report dict.

### Auth / storage / secrets
- `utils/auth.py`: JWT HS256 with a HARD-CODED placeholder `SECRET_KEY`; `verify_doctor_token` exists but no route uses it. Token lifetime 60 min (Express: 7 days).
- Storage: SQLite `data/patients.db`, table `patients` (name, age, gender, phone, risk, diagnosis, status, clinical_data, genomic_data, ai_results JSON, image_url). PII stored unencrypted, no auth, no per-doctor scoping, no audit trail.
- Secrets: `.env` exists in backend/ and frontend/server/ (not opened). `.env.example` files hold only placeholder secrets and a postgres URL with default creds. No real API key seen in anything I opened. No LLM key in backend config at all.
- `endpoints.py` returns `str(e)` to clients in 500 responses; temp image files are written with `delete=False` then unlinked.

### Hard-coded to oral cancer
Every file: title strings, "OSCC" text in the report, clinical feature set, gene list, lesion-location enum in `schemas.py` (tongue, floor_of_mouth, buccal_mucosa, ...), TNM patterns, `oral_cancer_db`.

## 3. Frontend details

Routes (`App.jsx`, BrowserRouter plus framer-motion, `ProtectedRoute` checks `user` from `AuthContext`): `/` LandingPage, `/login` LoginPage (signup toggle), `/dashboard`, `/new-analysis` WizardPage, `/processing`, `/results`, `/patients` PatientHistoryPage. ResultsPage redirects to a non-existent `/wizard` when state is missing.

- `AuthContext.jsx`: token and user in localStorage (`oral_ai_token`, `oral_ai_user`), no expiry check.
- `WizardPage.jsx` (40 KB): 5 steps Profile / Clinical / Genomic / Imaging / Review. Saves the patient (POST then PUT) after EVERY step to `http://localhost:3001/api/patients` with a Bearer token. Step 4 uses react-dropzone: exactly two images (microscopic + macroscopic), png/jpg/jpeg/webp, one file each. Final submit POSTs FormData to `http://localhost:3001/api/predict_complete`, then PUTs `aiResults` back to the patient (without the auth header), then navigates to `/results` with router state. All URLs are hard-coded `localhost:3001` (no env/base-URL).
- `ResultsPage.jsx` (24 KB): banner ("Immediate Clinical Attention Required" if risk >= 50; "Cancer Detected / No Cancer Detected" plus confidence), two Grad-CAM cards, SHAP clinical bar, SHAP gene bar, Fusion Attention modality chart plus top modalities, "AI-Generated Diagnosis Report" card (summary, key findings, treatment plan, follow-up, disclaimer), and a "Clinical AI Assistant" chat. The chat is FAKE: keyword matching (`heatmap`, `risk`, `treatment`) with canned strings and a setTimeout, not an LLM. The report "loading" state is a 2 s fake delay.
- `ProcessingPage.jsx`: pure timer animation (1.4% per 50 ms) with stage labels; does not wait on the real request.
- `DashboardPage.jsx`: entirely hard-coded stats (Total Patients 1,247; Recent Analyses 84; High Risk 17; Avg Confidence 96.1%) and 6 fake named patients. `PatientHistoryPage.jsx`: real list from `/api/patients`, risk bands High >=70 / Medium >=40.
- Unused components (not imported by any page): `ModalityWeightMap.jsx` (hard-coded 92/85/78 "confidence" and uncertainty), `DualSourcePreview.jsx`, `ClinicianFeedback.jsx`, `DataGlassCard.jsx`. Used: Navbar, Sidebar, Topbar, PageWrapper.
- `LandingPage.jsx` / `LoginPage.jsx` marketing claims: "Clinically Validated. Trained on 50,000+ cases. 97.3% sensitivity across independent test sets", "97.3% Sensitivity, 94.8% Specificity, < 2s Inference", and fake testimonials attributed to named doctors (one "Oral Oncologist, AIIMS"). All unsupported.
- Design: dark/glass UI, Inter font, brand blue; generic and easy to reskin.

### Express server (frontend/server/index.js), port 3001
Real auth: bcrypt hash, JWT 7 d, `authenticate` middleware, patient CRUD scoped by `doctorId`. Prisma schema is oral-specific (tobaccoUse, betelQuidUse, oralLesions, ...). Signup auto-creates 5 fake patients. Fallback `JWT_SECRET || 'secret'`. README claims PostgreSQL but schema is sqlite; `dev.db` is bundled. It does NOT proxy to the Python model API. So the frontend's single base URL only works if one server runs; the FastAPI has its own (insecure, SQLite) auth and patients routes, which is probably what teammates actually ran.

## 4. llm_rag

- Purpose: turn model outputs plus explainability evidence into a "doctor-facing" structured report. `generate_doctor_diagnosis_report(...)` builds a retrieval query (age, tobacco, risk class, top SHAP features), retrieves top-6 chunks, sends a system+user prompt requiring strict JSON keys (overall_assessment, risk_summary, evidence_synthesis, modality_breakdown, explainability_summary, referenced_knowledge, differential_considerations, recommended_next_steps, safety_notes), parses the JSON, and falls back to a templated report on any exception (`_fallback_report`).
- Prompt: "clinical decision-support writer for oral oncology ... Use ONLY provided evidence ... avoid definitive diagnosis claims". Reasonable guardrail wording.
- LLM adapters (`adapters.py`): `HTTPChatLLMClient` (OpenAI-compatible /chat/completions via requests, key supplied by caller), `GeminiLLMClient` (google-generativeai, default `gemini-1.5-flash`, outdated), `EchoJsonLLMClient` (dev stub with canned oral-cancer text). No keys in code.
- Vector store: not a vector DB. `TfidfRagRetriever` (sklearn TF-IDF unigrams+bigrams, 30k features, 1200-char chunks, 150 overlap, cosine through a sparse matrix) over txt/md/json/csv/pdf (pypdf). Persists `rag_chunks.json`, `tfidf_matrix.npz`, `tfidf_vectorizer.pkl` (pickle; unsafe to load from untrusted sources). The built index has 296 chunks from 5 PDFs: Kijowska 2024 (Cancers) oral cancer review, J Oncol Sci 2025 review, Ramachandran oral-cancer review, NDB-UFES dataset paper (Data in Brief 2023), Sci Data 2026 OSCC histopathology dataset paper. Only 3 of those PDFs exist in the Drive knowledge_base, and the vectorizer pickle is missing, so the saved index cannot be reloaded as is (`from_index` sets vectorizer None and `retrieve` returns []). Rebuilding from PDFs is trivial.
- Wiring into the platform: NOT wired. Backend never imports `llm_rag`. `complete_model_orchestrator._generate_diagnosis_report` is an f-string template, labelled "LLM-powered" in docstrings and test output, but no LLM is called. README imports `app.llm_rag` (package layout of the original hackathon repo, absent here). Hard-coded absolute Windows paths (`C:/Anish/Hackathons/Krithoathon`) in `build_rag_database.py`, `rag_meta.json`, and the knowledge_base README.
- Hard-coded medical claims live in the backend template, not llm_rag: "URGENT: Schedule biopsy within 48-72 hours", staging workup (CT/MRI, PET), tumour board, "Routine follow-up every 3-6 months", "NO CANCER DETECTED ... likely benign etiology". Inside llm_rag the oral-specific text is the prompt, the retrieval query, the differential list (inflammatory/premalignant/infective), and the Echo stub.

## 5. Reuse assessment for a breast-cancer platform

### Reusable as shell (with changes)
1. **llm_rag module** (best piece): typed evidence containers, `generate_doctor_diagnosis_report`, JSON-safe parsing plus fallback, adapter interfaces, TF-IDF retriever. Changes: swap system prompt and retrieval query to breast; rebuild the index from breast guidelines and papers; replace pickle with joblib or embeddings (sentence-transformers plus FAISS/Chroma); update the Gemini model id or use any OpenAI-compatible endpoint; remove absolute paths; make safety notes mandatory in the schema; keep temperature low; actually call it from the API. Fail closed (show "report unavailable") rather than silently using the canned fallback, and require chunk-source citations.
2. **FastAPI skeleton** (`main.py` lifespan model loading, router, Pydantic schemas, multipart upload, CORS, SQLite store): keep the structure, delete the heuristics. Changes: config from env (ports, CORS, secret, model paths); one model registry that loads per-modality models (imaging, clinical/tabular, omics) and a fusion head and really calls them; return `model_version`, dataset, calibrated probabilities; real SHAP (TreeExplainer/KernelExplainer on the tabular model) and real Grad-CAM (the `GradCAM` class in `gradcam.py` is a decent start: use `register_full_backward_hook` instead of the deprecated `register_backward_hook`); an auth dependency on every route; DB with doctor scoping; remove venv/pycache from the repo.
3. **Frontend shell**: router, protected routes, AuthContext, multi-step wizard with dropzone, results page layout (heatmap cards, SHAP bar, modality bar, report card), patient history. Changes: central `API_BASE` via `import.meta.env.VITE_API_URL`; replace oral fields (wizard steps 2-3, lesion-site list) with breast ones; replace the two image slots with whatever modalities the final dataset has (mammogram, ultrasound, histology); make ProcessingPage await the real request; drive the dashboard from the API; remove the fake chat or back it with the RAG/LLM endpoint; show uncertainty and a "research prototype, not for clinical use" banner.
4. **Express/Prisma server** is optional. Its auth is the only real auth in the repo (bcrypt plus per-doctor scoping). Either keep it as auth/patient service and have it proxy to Python, or port the logic to FastAPI. Do not run both on 3001.

### Oral-specific (rewrite)
`schemas.py` enums/fields, `preprocessing.TabularPreprocessor`, `complete_model_orchestrator._map_wizard_to_fusion_format` and all three heuristics, `shap_explainer.py` weights, report templates, Prisma `Patient` model, `endpoints.py` clinical field lists, WizardPage steps 2-3 and review, all landing/login/dashboard copy, `.env` DB name, RAG knowledge base and prompts, `multimodal_fusion_final.pt` (invalid), `check_model.py`.

### Risks (fix before anything is shown to anyone)
1. Fabricated "AI": prediction is colour statistics plus risk checklists, labelled in code as "disguised as fusion model output". "SHAP", "Grad-CAM" and "fusion attention" are synthetic. Do not reuse `complete_model_orchestrator.py`, the `explain_*` functions in `shap_explainer.py`, or the `generate_gradcam_for_*` functions.
2. Unsupported numbers: "97.3% sensitivity", "94.8% specificity", "50,000+ cases", "96.1% avg confidence", "< 2 s", fake clinician testimonials, modality confidences 92/85/78, dashboard counts and fake patient names. Remove all; replace with metrics computed from the new validated models.
3. Unsafe medical text: definitive "ORAL CANCER DETECTED", "URGENT biopsy within 48-72 hours", "likely benign" for low scores, "Immediate Clinical Attention Required" driven by an arbitrary 0.5 threshold; low-risk output gives reassurance and 3-6 month follow-up. Needs clinician-reviewed, hedged, guideline-cited wording and no reassurance statements.
4. Security/privacy: login accepts anything; patient routes unauthenticated with PII (name, phone) in SQLite; hard-coded JWT secrets (`'secret'` fallback in Express, placeholder in FastAPI); tokens in localStorage; 500 responses leak exceptions; `.env` files and `dev.db` were uploaded to Drive (check the `.env` contents and rotate anything real); fake demo patients injected into real responses.
5. Integration bugs: wrong orchestrator type in `/predict`, port 3001 shared by two servers, missing `ai_layer`, missing vectorizer pickle, README/port inconsistencies, ResultsPage navigates to `/wizard`, PUT of aiResults sent without auth header.
6. Test claims: `test_integration.py` passes on solid-colour images, so "all components working" is meaningless.

### Suggested minimal plan
Keep: llm_rag (adapted), FastAPI lifespan/router/schemas pattern, frontend routing/layout/wizard/results components, the GradCAM class, Express auth (optional). Delete: all oral heuristics, fake explainers, `model_loader.py`, `check_model.py`, the `.pt`, venv, node_modules, pycache, `dev.db`, both `.env`. Then wire real models in behind the same response contract (`prediction`, `explainability.{gradcam_*, shap_*, fusion_attention}`, `diagnosis_report`) so frontend changes stay small.
