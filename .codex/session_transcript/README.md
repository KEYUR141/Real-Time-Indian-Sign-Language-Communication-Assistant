# Codex Session Transcript — Real-Time Indian Sign Language Communication Assistant

- **Session Title:** `Implement INCLUDE-50 extractor`
- **Session ID:** `01a0bd84-169c-7a13-9d34-16af06385433`
- **Full Unedited Transcript:** [ISL_Codex_Session_Full_Transcript.md](./ISL_Codex_Session_Full_Transcript.md) (152 turns · 3,225 recorded events · 17.22 MB — click **View raw** or **Download** on GitHub)
- **Repository:** [Real-Time-Indian-Sign-Language-Communication-Assistant](https://github.com/KEYUR141/Real-Time-Indian-Sign-Language-Communication-Assistant)

---

## Session Overview (End-to-End Timeline)

| Phase | Turns | Key Engineering Work |
|---|---:|---|
| **1. Data Pipeline & Validation** | 1–10 | Fixed nested `Extra` manifest paths in `label_from_path()`, implemented manifest-driven MediaPipe landmark extraction, validated all 979 INCLUDE-50 `.npz` archives (`0` invalid, `0` warnings), and built per-class data quality & landmark coverage reports before training any model. |
| **2. Baselines & Model Selection** | 11–55 | Progressed deliberately from **RBF SVM → GRU / LSTM → Compact Transformer**, comparing validation Macro F1 on the same splits. Evaluated architectural and data trade-offs (Compact vs standard Transformer, INCLUDE dataset purity vs mixing Kaggle/ISLVT, CPU vs CUDA execution) and scaled from INCLUDE-50 (50 classes) to the full local INCLUDE benchmark (262 classes, 4,284 videos). |
| **3. Live Inference & Debugging** | 56–85 | Diagnosed why continuous webcam streams failed (idle poses, transition frames, low hand-landmark coverage), pivoted to a manual start/stop isolated-sign capture flow with quality/confidence checks and `unknown` rejection, and debugged the FastAPI + React/Vite + browser MediaPipe integration from live server logs. |
| **4. System Documentation & Delivery** | 85–152 | Produced clear system-flow diagrams for non-technical reviewers, documented metrics and known failure cases honestly, and packaged the final project presentation and B.Tech thesis. |

## Recorded Benchmark Results

| Benchmark | Model | Test Accuracy | Test Macro F1 |
|---|---|---:|---:|
| **INCLUDE-50 (50 classes, 958 clips)** | RBF SVM | 67.19% | 63.94% |
| **INCLUDE-50 (50 classes, 958 clips)** | LSTM | 71.35% | 63.16% |
| **INCLUDE-50 (50 classes, 958 clips)** | **Compact Transformer** | **97.92%** | **97.83%** |
| **Full Local INCLUDE (262 classes, 4,284 clips)** | RBF SVM | 53.92% | 51.05% |
| **Full Local INCLUDE (262 classes, 4,284 clips)** | LSTM | 64.83% | 64.01% |
| **Full Local INCLUDE (262 classes, 4,284 clips)** | **Compact Transformer** | **94.36%** | **94.47%** |

## Workflow Highlights

- **Explicit human-in-the-loop boundary (Turn 2):** Codex wrote modular code, system designs, and test scripts while I executed landmark extractions, GPU training runs, and live servers locally and fed real terminal outputs back.
- **Data-first validation:** Built manifest integrity checks and per-class landmark coverage reports before modeling, cleanly excluding the incomplete `Second (Number)` class (8 missing videos).
- **Iterative learning & trade-off verification:** Asked for plain-language explanations of ML metrics, model families, and CUDA vs CPU behavior, saving study notes and making architecture decisions based on validation Macro F1 rather than guesswork.
- **Honest failure analysis:** Identified the domain gap between trimmed isolated INCLUDE clips and continuous live webcam streams, leading to quality gating and explicit `unknown` rejection.
