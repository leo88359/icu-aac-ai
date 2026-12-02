# icu-aac-ai — AI Communication Board for Intubated ICU Patients

[繁體中文](README.md) ｜ **English** ｜ [日本語](README.ja.md)

An AI-powered communication board for **ICU patients who are awake but cannot speak** because of an endotracheal tube or tracheostomy.
The AI considers both **what the caregiver asked** and **the patient's current clinical state**, ranks the answers the patient is most likely to want to give, and speaks the chosen answer aloud with one tap.

This project is a **reproduction and upgrade of the author's 2022 [master's thesis](https://hdl.handle.net/11296/meyqk4)**. The core idea is kept, the model is replaced with one better suited to 2026, the training data is regenerated and relabeled, and the clinical use scenarios are re-examined.

**▶ Live demo: <https://leo88359.github.io/icu-aac-ai/>** (Chrome recommended; the AI runs offline in the browser, and no data is uploaded. The UI is in Traditional Chinese.)

**🎬 Walkthrough video (about 2 min, Traditional Chinese narration and subtitles): [assets/video/icu-aac-ai_intro.mp4](assets/video/icu-aac-ai_intro.mp4)**

**📱 30-second short (vertical, for social media): [assets/video/icu-aac-ai_short.mp4](assets/video/icu-aac-ai_short.mp4)**

| Caregiver question | Patient-initiated | Urgent alert |
|---|---|---|
| ![Caregiver mode](assets/01-caregiver.jpg) | ![Patient-initiated mode](assets/04-patient-mode.jpg) | ![Urgent alert](assets/05-urgent-alert.jpg) |

> ⚠️ Research prototype. All cases and clinical data are simulated, and no real patient data is included. This is not a medical device.

---

## 1. Problem

Patients with an artificial airway are often fully conscious but **cannot vocalize**, because air no longer passes through the vocal cords. They rely on lip reading, gestures, and writing. But the tube blurs mouth shapes, and days in bed weaken their hands, so staff spend a lot of time guessing. Unmet needs lead to anxiety and agitation, and sometimes to more restraint or sedation.

Existing high-tech AAC boards make the patient search through large sets of word cards, which is hard for someone who was just intubated and feels unwell.

**Core idea:** when the caregiver asks a question, the AI understands it, combines it with the patient's clinical state, and puts the most likely answers first.

## 2. The 2022 thesis (original version)

| | |
|---|---|
| Title | *Improving the communication efficiency of artificial airway patients by natural language processing technology* (M.S., Dept. of Biomedical Engineering, National Yang Ming Chiao Tung University, 2022; advisor: Dr. Ying-Hui Lai) |
| Full thesis | [National Digital Library of Theses and Dissertations in Taiwan](https://hdl.handle.net/11296/meyqk4) (in Traditional Chinese) |
| Method | Google Chinese BERT plus a "clinical department" embedding layer; 77 fixed answers; 20,430 hand-labeled examples; Android tablet with Google speech recognition and speech synthesis |
| System evaluation | 30 raters, 16 external questions: MAP 0.67 (0.60 without department), MRR 0.86 (0.78) |
| Clinical trial | Randomized crossover trial in an ICU (4 patients and 7 staff completed): 15.95 s per exchange vs 30.48 s with traditional methods; completion rate 100% vs 95%; significantly lower HADS depression and anxiety scores; median SUS 92.5 (patients) and 85 (staff) |

## 3. What was re-examined in 2026

Reviewing the original design from a respiratory therapist's ICU perspective surfaced five scenario problems:

| Problem in the original | 2026 approach |
|---|---|
| Only caregivers could start a conversation, yet sudden breathlessness, pain, or a need for suctioning is often the most urgent case | **Patient-initiated mode**: the patient picks a category, and the AI predicts what they want to say from their clinical state |
| Each question was handled independently, with no memory of the previous turn | **Multi-turn narrowing**: where is it uncomfortable → wound → what does it feel like → pain score 0–10 |
| 77 closed answers with no fallback | **Hierarchical answer bank of 129 items**, adding severity levels, context-dependent sites (tracheostomy, urinary catheter), and emotional or social expressions |
| "Department" was a weak feature (in the thesis it slightly hurt food questions) | **Multimodal clinical data**: demographics, vital signs with 10-minute trends, ventilator settings and alarms, nursing events, CPOT pain scale, diet orders |
| Choosing "I can't breathe" only spoke the phrase | **Urgent symptoms pinned to the top, plus a full-screen alert**. A fasting (NPO) patient asked about food still sees food options, but labeled "NPO" |

Every suggestion also shows an **AI rationale** (e.g., "SpO₂ 89%, −7 in 10 min"), so staff can see why it was ranked there.

## 4. Architecture

```mermaid
flowchart TB
  subgraph Data["Data (all simulated)"]
    T["21 case<br/>templates"] --> S["Case simulator<br/>200 cases"]
    R["39 clinical<br/>rules"] --> L["Multi-label<br/>graded labels"]
    Q["Question bank<br/>colloquial<br/>+ ASR typos"] --> L
    S --> L
  end
  L --> D[("~14,000<br/>examples<br/>split by case")]
  D --> M["Training<br/>bge-small-zh<br/>+ clinical<br/>features"]
  M --> O["ONNX int8<br/>24 MB"]
  subgraph App["PWA (offline in-browser inference)"]
    O --> I["ONNX<br/>Runtime Web"]
    V["Simulated<br/>monitor"] --> I
    A["Speech<br/>recognition"] --> I
    I --> G["Rule layer<br/>pin urgent<br/>label NPO"]
    G --> U["Patient taps<br/>speech output"]
  end
```

### Data
- **Case simulator**: 21 templates (pneumonia, COPD, ARDS, heart failure, MI with shock, sepsis, GI bleeding, pancreatitis, abdominal surgery, cardiac surgery, aortic dissection, lobectomy and esophagectomy, craniotomy, trauma, hip fracture, burns with grafting…). Each template defines physiological baselines and typical events; 200 cases × 8 time points are generated.
- **Clinical rules** ([`data/clinical_rules.yaml`](data/clinical_rules.yaml)): 39 rules mapping clinical state to what the patient probably wants to say. For example, a high-pressure ventilator alarm plus a long time since the last suction → "please suction me" and "I feel phlegm stuck". The rule table was drafted by AI from common clinical situations; the author made several key clinical design decisions (e.g. how to handle NPO patients, using CPOT for pain), which are recorded in the file. The remaining rules have not yet been clinically reviewed one by one.
- **Question bank** ([`data/question_bank.yaml`](data/question_bank.yaml)): 24 caregiver intents (including follow-ups) and 5 patient-initiated categories, with colloquial Taiwanese Mandarin, honorifics, and common speech-recognition errors.
- **Labels**: changed from one correct answer per question to **multiple answers with graded relevance (0–3)**, reflecting that most questions have several reasonable answers.
- **Split**: by case, so the same patient never appears in both training and test. The test set also uses only question phrasings unseen in training.

### Model
- Text encoder: [BAAI/bge-small-zh-v1.5](https://huggingface.co/BAAI/bge-small-zh-v1.5) (~24M parameters, small enough for a tablet browser)
- Clinical features: 104 dimensions (normalized numerics, missing-value flags, one-hot categories, cyclic time encoding) → MLP
- Fused head scores all 129 answers; loss = ListNet + binary cross-entropy
- Exported to ONNX with int8 dynamic quantization (24 MB); in-browser inference with ONNX Runtime Web takes about 10–70 ms

## 5. Results (ablation, test set)

Relevant = graded label ≥ 2. Metrics are computed on the final ranking the app displays, after the rule layer.

| Setting | Model | MAP | MRR | Top-3 | Patient-initiated MAP | Yes/No MAP |
|---|---|---|---|---|---|---|
| Text only | bge-small-zh | 0.681 | 0.827 | 0.877 | 0.715 | 0.829 |
| Text + department (thesis design) | bge-small-zh | 0.716 | 0.836 | 0.880 | 0.783 | 0.843 |
| Text + department (thesis model) | bert-base-chinese | 0.725 | 0.844 | 0.898 | 0.783 | 0.856 |
| **Text + full clinical data (this project)** | **bge-small-zh** | **0.793** | **0.875** | **0.892** | **0.922** | **0.881** |

![Ablation](results/ablation.png)

- **Clinical data gives the largest gain**, extending the thesis finding that clinical information improves answer ranking.
- The biggest jump is in **patient-initiated mode (0.72 → 0.92)**, where there is no question to rely on and only clinical data can guide the ranking.
- A model about a quarter the size of the thesis model performs better and runs offline on a tablet.
- Full numbers, including a CPU-only TF-IDF baseline: [`results/RESULTS.md`](results/RESULTS.md)

### Why does the AI rank options this way?

The "AI reasons" next to options are **not generated by the model**; they are the clinical rules' own text. The same rules label the training data and, at runtime, decide which reasons to show. The model learns the associations behind the rules from the labels and also handles everyday phrasings and speech-recognition typos. The explainability analysis shows:

- **The model discovered the clinical thresholds itself**: lowering only SpO₂ from 99% to 84% moves 吸不到氣 ("can't get air") from rank 22.5 to 2.5, with the steepest change right around the rule threshold of 90% (below)
- **It agrees with the rules**: 97% of 93 rule→answer pairs move up when the rule fires, and higher rule weights have stronger effects
- **Follow-up options depend on the previous answer**: the same 「那裡怎麼了？」 ("What's wrong there?") gives 喘 (short of breath), 痛 (pain), 胸痛 (chest pain) after 胸部 (chest), and 口乾 (dry mouth), 管子不舒服 (tube discomfort) after 喉嚨 (throat)

![Counterfactual sweeps](assets/explain/1_sweeps_en.png)

👉 Full explanation with four analysis charts (sweeps, rule weights, occlusion, follow-ups): [**EXPLAINABILITY.en.md**](EXPLAINABILITY.en.md)

## 6. App features

- **Caregiver mode**: speak (🎤) or type a question; the AI ranks answers from the question plus clinical state. One-tap example questions are provided.
- **Patient-initiated mode**: five categories: Suggestions, I feel unwell, I want…, Call someone, Feelings.
- **Multi-turn follow-ups**: choosing a body site asks for the sensation, choosing a sensation asks for severity, and "pain" opens a 0–10 pain scale.
- **Simulated bedside monitor** (always on top): random case, sliders for SpO₂, heart rate, temperature, CPOT and more, and 19 clinical events; answers re-rank live.
- **Safety rule layer**:
  - Urgent symptoms are pinned to the top with a full-screen alert (a pain score ≥ 7 also triggers it).
  - Answers that do not apply to this patient are hidden.
  - Food is labeled "NPO" for fasting patients.
  - A warning appears when CAM-ICU is positive, since the system is intended only for alert patients.
- **PWA**: installable on a tablet home screen and works offline after the first visit.
- **Separate voices for each role**: the patient's answers and the system's follow-up questions use different voices, with a chime before each system question. The patient's voice follows the case's sex and age (older patients speak slower and lower)
- **Speech results can be confirmed or deleted**: recognized text first appears in a confirmation bar and is only ranked and logged after "Send". A misrecognition can simply be deleted and leaves no record. Sent questions can also be deleted from the conversation log

| NPO patient asked "What would you like for breakfast?" | Simulated monitor panel |
|---|---|
| ![NPO labels](assets/02-npo-food.jpg) | ![Monitor](assets/03-monitor-panel.jpg) |

## 7. Limitations

- **The data is simulated.** The model essentially learns the clinical logic in the rule table, and the test set comes from the same logic. The scores show how well the model learned that logic; they are **not real-world clinical accuracy**.
- The model alone places urgent symptoms in the top 3 only 54% of the time, so the app pins them with a deterministic rule instead of relying on the model.
- The quantized model's ranking diverges from the original when padded batches are used, so the app always runs a single unpadded query.
- Speech recognition depends on browser support (best in Chrome and Edge).
- This is a prototype: not clinically validated, and not a medical device.

## 8. Path to clinical use

1. **Integrate with hospital systems**: pull vitals, ventilator data, orders, and nursing records via HL7 FHIR in place of the simulator. The feature format is defined in [`docs/model/feature_spec.json`](docs/model/feature_spec.json).
2. **Collect real data** under IRB approval (caregiver question → patient's actual choice), then fine-tune the model and calibrate the rules.
3. **Clinical validation**: repeat the randomized crossover trial with a larger sample, measuring communication time, completion rate, HADS, and SUS.
4. **Regulation**: assess whether it qualifies as Software as a Medical Device (Taiwan TFDA, Japan PMDA).

## 9. Reproduce

```bash
pip install -r requirements.txt
python sim/build_dataset.py        # generate cases and training data (~3 s)
python train/baseline_cpu.py       # CPU-only ablation baseline (~1 min)
python train/report.py             # summarize results
python tools/build_app_data.py     # build app data
python tools/explain.py            # explainability charts (uses the app's ONNX model)
node tests/parity.test.mjs         # verify the app (JS) matches the training code (Python)
```

Transformer training runs in Google Colab (about 5 min on a T4): [`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb)

Preview the app locally: `cd docs && python -m http.server 8000`, then open <http://localhost:8000>

## 10. Repository layout

```
data/        answer bank, clinical rules, case templates, question bank (human-reviewable YAML)
sim/         case simulator and dataset builder
train/       features, metrics, CPU baseline, transformer training and ONNX export
notebooks/   Google Colab training notebook
results/     ablation results
docs/        PWA (GitHub Pages): js/ core logic, model/ ONNX model, data/ app data
tests/       JS ↔ Python parity tests and flow tests
tools/       YAML → app JSON conversion (including rule conditions → JavaScript); explainability analysis
```

## Author

**Tsung-Tse Ho**

Former respiratory therapist at a medical center who moved into medical-technology project management, leading hospital deployments of digital pathology and medical AI. M.S. in Biomedical Engineering, National Yang Ming Chiao Tung University; this project builds on that master's thesis.

Clinical scenario design, key clinical decisions, and product planning by the author; code and simulated data built in collaboration with an AI assistant (Claude).
