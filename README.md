# ICU Mortality Prediction — Clinical Risk, Evidence RAG & Agent

🔗 **[Live demo](https://icu-mortality-prediction-r7htks4wtyq38jcmfhi7ef.streamlit.app/)** · [Repository](https://github.com/GustavoSimoesFerreira/icu-mortality-prediction)

An end-to-end, **100% free and local** healthcare-AI project with three pillars:

1. a **predictive risk model** for 28-day ICU mortality (calibrated probabilities,
   bootstrap confidence intervals, interpretability, a fairness audit, a
   sensitivity analysis and a clinical operating threshold chosen without
   touching the test set);
2. a **RAG evidence assistant** that answers clinical questions from real PubMed
   literature with inline citations, evaluated for retrieval, refusal of
   unanswerable questions and **human-checked groundedness**; and
3. an **agentic workflow** in which a local LLM calls the risk model and the
   evidence assistant to write a cited clinical summary.

An interactive **Streamlit demo** ties all three together. The project covers
classic predictive modeling *and* modern GenAI (LLMs, retrieval-augmented
generation, semantic search, agentic tool calling) — using only open data and
locally-run models.

> ⚠️ **Research / portfolio use only.** Not a medical device and not clinical
> advice. Tabular data is the **Open Access** PhysioNet Indwelling Arterial
> Catheter dataset (de-identified). No patient data is committed to this repo.

![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![GenAI](https://img.shields.io/badge/GenAI-RAG%20%2B%20agent%20%2B%20local%20LLM-8A2BE2)
![CI](https://img.shields.io/badge/CI-github--actions-blue)

---

## Table of Contents
- [What's inside](#whats-inside)
- [Skills demonstrated](#skills-demonstrated)
- [Architecture](#architecture)
- [Data Sources](#data-sources)
- [Tech Stack (free & local)](#tech-stack-free--local)
- [Results](#results)
- [Responsible AI & Governance](#responsible-ai--governance)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Roadmap](#roadmap)
- [Limitations](#limitations)
- [License & Attribution](#license--attribution)

## What's inside

**1. Risk model — 28-day ICU mortality.** A logistic-regression baseline and an
XGBoost model trained on de-identified ICU data, with median/most-frequent
imputation, a stratified train/test split (one row per patient), SHAP
explanations, calibration analysis (intercept and slope), bootstrap 95%
confidence intervals, a subgroup fairness audit, cross-validated
hyperparameter tuning on log loss, a sensitivity analysis, and an operating
threshold chosen on out-of-fold training predictions. A single sklearn
`Pipeline` (preprocessing + XGBoost) is shared by training, tuning, the agent
and the demo, so every part of the project scores patients with the same model.

**2. Evidence assistant — clinical RAG.** Fetches abstracts from PubMed, embeds
and indexes them locally, retrieves the most relevant articles for a question,
and asks a **local LLM (Ollama)** to answer *with inline citations* from the
full abstracts — or to decline when the corpus does not answer. Evaluated on a
labelled question set for retrieval recall, refusal of unanswerable questions,
citation validity and groundedness, with every answer reviewed by hand.

**3. Agentic workflow.** Given a patient, the LLM decides to call the risk model
(to get the predicted risk and its top drivers) and the evidence assistant (to
find literature on the main driver), then writes a concise, cited clinical
summary — orchestration handled via Ollama tool calling.

**Interactive demo.** A Streamlit app exposes all three: pick a patient, see the
risk with a SHAP explanation and an adjustable decision threshold (defaulting
to the recommended one), query the evidence assistant, and run the agent. It is
**hybrid** — fully live when Ollama is running locally, and it falls back to
pre-generated examples when hosted without a local LLM.

## Skills demonstrated

| Area | In this project |
|------|-----------------|
| Predictive modeling | Logistic regression + XGBoost on real-world clinical data |
| Imbalanced evaluation | AUROC, **AUPRC**, Brier score, calibration curves, intercept and slope, bootstrap 95% CIs |
| Hyperparameter tuning | Randomized search with stratified cross-validation on a proper scoring rule (log loss) |
| Interpretability | SHAP (feature attributions), per-patient explanations |
| Decision science | Operating threshold for a clinical recall target, chosen on out-of-fold predictions |
| Responsible AI | Subgroup fairness audit with minimum-event rule; leakage control; sensitivity analysis |
| GenAI / LLMs | Retrieval-augmented generation with a locally-run LLM |
| Semantic search | Embedding-based retrieval over a PubMed corpus |
| Agentic AI | Multi-step LLM tool calling orchestrating model + retrieval |
| Model evaluation | Retrieval recall@k, refusal rate, citation validity, LLM-judge vs human-labelled groundedness |
| Engineering | Config-driven, tested (pytest), linted (ruff), CI, Streamlit demo |

## Architecture

```
  PhysioNet ICU data - preprocessing - LogReg / XGBoost - SHAP + calibration + bootstrap CIs
  (Open Access)        (impute, split)  (CV-tuned, one    |- fairness audit
                                         shared pipeline)  |- sensitivity analysis
                                                           |- threshold (out-of-fold, train)

  PubMed abstracts - chunk - embed (Ollama) - vector store - retrieve top-k articles
  (E-utilities)                                                   |
                                     local LLM (Ollama) - cited answer or decline
                                                                  |- evaluation: recall@k, refusal,
                                                                     citations, judge + human labels

  Agent - [tool] get_patient_risk --,
          [tool] search_evidence  --+- local LLM writes a cited clinical summary

  Streamlit demo - risk + SHAP + threshold | evidence assistant | agent
```

## Data Sources

| Purpose | Source | Access |
|---------|--------|--------|
| Tabular ICU data | **PhysioNet Indwelling Arterial Catheter** (`mimic2-iaccd`) | **Open** (ODC-By) — 1,776 patients, no credentialing |
| RAG corpus | **PubMed** abstracts (NCBI E-utilities) | Open API |

> No patient data is committed. The PhysioNet CSV is downloaded on demand into
> gitignored `data/`; the PubMed index is built locally.

## Tech Stack (free & local)

Everything runs on your machine at **zero cost** — no paid APIs, no cloud bills.
Running the LLM locally also means no data leaves the machine.

| Layer | Tool | Cost |
|-------|------|------|
| Modeling & tuning | scikit-learn, XGBoost | Free |
| Calibration statistics | statsmodels | Free |
| Interpretability | SHAP | Free |
| LLM (RAG + agent) | Ollama + qwen2.5 (+ nomic-embed-text) | Free, local |
| LLM judge (evaluation) | Ollama + llama3.1 | Free, local |
| Vector search | numpy (cosine similarity) — swappable for Chroma/FAISS | Free |
| Data / HTTP | pandas, pyarrow, requests | Free |
| Demo | Streamlit (+ Altair charts) | Free |
| Dev | pytest, ruff, GitHub Actions | Free |

## Results

### Risk model

Trained on the PhysioNet IAC dataset (1,776 ICU patients, 15.9% 28-day
mortality) and evaluated once on a held-out, stratified test set (356 patients,
57 deaths). No class weights are used, so predicted probabilities can be read
as risks; class imbalance is handled when choosing the decision threshold.
XGBoost hyperparameters were tuned by randomized search with 5-fold stratified
cross-validation on the training set, optimizing log loss.

| Model | AUROC (95% CI) | AUPRC (95% CI) | Brier (95% CI) | Cal. intercept | Cal. slope |
|-------|----------------|----------------|----------------|----------------|------------|
| Logistic Regression | 0.90 (0.86–0.94) | 0.66 (0.54–0.78) | 0.084 (0.065–0.104) | 0.08 | 1.08 |
| XGBoost | 0.89 (0.85–0.93) | 0.64 (0.52–0.77) | 0.089 (0.069–0.110) | 0.17 | 1.17 |

Ideal calibration: intercept 0, slope 1. Bootstrap 95% CIs (1,000 resamples).

**XGBoost is not better than logistic regression on this cohort.** Paired
bootstrap differences, XGBoost minus logistic regression: AUROC −0.007 (95% CI
−0.031 to 0.012), AUPRC −0.016 (−0.111 to 0.074), Brier +0.004 (−0.005 to
0.015). Every interval includes zero, so the two models are equivalent on this
sample, with point estimates slightly favouring the simpler model. XGBoost is
kept as the model behind the demo and the agent, but logistic regression is an
equally valid — and more parsimonious — choice; with 1,776 patients, the extra
flexibility of boosting adds nothing measurable.

Both models are reasonably calibrated. Intercepts above 0 mean that, on
average, predicted risks are slightly lower than observed mortality; slopes
above 1 mean predictions are slightly too conservative (not spread out
enough). The deviation is larger for XGBoost. With 57 test deaths these
calibration estimates are imprecise.

![SHAP summary](reports/figures/shap_summary.png)
![Calibration](reports/figures/calibration.png)

**Interpretability (SHAP).** For XGBoost, the strongest drivers of predicted
risk are older age, a stroke diagnosis, a higher SAPS I score, a respiratory
diagnosis and a higher white-cell count, followed by IV fluids on day 1, SOFA,
the number of arterial blood gases, urea (BUN), PaCO2 and atrial fibrillation.
Most directions match clinical knowledge: higher severity scores, urea and
white-cell count, and lower haemoglobin, raise the predicted risk. Two patterns
deserve care rather than a causal reading:

- **Low PaCO2 raises the predicted risk** (low values on the right of the
  plot), consistent with the literature linking hypocapnia to mortality — but
  hypocapnia can also be compensation for metabolic acidosis, i.e. a marker of
  severity.
- **Less IV fluid on day 1 is associated with higher risk.** This is unlikely to
  be harmful in itself; it more plausibly reflects which patients receive fluids
  (e.g. stroke patients, or limitation of treatment).

`abg_count` (number of arterial blood gases) ranks eighth; its timing relative
to admission is not documented, which is why the sensitivity analysis below
removes it. No outcome-derived feature appears among the predictors; outcome,
censoring and length-of-stay columns are excluded by configuration and by a
unit test. SHAP values describe the model, not causal effects.

**Fairness audit.** AUROC per subgroup with a bootstrap 95% CI. Subgroups with
fewer than 10 deaths or 10 survivors are listed without an AUROC, because the
estimate would be unstable.

| Attribute | Group | n | Deaths | AUROC (95% CI) |
|-----------|-------|---|--------|----------------|
| Sex | Female | 142 | 29 | 0.90 (0.84–0.95) |
| Sex | Male | 214 | 28 | 0.88 (0.82–0.94) |
| Age band | <55 | 192 | 7 | not reported (too few deaths) |
| Age band | 55-69 | 64 | 9 | not reported (too few deaths) |
| Age band | 70-84 | 72 | 27 | 0.86 (0.77–0.94) |
| Age band | 85+ | 28 | 14 | 0.69 (0.46–0.87) |

Discrimination is similar for women and men. The oldest patients (85+) are the
weakest subgroup, but with 28 patients the interval is wide and overlaps the
others. Two of the four age bands have fewer than 10 deaths in the test set,
so the audit is underpowered for age; a cross-validated audit over the whole
cohort would be the next step.

**Operating threshold.** The model outputs probabilities, so the decision
threshold is a separate, deliberate choice. Because a missed death costs more
than a false alarm, the threshold is chosen for a target recall of 85%. It is
chosen on **out-of-fold predictions from the training set** (5-fold
cross-validation) and then evaluated once on the test set, so the test set
plays no part in the choice.

| Threshold | Chosen on | Test recall | Test precision | Test specificity |
|-----------|-----------|-------------|----------------|------------------|
| 0.50 (default baseline) | — | 0.37 | 0.78 | 0.98 |
| **0.11 (recommended)** | out-of-fold, train (recall 0.86) | **0.86** | **0.39** | **0.74** |

![Threshold trade-off](reports/figures/threshold_analysis.png)

The default 0.50 cut-off misses 63% of deaths. That is expected: without class
weights, predicted probabilities are centred near the 16% base rate, so 0.50 is
far too high for a mortality screen. At 0.11 the model flags about 35% of
patients and catches 86% of deaths; roughly 2 in 5 flagged patients die. Recall
on the test set (0.86) matched the out-of-fold estimate (0.86), so the
threshold transferred to unseen patients. This separates model *quality* from
the operating-point *decision* — a clinical judgement about the relative cost
of false negatives vs false positives. The demo's threshold slider starts at
the recommended value.

**Sensitivity analysis.** Two features have a timing relative to admission that
the dataset does not document: `abg_count` (number of arterial blood gases) and
`aline_flg` (arterial line, the exposure of the original study). Without them,
XGBoost reaches AUROC 0.90 (95% CI 0.86–0.93) and logistic regression 0.90
(0.86–0.94) — the same as with them, so the model's performance does not
depend on these two features. XGBoost's calibration did shift (intercept
0.37, slope 0.87), a reminder that calibration estimates on 57 deaths are
less stable than discrimination.

### RAG evaluation

**Setup.** 444 PubMed abstracts retrieved on 19 Dec 2026 with 8 topic queries
(one conference abstract book excluded), split into 1,562 chunks and embedded
with `nomic-embed-text`. For each question the top-4 articles (similarity
≥ 0.65) are passed to the generator as full abstracts. Answers are generated by
`qwen2.5` (7B) and judged by a different model, `llama3.1` (8B); both run
locally through Ollama with temperature 0 and a fixed seed, so the evaluation
is near-deterministic (judge scores varied by at most 0.1 between runs).
PubMed results change over time, so the indexed `docs.json` is the reference
for reproduction.

**Question set.** 36 questions written for this corpus: 31 answerable, with the
relevant PMIDs labelled by reading the abstracts, and 5 that the corpus cannot
answer, including look-alike topics (neonatal sepsis, pediatric heart
transplantation) whose retrieved articles seem related but do not answer. The
prompt was tuned on a separate development set of 6 questions; the evaluation
set was run once.

**Labelling protocol.** Every answer was reviewed by hand against the abstracts
it was given. An answer is grounded (1) only if every factual claim is
supported by at least one of the sources it cites and contradicted by none.
Omissions and generic caveats do not count against an answer; a hedged
synthesis that restates what the sources conclude is accepted, and so is a
misplaced qualifier that does not change what the reader concludes. A claim
stated beyond the sources (reversed finding, another population, variable or
outcome, extrapolation, wrong source) makes the answer ungrounded (0).

| Metric | Result (95% CI) | n |
|--------|-----------------|---|
| Retrieval recall@4 | 0.97 (0.84–0.99) | 31 |
| Citation validity (cited numbers refer to given sources) | 1.00 (0.87–1.00) | 26 |
| **Groundedness, human labels** | **0.62 (0.43–0.78)** | 26 |
| Groundedness, LLM judge (0–1) | 0.88 (0.86–0.91) | 26 |
| Correct decline on unanswerable questions | 1.00 (0.57–1.00) | 5 |
| False decline on answerable questions | 0.16 (0.07–0.33) | 31 |

Wilson intervals for proportions; percentile bootstrap for the mean judge score.
Answers and labels are in [`reports/rag_eval.csv`](reports/rag_eval.csv).

**Retrieval works; faithful synthesis is the bottleneck.** 10 of 26 answers
contained at least one unsupported claim. They fall into five patterns:

- *Reversed findings* (2): e.g. "hypocapnia was not associated with mortality"
  where the source reports OR 2.06 (95% CI 1.15–3.70).
- *Swapped population, variable or outcome* (4): a white-cell-to-haemoglobin
  ratio reported as a white-cell count; AUCs from an obstetric ICU described as
  a general ICU; a kidney-injury result reported as a mortality result.
- *Extrapolation* (2): e.g. an effect of hypercapnia inferred from a study of
  hypocapnia.
- *Citation misattribution* (1): a finding from a retrospective study cited to
  a meta-analysis that found no difference.
- *Hypothesis as result* (1): a trial protocol cited as evidence that the
  intervention works.

**The LLM judge is not reliable on its own.** It scored all 26 answers at 0.8
or higher and flagged none of the 10 ungrounded ones (raw agreement with the
human labels 0.62; Cohen's κ undefined because the judge used a single class).
Citation validity has the same blind spot: it checks that a cited number
exists, not that the source supports the claim. Human-labelled groundedness is
therefore the primary metric.

**Other errors.** The single retrieval miss (age) is a question whose relevant
abstracts report age only as one predictor among many. The five false declines
concentrate on questions that require combining several studies or that the
corpus answers only in part. No unanswerable question was answered, but with
n = 5 the interval is wide. The generator sometimes appends the refusal
sentence to a real answer; these are counted as answers.

### Agent

For a given patient, the agent calls the risk model, identifies the main
driver, retrieves PubMed evidence for it, and writes a short cited summary.
The risk tool returns each driver's value and where it sits in the training
cohort (below the 25th percentile = low, above the 75th = high), so the
generator does not have to judge whether a number is high or low.

Because it relies on the same generator, its summaries are subject to the
groundedness errors measured above. The demo shows the summary for patient 0
with a human review: the direction of the main driver (low PaCO2) is correct,
but the summary gives a 35–45 mmHg range that no source reports, cites a
hypercapnia study for low PaCO2, generalises from brain-injury and sepsis
cohorts, and ends with a management recommendation. The agent has not yet
been evaluated systematically (see Roadmap).

## Responsible AI & Governance

- **Fairness audit** across age and sex subgroups (race is not in this
  dataset), with AUROC reported only where a subgroup has enough events.
- **Interpretability:** SHAP for the risk model; inline source citations for RAG.
- **Leakage control:** outcome, censoring and length-of-stay columns are
  excluded from features (unit-tested); a sensitivity analysis drops
  `abg_count` and `aline_flg`, whose timing is not documented.
- **No test-set tuning:** hyperparameters and the operating threshold are
  chosen with cross-validation on the training set; the test set is used once.
- **Honest evaluation of generated text:** the LLM judge was checked against
  human labels and found too lenient; human-labelled groundedness is reported
  as the primary metric.
- **Local-only LLM:** embeddings and generation run on Ollama, so no data is
  sent to third-party LLM services — a good practice reinforced by PhysioNet's
  responsible-use guidance.
- **Privacy:** de-identified Open Access data; no PHI committed.

## Project Structure

```
icu-mortality-prediction/
├── configs/            # data, model, model_sensitivity, tune, threshold, rag, agent (.yaml)
├── data/               # (gitignored) downloaded data + RAG index
├── models/             # (gitignored) trained pipeline (joblib)
├── reports/            # metrics, threshold analysis, RAG evaluation (+ figures/)
├── src/
│   ├── data/           # dataset loading & exploration (load_iac.py)
│   ├── features/       # preprocessing (impute, encode, stratified split)
│   ├── models/         # shared pipeline, training (LogReg + XGBoost) and CV tuning
│   ├── evaluation/     # metrics, bootstrap CIs, calibration, fairness, threshold analysis
│   ├── explain/        # SHAP
│   ├── rag/            # PubMed ingest, vector store, assistant, evaluation
│   └── agent/          # agentic workflow (risk model + RAG orchestration)
├── app/                # Streamlit demo (streamlit_app.py, demo_utils.py)
├── tests/              # offline unit tests
├── .github/workflows/  # CI (lint + tests)
├── requirements.txt
└── README.md
```

## Getting Started

**Requirements:** Python **3.11 or newer** (3.12 recommended). Older versions
fail to install `shap>=0.50`.

```bash
# Setup — Linux / macOS
python3.12 -m venv .venv && source .venv/bin/activate

# Setup — Windows (PowerShell): `py -3.12` picks the right interpreter;
# a plain `python` may open an older Microsoft Store version.
py -3.12 -m venv .venv      # or any installed 3.11+ version (see `py --list`), e.g. py -3.14
.venv\Scripts\Activate.ps1

python --version            # must show 3.11 or newer
pip install -r requirements.txt

# 1. Load the ICU dataset (auto-downloads from PhysioNet, then caches)
python -m src.data.load_iac --config configs/data.yaml

# 2. (Optional) Tune hyperparameters with cross-validation, then copy
#    reports/best_params.json into configs/model.yaml -> model.xgboost
python -m src.models.tune --config configs/model.yaml --tune-config configs/tune.yaml

# 3. Train & evaluate (LogReg + XGBoost, bootstrap CIs, SHAP, calibration, fairness)
python -m src.models.train --config configs/model.yaml

# 4. Sensitivity analysis (same model without abg_count and aline_flg)
python -m src.models.train --config configs/model_sensitivity.yaml

# 5. Choose the operating threshold (out-of-fold on train, evaluated on test)
python -m src.evaluation.threshold_analysis --config configs/model.yaml --threshold-config configs/threshold.yaml
```

**For the RAG assistant and agent**, install [Ollama](https://ollama.com/download)
and pull the models once:

```bash
ollama pull nomic-embed-text     # embeddings
ollama pull qwen2.5              # generation + tool calling
ollama pull llama3.1             # judge for the RAG evaluation

# 6. Build the PubMed index, then ask questions
python -m src.rag.ingest   --config configs/rag.yaml
python -m src.rag.ask      --config configs/rag.yaml --question "What predicts ICU mortality?"

# 7. Evaluate the assistant on the labelled question set (configs/rag.yaml)
python -m src.rag.evaluate --config configs/rag.yaml
#    label the human_grounded column of reports/rag_eval.csv (1/0), then:
python -m src.rag.evaluate --config configs/rag.yaml --kappa

# 8. Run the agent for a patient (orchestrates the model + evidence retrieval)
python -m src.agent.run --config configs/agent.yaml --patient 0
```

**Interactive demo:**

```bash
streamlit run app/streamlit_app.py
```

> The agent and RAG use **qwen2.5** (via Ollama) because it handles multi-step
> tool calling more reliably than smaller local models.
> Set your contact email in `configs/rag.yaml` (`pubmed.email`) before ingesting —
> NCBI requests it. Re-running the ingest queries PubMed again, so the corpus
> (and the relevant PMIDs) can change over time.

## Roadmap

- [x] Data loading & exploration
- [x] Risk model (LogReg + XGBoost) with SHAP, calibration, bootstrap CIs, fairness
- [x] Cross-validated hyperparameter tuning on a proper scoring rule
- [x] Operating-threshold analysis without test-set leakage
- [x] Sensitivity analysis for features with undocumented timing
- [x] RAG evidence assistant with refusal of unanswerable questions
- [x] RAG evaluation with human-labelled groundedness
- [x] Agentic workflow tying the risk model + evidence retrieval into a summary
- [x] Streamlit demo (hybrid: live locally, fallback when hosted)
- [ ] Cross-validated fairness audit over the whole cohort (two age bands have
      fewer than 10 test-set deaths)
- [ ] Evaluate the agent's summaries with the same human review as the RAG
- [ ] Reduce false declines in the RAG (0.16) without answering unanswerable questions
- [ ] Larger or specialised generator to reduce unsupported claims in the RAG
- [ ] Second annotator for the groundedness labels
- [ ] External validation of the risk model on another cohort (e.g. eICU)

## Limitations

- The cohort is small (1,776 patients) and single-center ICU data — results
  illustrate methodology, not generalizable performance; there is no external
  validation.
- The test set has only 57 deaths, so confidence intervals are wide, small
  differences between models are not meaningful, and the fairness audit cannot
  assess two of the four age bands.
- RAG answers contained unsupported claims in 10 of 26 evaluated cases, and an
  LLM judge did not detect them; generated text must always be checked against
  the cited sources.
- The RAG question set is small, and relevance and groundedness were labelled
  by a single annotator.
- Local LLM tool calling can occasionally be imperfect; the agent guards against
  malformed calls but quality depends on the chosen model.
- Not validated for clinical use; **research/educational only**.

## License & Attribution

Code released under the **MIT License** (see `LICENSE`).

The PhysioNet Indwelling Arterial Catheter dataset is licensed **ODC-By** and
requires attribution: Raffa, J. (2016), *Clinical data from the MIMIC-II
database for a case study on indwelling arterial catheters*, PhysioNet.
