# Data

This folder is **gitignored** — no data files are ever committed (only this
README and `.gitkeep`).

- `raw/` — the PhysioNet IAC cohort CSV as downloaded (created at runtime).
- `processed/` — cleaned data produced by the pipeline (`iac.parquet`).
- `rag/` — the local PubMed index (`index.npz`, `docs.json`) built by
  `src.rag.ingest`.

To download and prepare the ICU dataset, run from the project root:

```bash
python -m src.data.load_iac --config configs/data.yaml
```

This downloads the Open Access PhysioNet Indwelling Arterial Catheter dataset
(`mimic2-iaccd`, 1,776 patients) and writes `processed/iac.parquet`.

To build the RAG index (requires Ollama):

```bash
python -m src.rag.ingest --config configs/rag.yaml
```

PubMed results change over time; the evaluation in the main README used the
index built on 19 Dec 2026.