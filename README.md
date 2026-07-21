# MAS as Stochastic Operator

Can a multi-agent LLM pipeline be measured for stability? This work models each agent role as a stochastic operator $T_k : \mathcal{X} \to \mathcal{P}(\mathcal{Y})$ and empirically estimates its Lipschitz constant by comparing output distributions over semantically varied input pairs via Wasserstein-1 distance. For each agent role $k$ and input pair $(x, x')$, the empirical Lipschitz ratio is computed as

$$\hat{r}_k(x, x') = \frac{\widehat{W}(\hat\mu_k(x),\, \hat\mu_k(x'))}{d_{\mathcal{X}}(x, x')}$$

across seven experiments (F0.1–F1.4) spanning three tasks (summarisation, multi-hop QA, code generation). The full theoretical framework and experimental findings are documented in [`report.pdf`](report.pdf). See [IMPLEMENTATION.md](IMPLEMENTATION.md) for the codebase description.

---

## Installation

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Requires Python >= 3.11.

---

## Two paths: analysis from archive vs. experiments

### Path A — Reproduce from the archived llama3.1:8b run (no Ollama, no GPU)

All headline numbers in the report can be verified from the cached data alone. A safety guard (`config.py::ALLOW_MODEL_CALLS = False`) blocks live model calls by default, so analysis scripts cannot accidentally trigger Ollama.

**1. Extract the data archive** (available as a GitHub release):

```bash
tar -xzf mas_stochoperator_data.tar.gz -C ~/
ln -sf ~/mas_stochoperator_data/cache cache
ln -sf ~/mas_stochoperator_data/logs  logs
```

**2. Verify the setup:**

```bash
python test_run.py
# Runs 3 cached pairs end-to-end in < 5 s; prints r_hat values and exits 0.
```

**3. Regenerate derived tables and figures:**

```bash
cp logs/llama3.1/*.csv logs/          # expose archived CSVs to evaluate_results.py
python scripts/compare_output_embeddings.py
python -m scripts.analyze_distance_ratio
python -m scripts.noise_floor_baseline
python -m scripts.evaluate_results    # writes to logs/evaluation/
```

### Path B — Run fresh experiments (Ollama required)

```bash
ollama serve
ollama pull llama3.1:8b               # or whichever model is in configs/models.yaml

ALLOW_MODEL_CALLS=true python run.py --experiment F1_1
```

Run all experiments sequentially:

```bash
for exp in F0_1 F0_2 F0_3 F1_1 F1_2 F1_3 F1_4; do
    ALLOW_MODEL_CALLS=true python run.py --experiment $exp
done
```

Before switching models, archive the current results:

```bash
mkdir -p logs/<model-tag> && mv logs/*.csv logs/*.png logs/*.jsonl logs/<model-tag>/
```

---

## Experiments at a glance

| Code | What it measures |
|---|---|
| F0.1 | Adversarial search: $\hat{r}_k$ growth and boundedness |
| F0.2 | Repair-loop hitting time $\tau_H$ and termination rate |
| F0.3 | $\hat{L}\_k$ stability across input metrics $d\_{\mathcal{X}}$ |
| F1.1 | Per-role $\hat{L}\_k$ (max, median, p95) across tasks and pair types |
| F1.2 | $\hat{L}\_k(\tau)$ temperature sweep |
| F1.3 | Product bound $\prod\_k \hat{L}\_k$ vs. full-pipeline $\hat{L}\_P$ |
| F1.4 | $\hat{L}\_k$ vs. read-mask size $\|R\_k\|$ |

Run `python run.py --experiment <CODE> --help` for per-experiment flags.

---

## Key configuration

| File | Controls |
|---|---|
| `config.py` | `ALLOW_MODEL_CALLS` safety switch |
| `configs/models.yaml` | Active model (`default_model`) and Ollama URL |
| `configs/sampling.yaml` | Sample budget, convergence threshold, Wasserstein method |
| `configs/tasks.yaml` | Pipeline definitions (agent sequence, read masks) |
| `configs/metrics.yaml` | Embedding model, active $d_X$ metrics |

---

## Citation

If you use this code or build on this work, please cite:

```bibtex
@misc{wolf2025lipschitz,
  author       = {Elise Wolf},
  title        = {{Lipschitz Contractivity in Multi-Agent LLM Pipelines}:
                  A Stochastic-Operator Model and Its Empirical Test},
  year         = {2025},
  institution  = {University of Mannheim},
  note         = {Individual Project, M.Sc. Data Science (MMDS, 8 ECTS).
                  Supervisor: Prof.\ Dr.\ Leif D{\"o}ring.
                  Code, data, and report available at
                  \url{https://github.com/eelisee/mas_as_stochasticoperator}},
}
```
