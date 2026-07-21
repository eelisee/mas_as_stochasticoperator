# Empirical Investigation of the Lipschitz Hypothesis — Formal Setup and Implementation

---

## Part I — Formal Framework

### 1. State Space

Let $\mathcal{X}$ denote the space of natural language inputs (documents, questions, or specifications), and $\mathcal{Y}$ the space of model outputs. Both are embedded into a shared metric representation space via a fixed encoder:

$$e: \mathcal{X} \cup \mathcal{Y} \rightarrow \mathbb{R}^d.$$

### 2. Input and Output Metrics

All input distances are defined via an embedding or lexical metric:

$$d_{\mathcal{X}}(x, x') = \| e(x) - e(x') \|_2,$$

with alternatives (cosine, TF-IDF, edit distance, entity Jaccard) used for robustness analysis. Outputs are embedded in the same space so that $d_{\mathcal{Y}}(y, y') = \| e(y) - e(y') \|_2$.

### 3. Agent as Stochastic Operator

Each agent role $k$ defines a stochastic mapping:

$$T_k: \mathcal{X} \rightarrow \mathcal{P}(\mathcal{Y}),$$

where $\mathcal{P}(\mathcal{Y})$ is the space of probability distributions over outputs. Randomness arises solely from model sampling at temperature $\tau > 0$.

### 4. Empirical Distribution Approximation

Since $T_k(x)$ is not analytically accessible, it is approximated by Monte Carlo sampling:

$$y_1, \dots, y_S \sim T_k(x, \tau), \qquad \hat{\mu}_k(x) = \frac{1}{S} \sum_{i=1}^S \delta_{y_i}.$$

### 5. Wasserstein Distance

Given two empirical output distributions, we compute $\widehat{W}(\hat{\mu}_k(x), \hat{\mu}_k(x'))$ using one of three estimators:

- **M1** - Exact optimal transport (EMD via the POT library)
- **M2** - Sinkhorn regularisation
- **M3** - Kantorovich–Rubinstein dual critic (small neural network)

All estimators operate on embedded samples $e(y)$.

### 6. Empirical Lipschitz Ratio

For an input pair $(x, x')$, the empirical Lipschitz ratio is:

$$\hat{r}_k(x, x') = \frac{\widehat{W}(\hat{\mu}_k(x), \hat{\mu}_k(x'))}{d_{\mathcal{X}}(x, x')}.$$

This measures local sensitivity of the agent operator. If $d_{\mathcal{X}}(x, x') = 0$ the ratio is undefined and treated as $+\infty$.

### 7. Empirical Lipschitz Constant

Over a finite evaluation set $\mathcal{P} \subset \mathcal{X} \times \mathcal{X}$:

$$\hat{L}_k = \max_{(x,x') \in \mathcal{P}} \hat{r}_k(x,x').$$

This is a finite-sample lower bound on the global Lipschitz constant.

### 8. Pipeline Architecture

A full system is a sequential composition of agents operating on a shared state vector (slots):

$$x \xrightarrow{T_1} z_1 \xrightarrow{T_2} z_2 \xrightarrow{T_3} \cdots \xrightarrow{} y.$$

Each agent may read and write only to a designated subset of slots (its read mask and write slot), making the information flow explicit and controllable. This is captured by the `PipelineConfig` (report Def. 3.3–3.5).

### 9. Pipeline State Dynamics

Let $z_t$ denote the system state at step $t$. Each activation applies:

$$z_{t+1} = f_k(z_t;\, \tau_k),$$

where $k$ is the active agent, $f_k$ is deterministic prompt encoding followed by stochastic decoding, and randomness enters only through model sampling.

### 10. Empirical Objective

The goal of all experiments is to estimate:

1. Whether $\hat{L}_k < \infty$ (boundedness of the stochastic operator)
2. Whether $\hat{L}_k < 1$ (contractivity)
3. Whether $\hat{L}_k$ is stable across metrics, temperatures, roles, and tasks

### 11. Experimental Reduction

All experiments reduce to repeated evaluation of $(x, x') \mapsto \hat{r}_k(x, x')$ under variations of:

- agent role $k$
- temperature $\tau$
- metric choice $d_{\mathcal{X}}$, $d_{\mathcal{Y}}$
- task structure
- pipeline depth and read-mask size

### 12. Key Empirical Assumption

The stochastic agent operator $T_k$ is measurable and admits a well-defined empirical Wasserstein approximation under finite sampling.

### 13. Output of the Framework

The system produces:

- empirical distributions of $\hat{r}_k$
- estimates of $\hat{L}_k$
- robustness statistics across metrics and temperatures
- termination statistics for multi-step systems
- composition versus per-step contraction diagnostics

---

## Part II — Codebase

### 1. Repository Layout

```
config.py                  ALLOW_MODEL_CALLS safety switch (default False)
run.py                     Experiment dispatcher (--experiment F0_1 … F1_4)
test_run.py                End-to-end smoke test (3 cached pairs, no Ollama)
requirements.txt

core/                      Stateless, experiment-agnostic building blocks
  model_interface.py         Cache lookup + Ollama backend + safety guard
  embeddings.py              Sentence-transformer embeddings (disk-cached .npy)
  metrics.py                 d_X (euclidean, cosine, tfidf, levenshtein, jaccard)
  wasserstein.py             M1 (exact OT/POT), M2 (Sinkhorn), M3 (KR dual critic)
  sampling.py                Monte Carlo sampler with adaptive sample size
  lipschitz.py               InputPair, LipschitzResult, r_hat, aggregate_lipschitz()
  logging_utils.py           CSV writers and LOGS_DIR path
  plotting.py                Ratio-distribution and L_hat(tau) plots

agents/
  configuration.py           PipelineConfig / Agent / RepairLoop (report Def. 3.3–3.5)
  factory.py                 Builds task pipelines from configs/tasks.yaml
  roles/                     Per-role prompt_encode() / decode() implementations
    planner.py, critic.py, refiner.py, generator.py
    retriever.py, synthesiser.py, coder.py, tester.py, repair_coder.py

pair_generation/
  _common.py                 InputPair, SYNONYM_MAP, paraphrase(), ambiguity(), random()
  summarisation_pairs.py     generate_pairs() for summarisation
  qa_pairs.py                generate_pairs() for multi_hop_qa (incl. ENTITY_SWAP_MAP)
  code_pairs.py              generate_pairs() for code_generation
  adversarial_search.py      Iterative semantic maximisation for F0.1

experiments/
  _common.py                 evaluate_pairs() — the universal loop used by all experiments
  F0_1_lipschitz_existence.py
  F0_2_termination.py
  F0_3_metric_tractability.py
  F1_1_role_constants.py
  F1_2_temperature.py
  F1_3_submultiplicativity.py
  F1_4_read_mask.py

scripts/
  evaluate_results.py        CSVs -> derived tables (logs/evaluation/tables/) + figures
  compare_output_embeddings.py   Output-embedding robustness sub-analysis
  analyze_distance_ratio.py      d_X vs W decomposition sub-analysis
  noise_floor_baseline.py        Sampling noise floor, critical distance d*, noise-corrected ratios
  make_data_archive.sh           Packages cache/ + logs/ into the LFS-backed tarball

configs/
  models.yaml                Ollama URL, default_model, per-role model overrides
  metrics.yaml               Embedding model, active d_X metrics
  sampling.yaml              S_init, S_max, convergence ε, Wasserstein method, seed
  tasks.yaml                 Three pipelines: summarisation, multi_hop_qa, code_generation

tasks/
  summarisation/data.json
  multi_hop_qa/data.json     6 multi-hop questions (qa_01 – qa_06)
  code_generation/data.json

cache/                       -> symlink to ~/mas_stochoperator_data/cache/
  generation_cache.sqlite3     All cached generations, keyed (model, prompt, temperature, seed)
  embeddings/                  Per-text .npy embedding vectors

logs/                        -> symlink to ~/mas_stochoperator_data/logs/
  F0_1_*.csv, ..., F1_4_*.csv   Experiment output CSVs (F0.1-F0.3, F1.1-F1.4)
  noise_floor_by_samples.csv    W_0 stability across sample size S
  noise_floor_dstar.csv         d* breakdown by pair type
  evaluation/
    tables/                    Derived tables from scripts/evaluate_results.py and noise_floor_baseline.py
    figures/                   PNG plots
```

**Note on `cache/` and `logs/`:** these directories are symlinks pointing outside the repository (and outside any cloud-sync folder) to prevent SQLite corruption. On a fresh GitHub clone they do not exist. They must be created by extracting the data archive, see §7.

### 2. Architecture

#### 2.1 Core Primitives

`core/` contains stateless, experiment-agnostic modules. Nothing in `core/` knows about tasks, roles, or experiment structure. The central data classes are defined in `core/lipschitz.py`:

```python
@dataclass
class InputPair:
    x: str
    x_prime: str
    pair_type: str
    metadata: dict

@dataclass
class LipschitzResult:
    r_hat: float
    wasserstein: float
    input_distance: float
    metric_name: str
    temperature: float
    agent_role: str
    task: str
    pair_type: str
    samples: int
    pair_id: str
    seed: int
```

#### 2.2 PipelineConfig

`agents/configuration.py` defines the pipeline model:

```python
@dataclass
class Agent:
    role: str
    model: str
    read_mask: list[str]    # slots the agent is allowed to read
    write_slot: str         # slot the agent writes its output to
    prompt_encode(state) -> str
    step(state, temperature, seed) -> str

@dataclass
class RepairLoop:
    max_iterations: int
    termination_slot: str

@dataclass
class PipelineConfig:
    agents: list[Agent]
    repair_loop: RepairLoop | None
    run(x, temperature, seed) -> dict  # returns the final state
```

`agents/factory.py` constructs `PipelineConfig` instances from `configs/tasks.yaml` via `build_pipeline_config(task_name)`. The function `build_single_agent_runner(task, role)` returns a `generate_fn(x, temperature, seed) -> str` wrapper that runs only one agent in isolation (used by F1.1, F1.2, F1.3 for per-role measurement).

#### 2.3 Universal Loop

`experiments/_common.py::evaluate_pairs()` is the central loop used by every experiment:

```
FOR each input pair (x, x'):
  1. Sample outputs:        Y  = [generate_fn(x,  τ, seed + i) for i in 0..S-1]
                            Y' = [generate_fn(x', τ, seed + 1_000_000 + i) for i in 0..S-1]
  2. Embed outputs:         embed(y) -> R^d  for all y ∈ Y ∪ Y'
  3. Adaptive convergence:  repeat steps 1–2 until |W_S − W_{S-2}| < ε
  4. Compute Wasserstein:   W_hat = W(embed(Y), embed(Y'))
  5. Compute d_X:           d = d_X(x, x')  (one or more metrics)
  6. Compute ratio:         r_hat = W_hat / d
  7. Store LipschitzResult
```

The offset of $10^6$ for $x'$ seeds ensures that generation draws for $x$ and $x'$ are always statistically independent even when $x = x'$ (e.g., a paraphrase that happens to leave the text unchanged).

#### 2.4 Caching

**Generation cache** — `cache/generation_cache.sqlite3`, keyed by `SHA-256(model + prompt + temperature + seed)`. A cache hit bypasses Ollama entirely. The cache is safe across model switches: rows carry the `model` field, so different models share the same file without collision.

**Embedding cache** — `cache/embeddings/<hash>.npy`, one file per unique output text. Embeddings are computed by a fixed sentence-transformer model (`configs/metrics.yaml::embedding_model`) and never recomputed for the same text.

Both caches are append-only during a run and read-only during analysis. All analysis scripts use only cached data; they complete without Ollama.

#### 2.5 Safety Guard

`config.py` exposes `ALLOW_MODEL_CALLS: bool` (default `False`). After every cache miss, `core/model_interface.generate()` checks this flag:

```
cache hit  ->  always allowed
cache miss ->  raises ModelCallsDisabledError  (when ALLOW_MODEL_CALLS=False)
           ->  calls Ollama                     (when ALLOW_MODEL_CALLS=True)
```

This ensures that analysis scripts running over archived data can never accidentally trigger live model calls.

#### 2.6 Ollama Backend

All generation calls go through a single HTTP endpoint:

```
POST http://localhost:11434/api/generate
{
  "model": "<model>",
  "prompt": "<prompt>",
  "temperature": <τ>,
  "seed": <seed>,
  "stream": false
}
```

The `seed` field ensures determinism: identical `(model, prompt, temperature, seed)` tuples produce identical outputs, which is the foundation of the caching guarantee. If Ollama is unreachable, the client retries three times with exponential backoff and then fails explicitly.

### 3. Data Flow

```
tasks/*/data.json
       │
       ▼
pair_generation/   ->   (x, x') InputPairs
                                │
                                ▼
                    experiments/_common.py::evaluate_pairs()
                         │              │
                         ▼              ▼
                 core/model_interface   core/embeddings
                 (cache/generation_cache.sqlite3)
                 (cache/embeddings/*.npy)
                         │              │
                         └──────┬───────┘
                                ▼
                    core/wasserstein  ->  W_hat
                    core/metrics     ->  d_X
                    core/lipschitz   ->  r_hat, L_hat
                                │
                                ▼
                    experiments/F*  ->  logs/*.csv
                                               │
                                   scripts/noise_floor_baseline.py
                                        -> logs/noise_floor_*.csv
                                        -> logs/evaluation/tables/noise_floor_*.csv
                                        -> logs/evaluation/figures/noise_floor_*.png
                                               │
                                   scripts/evaluate_results.py
                                        -> logs/evaluation/tables/
                                        -> logs/evaluation/figures/
```

### 4. Pair Generation

Each task has a dedicated generator in `pair_generation/`. All generators are deterministic given the input text.

**Summarisation** (`summarisation_pairs.py`)

| Type | Description |
|---|---|
| `paraphrase` | Synonym substitution via SYNONYM_MAP |
| `minimal_edit` | Single word or clause replacement |
| `semantic_shift` | Change of document topic or framing |
| `expansion` | Adds a sentence with new information |
| `redundancy` | Adds a sentence that repeats existing content |
| `random` | Unrelated document from the same dataset |

**Multi-hop QA** (`qa_pairs.py`) — 6 questions (qa_01–qa_06), 4 pair types = 24 pairs total

| Type | Description |
|---|---|
| `paraphrase` | Word-level synonym substitution (SYNONYM_MAP) |
| `entity_swap` | Hand-crafted per-question variant that changes a named entity while preserving semantic difficulty |
| `ambiguity` | Replaces a key noun phrase with the placeholder "that one" |
| `random` | A different question from the dataset |

The `entity_swap` variants are defined in `ENTITY_SWAP_MAP` in `qa_pairs.py` — one hand-crafted replacement per question to ensure the swapped entity still yields a well-defined (but different) answer, avoiding degenerate zero-distance pairs.

**Code generation** (`code_pairs.py`)

| Type | Description |
|---|---|
| `paraphrase_specs` | Reworded specification, same semantics |
| `minimal_change` | Single requirement modified |
| `semantic_shift` | Change of algorithmic task |
| `random` | Unrelated specification |

### 5. Experiments

| Code | What it measures |
|---|---|
| F0.1 | Adversarial search: iteratively maximise $\hat{r}_k$ to find pairs with large local Lipschitz ratio, testing for unboundedness |
| F0.2 | Repair-loop termination: hitting time $\tau_H$ and termination rate under the code-generation feedback loop |
| F0.3 | Metric stability: $\hat{L}_k$ across all $d_{\mathcal{X}}$ alternatives, testing whether the sign of $\hat{L}_k - 1$ is preserved |
| F1.1 | Per-role constants: $\hat{L}_k$ (max, median, p95) per agent role across all tasks and pair types |
| F1.2 | Temperature sweep: $\hat{L}_k(\tau)$ for $\tau \in [0.1, 1.5]$, linear fit |
| F1.3 | Submultiplicativity: product bound $\prod_k \hat{L}_k$ vs. full-pipeline $\hat{L}_P$ (see note below) |
| F1.4 | Read-mask sensitivity: $\hat{L}_k$ as a function of the read-mask size $|R_k|$ |


**F1.3 note:** The code measures each agent in isolation (treating it as first in a single-agent pipeline), yielding a tractable proxy $\hat{L}_k^u \leq \hat{L}_k$ for the upper bound on the per-step constant. The product bound is therefore a conservative lower estimate of the true submultiplicativity ratio. This is documented in the report §Context anchoring.

### 6. Configuration

| File | Controls |
|---|---|
| `configs/models.yaml` | Ollama base URL, `default_model`, per-role model overrides |
| `configs/metrics.yaml` | Embedding model name, list of active $d_X$ metrics |
| `configs/sampling.yaml` | $S_{\min}$, $S_{\max}$, convergence $\varepsilon$, Wasserstein method, temperature sweep range, base seed |
| `configs/tasks.yaml` | Pipeline definitions: agent sequence, read masks, write slots, repair loop |

`default_model` in `models.yaml` is the single source of truth for which model is active. All experiment scripts read it at runtime — no model name is hardcoded.

### 7. Reproducibility

The data archive `mas_stochoperator_data.tar.gz` (tracked via Git LFS — run `git lfs pull` after cloning) contains:

```
cache/generation_cache.sqlite3      33,375 cached generations (llama3.1:8b only)
cache/embeddings/*.npy              sentence-transformer embedding vectors (one per unique output text)
logs/F0_1_*.csv ... logs/F1_4_*.csv experiment output CSVs (F0.1-F0.3, F1.1-F1.4)
logs/noise_floor_by_samples.csv     W_0 stability across S
logs/noise_floor_dstar.csv          d* breakdown by pair type
logs/evaluation/tables/*.csv        derived tables (noise floor corrected ratios, summaries)
logs/evaluation/figures/*.png       plots
```

On a fresh clone, pull the LFS archive, extract it, and create the symlinks:

```bash
git lfs pull                                   # downloads the tar.gz via LFS
tar -xzf mas_stochoperator_data.tar.gz -C ~/
ln -sf ~/mas_stochoperator_data/cache cache
ln -sf ~/mas_stochoperator_data/logs  logs
```

Verify the setup with the test:

```bash
python test_run.py
# Expected: 3 pairs processed from cache in < 5 s, no Ollama required
```

To regenerate all derived tables and figures from the archived CSVs (no model calls):

```bash
source .venv/bin/activate

# Sub-analyses (cache-only; no model calls needed):
python scripts/compare_output_embeddings.py
python scripts/analyze_distance_ratio.py
python scripts/noise_floor_baseline.py

# Derived tables and figures:
python -m scripts.evaluate_results
```

Cache statistics for the archived llama3.1:8b run:

```bash
sqlite3 cache/generation_cache.sqlite3 "SELECT COUNT(*) FROM generations;"
# -> 33,375 rows  (llama3.1:8b only)

ls cache/embeddings/*.npy | wc -l
# -> embedding file count (includes files from auxiliary runs)
```

### 8. Running Fresh Experiments

Set `ALLOW_MODEL_CALLS=true` and ensure Ollama is running with the target model pulled:

```bash
ollama serve
ollama pull llama3.1:8b   # or whichever model is set in configs/models.yaml

ALLOW_MODEL_CALLS=true python run.py --experiment F1_1
```

All experiments share the flags `--temperature`, `--metric`, `--seed-base`. F1.1 additionally accepts `--tasks`, `--pair-types`, `--output-suffix`. Run `python run.py --experiment <CODE> --help` for the full list.

To run all experiments sequentially:

```bash
for exp in F0_1 F0_2 F0_3 F1_1 F1_2 F1_3 F1_4; do
    ALLOW_MODEL_CALLS=true python run.py --experiment $exp
done
```

Each experiment writes to fixed paths under `logs/` and overwrites without warning. Before switching models, archive the current results:

```bash
mkdir -p logs/<model-tag>
mv logs/*.csv logs/*.png logs/*.jsonl logs/<model-tag>/
```

The SQLite cache is safe across model switches — rows are keyed on `model`, so different models share the same file without collision.

If you switch to a "thinking" model (e.g., Qwen3 family), prepend `/no_think` to the agent prompt templates in `agents/roles/*.py` to suppress `<think>…</think>` blocks in decoded outputs.
