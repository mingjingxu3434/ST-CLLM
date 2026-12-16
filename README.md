# ST-CLLM

## Expected real-data NPZ format

- `x`: float32 `[T,N,6]`
- `efficiency`: float32 `[T,N]`
- `intervention`: int64 `[T,N]`
- optional `market_names`: `[N]`
- optional `feature_names`: `[6]`

CNASC expected: `T=96, N=156`; GFMD expected: `T=624, N=128`.

## Install

```bash
pip install -r requirements.txt
```

## Quick smoke run

```bash
python experiments/run_experiment.py --config configs/cnasc.yaml --fast
```

## Full configured run

```bash
python experiments/run_experiment.py --config configs/cnasc.yaml
python experiments/run_experiment.py --config configs/gfmd.yaml
```

## Run on real processed data

```bash
python experiments/run_experiment.py --config configs/cnasc.yaml --data data/processed/cnasc_real.npz
```

## Enable local Qwen2.5-7B-Instruct

```bash
python experiments/run_experiment.py --config configs/cnasc.yaml --data data/processed/cnasc_real.npz --use-llm
```

This downloads/loads the model through Hugging Face and needs substantial GPU memory. The default uses an offline heuristic reasoner so the pipeline can run without a 7B model.


## files

- `src/data.py`: partition-local imputation, train-only normalization, strict splits/purging
- `src/causal.py`: pooled variable graph, lag estimation utility, nonlinear CI approximation, market graph
- `src/model.py`: GRU + causal GNN + attention readout + MLP
- `src/llm_reasoner.py`: causal summaries and Qwen/heuristic reasoning backends
- `src/refinement.py`: beta=1.05 incident-edge update + spectral-radius preservation
- `experiments/run_experiment.py`: end-to-end pipeline
- `experiments/run_ablation.py`: component ablations
- `scripts/plot_paper_results.py`: figures from reported table values

