# ST-CLLM Python Reproduction (multi-file)

This package reproduces the **methodological pipeline** described in the supplied manuscript:

1. Two-level causal graph construction (PC-LSTM idea): variable-level nonlinear conditional-independence testing + lag estimation, then channel-guided market-level graph construction.
2. ST-CGNN: 2-layer GRU (hidden 256), 3 causal message-passing layers, attention readout, 256→128→1 MLP.
3. Causal summary + LLM decision interface (Qwen2.5-7B-Instruct optional) and beta=1.05 online graph refinement.
4. Strict chronological split / H=4 boundary-purging utilities.
5. Main experiment, ablation, robustness-compatible corruption hooks, paper-result plotting.

## Important reproducibility note

The manuscript describes CNASC as an assembled dataset from multiple public portals and GFMD as an assembled weekly benchmark, but the uploaded manuscript does **not** include the actual processed matrices, labels, exact expert causal-reference graph, or the authors' original code. Therefore exact reported numbers (e.g. CNASC MAE 8.07/F1 0.836) cannot be honestly regenerated from the manuscript alone.

To keep the project executable, `src/data.py` provides a causally structured **surrogate dataset generator** with the same dimensions/splits. If you provide the real processed arrays, the same pipeline can run on them.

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

## Ablation

```bash
python experiments/run_ablation.py --config configs/cnasc.yaml
# add --full for configured training epochs
```

## Plot the manuscript-reported results

```bash
python scripts/plot_paper_results.py
```

These plots visualize the numbers **reported in the manuscript**; they are not claimed as newly recomputed results.

## Mapping manuscript → files

- `src/data.py`: partition-local imputation, train-only normalization, strict splits/purging
- `src/causal.py`: pooled variable graph, lag estimation utility, nonlinear CI approximation, market graph
- `src/model.py`: GRU + causal GNN + attention readout + MLP
- `src/llm_reasoner.py`: causal summaries and Qwen/heuristic reasoning backends
- `src/refinement.py`: beta=1.05 incident-edge update + spectral-radius preservation
- `experiments/run_experiment.py`: end-to-end pipeline
- `experiments/run_ablation.py`: component ablations
- `scripts/plot_paper_results.py`: figures from reported table values

## KCIT note

The paper names KCIT but does not specify the exact library/kernel/bandwidth/permutation implementation. `src/causal.py` therefore implements a self-contained **KCIT-style nonlinear CI approximation** using kernel-ridge residualization followed by HSIC permutation testing. Replace `conditional_kernel_test()` with the authors' exact KCIT routine if it becomes available.

## Expanded full pipeline
This package now also includes raw-data adapters, paper-aligned preprocessing, real-data conversion scripts, source-entry listing, dataset validation, robustness and sensitivity drivers, baseline scaffolding, and separate raw/interim/processed directories.

See `PIPELINE.md` and `data/README.md` for the complete workflow.
