# End-to-end reproduction pipeline

1. **Acquire data** from the official portals listed in the manuscript.
2. **Convert to long table** with the schema in `data/README.md`.
3. **Preprocess** with `scripts/prepare_real_data.py`.
4. **Causal discovery**: Level-A variable graph, lag estimation, Level-B market graph.
5. **Train ST-CGNN** with GRU temporal encoder and causal masked message passing.
6. **Tune validation threshold** on the unpurged validation portion allowed by the manuscript protocol.
7. **LLM reasoning** using Qwen2.5-7B-Instruct, top-5 causal edges and top-3 bottleneck nodes.
8. **Online refinement** with beta=1.05, preserving graph topology.
9. **Evaluate** MAE, RMSE, decision F1, CGP where a reference causal graph is available.
10. **Run ablation/robustness/sensitivity** and regenerate figures.

The code distinguishes exact paper-specified operations from implementation choices that were not disclosed in the manuscript.
