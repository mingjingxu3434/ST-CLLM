from pathlib import Path
import subprocess,sys
ROOT=Path(__file__).resolve().parent
cmds=[
 [sys.executable,str(ROOT/'scripts/prepare_synthetic.py'),'--config',str(ROOT/'configs/cnasc.yaml')],
 [sys.executable,str(ROOT/'experiments/run_experiment.py'),'--config',str(ROOT/'configs/cnasc.yaml'),'--fast'],
 [sys.executable,str(ROOT/'scripts/plot_paper_results.py')],
]
for c in cmds:
 print('RUN',' '.join(c)); subprocess.run(c,check=True,cwd=ROOT)
