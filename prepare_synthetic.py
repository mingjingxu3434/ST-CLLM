from pathlib import Path
import sys,argparse
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.utils import load_config
from src.data import make_synthetic_dataset,save_npz
p=argparse.ArgumentParser();p.add_argument("--config",default=str(ROOT/"configs/cnasc.yaml"));p.add_argument("--out",default=None);p.add_argument("--seed",type=int,default=0);a=p.parse_args()
cfg=load_config(a.config);b=make_synthetic_dataset(cfg,a.seed);out=a.out or str(ROOT/"data/processed"/f"{cfg['name']}_synthetic.npz");save_npz(b,out);print(out)
