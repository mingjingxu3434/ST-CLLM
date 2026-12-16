from pathlib import Path
import sys,torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.model import STCGNN

def test_model_shapes():
 m=STCGNN();x=torch.randn(2,8,10,6);a=torch.eye(10);o=m(x,a);assert o['node_eff'].shape==(2,10);assert o['graph_eff'].shape==(2,)
