from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results";OUT.mkdir(exist_ok=True)
methods=["ARIMA","LightGBM","STGCN","GraphWaveNet","CausalGNN","CausalSTNet","LLM-KG","ST-CLLM"]
cnasc_mae=[21.34,16.92,13.41,12.17,11.43,11.08,10.63,8.07]; cnasc_f1=[.588,.643,.701,.718,.731,.738,.755,.836]
gfmd_mae=[24.61,19.38,15.72,14.05,13.21,12.84,12.31,9.54]; gfmd_f1=[.571,.619,.683,.709,.721,.729,.741,.819]
for name,mae,f1 in [("cnasc",cnasc_mae,cnasc_f1),("gfmd",gfmd_mae,gfmd_f1)]:
 fig,ax=plt.subplots(figsize=(9,4.5));x=np.arange(len(methods));w=.38;ax.bar(x-w/2,mae,w,label="MAE");ax2=ax.twinx();ax2.bar(x+w/2,f1,w,label="F1");ax.set_xticks(x);ax.set_xticklabels(methods,rotation=30,ha="right");ax.set_ylabel("MAE");ax2.set_ylabel("F1");ax.set_title(f"Reported overall performance: {name.upper()}");fig.tight_layout();fig.savefig(OUT/f"reported_{name}_performance.png",dpi=200);plt.close(fig)
# ablation
labs=["Full","w/o LLM","Static","w/o LLM+Static","w/o Causal","w/o ST"]
mae=[8.07,9.42,10.21,10.21,11.34,11.83];f1=[.836,.791,.771,.749,.758,.744]
fig,ax=plt.subplots(figsize=(8,4.5));x=np.arange(len(labs));ax.plot(x,mae,marker='o',label='MAE');ax.set_xticks(x);ax.set_xticklabels(labs,rotation=25,ha='right');ax.set_ylabel('MAE');ax2=ax.twinx();ax2.plot(x,f1,marker='s',label='F1');ax2.set_ylabel('F1');fig.tight_layout();fig.savefig(OUT/'reported_ablation.png',dpi=200);plt.close(fig)
print(OUT)
