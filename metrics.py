from __future__ import annotations
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, precision_recall_fscore_support, confusion_matrix


def regression_metrics(y,p):
    y=np.asarray(y).ravel(); p=np.asarray(p).ravel()
    return {"mae":float(mean_absolute_error(y,p)), "rmse":float(mean_squared_error(y,p)**0.5)}


def classification_metrics(y,pred):
    y=np.asarray(y).ravel(); pred=np.asarray(pred).ravel()
    pr,re,f1,_=precision_recall_fscore_support(y,pred,average="binary",zero_division=0)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {"precision":float(pr),"recall":float(re),"f1":float(f1),"tp":int(tp),"fp":int(fp),"fn":int(fn),"tn":int(tn)}


def graph_precision(pred_adj, ref_adj):
    pe=pred_adj>0; re=ref_adj>0
    return float((pe & re).sum()/max(pe.sum(),1))
