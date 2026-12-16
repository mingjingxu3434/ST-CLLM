#!/usr/bin/env python
import argparse, numpy as np
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('path'); a=p.parse_args(); d=np.load(a.path, allow_pickle=True)
    print('keys:', d.files)
    for k in d.files:
        v=d[k]
        print(f'{k:20s}', getattr(v,'shape',None), getattr(v,'dtype',None))
