#!/usr/bin/env python
"""Grid definitions for manuscript sensitivity experiments."""
import json
if __name__=='__main__':
    print(json.dumps({"gnn_depth":[1,2,3,4,5],"prompt_tokens":[64,128,256,512,1024]}, indent=2))
