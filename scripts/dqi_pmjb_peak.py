import sys; sys.path.insert(0,'.')
from collections import Counter
from vqcc.dqi_pmjb_model import *
from vqcc.dqi_pmj_model import GF
from vqcc.dqi_decoder_model import Field, Params
m=int(sys.argv[1])
P,info=build_j_stage(GF(Field(Params())),70,m)
live={}; peaks={}; stage='-'
for idx,op in enumerate(P.ops):
    k=op[0]
    if k=='st': stage=op[1]; continue
    if k=='al': live[op[1]]=P.sizes[op[1]]
    elif k=='fr': live.pop(op[1])
    if k=='xm': tr=13 if op[-1] else 1
    elif k=='mk': tr=1
    elif k in('iv','id','ix'): tr=34+len(op[3])
    elif k in('zt','zd'): tr=11
    else: tr=0
    q=840+sum(live.values())+tr
    if q>peaks.get(stage,(0,))[0]: peaks[stage]=(q,op,dict(live),tr)
for st,(q,op,lv,tr) in sorted(peaks.items(), key=lambda x:-x[1][0])[:4]:
    c=Counter()
    for n,sz in lv.items(): c[n.split('#')[0].rstrip('0123456789_')]+=sz
    print(q,st,op[:2],'tr',tr,sorted(c.items(),key=lambda x:-x[1]))
