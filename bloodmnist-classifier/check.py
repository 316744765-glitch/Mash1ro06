"""Check only the interchange files. No training or network operations."""
from pathlib import Path
import json, math, sys
def check(ok, msg):
    if not ok: raise ValueError(msg)
def num(x): return type(x) in (int,float) and math.isfinite(x)
def vector(v,n): return isinstance(v,list) and len(v)==n and all(num(x) for x in v)
def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))
root=Path(__file__).resolve().parent
names=read(root/'shared'/'labels.json')
def validate(role,d):
    check(isinstance(d,dict),'expected JSON object')
    if role=='A':
        check(d['version']=='2.0','version must be string 2.0')
        check(d['class_names']==names,'class_names order or text')
        for k in ['mean','std']:
            check(vector(d[k],3) and all(0<=x<=1 for x in d[k]),k+' must be three RGB values in [0,1]')
        check(min(d['std'])>0,'zero std')
    if role=='B':
        p=d['probs']; i=d['class_id']
        check(vector(p,8) and min(p)>=0 and max(p)<=1 and abs(sum(p)-1)<=1e-5,'probs length/range/sum')
        check(type(i) is int and i==p.index(max(p)),'class_id vs argmax')
        check(d['label']==names[i],'label vs class_id')
        check(num(d['confidence']) and abs(d['confidence']-max(p))<=1e-5,'confidence vs max')
    if role=='C':
        check(d['model_id'] in ['M1','M2','M3','M4'],'model_id')
        check(d['optimizer'] in ['Adam','AdamW'],'optimizer')
        check(d['activation'] in ['ReLU','GELU'] and (d['model_id']!='M4' or d['activation']=='ReLU'),'activation')
        check(num(d['lr']) and d['lr']>0,'lr')
        for k in ['epochs','batch_size','seed']:check(type(d[k]) is int and d[k]>=(0 if k=='seed' else 1),k)
files={'A':'preprocess.json','B':'prediction.json','C':'config.json'}
mode=sys.argv[1].upper() if len(sys.argv)>1 else 'SAMPLE'
if mode not in ['SAMPLE','ALL',*files]:sys.exit('Usage: python check.py [sample|A|B|C|all]')
folder=root/('shared/example' if mode=='SAMPLE' else 'exchange')
ok=True
for r,name in files.items():
    if mode in files and mode!=r:continue
    try:
        d=read(folder/name);validate(r,d)
        if r=='A' and mode!='SAMPLE':
            ref=read(root/'shared/example/preprocess.json')
            for k in ['mean','std']:
                check(max(abs(x-y) for x,y in zip(d[k],ref[k]))<=1e-5,k+' differs from mini.npz training statistics')
        print('PASS',mode,r,name)
    except Exception as err:print('FAIL',r,name,str(err));ok=False
print('Only fixture and interface checks. Real integration still required.')
sys.exit(0 if ok else 1)
