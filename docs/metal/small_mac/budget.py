import sys,re
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from hdr_parse import load,BS
files=['IQ1_M','IQ2_XXS','IQ2_M','Q2_K_XL','IQ3_XXS','Q3_K_XL','IQ4_XS','Q4_K_XL']
fsz={'IQ1_M':10825818208,'IQ2_XXS':11876524128,'IQ2_M':15092736096,'Q2_K_XL':16161538144,'IQ3_XXS':17214963808,'Q3_K_XL':19360743520,'IQ4_XS':20516282464,'Q4_K_XL':24719106144}
res={}
for q in files:
    kv,ts=load('hdr/raw/%s.bin'%q)
    mtp=emb=exp=dense=0; newt=set()
    for n,t,d in ts:
        ne=1
        for x in d: ne*=x
        be,bb=BS[t]; by=ne//be*bb
        if t not in ('F32','F16','BF16','Q8_0','IQ4_NL','Q4_K','Q5_K','Q6_K'): newt.add(t)
        if n.startswith('blk.40.'): mtp+=by; continue
        if n=='token_embd.weight': emb+=by; continue
        if '_exps' in n: exp+=by
        else: dense+=by
    act=dense+exp*8/256  # per token decode bytes (trunk), output included in dense
    res[q]=(fsz[q],mtp,emb,exp,dense,act,sorted(newt))
    print('%-8s file %.2f  mtp_blk %.3f  tok_embd %.3f  experts %.2f dense %.3f  decode_bytes/tok %.2f GB new=%s'%(q,fsz[q]/1e9,mtp/1e9,emb/1e9,exp/1e9,dense/1e9,act/1e9,sorted(newt)))
import json; json.dump(res,open('hdr/budget.json','w'))
