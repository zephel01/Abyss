import sys,struct,collections,re
TS={0:'F32',1:'F16',2:'Q4_0',3:'Q4_1',6:'Q5_0',7:'Q5_1',8:'Q8_0',10:'Q2_K',11:'Q3_K',12:'Q4_K',13:'Q5_K',14:'Q6_K',16:'IQ2_XXS',17:'IQ2_XS',18:'IQ3_XXS',19:'IQ1_S',20:'IQ4_NL',21:'IQ3_S',22:'IQ2_S',23:'IQ4_XS',29:'IQ1_M',30:'BF16',39:'MXFP4'}
# (block elems, bytes)
BS={'F32':(1,4),'F16':(1,2),'BF16':(1,2),'Q8_0':(32,34),'Q5_1':(32,24),'Q4_0':(32,18),'IQ4_NL':(32,18),'Q2_K':(256,84),'Q3_K':(256,110),'Q4_K':(256,144),'Q5_K':(256,176),'Q6_K':(256,210),'IQ2_XXS':(256,66),'IQ2_XS':(256,74),'IQ2_S':(256,82),'IQ3_XXS':(256,98),'IQ3_S':(256,110),'IQ1_S':(256,50),'IQ1_M':(256,56),'IQ4_XS':(256,136)}
def rd(f,fmt): return struct.unpack('<'+fmt,f.read(struct.calcsize('<'+fmt)))
def rstr(f): n,=rd(f,'Q'); return f.read(n).decode('utf-8','replace')
SZ={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
def val(f,t):
    if t==8: return rstr(f)
    if t==9:
        at,n=rd(f,'IQ')
        if at==8: [rstr(f) for _ in range(n)]; return '[strarr %d]'%n
        f.read(SZ[at]*n); return '[arr %d]'%n
    fm={0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}[t]
    return rd(f,fm)[0]
def load(p):
    f=open(p,'rb'); assert f.read(4)==b'GGUF'; v,nt,nkv=rd(f,'IQQ'); kv={}
    for _ in range(nkv):
        k=rstr(f); t,=rd(f,'I'); kv[k]=val(f,t)
    ts=[]
    for _ in range(nt):
        name=rstr(f); nd,=rd(f,'I'); dims=rd(f,'Q'*nd); tt,=rd(f,'I'); off,=rd(f,'Q'); ts.append((name,TS.get(tt,str(tt)),dims))
    return kv,ts
def role(n):
    m=re.sub(r'^blk\.\d+\.','',n)
    if 'exps' in m:
        for k in ('gate_up','gate','up','down'):
            if 'ffn_%s_exps'%k in m: return 'exp_'+k
        return 'exp_other'
    if 'shexp' in m or 'ffn_gate_inp_shexp' in m: return 'shared'
    if m.startswith('attn_q') or m.startswith('attn_k') or m.startswith('attn_v') or m.startswith('attn_output') and 'blk' in n: pass
    if n.startswith('blk.') and ('.hc_' in n): return 'hyperconn'
    if n.startswith('blk.') and ('.ple_' in n): return 'ple_mix'
    if n.startswith('blk.') and ('indexer' in n): return 'indexer'
    if n.startswith('blk.') and ('nextn' in n): return 'mtp_head'
    if n.startswith('output_hc'): return 'output'
    if n.startswith('blk.'):
        if m.startswith(('attn_qkv','attn_gate','ssm_')): return 'deltanet'
        if m.startswith(('attn_q','attn_k','attn_v','attn_output')): return 'attn'
        if m.startswith('ffn_gate_inp'): return 'router'
        if 'norm' in m: return 'norm'
        return 'blk_other:'+m
    if n.startswith('output'): return 'output' if 'norm' not in n else 'norm'
    if 'per_layer' in n: return 'ple:'+n
    if 'token_embd' in n: return 'token_embd'
    return 'other:'+n
if __name__=='__main__':
    p=sys.argv[1]; kv,ts=load(p)
    if '-kv' in sys.argv:
        for k,v in kv.items():
            if not k.startswith('tokenizer.ggml'): print(k,v)
    agg=collections.defaultdict(lambda:[0,0])
    tot=collections.defaultdict(int)
    for n,t,d in ts:
        ne=1
        for x in d: ne*=x
        be,bb=BS[t]; by=ne//be*bb
        r=role(n); agg[(r,t)][0]+=1; agg[(r,t)][1]+=by; tot[t]+=by
    print('#',p,'tensors',len(ts))
    for (r,t),(c,b) in sorted(agg.items()): print('%-28s %-8s %4d %8.3f GB'%(r,t,c,b/1e9))
    print('by type:',{t:round(b/1e9,3) for t,b in sorted(tot.items())},'total',round(sum(tot.values())/1e9,3))
    if '-names' in sys.argv:
        seen=set()
        for n,t,d in ts:
            k=re.sub(r'^blk\.\d+\.','blk.N.',n)
            if k not in seen: seen.add(k); print(k,t,d)
