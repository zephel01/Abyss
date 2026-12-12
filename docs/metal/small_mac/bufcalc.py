import sys
def calc(ctx=8192, ub=2048, mtp=True):
    E=2048;hc=4;hcE=hc*E;F=4;nv=248320;KV=2;D=256;ID=128;G=4;H=16;IH=4
    S_=128;HK=16;HV=32;V=HV*S_;C=2*HK*S_+V;k=8;ff=512;nexp=256;NCOL=8
    ctx=(ctx+G-1)//G*G
    if ub: ub=max(NCOL,ub); ub=min(ub,max(NCOL,(ctx+31)//32*32))
    tot={}
    def add(n,b): tot[n]=tot.get(n,0)+b
    def S(words,name,ncol=0):
        cs=(words+63)//64*64; add('scratch',cs*(ncol if ncol else max(NCOL,ub))*4)
    QN=min(ub,64) if ub else NCOL
    add('hist',(ctx+1)*4); add('rope',ctx*32*8)
    S(hcE,'R'); S(nv,'logits',NCOL); add('ple_ring',16*hcE*F)
    natt=11; ngdn=30
    add('state', ngdn*2*((3)*C*F + HV*S_*S_*F))
    add('kv', natt*(ctx*KV*D*2*2 + ctx*ID*F + (ctx//G)*ID*F))
    for w in [hcE,1024,1024,16,hcE,E,E,C+V,2*HV,C,max(V,H*D),2*H*D,KV*D,KV*D,IH*ID,ID,H*D,IH*ID]: S(w,'')
    m=max(QN,NCOL)
    for w in [ctx//G,ctx//G,ctx//G+1,H*8*D,H*8*2]: S(w,'',m)
    for w in [H*D,nexp,16,16,(k+1)*ff,(k+1)*ff,(k+1)*ff,(k+1)*E,4,16*128,hcE,E]: S(w,'')
    np_=(nv+4095)//4096; S(np_,'',NCOL); S(np_,'',NCOL)
    if ub and ub*k<=16384:
        add('moe_map',(4+4*0+ub*k)*4)  # map_wmax unknown: small
    if mtp: add('mtp', 8*hcE*F + 2*E*F + hcE*F + 2*hcE*F)
    snap = 16*hcE*F + hcE*4 + ngdn*(HV*S_*S_*F + 3*C*F)
    return tot, snap
for ctx,ub in [(8192,2048),(8192,1024),(8192,512),(4096,512),(16384,512),(8192,256)]:
    t,snap=calc(ctx,ub)
    print(ctx,ub,{k:round(v/1e6,1) for k,v in t.items()},'total MB',round(sum(t.values())/1e6,1),'snap MB',round(snap/1e6,1))
