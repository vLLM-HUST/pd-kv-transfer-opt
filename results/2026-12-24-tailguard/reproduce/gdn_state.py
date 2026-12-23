"""CPU functional checks, not a model-quality or accelerator timing test.
Three real layers, synthetic BF16 post-normalization inputs, nonempty previous history.
Only four audited tensor-operation functions are taken from the SHA-256-pinned HF source.
"""
import ast,os,sys,hashlib,math,csv
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OMP_NUM_THREADS']='2'
import torch
from torch.nn import functional as F
import pandas as pd
from audit import write
from fetch_gdn import REFSHA,LAYERS,sha,NAMES
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
torch.set_default_device('cpu')
DT=torch.bfloat16
def reference(scratch):
    src=(scratch/'reference.py').read_bytes()
    if sha(src)!=REFSHA:raise ValueError('unexpected HF source')
    allowed={'l2norm','torch_chunk_gated_delta_rule','torch_recurrent_gated_delta_rule','torch_causal_conv1d_update'}
    functions=[x for x in ast.parse(src).body if isinstance(x,ast.FunctionDef) and x.name in allowed]
    assert len(functions)==len(allowed) and all(not x.decorator_list for x in functions)
    d=dict(torch=torch,F=F)
    exec(compile(ast.Module(functions,type_ignores=[]),'hf-reference','exec'),d)
    return d

def load_weights(scratch,out,idx):
    w={}
    with (out/'gdn_tensors.csv').open(encoding='utf-8') as f:
        for r in csv.DictReader(f):
            if int(r['layer'])!=idx:continue
            shape=tuple(map(int,r['shape'].split('x')))
            with (scratch/r['container']).open('rb') as u:
                u.seek(int(r['offset']));b=bytearray(u.read(int(r['length'])))
            assert sha(b)==r['sha256']
            typ={'F32':torch.float32,'BF16':torch.bfloat16}[r['dtype']]
            w[r['kind']]=torch.frombuffer(b,dtype=typ).view(*shape)
    assert set(w)==set(NAMES)
    return w

def serialize(x):
    return torch.frombuffer(bytearray(x.contiguous().view(torch.uint8).numpy().tobytes()),dtype=x.dtype).view_as(x)
def project(ref,w,x,old,tiny=False,missing_conv=False):
    """Previous 3 raw projected tokens suffice for the next width-4 causal convolution.
    The reference update accepts a buffer of 4. Set the unused oldest entry to zero.
    """
    assert x.dim()==2 and x.shape[-1]==2048
    T=x.shape[0]
    W=w['in_proj_qkv.weight']
    if tiny:
        # To update the recurrent matrix the current queries are unnecessary.
        # They are still required at the convolution boundary for subsequent steps.
        kv=F.linear(x,W[2048:])
        q=F.linear(x[-3:],W[:2048])
        qkv=torch.cat((F.pad(q,(0,0,T-len(q),0)),kv),1)
    else:qkv=F.linear(x,W)
    conv=F.pad(old,(1,0)).clone()
    if missing_conv:conv.zero_()
    raw=ref['torch_causal_conv1d_update'](qkv.T.unsqueeze(0),conv,w['conv1d.weight'].squeeze(1))
    q,k,v=raw.transpose(1,2).split([2048,2048,4096],-1)
    def heads(z):return z.reshape(1,T,-1,128).repeat_interleave(2,dim=2).contiguous()
    z=F.linear(x,w['in_proj_a.weight']).float()
    g=-w['A_log'].float().exp()*F.softplus(z+w['dt_bias'])
    beta=F.linear(x,w['in_proj_b.weight']).sigmoid()
    return (heads(q),heads(k),v.reshape(1,T,32,128),g.unsqueeze(0),beta.unsqueeze(0)),conv[:,:,-3:].contiguous()

def state_only(key,value,logdecay,beta,S,chunk=64):
    """Recurrent state update preserving the order of HF's blocked operator.
    No token-output or Q-dependent attention. Independent CPU implementation.
    """
    length=key.shape[1];m=(-length)%chunk
    k=key*torch.rsqrt((key*key).sum(-1,keepdim=True)+1e-6)
    def block(z):
        u=z.transpose(1,2).contiguous().float()
        u=F.pad(u,(0,0,0,m))
        return u.reshape(1,u.shape[1],-1,chunk,u.shape[-1])
    K=block(k); V=block(value)
    B=block(beta[...,None]);G=block(logdecay[...,None]).squeeze(-1).cumsum(-1)
    # Generate the same triangular dependency weights. The solution uses
    # row-ordered products to keep the floating point schedule unchanged.
    scaled=K*B
    propagator=(G.unsqueeze(-1)-G.unsqueeze(-2)).tril().exp().tril()
    L=(-(scaled@K.transpose(-2,-1))*propagator).tril(diagonal=-1)
    for i in range(1,chunk):
        r=L[...,i,:i].clone()
        L[...,i,:i]=r+(r[...,None]*L[...,:i,:i].clone()).sum(-2)
    L=L+torch.eye(chunk)
    values=L@(V*B)
    carry=L@(scaled*G.exp()[...,None])
    state=S.float()
    for b in range(K.shape[2]):
        coef=G[:,:,b]
        tail=coef[:,:,-1]
        correction=values[:,:,b]-(carry[:,:,b]@state)
        U=(K[:,:,b]*(tail[...,None]-coef).exp()[...,None]).transpose(-2,-1)
        state=state*tail[...,None,None].exp()+U@correction
    return state

def chunk(ref,qkv,S,n=64):
    return ref['torch_chunk_gated_delta_rule'](*qkv,chunk_size=n,initial_state=S,
                                             output_final_state=True,use_qk_l2norm_in_kernel=True)
def serial(ref,qkv,S):
    return ref['torch_recurrent_gated_delta_rule'](*qkv,initial_state=S,
                                             output_final_state=True,use_qk_l2norm_in_kernel=True)
def bit(a,b):
    return torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8))
@torch.inference_mode()
def run(ref,weights,layer,seed,lengths):
    rng=torch.Generator(device='cpu').manual_seed(seed+layer*101)
    def signal(n):
        x=torch.randn(n,2048,generator=rng)
        return (x*torch.rsqrt((x*x).mean(1,keepdim=True)+1e-6)).bfloat16()
    root=signal(79)
    init=torch.zeros((1,32,128,128))
    empty=torch.zeros((1,8192,3),dtype=DT)
    q0,c0=project(ref,weights,root,empty)
    _,s0=chunk(ref,q0,init); assert not bit(s0,init)
    data=[]
    for T in lengths:
        sent=signal(T);probe=signal(1)
        source,conv=project(ref,weights,sent,c0)
        _,expected=chunk(ref,source,s0)
        nextq,_=project(ref,weights,probe,conv)
        read,next_s=serial(ref,nextq,expected)
        dest=serialize(sent)
        regenerated,present=project(ref,weights,dest,serialize(c0))
        assert bit(conv,present) and all(bit(x,y) for x,y in zip(source,regenerated))
        def record(name,s,c):
            q,_=project(ref,weights,probe,c)
            o,l=serial(ref,q,s)
            diff=(s-expected).abs()
            assert s.isfinite().all() and c.isfinite().all() and o.isfinite().all()
            data.append(dict(layer=layer,seed=seed,tokens=T,case=name,conv_equal=bit(c,conv),matrix_equal=bit(s,expected),
                    state_equal=bit(c,conv) and bit(s,expected),read_equal=bit(o,read),next_equal=bit(l,next_s),
                    state_neq=int((s!=expected).sum()),state_max=float(diff.max()),read_neq=int((read!=o).sum()),
                    read_max=float((read.float()-o.float()).abs().max()),hidden_B=dest.numel()*dest.element_size(),
                    full_B=expected.numel()*4+conv.numel()*2))
        _,ctrl=chunk(ref,regenerated,serialize(s0))
        record('same_full',ctrl,present)
        same=state_only(*regenerated[1:],serialize(s0))
        record('same_state',same,present)
        kv,tail=project(ref,weights,dest,serialize(c0),tiny=True)
        record('trim_q',state_only(*kv[1:],s0),tail)
        _,small=chunk(ref,regenerated,s0,32)
        record('retile32',small,present)
        _,token=serial(ref,regenerated,s0)
        record('stepwise',token,present)
        partial,partial_conv=project(ref,weights,dest,c0,missing_conv=True)
        record('missing_conv',state_only(*partial[1:],s0),partial_conv)
        record('missing_recurrent',state_only(*regenerated[1:],init),present)
    return data

def main():
    scratch,out=map(Path,sys.argv[1:3])
    ref=reference(scratch);logs=[]
    test='--test' in sys.argv
    lengths=[1,3,7,17,31,63,64,65,127,129,257,511,512,513]
    for layer in (LAYERS[:1] if test else LAYERS):
        w=load_weights(scratch,out,layer)
        for seed in ([7401] if test else [7401,37149,108111]):
            logs+=run(ref,w,layer,seed,([1,17,65] if test else lengths))
            print('layer',layer,seed,len(logs),flush=True)
    tb=pd.DataFrame(logs)
    report=tb.groupby('case',sort=True).agg(n=('tokens','size'),matrix=('matrix_equal','sum'),conv=('conv_equal','sum'),
                   state=('state_equal','sum'),probe=('read_equal','sum'),next_state=('next_equal','sum'),
                   med_diff=('state_neq','median'),worst_abs=('state_max','max'),worst_read=('read_max','max')).reset_index()
    print(report.to_string(index=False),flush=True)
    if not test:
        write(tb,out,'gdn_trials')
        write(report,out,'gdn_check')
    assert tb[tb.case=='same_full'].state_equal.all()
if __name__=='__main__':main()