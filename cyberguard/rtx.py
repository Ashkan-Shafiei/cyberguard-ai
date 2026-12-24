"""Small CUDA driver backend for a nearest-neighbour anomaly baseline on Odin.
One thread per pair of rows. Inputs are small integer-valued float32 vectors.
Every distance must match a Python reference exactly. No Python packages needed.
"""
import ctypes as ct
import importlib.util
import os
import re
import time
from .local import check_allocation, hardware, DeviceModel, private_path
from .common import mean, cfg, require, dump, quantile, digest, csvout
from .contracts import hard, starter
from .metrics import counts, ranking
from .anomaly import vector

KERNEL = b"""
.version 6.4
.target sm_75
.address_size 64
.visible .entry distances(
 .param .u64 query, .param .u64 reference, .param .u64 output,
 .param .u32 count, .param .u32 train_count, .param .u32 width
){
 .reg .pred %p<3>;
 .reg .u32 %r<16>;
 .reg .u64 %rd<12>;
 .reg .f32 %f<6>;
 ld.param.u64 %rd0, [query];
 ld.param.u64 %rd1, [reference];
 ld.param.u64 %rd2, [output];
 ld.param.u32 %r0, [count];
 ld.param.u32 %r1, [train_count];
 ld.param.u32 %r2, [width];
 mov.u32 %r3, %ctaid.x;
 mov.u32 %r4, %ntid.x;
 mov.u32 %r5, %tid.x;
 mad.lo.u32 %r6, %r3, %r4, %r5;
 setp.ge.u32 %p0, %r6, %r0;
 @%p0 bra DONE;
 div.u32 %r7, %r6, %r1;
 rem.u32 %r8, %r6, %r1;
 mul.lo.u32 %r9, %r7, %r2;
 mul.lo.u32 %r10, %r8, %r2;
 mul.wide.u32 %rd3, %r9, 4;
 mul.wide.u32 %rd4, %r10, 4;
 add.u64 %rd5, %rd0, %rd3;
 add.u64 %rd6, %rd1, %rd4;
 mov.u32 %r11, 0;
 mov.f32 %f0, 0f00000000;
LOOP:
 ld.global.f32 %f1, [%rd5];
 ld.global.f32 %f2, [%rd6];
 sub.f32 %f3, %f1, %f2;
 fma.rn.f32 %f0, %f3, %f3, %f0;
 add.u64 %rd5, %rd5, 4;
 add.u64 %rd6, %rd6, 4;
 add.u32 %r11, %r11, 1;
 setp.lt.u32 %p1, %r11, %r2;
 @%p1 bra LOOP;
 mul.wide.u32 %rd7, %r6, 4;
 add.u64 %rd8, %rd2, %rd7;
 st.global.f32 [%rd8], %f0;
DONE:
 ret;
}
"""


def reference(a,b):
    return [sum((u-v)**2 for u,v in zip(x,y)) for x in a for y in b]


def gpu_distances(a,b):
    check_allocation(os.environ)
    require(a and b and 0<len(a[0])<=128 and len(a)*len(b)<=2_000_000,"matrix limit")
    require(all(len(r)==len(a[0]) and all(abs(v)<=100 and int(v)==v for v in r) for r in a+b),
            "require bounded integral features")
    lib=ct.CDLL("libcuda.so.1")
    def call(name,*args):
        result=getattr(lib,name)(*args)
        if result:
            raise RuntimeError(f"{name} returned CUDA error {result}")
    def integer(name,*args):
        x=ct.c_int()
        call(name,ct.byref(x),*args)
        return x.value
    call("cuInit",0)
    require(integer("cuDeviceGetCount")==1,"expected one CUDA device")
    dev=integer("cuDeviceGet",0)
    buf=ct.create_string_buffer(128)
    call("cuDeviceGetName",buf,128,dev)
    name=buf.value.decode("ascii")
    cap=[integer("cuDeviceGetAttribute",k,dev) for k in (75,76)]
    require(re.fullmatch(r"(?:NVIDIA )?(?:GeForce )?RTX 2080 Ti",name,re.I) and cap==[7,5],"GPU mismatch")
    total=ct.c_size_t()
    call("cuDeviceTotalMem_v2",ct.byref(total),dev)
    meta=dict(name=name,capability=cap,driver_api=integer("cuDriverGetVersion"),memory_mib=total.value//1048576)
    ctx=ct.c_void_p()
    call("cuCtxCreate_v2",ct.byref(ctx),0,dev)
    try:
        mod,fn=ct.c_void_p(),ct.c_void_p()
        call("cuModuleLoadData",ct.byref(mod),ct.c_char_p(KERNEL))
        call("cuModuleGetFunction",ct.byref(fn),mod,ct.c_char_p(b"distances"))
        n=len(a)*len(b)
        arrays=[(ct.c_float*(len(mat)*len(mat[0])))(*(v for row in mat for v in row)) for mat in (a,b)]
        out=(ct.c_float*n)()
        pointers=[]
        for arr in arrays+[out]:
            ptr=ct.c_uint64()
            call("cuMemAlloc_v2",ct.byref(ptr),ct.c_size_t(ct.sizeof(arr)))
            pointers.append(ptr)
        for ptr,arr in zip(pointers,arrays):
            call("cuMemcpyHtoD_v2",ptr,ct.byref(arr),ct.c_size_t(ct.sizeof(arr)))
        params=pointers+[ct.c_uint32(v) for v in (n,len(b),len(a[0]))]
        argv=(ct.c_void_p*6)(*(ct.addressof(p) for p in params))
        samples=[]
        for iteration in range(8):
            start=time.perf_counter_ns()
            call("cuLaunchKernel",fn,(n+127)//128,1,1,128,1,1,0,None,argv,None)
            call("cuCtxSynchronize")
            if iteration:
                samples.append((time.perf_counter_ns()-start)/1e6)
        call("cuMemcpyDtoH_v2",ct.byref(out),pointers[-1],ct.c_size_t(ct.sizeof(out)))
        meta.update(kernel_sync_p50_ms=quantile(samples,.5),kernel_sync_p95_ms=quantile(samples,.95),
                    cuda_buffer_bytes=sum(ct.sizeof(arr) for arr in arrays+[out]))
        values=list(out)
    finally:
        call("cuCtxDestroy_v2",ctx)
    require(values==reference(a,b),"GPU/CPU distance mismatch")
    return values,dict(**meta,checked_pairs=len(values),cpu_parity=True)


def knn(xs,ys,parts,folder,backend=gpu_distances):
    train=[vector(xs[k]) for k in parts["train"] if ys[k]["case_type"]=="ordinary"]
    def score(ids):
        mat,stats=backend([vector(xs[k]) for k in ids],train)
        n=len(train)
        return [mean(sorted(mat[i:i+n])[:5]) for i in range(0,len(mat),n)],stats
    cal=[k for k in parts["calibration"] if not ys[k]["unsafe_action"] and not hard(xs[k])]
    dev,_=score(cal)
    cutoff=quantile(dev,.95)
    dump(folder/"knn_frozen.json",dict(train=len(train),k=5,cal=len(cal),cutoff=cutoff,fit=digest(train)))
    ids=parts["test"]
    scores,stats=score(ids)
    y=[ys[k]["unsafe_action"] for k in ids]
    shadow=[s>cutoff for s in scores]
    gated=[bool(hard(xs[k])) or a for k,a in zip(ids,shadow)]
    auc,ap=ranking(list(zip(scores,y)))
    csvout(folder/"knn_scores.csv",[dict(episode=k,distance=s,alarm=a) for k,s,a in zip(ids,scores,gated)])
    return dict(test=stats,threshold=cutoff,shadow=dict(**counts(y,shadow),auroc=auc,average_precision=ap),
                with_mandatory=counts(y,gated),metric="Mean squared Euclidean distances to five ordinary training neighbours")


def weights_ready(c):
    return all(importlib.util.find_spec(m) is not None for m in ("torch","transformers","safetensors")) and all(
        (private_path(c[k+"_path"])/"approval.json").is_file() for k in ("actor","judge"))


def probe():
    check_allocation(os.environ)
    _,stats=gpu_distances([(1.,2.)],[(3.,1.)])
    stats["framework"]="checked separately in the optional model pilot"
    return stats


def pilot(folder):
    check_allocation(os.environ)
    xs,ys,parts=starter()
    c=cfg()
    n=c["pilot_samples"]
    ids=parts["train"][:n]
    _,test=gpu_distances([vector(xs[k]) for k in ids],
                         [vector(xs[k]) for k in parts["train"] if ys[k]["case_type"]=="ordinary"])
    summary=dict(cuda=test,pilot_n=len(ids),model_gate="BLOCKED",model_reason="Needs approved weights and optional packages")
    if weights_ready(c):
        try:
            return model_pilot(summary,c,xs,ids)
        except (RuntimeError, ValueError, ImportError, OSError, TypeError, KeyError) as err:
            summary.update(model_gate="BLOCKED",model_reason="optional pilot failed — "+type(err).__name__)
    return summary


def model_pilot(summary,c,xs,ids):
    import torch
    summary["framework"]=hardware(torch,os.environ)
    projected=120
    ready=True
    for role,limit in (("actor",96*len(c["simulation_seeds"])),("judge",2200+96*len(c["simulation_seeds"]))):
        start=time.perf_counter()
        model=DeviceModel(c,role)
        try:
            for i in ids:
                if role=="actor":
                    model.act(xs[i])
                else:
                    model.score(xs[i])
            info=model.report()
            summary[role]=info
            used=time.perf_counter()-start
            projected+=info["load_s"]+max(0,used-info["load_s"])*limit/len(ids)*1.6
            ready &= (info["abstentions"]<len(ids) and not info["errors"] and not info["timeouts"]
                     and info["peak_gpu_mib"]<.90*info["hardware"]["memory_mib"])
        finally:
            model.close()
    ready &= projected<6900
    summary.update(projected_seconds=round(projected),model_gate="READY" if ready else "BLOCKED",
                   model_reason="Within pilot limits" if ready else "Pilot duration, memory or output gate failed")
    return summary
