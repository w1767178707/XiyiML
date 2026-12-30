// One group owns a complete (possibly strided) row. The first 256
// exponentials stay in registers. Additional lanes spill to the output
// and are read only by the same invocation, never by another lane.
struct RowConfig { rows:u32, width:u32, stride:u32, op:u32 }
@group(0) @binding(0) var<uniform> p:RowConfig;
@group(0) @binding(1) var<storage,read> data:array<Real>;
@group(0) @binding(2) var<storage,read> grad:array<Real>;
@group(0) @binding(3) var<storage,read_write> out:array<Real>;
var<workgroup> partial:array<Real,128>;

fn row_reduce(lane:u32, value:Real, peak:bool) -> Real {
    partial[lane]=value;
    workgroupBarrier();
    for(var offset=64u;offset>0u;offset>>=1u){
        if lane<offset {
            let a=partial[lane];
            let b=partial[lane+offset];
            if peak {partial[lane]=max(a,b);}
            else {partial[lane]=a+b;}
        }
        workgroupBarrier();
    }
    let v=partial[0];
    workgroupBarrier();
    return v;
}

@compute @workgroup_size(128)
fn normalized_row(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) lane:u32) {
    let row=group.x+group.y*65535u;
    if row>=p.rows {return;}
    let start=row/p.stride*p.width*p.stride+row%p.stride;
    let sign=select(Real(1),Real(-1),p.op==20u || p.op==21u || p.op==22u);
    let log_grad=p.op==9u || p.op==22u;
    if p.op==8u || log_grad || p.op==21u {
        var sum=Real(0);
        for(var j=lane;j<p.width;j+=128u) {
            let k=start+j*p.stride;
            sum+=select(grad[k]*data[k],grad[k],log_grad);
        }
        let total=row_reduce(lane,sum,false);
        for(var j=lane;j<p.width;j+=128u) {
            let k=start+j*p.stride;
            if log_grad {out[k]=sign*(grad[k]-real_exp(data[k])*total);}
            else {out[k]=sign*data[k]*(grad[k]-total);}
        }
        return;
    }
    var local_peak=sign*data[start+min(lane,p.width-1u)*p.stride];
    for(var j=lane+128u;j<p.width;j+=128u){
        local_peak=max(local_peak,sign*data[start+j*p.stride]);
    }
    let peak=row_reduce(lane,local_peak,true);
    var a=Real(0);
    var b=Real(0);
    var sum=Real(0);
    for(var j=lane;j<p.width;j+=128u){
        let k=start+j*p.stride;
        let v=sign*data[k]-peak;
        let e=real_exp(v);
        sum+=e;
        let r=select(e,v,p.op==5u);
        if j<128u {a=r;}
        else if j<256u {b=r;}
        else {out[k]=r;}
    }
    let total=row_reduce(lane,sum,false);
    var adjust=Real(0);
    if p.op==5u {adjust=normalizer_log(total);}
    else {adjust=Real(1)/total;}
    for(var j=lane;j<p.width;j+=128u){
        let k=start+j*p.stride;
        var v=a;
        if j>=256u {v=out[k];}
        else if j>=128u {v=b;}
        out[k]=select(v*adjust,v-adjust,p.op==5u);
    }
}
