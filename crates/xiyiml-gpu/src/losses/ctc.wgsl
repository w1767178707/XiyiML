struct Params {
    time:u32, batch:u32, classes:u32, states:u32,
    zero_inf:u32, mean:u32, factor:Real,
}
@group(0) @binding(0) var<uniform> p:Params;
@group(0) @binding(1) var<storage,read> logp:array<Real>;
@group(0) @binding(2) var<storage,read> plan:array<u32>;
@group(0) @binding(3) var<storage,read_write> values:array<Real>;
@group(0) @binding(4) var<storage,read_write> grad:array<Real>;
@group(0) @binding(5) var<storage,read_write> work:array<Real>;

fn logadd(a:Real,b:Real)->Real {
    let inf=Real(bitcast<f32>(0xff800000u));
    if a==inf {return b;}
    if b==inf {return a;}
    return max(a,b)+loss_log1p(loss_exp(-abs(a-b)));
}

// Each sample occupies one workgroup. Lanes evaluate the lattice states in
// parallel. All lanes reach the barriers, including those in padded frames.
@compute @workgroup_size(128)
fn loss(@builtin(workgroup_id) id:vec3u,@builtin(local_invocation_index) lane:u32){
    let b=id.x+65535u*id.y;
    if b>=p.batch {return;}
    let neg_inf=Real(bitcast<f32>(0xff800000u));
    let nan=Real(bitcast<f32>(0x7fc00000u));
    let base=b*(2u+3u*p.states);
    let length=plan[base];
    let labels=plan[base+1u];
    let count=2u*labels+1u;
    let seq=base+2u;
    let first=b*(p.time+2u)*p.states;
    let beta=first+p.time*p.states;
    for(var t=0u;t<p.time;t++){
        if t<length {
            let row=first+t*p.states;
            let x=(t*p.batch+b)*p.classes;
            for(var s=lane;s<count;s+=128u){
                let c=plan[seq+s];
                var score=neg_inf;
                if t==0u {
                    if s<2u {score=0.0;}
                } else {
                    let prev=row-p.states+s;
                    score=work[prev];
                    if s>0u {score=logadd(score,work[prev-1u]);}
                    if s>1u && plan[seq+s-2u]!=c {score=logadd(score,work[prev-2u]);}
                }
                work[row+s]=score+logp[x+c];
            }
        }
        storageBarrier();
    }
    var total=neg_inf;
    if length>0u {
        let last=first+(length-1u)*p.states+count-1u;
        total=work[last];
        if count>1u {total=logadd(total,work[last-1u]);}
    } else if labels==0u {total=0.0;}
    let impossible=total==neg_inf;
    let normalizer=select(1.0,1.0/Real(max(1u,labels)),p.mean!=0u);
    let factor=normalizer*p.factor;
    if lane==0u {
        if impossible {values[b]=select(-neg_inf,0.0,p.zero_inf!=0u);}
        else {values[b]=-total*normalizer;}
    }
    for(var step=0u;step<p.time;step++){
        let t=p.time-1u-step;
        let x=(t*p.batch+b)*p.classes;
        let row=beta+(t%2u)*p.states;
        for(var c=lane;c<p.classes;c+=128u){
            var g:Real=0.0;
            if t<length {
                g=loss_exp(logp[x+c])*factor;
                if impossible {g=select(nan,0.0,p.zero_inf!=0u);}
            }
            grad[x+c]=g;
        }
        if t<length && !impossible {
            for(var s=lane;s<count;s+=128u){
                var score=neg_inf;
                if t+1u==length {
                    if s+2u>=count {score=0.0;}
                }else{
                    let next=beta+((t+1u)%2u)*p.states+s;
                    let y=x+p.batch*p.classes;
                    score=work[next]+logp[y+plan[seq+s]];
                    if s+1u<count {
                        score=logadd(score,work[next+1u]+logp[y+plan[seq+s+1u]]);
                    }
                    if s+2u<count && plan[seq+s+2u]!=plan[seq+s] {
                        score=logadd(score,work[next+2u]+logp[y+plan[seq+s+2u]]);
                    }
                }
                work[row+s]=score;
            }
        }
        storageBarrier();
        if t<length && !impossible {
            let alpha=first+t*p.states;
            for(var s=lane;s<count;s+=128u){
                if plan[seq+2u*p.states+s]==0u {continue;}
                var posterior:Real=0.0;
                for(var k=s;k<count;k=plan[seq+p.states+k]){
                    posterior+=loss_exp(work[alpha+k]+work[row+k]-total);
                }
                grad[x+plan[seq+s]]-=posterior*factor;
            }
        }
        storageBarrier();
    }
}
