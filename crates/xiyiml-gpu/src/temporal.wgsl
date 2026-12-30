struct Params {
    kind:u32, stage:u32, count:u32, steps:u32,
    stride:u32, width:u32, window:u32, learn:u32,
    value:f32, surrogate:u32, alpha:f32, channels:u32,
    area:u32, beta:f32, terms:u32, shared_w:u32,
    factor:f32, rate:u32, rows:u32, param_count:u32,
}
@group(0) @binding(0) var<uniform> p:Params;
@group(0) @binding(1) var<storage,read> x:array<f32>;
@group(0) @binding(2) var<storage,read> seed:array<f32>;
@group(0) @binding(3) var<storage,read_write> dst:array<f32>;
@group(0) @binding(4) var<storage,read_write> partial:array<f32>;
@group(0) @binding(5) var<storage,read> w:array<f32>;
@group(0) @binding(6) var<storage,read> b:array<f32>;
@group(0) @binding(7) var<storage,read> y:array<f32>;

fn offset(lane:u32,t:u32) -> u32 {
    return ((lane/p.stride)*p.steps+t)*p.stride+lane%p.stride;
}

// Synapse and NeuNorm use rows for boundary flags and param_count for
// the number of boundary words before the per-lane parameter gradients.
fn previous(lane:u32) -> f32 {
    if (p.rows & 2u)!=0u {return b[lane];}
    return 0.0;
}
fn save_state(lane:u32,t:u32,v:f32) {
    if (p.rows & 8u)!=0u {partial[t*p.count+lane]=v;}
    else if (p.rows & 1u)!=0u && t+1u==p.steps {partial[lane]=v;}
}
fn state_seed(lane:u32,t:u32) -> f32 {
    if (p.rows & 4u)!=0u {
        if (p.rows & 8u)!=0u {return partial[t*p.count+lane];}
        if t+1u==p.steps {return partial[lane];}
    }
    return 0.0;
}
fn synapse(lane:u32) {
    var r=p.value;
    if p.learn!=0u { r=1.0/(1.0+exp(-w[0])); }
    var v=previous(lane);
    if p.stage==0u {
        for(var t=0u;t<p.steps;t++) {
            let i=offset(lane,t);
            v=v-(1.0-x[i])*v*r+x[i];
            dst[i]=v;
            save_state(lane,t,v);
        }
        return;
    }
    var dr=0.0;
    v=0.0;
    for(var t=p.steps;t>0u;t--) {
        let i=offset(lane,t-1u);
        var prev=previous(lane);
        if t>1u { prev=y[i-p.stride]; }
        let gate=1.0-x[i];
        let dv=seed[i]+v+state_seed(lane,t-1u);
        dst[i]=dv+dv*r*prev;
        dr-=dv*(gate*prev);
        v=dv-dv*r*gate;
    }
    if (p.rows & 1u)!=0u { partial[lane]=v; }
    if p.learn!=0u { partial[p.param_count+lane]=dr*r*(1.0-r); }
}

fn norm(lane:u32) {
    let base=(lane/p.area)*p.channels*p.area+lane%p.area;
    let pixel=lane%p.area;
    let channel_step=select(p.area,0u,p.shared_w==1u);
    var v=previous(lane);
    for(var t=0u;t<p.steps;t++) {
        var sum=0.0;
        for(var c=0u;c<p.channels;c++) { sum+=x[offset(base+c*p.area,t)]; }
        v=v*p.value+sum*p.factor;
        if p.stage==0u {
            save_state(lane,t,v);
            for(var c=0u;c<p.channels;c++) {
                let i=offset(base+c*p.area,t);
                dst[i]=select(x[i],0.0,p.learn!=0u)-v*w[pixel+c*channel_step];
            }
        } else {
            // Reuse the first channel of dx for the forward trace before its reverse visit.
            dst[offset(base,t)]=v;
        }
    }
    if p.stage==0u { return; }
    var carry=0.0;
    for(var t=p.steps;t>0u;t--) {
        let trace=dst[offset(base,t-1u)];
        var dv=carry+state_seed(lane,t-1u);
        for(var c=0u;c<p.channels;c++) {
            let f=c*p.area;
            let dy=seed[offset(base+f,t-1u)];
            dv-=dy*w[pixel+c*channel_step];
            let j=p.param_count+base+f;
            if t==p.steps { partial[j]=0.0; }
            partial[j]-=dy*trace;
        }
        for(var c=0u;c<p.channels;c++) {
            let i=offset(base+c*p.area,t-1u);
            dst[i]=select(seed[i],0.0,p.learn!=0u)+dv*p.factor;
        }
        carry=dv*p.value;
    }
    if (p.rows & 1u)!=0u { partial[lane]=carry; }
}

fn mask(r:u32,c:u32)->f32 {
    return select(p.value,1.0,c<=r && r-c<p.window);
}

fn project(i:u32) {
    let t=(i/p.stride)%p.steps;
    let base=i-t*p.stride;
    var sum=0.0;
    if p.stage==2u {
        if p.kind==5u {
            for(var lag=0u;lag<min(p.window,p.steps-t);lag++) {
                sum+=seed[i+lag*p.stride]*w[p.window-1u-lag];
            }
        } else {
            for(var r=0u;r<p.steps;r++) {
                sum+=seed[base+r*p.stride]*(w[r*p.rows+t]*mask(r,t));
            }
        }
        dst[i]=sum;
        return;
    }
    if p.kind==5u {
        for(var lag=0u;lag<min(p.window,t+1u);lag++) {
            sum+=x[i-lag*p.stride]*w[p.window-1u-lag];
        }
        if p.learn==0u {sum+=b[0];}
    } else {
        for(var c=0u;c<p.steps;c++) {
            sum+=x[base+c*p.stride]*(w[t*p.rows+c]*mask(t,c));
        }
        if p.learn==0u {sum+=b[t];}
    }
    if p.stage==3u {
        dst[i]=sum;
    } else if p.stage==0u {
        dst[i]=select(0.0,1.0,sum>=0.0);
    } else {
        var dy=0.0;
        if p.rate==1u {
            let lane=(i/(p.stride*p.steps))*p.stride+i%p.stride;
            dy=seed[lane]/f32(p.steps);
        } else { dy=seed[i]; }
        dst[i]=dy*surrogate_slope(sum);
    }
}

@compute @workgroup_size(128)
fn temporal(@builtin(global_invocation_id) gid:vec3u) {
    let i=gid.x+gid.y*65535u*128u;
    if i>=p.count { return; }
    switch p.kind {
        case 0u: {
            let shift=p.stride*p.window;
            let t=(i/p.stride)%p.steps;
            var v=0.0;
            if p.stage==0u && t>=p.window { v=x[i-shift]; }
            if p.stage!=0u && t+p.window<p.steps { v=seed[i+shift]; }
            dst[i]=v;
        }
        case 1u: {
            let groups=p.width/p.window;
            if p.stage==0u {
                let start=(i/groups)*p.width+(i%groups)*p.window;
                var total=0.0;
                for(var j=0u;j<p.window;j++) { total+=x[start+j]; }
                dst[i]=total/f32(p.window);
            } else {
                let group=(i%p.width)/p.window;
                var v=0.0;
                if group<groups { v=seed[(i/p.width)*groups+group]/f32(p.window); }
                dst[i]=v;
            }
        }
        // Rolling delay lines. x is [history + steps, ..frame]. Each
        // reverse lane sums its own overlapping windows without atomics.
        case 6u: {
            let row=i/p.width;
            if p.stage==0u {
                let t=row/p.window;
                dst[i]=x[(t+1u+row%p.window)*p.width+i%p.width];
            } else {
                var g=x[i];
                if p.rows==0u {
                    if row>=p.steps {g+=seed[i-p.steps*p.width];}
                } else {
                    let begin=max(row,p.window)-p.window;
                    for(var t=begin;t<min(row,p.steps);t++){
                        g+=seed[(t*p.window+row-t-1u)*p.width+i%p.width];
                    }
                }
                dst[i]=g;
            }
        }
        case 2u: { synapse(i); }
        case 3u: { norm(i); }
        default: { project(i); }
    }
}

var<workgroup> sums:array<f32,128>;
@compute @workgroup_size(128)
fn psn_grad(@builtin(workgroup_id) group:vec3u, @builtin(local_invocation_index) local:u32) {
    let j=group.x+group.y*65535u;
    let bias=j>=p.param_count;
    let index=select(j,j-p.param_count,bias);
    let sliding=p.kind==5u;
    let r=select(index/p.rows,index,bias);
    let c=index%p.rows;
    let lag=select(p.window-1u-index,0u,bias);
    let row_count=select(p.steps,1u,!sliding);
    var v=0.0;
    if (!sliding && r<p.steps && (bias || c<p.steps)) || (sliding && lag<p.steps) {
        for(var k=local;k<row_count*p.width;k+=128u) {
            let t=select(r,k/p.width,sliding);
            let lane=k%p.width;
            if sliding && t<lag { continue; }
            let dz=seed[offset(lane,t)];
            if bias { v+=dz; }
            else { v+=dz*x[offset(lane,select(c,t-lag,sliding))]; }
        }
    }
    sums[local]=v;
    for(var step=64u;step>0u;step>>=1u) {
        workgroupBarrier();
        if local<step { sums[local]+=sums[local+step]; }
    }
    if local==0u {
        if bias {
            if index<arrayLength(&partial) { partial[index]=sums[0]; }
        } else {
            dst[index]=sums[0]*select(mask(r,c),1.0,sliding);
        }
    }
}
