// op = max, min, first-max, first-min, var, deviation, logsumexp,
//      cumsum, cumprod, logcumsumexp. Mode = value, JVP, VJP, d(J^T g).
struct Params { rows:u32,width:u32,stride:u32,op:u32,mode:u32,denom:u32 }
@group(0) @binding(0) var<uniform> p:Params;
@group(0) @binding(1) var<storage,read> x:array<f64>;
@group(0) @binding(2) var<storage,read_write> dst:array<f64>;
@group(0) @binding(3) var<storage,read> dx:array<f64>;
@group(0) @binding(4) var<storage,read> g:array<f64>;
@group(0) @binding(5) var<storage,read_write> prefix:array<R2>;

@compute @workgroup_size(64)
fn reduce64(@builtin(global_invocation_id) id:vec3u){
    let row=id.x+65535u*64u*id.y;
    if row>=p.rows {return;}
    let s=p.stride;
    let n=p.width;
    let start=row/s*n*s+row%s;
    if p.op<=3u {
        let least=p.op%2u==1u;
        var first=start;
        var count=1u;
        var tangent=dx[start];
        for(var j=1u;j<n;j++){
            let i=start+j*s;
            if select((x[i]>x[first]),(x[i]<x[first]),least) || (isnan64(x[i]) && !isnan64(x[first])) {
                first=i;
                count=1u;
                tangent=dx[i];
            }else if p.op<2u && x[i]==x[first] {
                count++;
                tangent+=dx[i];
            }
        }
        if p.mode<2u {dst[row]=select(x[first],tangent/f64(count),p.mode==1u);return;}
        for(var j=0u;j<n;j++){
            let i=start+j*s;
            let take=select(x[i]==x[first],i==first,p.op>=2u);
            dst[i]=select(0.0,g[row]/f64(count),take && p.mode==2u);
        }
        return;
    }
    if p.op==6u {
        var peak=x[start];
        for(var j=1u;j<n;j++){peak=max(peak,x[start+j*s]);}
        let shift=select(0.0,peak,real_finite(peak));
        var z=f64(0.0);
        var dz=f64(0.0);
        for(var j=0u;j<n;j++){
            let i=start+j*s;
            let w=real_exp(x[i]-shift);
            z+=w;
            dz+=dx[i]*w;
        }
        if p.mode<2u {dst[row]=select(shift+log64(z),dz/z,p.mode==1u);return;}
        for(var j=0u;j<n;j++){
            let i=start+j*s;
            dst[i]=g[row]*real_exp(x[i]-shift)/z*select(1.0,dx[i]-dz/z,p.mode==3u);
        }
        return;
    }
    var mean=R2(0.0);
    for(var j=0u;j<n;j++){
        let i=start+j*s;
        mean+=R2(x[i],dx[i]);
    }
    mean/=f64(n);
    var mom=R2(0.0);
    for(var j=0u;j<n;j++){
        let i=start+j*s;
        let v=R2(x[i],dx[i])-mean;
        mom+=v.x*v;
    }
    let denom=f64(p.denom);
    let variance=mom.x/denom;
    let deviation=sqrt(variance);
    let is_std=p.op==5u;
    let k=select(2.0/denom,1.0/(denom*deviation),is_std);
    let flat=is_std && deviation==0.0;
    let tangent=select(k*mom.y,0.0,flat);
    if p.mode<2u {dst[row]=select(select(variance,deviation,is_std),tangent,p.mode==1u);return;}
    for(var j=0u;j<n;j++){
        let i=start+j*s;
        let v=R2(x[i],dx[i])-mean;
        let d=v.y-select(0.0,v.x*tangent/deviation,is_std);
        dst[i]=select(g[row]*k*select(v.x,d,p.mode==3u),0.0,flat);
    }
}

@compute @workgroup_size(64)
fn scan64(@builtin(global_invocation_id) id:vec3u){
    let row=id.x+65535u*64u*id.y;
    if row>=p.rows {return;}
    let s=p.stride;
    let n=p.width;
    let start=row/s*n*s+row%s;
    let prod=p.op==8u;
    let logadd=p.op==9u;
    var state=R2(f64(prod),0.0);
    if p.mode<2u || p.op!=7u {
        for(var j=0u;j<n;j++){
            let i=start+j*s;
            let t=R2(x[i],dx[i]);
            if prod {
                if p.mode>=2u {prefix[i]=state;}
                state=R2(state.x*t.x,state.y*t.x+state.x*t.y);
            }else if logadd {
                if j==0u {state=t;}
                else {
                    let a=logistic64(t.x-state.x);
                    let b=logistic64(state.x-t.x);
                    state=R2(logadd64(t.x,state.x,1.0),a*t.y+b*state.y);
                }
                if p.mode>=2u {prefix[i]=state;}
            }else{state+=t;}
            if p.mode<2u {dst[i]=state[p.mode];}
        }
    }
    if p.mode<2u {return;}
    var adj=R2(0.0);
    for(var j=n;j>0u;j--){
        let i=start+(j-1u)*s;
        adj.x+=g[i];
        var value=adj;
        if prod {
            let v=prefix[i];
            value=adj*v.x+R2(0.0,adj.x*v.y);
            adj=adj*x[i]+R2(0.0,adj.x*dx[i]);
        }else if logadd && j>1u {
            let left=prefix[i-s];
            let a=logistic64(x[i]-left.x);
            let b=logistic64(left.x-x[i]);
            let partial=R2(0.0,adj.x*a*b*(dx[i]-left.y));
            value=adj*a+partial;
            adj=adj*b-partial;
        }
        dst[i]=value[p.mode-2u];
    }
}
