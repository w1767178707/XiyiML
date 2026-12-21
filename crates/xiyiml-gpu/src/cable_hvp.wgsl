// Each invocation propagates (value, direction, coordinate, mixed).
// H v uses a separate invocation per (sample, coordinate). J v uses
// one invocation per sample and writes the direction channel directly.
@group(0) @binding(2) var<storage,read> values: array<Io>;
@group(0) @binding(3) var<storage,read> tangent: array<Io>;
@group(0) @binding(4) var<storage,read> seeds: array<Io>;
@group(0) @binding(5) var<storage,read> history: array<Real>;
@group(0) @binding(6) var<storage,read_write> scratch: array<R4>;
@group(0) @binding(7) var<storage,read_write> packed: array<Real>;
@group(0) @binding(8) var<storage,read_write> currents: array<Io>;

var<private> lane: u32;
var<private> basis: u32;
var<private> weights: u32;
var<private> weight_start: u32;
var<private> input_start: u32;
var<private> state_size: u32;
var<private> diag: u32;
var<private> rhs: u32;
var<private> area: u32;
var<private> axial: u32;
var<private> previous: u32;

fn constant(x: Real) -> R4 { return R4(x,0.0,0.0,0.0); }
fn variable(i: u32, k: u32) -> R4 {
    return R4(Real(values[i]),Real(tangent[i]),select(Real(0.0),Real(1.0),k==basis),0.0);
}
fn weight(k: u32) -> R4 { return variable(weight_start+k,state_size+k); }
fn mul(a:R4, b:R4)->R4 {
    return R4(a.x*b.x, a.yz*b.x+a.x*b.yz,
              a.w*b.x+a.y*b.z+a.z*b.y+a.x*b.w);
}
fn unary(x:R4, f:Real, d:Real, dd:Real)->R4 {
    return R4(f,x.yz*d,x.w*d+x.y*x.z*dd);
}
fn inv(x:R4)->R4 {
    let r = 1.0/x.x;
    return unary(x,r,-r*r,2.0*r*r*r);
}
fn exponential(x:R4)->R4 {
    let a = real_exp(x.x);
    return unary(x,a,a,a);
}
fn logistic(x:R4)->R4 {
    let e = real_exp(-abs(x.x));
    let f = select(e,Real(1.0),x.x>=0.0)/(1.0+e);
    let d = f*(1.0-f);
    return unary(x,f,d,d*(1.0-2.0*f));
}
fn rate_ratio(x:R4)->R4 {
    let r = inverse_exprel(x.x);
    var dd: Real;
    if abs(x.x)<EXPREL_LIMIT {
        let z = x.x*x.x;
        dd = 1.0/6.0-z*(1.0/60.0-z/1008.0);
    } else {
        let e = real_exp(x.x);
        dd = -(r.x+2.0*r.y)*e/(e-1.0);
    }
    return unary(x,r.x,r.y,dd);
}
fn relaxation(x:R4,implicit:bool)->R4 {
    if implicit { return mul(x,inv(constant(1.0)+x)); }
    let decay = real_exp(-x.x);
    return unary(x,relax(R3(x.x),R3(decay)).x,decay,-decay);
}
fn gate(v:R4, old:R4, k:u32, j:u32)->R4 {
    var a:R4;
    var b:R4;
    if j==0u {
        a=rate_ratio(-0.1*(v+constant(40.0)));
        b=4.0*exponential((v+constant(65.0))*(-1.0/18.0));
    } else if j==1u {
        a=0.07*exponential((v+constant(65.0))*(-1.0/20.0));
        b=logistic(0.1*(v+constant(35.0)));
    } else {
        a=0.1*rate_ratio(-0.1*(v+constant(55.0)));
        b=0.125*exponential((v+constant(65.0))*(-1.0/80.0));
    }
    let speed=exponential(weight(k+7u+j))*(p.rate_scale*p.dt);
    let q=relaxation(mul(speed,a+b),p.solver!=0u);
    return old+mul(q,mul(a,inv(a+b))-old);
}
fn parent(i:u32)->u32 { return index_of(topology[3u*i]); }
fn shape(i:u32)->R4 { return weight(10u*p.n+p.s+i); }
fn half_r(i:u32)->R4 {
    let r=coefficient(3u*p.n+7u*p.s+i);
    if r==0.0 { return constant(0.0); }
    return exponential(shape(3u*i+1u)-2.0*shape(3u*i))*r;
}
fn geometry(){
    for(var i=0u;i<p.n;i++){
        let k=i*3u;
        var a=constant(coefficient(k+1u));
        var g=constant(coefficient(k+2u));
        if p.geometry!=0u {
            let r=half_r(i);
            a=mul(a,exponential(shape(k)+select(shape(k),shape(k+1u),r.x!=0.0)));
            if parent(i)!=0xffffffffu {
                if r.x!=0.0 { g=1e8*inv(r+half_r(parent(i))); }
                g=mul(g,exponential(shape(k+2u)));
            }
        }
        scratch[area+i]=a;
        scratch[axial+i]=g;
    }
}
fn primal(step:u32,k:u32)->Real {
    return history[(step*state_size+k)*p.batch+lane];
}

// Differentiate the residual at the recorded endpoint. Setting the
// constant term of the RHS to zero solves only for tangent increments.
// The matrix also carries derivatives, including both axial half resistances.
fn assemble(old:u32, next:u32, step:u32) {
    let t=(step-1u)/p.substeps;
    for(var i=0u;i<p.n;i++){
        let k=10u*i;
        let a=old+4u*i;
        let b=next+4u*i;
        let voltage=scratch[select(a,b,p.solver==2u)];
        for(var j=0u;j<3u;j++){
            var h=gate(voltage,scratch[a+1u+j],k,j);
            h.x=primal(step,4u*i+1u+j);
            scratch[b+1u+j]=h;
        }
        let m=scratch[b+1u];
        let h=scratch[b+2u];
        let n=scratch[b+3u];
        let cap=exponential(weight(k+6u))*(p.cap/p.dt);
        let gna=mul(exponential(weight(k))*p.g_na,mul(mul(m,m),mul(m,h)));
        let n2=mul(n,n);
        let gk=mul(exponential(weight(k+1u))*p.g_k,mul(n2,n2));
        let gl=exponential(weight(k+2u))*p.g_leak;
        let u=constant(primal(step,4u*i));
        let current=variable(input_start+(t*p.batch+lane)*p.n+i,state_size+weights+t*p.n+i);
        let flow=current+mul(cap,scratch[a]-u)+mul(gna,weight(k+3u)-u)
            +mul(gk,weight(k+4u)-u)+mul(gl,weight(k+5u)-u);
        scratch[diag+i]=mul(scratch[area+i],cap+gna+gk+gl);
        scratch[rhs+i]=mul(scratch[area+i],flow);
    }
    for(var i=0u;i<p.s;i++){
        let e=3u*p.n+7u*i;
        let pre=index_of(topology[e]);
        let post=index_of(topology[e+1u]);
        let j=4u*p.n+i;
        let voltage=scratch[select(old,next,p.solver==2u)+4u*pre];
        let a=logistic((voltage-constant(coefficient(e+4u)))*coefficient(e+5u));
        var q=constant(coefficient(e+6u));
        if p.geometry!=0u {
            let ratio=exponential(-shape(3u*p.n+i))*coefficient(4u*p.n+7u*p.s+i);
            q=relaxation(ratio,p.solver==2u);
        }
        let prev=scratch[old+j];
        var opened=prev+mul(q,a-prev);
        opened.x=primal(step,j);
        scratch[next+j]=opened;
        let g=mul(mul(opened,scratch[area+post]),exponential(weight(10u*p.n+i)))*coefficient(e+2u);
        scratch[diag+post]+=g;
        scratch[rhs+post]+=g*(coefficient(e+3u)-primal(step,4u*post));
    }
    for(var i=0u;i<p.n;i++){
        let j=parent(i);
        if j!=0xffffffffu {
            let flux=scratch[axial+i]*(primal(step,4u*j)-primal(step,4u*i));
            scratch[rhs+i]+=flux;
            scratch[rhs+j]-=flux;
        }
    }
}
fn hines(){
    for(var count=p.n;count>0u;count--){
        let i=count-1u;
        let j=parent(i);
        let d=scratch[diag+i];
        var b=scratch[rhs+i];
        b.x=0.0;
        if j==0xffffffffu {
            scratch[rhs+i]=mul(b,inv(d));
        } else {
            let g=scratch[axial+i];
            let z=inv(d+g);
            let f=mul(g,z);
            scratch[diag+j]+=mul(f,d);
            scratch[rhs+j]+=mul(f,b);
            scratch[diag+i]=f;
            scratch[rhs+i]=mul(b,z);
        }
    }
    for(var i=0u;i<p.n;i++){
        let j=parent(i);
        if j!=0xffffffffu { scratch[rhs+i]+=mul(scratch[diag+i],scratch[rhs+j]); }
    }
}
fn advance(old:u32,next:u32,step:u32)->bool {
    for(var i=0u;i<p.n;i++){
        let v=primal(step,4u*i);
        // Reject a failed forward solve before the voltage is converted
        // to a threshold crossing or the residual's value is zeroed.
        if !finite(v) {return false;}
        scratch[next+4u*i]=constant(v);
    }
    var omega:Real=1.0;
    var residual:Real=0.0;
    for(var iteration=0u;iteration<p.iterations;iteration++){
        assemble(old,next,step);
        hines();
        var change:Real=0.0;
        var cross:Real=0.0;
        var norm2:Real=0.0;
        for(var i=0u;i<p.n;i++){
            let j=next+4u*i;
            let r=scratch[rhs+i].yzw-scratch[j].yzw;
            let scale=1.0+abs(scratch[rhs+i].yzw);
            let rel=abs(r)/scale;
            if !(finite(rel.x)&&finite(rel.y)&&finite(rel.z)){return false;}
            change=max(change,max(rel.x,max(rel.y,rel.z)));
            if iteration!=0u {
                let before=scratch[previous+i].yzw;
                let delta=r-before;
                cross+=dot(before,delta);
                norm2+=dot(delta,delta);
            }
            scratch[previous+i]=R4(0.0,r);
        }
        let done=p.solver!=2u || change<=Real(p.tolerance);
        omega=damping(omega,residual,change,cross,norm2);
        residual=change;
        for(var i=0u;i<p.n;i++){
            let j=next+4u*i;
            let relaxed=scratch[j]+omega*scratch[previous+i];
            let raw=constant(primal(step,4u*i))+scratch[rhs+i];
            scratch[j]=select(relaxed,raw,done || omega==1.0);
        }
        if done {return true;}
    }
    return false;
}

// Hard crossing in the primal, smooth ATan derivatives for both ends.
// The product also contributes the mixed derivative of the two factors.
fn spike(v:R4)->R4 {
    let k=p.alpha*1.5707963267948966;
    let z=k*(v.x-p.threshold);
    let r=1.0/(1.0+z*z);
    return unary(v,select(Real(0.0),Real(1.0),v.x>=p.threshold),
                 0.5*p.alpha*r,-p.alpha*k*z*r*r);
}

@compute @workgroup_size(64)
fn hvp(@builtin(global_invocation_id) gid:vec3u) {
    let local=gid.x+gid.y*65535u*64u;
    let job=p.reserved+local;
    let width=max(1u,p.flags>>2u);
    weights=10u*p.n+p.s+select(0u,3u*p.n+p.s,p.geometry!=0u);
    input_start=width*(weights+3u*((p.readout>>1u)&1u));
    state_size=4u*p.n+p.s;
    let jvp=(p.readout&4u)!=0u;
    let columns=select(state_size+weights+p.steps*p.n,1u,jvp);
    let spikes=(p.readout&1u)!=0u;
    let stride=2u*state_size+(5u+(p.readout&1u))*p.n;
    if job>=columns*p.batch || local>=arrayLength(&scratch)/stride {return;}
    lane=job/columns;
    // A JVP has no coordinate seed. Only the y channel is required.
    basis=select(job%columns,0xffffffffu,jvp);
    weight_start=(lane%width)*weights;
    let input_len=p.steps*p.batch*p.n;
    var old=local*stride;
    var next=old+state_size;
    diag=next+state_size;
    rhs=diag+p.n;
    area=rhs+p.n;
    axial=area+p.n;
    previous=axial+p.n;
    geometry();
    for(var i=0u;i<state_size;i++){
        let direction=Real(tangent[input_start+input_len+lane*state_size+i]);
        scratch[old+i]=R4(primal(0u,i),direction,select(Real(0.0),Real(1.0),basis==i),0.0);
    }
    var sum: Real=0.0;
    let counts=previous+p.n;
    for(var t=0u;t<p.steps;t++){
        if spikes { for(var i=0u;i<p.n;i++){scratch[counts+i]=R4(0.0);} }
        for(var sub=0u;sub<p.substeps;sub++){
            if !advance(old,next,t*p.substeps+sub+1u) {sum=nan_value(); break;}
            if spikes {
                for(var i=0u;i<p.n;i++){
                    let before=spike(scratch[old+4u*i]);
                    let after=spike(scratch[next+4u*i]);
                    scratch[counts+i]+=mul(constant(1.0)-before,after);
                }
            }
            let temp=old;
            old=next;
            next=temp;
        }
        if !finite(sum){break;}
        for(var i=0u;i<p.n;i++){
            let slot=(t*p.batch+lane)*p.n+i;
            let v=scratch[select(old+4u*i,counts+i,spikes)];
            if jvp {
                if !finite(v.x) || !finite(v.y) {sum=nan_value(); break;}
                currents[slot]=Io(v.y);
                continue;
            }
            let seed=Real(seeds[slot]);
            if (p.flags&2u)!=0u {
                sum+=2.0*((v.x-seed)*v.w+v.y*v.z)/Real(input_len);
            } else {sum+=seed*v.w;}
        }
    }
    if jvp {
        if !finite(sum) {
            // A failed solve invalidates the entire trajectory, including
            // any earlier frames emitted before the failure.
            for(var t=0u;t<p.steps;t++){
                for(var i=0u;i<p.n;i++){
                    currents[(t*p.batch+lane)*p.n+i]=Io(nan_value());
                }
            }
        }
        return;
    }
    if (p.flags&1u)!=0u {
        for(var i=0u;i<state_size;i++){
            sum+=Real(seeds[input_len+lane*state_size+i])*scratch[old+i].w;
        }
    }
    if basis<state_size+weights {
        packed[lane*(state_size+weights)+basis]=sum;
    } else {
        let index=basis-state_size-weights;
        currents[(index/p.n*p.batch+lane)*p.n+index%p.n]=Io(sum);
    }
}
