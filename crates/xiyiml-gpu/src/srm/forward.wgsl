@group(0) @binding(1) var<storage,read> x:array<f32>;
@group(0) @binding(2) var<storage,read> prior:array<f32>;
@group(0) @binding(3) var<storage,read> eps:array<f32>;
@group(0) @binding(4) var<storage,read> eta:array<f32>;
@group(0) @binding(5) var<storage,read> theta:array<f32>;
@group(0) @binding(6) var<storage,read_write> out:array<f32>;
@group(0) @binding(7) var<storage,read_write> state:array<f32>;
@group(0) @binding(8) var<storage,read_write> events:array<Event>;

fn old(row:u32,i:u32)->f32{
    if p.initial==0u{return 0.;}
    return prior[row*p.width+i];
}

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) g:vec3u){
    let i=g.x+g.y*65535u*128u;
    if i>=p.width{return;}
    let bound=max(p.refractory,p.rows-1u);
    var age=bound;
    if p.initial!=0u{age=bitcast<u32>(old(age_index(),i));}
    var voltage=0.;
    var count=0u;
    let w=p.width;
    let history=y0()*w+i;
    for(var k=0u;k<lags();k++){state[history+k*w]=old(y0()+k,i);}
    for(var t=0u;t<p.steps;t++){
        let row=min(age,p.rows-1u)*p.taps;
        let j=t*w+i;
        var response=eps[row]*x[j];
        for(var k=1u;k<p.taps;k++){
            var a=0.;
            if k<=t {a=x[j-k*w];}
            else {a=old(k-t-1u,i);}
            response+=eps[row+k]*a;
        }
        var feedback=0.;
        var adaptive=0.;
        for(var k=0u;k<lags();k++){
            let s=state[history+k*w];
            if k<p.eta{feedback+=s*eta[k];}
            if k<p.theta{adaptive+=s*theta[k];}
        }
        voltage=response+p.resting+feedback;
        let z=voltage-(p.threshold+adaptive);
        let allowed=age>=p.refractory;
        let fired=allowed && z>=0.;
        let spike=select(0.,1.,fired);
        if p.track!=0u {
            events[j]=Event(row,select(0.,surrogate_slope(z),allowed));
        }
        if p.rate!=0u && p.track==0u {count+=select(0u,1u,fired);}
        else {out[j]=spike;}
        if fired{age=0u;}else if age<bound{age++;}
        for(var k=lags()-1u;k>0u;k--){state[history+k*w]=state[history+(k-1u)*w];}
        state[history]=spike;
    }
    if p.rate!=0u && p.track==0u {out[i]=f32(count)/f32(p.steps);}
    for(var k=0u;k<y0();k++){
        if k<p.steps{state[k*w+i]=x[(p.steps-1u-k)*w+i];}
        else{state[k*w+i]=old(k-p.steps,i);}
    }
    state[age_index()*w+i]=bitcast<f32>(age);
    state[(age_index()+1u)*w+i]=voltage;
}
