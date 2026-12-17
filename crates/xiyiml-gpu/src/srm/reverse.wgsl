@group(0) @binding(1) var<storage,read> eps:array<f32>;
@group(0) @binding(2) var<storage,read> eta:array<f32>;
@group(0) @binding(3) var<storage,read> theta:array<f32>;
@group(0) @binding(4) var<storage,read> seed:array<f32>;
@group(0) @binding(5) var<storage,read> terminal:array<f32>;
@group(0) @binding(6) var<storage,read_write> events:array<Event>;
@group(0) @binding(7) var<storage,read_write> dx:array<f32>;
@group(0) @binding(8) var<storage,read_write> di:array<f32>;

fn end(row:u32,i:u32)->f32{
    if p.terminal==0u{return 0.;}
    return terminal[row*p.width+i];
}

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) g:vec3u){
    let i=g.x+g.y*65535u*128u;
    if i>=p.width{return;}
    let w=p.width;
    let last=end(age_index()+1u,i);
    for(var k=0u;k<age_index()+2u;k++){
        var grad=0.;
        if k<y0() && k+p.steps<y0() {grad=end(k+p.steps,i);}
        if p.detach==0u && k>=y0() && k+p.steps<age_index(){grad=end(k+p.steps,i);}
        di[k*w+i]=grad;
    }
    for(var time=p.steps;time>0u;time--){
        let t=time-1u;
        let j=t*w+i;
        let tail=p.steps-time;
        var ds=0.;
        if p.rate!=0u {ds=seed[i]/f32(p.steps);}else{ds=seed[j];}
        if p.detach==0u{
            if tail<lags(){ds+=end(y0()+tail,i);}
            for(var lag=min(tail,lags());lag>0u;lag--){
                let next=events[j+lag*w].delta;
                let v=next+select(0.,last,lag==tail);
                if lag<=p.eta {ds+=v*eta[lag-1u];}
                if lag<=p.theta {ds-=next*theta[lag-1u];}
            }
        }
        let event=ds*events[j].delta;
        let dv=event+select(0.,last,tail==0u);
        events[j].delta=event;
        var grad=0.;
        if tail<y0(){grad=end(tail,i);}
        for(var r=min(tail+1u,p.taps);r>0u;r--){
            let k=r-1u;
            let e=events[j+k*w];
            grad+=(e.delta+select(0.,last,k==tail))*eps[e.row+k];
        }
        dx[j]=grad;
        for(var k=time;k<p.taps;k++){
            di[(k-time)*w+i]+=dv*eps[events[j].row+k];
        }
        if p.detach==0u{
            for(var k=t;k<lags();k++){
                let a=(y0()+k-t)*w+i;
                if k<p.eta {di[a]+=dv*eta[k];}
                if k<p.theta {di[a]-=event*theta[k];}
            }
        }
    }
}
