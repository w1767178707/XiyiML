@group(0) @binding(1) var<storage,read> x:array<f32>;
@group(0) @binding(2) var<storage,read> prior:array<f32>;
@group(0) @binding(3) var<storage,read> spikes:array<f32>;
@group(0) @binding(4) var<storage,read> events:array<Event>;
@group(0) @binding(5) var<storage,read> terminal:array<f32>;
@group(0) @binding(6) var<storage,read_write> de:array<f32>;
@group(0) @binding(7) var<storage,read_write> da:array<f32>;
@group(0) @binding(8) var<storage,read_write> dt:array<f32>;
var<workgroup> partial:array<f32,128>;

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32){
    let tap=g.x+g.y*65535u;
    let n=p.rows*p.taps;
    if tap>=n+p.eta+p.theta{return;}
    let row=tap/p.taps*p.taps;
    let input=tap<n;
    let threshold=tap>=n+p.eta;
    let lag=select(select(tap-n+1u,tap-n-p.eta+1u,threshold),tap%p.taps,input);
    var sum=0.;
    for(var j=lane;j<p.steps*p.width;j+=128u){
        let e=events[j];
        if input && e.row!=row{continue;}
        let t=j/p.width;
        let i=j%p.width;
        var dv=e.delta;
        if threshold {dv=-dv;}
        else if p.terminal!=0u && t+1u==p.steps{dv+=terminal[(age_index()+1u)*p.width+i];}
        if t<lag {
            if p.initial!=0u {sum+=dv*prior[(select(y0(),0u,input)+lag-t-1u)*p.width+i];}
        }else if input{sum+=dv*x[j-lag*p.width];}
        else{sum+=dv*spikes[j-lag*p.width];}
    }
    partial[lane]=sum;
    workgroupBarrier();
    for(var width=64u;width>0u;width>>=1u){
        if lane<width{partial[lane]+=partial[lane+width];}
        workgroupBarrier();
    }
    if lane==0u{
        if input{de[tap]=partial[0];}
        else if threshold{dt[tap-n-p.eta]=partial[0];}
        else{da[tap-n]=partial[0];}
    }
}
