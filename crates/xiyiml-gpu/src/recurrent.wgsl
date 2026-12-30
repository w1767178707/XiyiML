override PACKED:bool=false;
var<workgroup> steps:u32;
struct Config {
    batches:u32, time:u32, hidden:u32, out:u32,
    kind:u32, gates:u32, reverse:u32, batch_first:u32,
    bias:u32, projection:u32, save:u32, stride:u32,
}
@group(0) @binding(0) var<uniform> p:Config;
@group(0) @binding(1) var<storage,read> x:array<Real>;
@group(0) @binding(2) var<storage,read> wh:array<Real>;
@group(0) @binding(3) var<storage,read> bias_or_history:array<Real>;
@group(0) @binding(4) var<storage,read> projection:array<Real>;
@group(0) @binding(5) var<storage,read_write> state:array<Real>;
@group(0) @binding(6) var<storage,read_write> y:array<Real>;
@group(0) @binding(7) var<storage,read_write> tape:array<Real>;
@group(0) @binding(8) var<storage,read_write> extra:array<Real>;

fn sigmoid(t:Real)->Real {
    let a = real_exp(-abs(t));
    return select(a,1.,t>=0.)/(1.+a);
}

fn state_offset(b:u32)->u32 {
    return b*(p.out+select(0u,p.hidden,p.kind==3u));
}

// The state tail holds original batch indices, lengths and row offsets.
fn index_word(i:u32)->u32 {return decode_row(state[state_offset(p.batches)+i]);}
fn origin(b:u32)->u32 {
    if PACKED {return index_word(b);}
    return b;
}
fn length_of(b:u32,lane:u32)->u32 {
    if PACKED {
        if lane==0u {steps=index_word(p.batches+b);}
        return workgroupUniformLoad(&steps);
    }
    return p.time;
}
fn position(b:u32,t:u32,len:u32)->u32 {
    let s=select(t,len-1u-t,(p.reverse&1u)!=0u);
    if PACKED {return index_word(2u*p.batches+s)+b;}
    return select(s*p.batches+b,b*p.time+s,p.batch_first!=0u);
}

fn reset(base:u32,lane:u32) {
    if (p.reverse&2u)==0u {
        for(var j=lane;j<state_offset(1u);j+=256u){state[base+j]=0.;}
        storageBarrier();
    }
}

// One group owns the full GRU state. Split recurrent dot products across
// 2 or 4 sets of lanes. Adjacent lanes load adjacent weight columns.
var<workgroup> hidden:array<Real,128>;
var<workgroup> parts:array<R4,256>;
var<workgroup> derivatives:array<Real,384>;

fn gru_scan(b:u32,lane:u32) {
    let h=p.hidden;
    let width=select(128u,64u,h<=64u);
    let j=lane%width;
    let section=lane/width;
    let splits=256u/width;
    let step=(h+splits-1u)/splits;
    let begin=section*step;
    let end=min(h,begin+step);
    let len=length_of(b,lane);
    let base=origin(b)*h;
    var old:Real=0.;
    var bias=R3(0.);
    if lane<h {
        if (p.reverse&2u)!=0u {old=state[base+lane];}
        if p.bias!=0u {
            bias=R3(bias_or_history[lane],bias_or_history[h+lane],bias_or_history[2u*h+lane]);
        }
        hidden[lane]=old;
    }
    for(var t=0u;t<len;t++){
        workgroupBarrier();
        var z=R3(0.);
        if j<h {
            for(var i=begin;i<end;i++){
                let w=i*p.gates+j;
                z+=hidden[i]*R3(wh[w],wh[w+h],wh[w+2u*h]);
            }
            parts[lane]=R4(z,0.);
        }
        workgroupBarrier();
        if lane<h {
            let row=position(b,t,len);
            let a=row*p.gates+j;
            z+=parts[lane+width].xyz;
            if width==64u {z+=parts[lane+128u].xyz+parts[lane+192u].xyz;}
            z+=bias;
            let r=sigmoid(x[a]+z.x);
            let update=sigmoid(x[a+h]+z.y);
            let n=recurrent_tanh(x[a+2u*h]+r*z.z);
            if p.save!=0u {
                let off=row*p.stride+j;
                tape[off]=r;
                tape[off+h]=update;
                tape[off+2u*h]=n;
                tape[off+3u*h]=z.z;
                extra[row*h+j]=old;
            }
            old=(1.-update)*n+update*old;
            hidden[lane]=old;
            y[row*h+j]=old;
        }
    }
    if lane<h {state[base+lane]=old;}
}

fn gru_bptt(b:u32,lane:u32) {
    let h=p.hidden;
    let width=select(128u,64u,h<=64u);
    let j=lane%width;
    let section=lane/width;
    let splits=256u/width;
    let step=(p.gates+splits-1u)/splits;
    let begin=section*step;
    let end=min(p.gates,begin+step);
    let len=length_of(b,lane);
    let base=origin(b)*h;
    var carry:Real=0.;
    if lane<h && (p.reverse&2u)!=0u {carry=state[base+lane];}
    for(var t=len;t>0u;t--){
        if lane<h {
            let row=position(b,t-1u,len);
            let at=row*h+j;
            let dh=x[at]+carry;
            let off=row*p.stride+j;
            let r=tape[off];
            let z=tape[off+h];
            let n=tape[off+2u*h];
            let hn=tape[off+3u*h];
            let dn=dh*(1.-z)*(1.-n*n);
            let dr=dn*hn*r*(1.-r);
            let dz=dh*(bias_or_history[at]-n)*z*(1.-z);
            let a=row*p.gates+j;
            y[a]=dr;
            y[a+h]=dz;
            y[a+2u*h]=dn;
            extra[a]=dr;
            extra[a+h]=dz;
            extra[a+2u*h]=dn*r;
            derivatives[j]=dr;
            derivatives[j+h]=dz;
            derivatives[j+2u*h]=dn*r;
            carry=dh*z;
        }
        workgroupBarrier();
        var sum:Real=0.;
        if j<h {
            var i=begin;
            for(;i+3u<end;i+=4u){
                let w=i*h+j;
                sum+=derivatives[i]*wh[w];
                sum+=derivatives[i+1u]*wh[w+h];
                sum+=derivatives[i+2u]*wh[w+2u*h];
                sum+=derivatives[i+3u]*wh[w+3u*h];
            }
            for(;i<end;i++){sum+=derivatives[i]*wh[i*h+j];}
            parts[lane].x=sum;
        }
        workgroupBarrier();
        if lane<h {
            sum+=parts[lane+width].x;
            if width==64u {sum+=parts[lane+128u].x+parts[lane+192u].x;}
            carry+=sum;
        }
    }
    if lane<h {state[base+lane]=carry;}
}

// A workgroup scans one sequence. The input projection is one GEMM for all steps.
@compute @workgroup_size(256)
fn scan(@builtin(workgroup_id) group:vec3u, @builtin(local_invocation_index) lane:u32) {
    let b=group.x+65535u*group.y;
    if b>=p.batches {return;}
    if p.projection==2u { gru_scan(b,lane);return; }
    let len=length_of(b,lane);
    let base=state_offset(origin(b));
    let h=p.hidden;
    reset(base,lane);
    for(var t=0u;t<len;t++){
        let row=position(b,t,len);
        let prev=position(b,max(1u,t)-1u,len);
        let off=row*p.stride;
        for(var j=lane;j<h;j+=256u){
            var z=R4(0.);
            for(var i=0u;i<p.out;i++){
                var v=state[base+i];
                if t>0u {v=y[prev*p.out+i];}
                let w=j*p.out+i;
                z.x+=v*wh[w];
                if p.kind>=2u {
                    z.y+=v*wh[w+h*p.out];
                    z.z+=v*wh[w+2u*h*p.out];
                }
                if p.kind==3u {z.w+=v*wh[w+3u*h*p.out];}
            }
            if p.bias!=0u {
                z.x+=bias_or_history[j];
                if p.kind>=2u {
                    z.y+=bias_or_history[j+h];
                    z.z+=bias_or_history[j+2u*h];
                }
                if p.kind==3u {z.w+=bias_or_history[j+3u*h];}
            }
            if p.save!=0u && j<p.out {
                var old=state[base+j];
                if t>0u {old=y[prev*p.out+j];}
                extra[row*p.out+j]=old;
            }
            let a=row*p.gates+j;
            let u=x[a]+z.x;
            if p.kind<2u {
                let next=select(recurrent_tanh(u),max(0.,u),p.kind==1u);
                y[row*h+j]=next;
                if p.save!=0u {tape[off+j]=next;}
            } else if p.kind==2u {
                let r=sigmoid(u);
                let update=sigmoid(x[a+h]+z.y);
                let n=recurrent_tanh(x[a+2u*h]+r*z.z);
                var old=state[base+j];
                if t>0u {old=y[prev*h+j];}
                y[row*h+j]=(1.-update)*n+update*old;
                if p.save!=0u {
                    tape[off+j]=r;
                    tape[off+h+j]=update;
                    tape[off+2u*h+j]=n;
                    tape[off+3u*h+j]=z.z;
                }
            } else {
                let i=sigmoid(u);
                let f=sigmoid(x[a+h]+z.y);
                let g=recurrent_tanh(x[a+2u*h]+z.z);
                let o=sigmoid(x[a+3u*h]+z.w);
                let old=state[base+p.out+j];
                let c=f*old+i*g;
                let raw=o*recurrent_tanh(c);
                state[base+p.out+j]=c;
                if p.projection==0u {y[row*h+j]=raw;}
                if p.save!=0u {
                    tape[off+j]=i;
                    tape[off+h+j]=f;
                    tape[off+2u*h+j]=g;
                    tape[off+3u*h+j]=o;
                    tape[off+4u*h+j]=old;
                    tape[off+5u*h+j]=c;
                    tape[off+6u*h+j]=raw;
                } else if p.projection!=0u {tape[j+b*h]=raw;}
            }
        }
        storageBarrier();
        if p.projection!=0u {
            let at=select(b*h,off+6u*h,p.save!=0u);
            for(var j=lane;j<p.out;j+=256u){
                var v:Real=0.;
                for(var i=0u;i<h;i++){v+=projection[j*h+i]*tape[at+i];}
                y[row*p.out+j]=v;
            }
            storageBarrier();
        }
    }
    let last=position(b,len-1u,len)*p.out;
    for(var j=lane;j<p.out;j+=256u){state[base+j]=y[last+j];}
}

// Reverse time, keeping only the carried state derivative and batched gate derivatives.
@compute @workgroup_size(256)
fn bptt(@builtin(workgroup_id) group:vec3u, @builtin(local_invocation_index) lane:u32) {
    let b=group.x+65535u*group.y;
    if b>=p.batches {return;}
    if p.projection==2u { gru_bptt(b,lane);return; }
    let len=length_of(b,lane);
    let base=state_offset(origin(b));
    let h=p.hidden;
    reset(base,lane);
    for(var t=len;t>0u;t--){
        let row=position(b,t-1u,len);
        let off=row*p.stride;
        let at=row*p.out;
        if p.projection!=0u {
            for(var j=lane;j<p.out;j+=256u){ extra[at+j]=x[at+j]+state[base+j]; }
            storageBarrier();
        }
        for(var j=lane;j<h;j+=256u){
            var dh:Real=0.;
            if p.projection!=0u {
                for(var i=0u;i<p.out;i++){dh+=projection[i*h+j]*extra[at+i];}
            } else { dh=x[at+j]+state[base+j]; }
            let a=row*p.gates+j;
            let v=tape[off+j];
            if p.kind<2u {
                let slope=select(1.-v*v,select(Real(0.),Real(1.),v>0.),p.kind==1u);
                y[a]=dh*slope;
            } else if p.kind==2u {
                let r=v;
                let z=tape[off+h+j];
                let n=tape[off+2u*h+j];
                let hn=tape[off+3u*h+j];
                let dn=dh*(1.-z)*(1.-n*n);
                let dr=dn*hn*r*(1.-r);
                let dz=dh*(bias_or_history[at+j]-n)*z*(1.-z);
                y[a]=dr;
                y[a+h]=dz;
                y[a+2u*h]=dn;
                extra[a]=dr;
                extra[a+h]=dz;
                extra[a+2u*h]=dn*r;
            } else {
                let i=v;
                let f=tape[off+h+j];
                let g=tape[off+2u*h+j];
                let o=tape[off+3u*h+j];
                let old=tape[off+4u*h+j];
                let c=recurrent_tanh(tape[off+5u*h+j]);
                let dc=state[base+p.out+j]+dh*o*(1.-c*c);
                y[a]=dc*g*i*(1.-i);
                y[a+h]=dc*old*f*(1.-f);
                y[a+2u*h]=dc*i*(1.-g*g);
                y[a+3u*h]=dh*c*o*(1.-o);
                state[base+p.out+j]=dc*f;
            }
        }
        storageBarrier();
        for(var j=lane;j<p.out;j+=256u){
            var d:Real=0.;
            if p.kind==2u {
                d=(x[at+j]+state[base+j])*tape[off+h+j];
                for(var i=0u;i<p.gates;i++){d+=extra[row*p.gates+i]*wh[i*p.out+j];}
            } else {
                for(var i=0u;i<p.gates;i++){d+=y[row*p.gates+i]*wh[i*p.out+j];}
            }
            state[base+j]=d;
        }
        storageBarrier();
    }
}
