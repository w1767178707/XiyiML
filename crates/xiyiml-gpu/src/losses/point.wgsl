struct Params {
    n:u32, kind:u32,
    full:u32, weighted:u32, extra:u32, pad:u32, a:Real, factor:Real,
}
@group(0) @binding(0) var<uniform> p:Params;
@group(0) @binding(1) var<storage,read> inputs:array<Real>;
@group(0) @binding(2) var<storage,read> labels:array<Real>;
@group(0) @binding(3) var<storage,read> weights:array<Real>;
@group(0) @binding(4) var<storage,read> aux:array<Real>;
@group(0) @binding(5) var<storage,read_write> values:array<Real>;
@group(0) @binding(6) var<storage,read_write> dx:array<Real>;
@group(0) @binding(7) var<storage,read_write> dv:array<Real>;

@compute @workgroup_size(256)
fn loss(@builtin(workgroup_id) id:vec3u,@builtin(local_invocation_index) lane:u32){
    let i=(id.x+65535u*id.y)*256u+lane;
    if i>=p.n {return;}
    let x=inputs[i];
    let y=labels[i];
    let r=x-y;
    let nan=Real(bitcast<f32>(0x7fc00000u));
    var v:Real=0.0;
    var g:Real=0.0;
    switch p.kind {
        case 0u: {
            values[i]=r*r;
            dx[i]=(2.0*p.factor)*r;
            return;
        }
        case 1u: { v=abs(r); g=sign(r); }
        case 2u,3u: {
            let a=p.a;
            if abs(r)<a {
                g=select(r,r/a,p.kind==3u);
                v=0.5*r*g;
            } else {
                let s=select(a,1.0,p.kind==3u);
                v=s*(abs(r)-0.5*a);
                g=s*sign(r);
            }
        }
        case 4u: {
            if x<0.0 || x>1.0 || y<0.0 || y>1.0 { v=nan; g=nan; }
            else {
                v=(y-1.0)*max(loss_log1p(-x),-100.0)-y*max(loss_log(x),-100.0);
                // CUDA BCE clamps the denominator to the binary32-rounded epsilon.
                g=r/max(x*(1.0-x),9.999999960041972e-13);
            }
        }
        case 5u,6u: {
            let pos=select(1.0,aux[i],p.extra!=0u)*y;
            let neg=1.0-y;
            let z=loss_exp(-abs(x));
            v=neg*max(x,0.0)+pos*max(-x,0.0)+(pos+neg)*loss_log1p(z);
            g=select(neg*z-pos,neg-pos*z,x>=0.0)/(1.0+z);
        }
        case 7u: {
            if y!=0.0 { v=y*(loss_log(y)-x); }
            g=-y;
        }
        case 8u: { g=-loss_exp(y); v=g*(x-y); }
        case 9u,10u: {
            if p.kind==9u { g=loss_exp(x)-y; v=loss_exp(x)-x*y; }
            else { g=1.0-y/(x+p.a); v=x-y*loss_log(x+p.a); }
            if p.full!=0u && y>1.0 { v+=y*(loss_log(y)-1.0)+0.5*loss_log(y)+0.91893853320467274178; }
        }
        case 11u: {
            let variance=select(max(aux[i],p.a),nan,aux[i]<0.0);
            g=r/variance;
            v=0.5*(loss_log(variance)+r*g)+select(Real(0.0),0.91893853320467274178,p.full!=0u);
            dv[i]=0.5*(1.0/variance-g*g)*p.factor;
        }
        case 12u: {
            let u=-x*y;
            let z=loss_exp(-abs(u));
            v=max(u,0.0)+loss_log1p(z);
            g=-y*select(z,1.0,u>=0.0)/(1.0+z);
        }
        case 13u: {
            if y!=-1.0 { v=x; g=1.0; }
            if y!=1.0 && x<p.a { v+=p.a-x; g-=1.0; }
        }
        default: {
            let d=p.a-y*x;
            if d>0.0 { v=d; g=-y; }
        }
    }
    let w=select(1.0,weights[i],p.weighted!=0u);
    values[i]=v*w;
    dx[i]=g*w*p.factor;
}
