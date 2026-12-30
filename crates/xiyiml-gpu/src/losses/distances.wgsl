struct Params {
    rows:u32, cols:u32, cosine:u32, pad:u32, unused:vec2u,
    // P-norm order or the cosine gradient scale, then epsilon or margin.
    param:Real, offset:Real,
}
@group(0) @binding(0) var<uniform> p:Params;
@group(0) @binding(1) var<storage,read> x:array<Real>;
@group(0) @binding(2) var<storage,read> y:array<Real>;
@group(0) @binding(3) var<storage,read> labels:array<Real>;
@group(0) @binding(4) var<storage,read_write> values:array<Real>;
@group(0) @binding(5) var<storage,read_write> dx:array<Real>;
@group(0) @binding(6) var<storage,read_write> dy:array<Real>;

@compute @workgroup_size(256)
fn loss(@builtin(workgroup_id) id:vec3u,@builtin(local_invocation_index) lane:u32){
    let row=(id.x+65535u*id.y)*256u+lane;
    if row>=p.rows {return;}
    let start=row*p.cols;
    let end=start+p.cols;
    if p.cosine!=0u {
        var xx:Real=1e-12;
        var yy:Real=1e-12;
        var xy:Real=0.0;
        for(var i=start;i<end;i++){
            xx+=x[i]*x[i]; yy+=y[i]*y[i]; xy+=x[i]*y[i];
        }
        let inv=inverseSqrt(xx*yy);
        let c=xy*inv;
        var g:Real=0.0;
        var v:Real=0.0;
        if labels[row]==1.0 {v=1.0-c; g=-p.param;}
        if labels[row]==-1.0 && c>p.offset {v=c-p.offset; g=p.param;}
        values[row]=v;
        for(var i=start;i<end;i++){
            dx[i]=g*(y[i]*inv-c*x[i]/xx);
            dy[i]=g*(x[i]*inv-c*y[i]/yy);
        }
        return;
    }
    let power=p.param;
    let inf=Real(bitcast<f32>(0x7f800000u));
    let extreme=abs(power)==inf;
    var total:Real=select(Real(0),inf,power == -inf);
    var zeros=0u;
    var ties=0u;
    for(var i=start;i<end;i++){
        let d=abs(x[i]-y[i]+p.offset);
        if extreme {
            if (power>0.0 && d>total) || (power<0.0 && d<total) {
                total=d;
                ties=1u;
            } else if d==total {ties++;}
        } else if power==2.0 {total+=d*d;}
        else if power==1.0 {total+=d;}
        else if d==0.0 {zeros++;}
        else if power==0.0 {total+=1.0;}
        else {total+=loss_pow(d,power);}
    }
    var norm=total;
    if power==2.0 {norm=sqrt(total);}
    else if !extreme && power<0.0 && zeros>0u {norm=0.0;}
    else if !extreme && power!=1.0 && power!=0.0 && total>0.0 {
        norm=loss_pow(total,1.0/power);
    }
    values[row]=norm;
    for(var i=start;i<end;i++){
        let d=x[i]-y[i]+p.offset;
        var g:Real=0.0;
        if d!=0.0 && norm>0.0 {
            if extreme {
                if abs(d)==norm {g=sign(d)/Real(ties);}
            } else if power==2.0 {g=d/norm;}
            else if power==1.0 {g=sign(d);}
            else if power!=0.0 {g=sign(d)*loss_pow(abs(d)/norm,power-1.0);}
        }
        dx[i]=g;
        dy[i]=-g;
    }
}
