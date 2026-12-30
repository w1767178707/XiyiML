struct Params {
    count:u32, op:u32, length:u32, inner:u32,
    factor:u32, lo:f32, hi:f32, unused:u32,
    axes:array<vec4u,8>,
}
@group(0) @binding(0) var<uniform> p:Params;
@group(0) @binding(1) var<storage,read> x:array<Scalar>;
@group(0) @binding(2) var<storage,read> grad:array<Scalar>;
@group(0) @binding(3) var<storage,read_write> y:array<Scalar>;

fn insert_axis(i:u32,n:u32,s:u32)->u32{
    return (i/s)*s*n+i%s;
}
fn remove_axis(i:u32,n:u32,s:u32)->u32{
    return i/(n*s)*s+i%s;
}

@compute @workgroup_size(256)
fn layout_transform(@builtin(global_invocation_id) id:vec3u) {
    let i=id.x+id.y*65535u*256u;
    if i>=p.count {return;}
    if p.op==0u {
        var index=0u;
        var remaining=i;
        for(var j=0u;j<p.length;j++){
            let a=p.axes[j];
            var k=remaining;
            if j+1u<p.length {
                remaining/=a.x;
                k-=remaining*a.x;
            }
            if a.x!=a.y {
                if a.y==1u {continue;}
                k%=a.y;
            }
            if a.w==0xffffffffu { k=a.y-1u-k; }
            else if a.w!=0u { k=select(k-a.w,k+a.y-a.w,k<a.w); }
            index+=k*a.z;
        }
        y[i]=x[index];return;
    }
    if p.op==9u || p.op==10u {
        let delta=i32(i%p.inner)-i32((i/p.inner)%p.length);
        let k=bitcast<i32>(p.factor);
        y[i]=select(0.,x[i],select(delta<=k,delta>=k,p.op==10u));
        return;
    }
    if p.op==11u || p.op==12u {
        let k=bitcast<i32>(p.factor);
        let d=p.axes[0];
        let height=p.length;
        let width=p.inner;
        // Insert the inner axis first. Remove the outer one first in reverse.
        if p.op==11u {
            let gather=p.axes[1];
            let batch=i/d.z;
            let j=i-batch*d.z;
            var off=batch*gather.z;
            if gather.z==0u {
                if d.w!=0u {
                    off=insert_axis(insert_axis(batch,width,d.y),height,d.x);
                }else{
                    off=insert_axis(insert_axis(batch,height,d.x),width,d.y);
                }
            }
            y[i]=x[off+gather.x+j*gather.y];
        }else{
            let row=i/d.x%height;
            let col=i/d.y%width;
            if i32(col)-i32(row)!=k {y[i]=0.;return;}
            var batch=0u;
            if d.w!=0u {
                batch=remove_axis(remove_axis(i,height,d.x),width,d.y);
            }else{
                batch=remove_axis(remove_axis(i,width,d.y),height,d.x);
            }
            y[i]=x[batch*d.z+min(row,col)];
        }
        return;
    }
    if p.op==7u {
        y[i]=round(clamp(x[i],0.,Scalar(p.factor)));return;
    }
    if p.op==8u {
        y[i]=grad[i]*select(Scalar(0.),1.,x[i]>=Scalar(p.lo) && x[i]<=Scalar(p.hi));return;
    }
    let pos=i/p.inner;
    let lane=i-pos*p.inner;
    switch p.op {
        case 1u: {
            let a=i+(pos/p.length)*p.inner*p.factor;
            let middle=x[a+p.inner];
            let first=middle-x[a];
            if p.factor==2u {
                y[i]=(x[a+2u*p.inner]-middle)-first;
            } else {
                y[i]=first;
            }
        }
        case 2u: {
            let block=pos/p.length;
            let k=pos-block*p.length;
            let a=i-block*p.inner;
            var value:Scalar=0.;
            if k>0u {value=x[a-p.inner];}
            if k+1u<p.length {value-=x[a];}
            y[i]=value;
        }
        case 3u,4u: {
            let source=pos/p.factor;
            let v=x[source*p.inner+lane];
            if p.op==3u {y[i]=v;}
            else {y[i]=select(Scalar(0.),1.,v>Scalar(pos-source*p.factor));}
        }
        default: {
            let start=pos*p.factor;
            let end=min(start+p.factor,p.length);
            var v:Scalar=0.;
            for(var t=start;t<end;t++){
                v+=x[t*p.inner+lane];
            }
            if p.op==6u {v/=Scalar(end-start);}
            y[i]=v;
        }
    }
}
