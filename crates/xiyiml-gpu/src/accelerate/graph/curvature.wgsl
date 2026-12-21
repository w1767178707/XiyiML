// Appended to map.wgsl. Each slot holds the scalar value and its first
// and second derivatives with respect to the single input of a fused region.
fn second(t:f32, v:f32, first:f32, op:u32, a:f32, b:f32)->f32 {
    switch op {
        case 1u: {return first*(1.-2.*v);}
        case 2u: {return -2.*v*first;}
        case 3u: {let s=sigmoid(t);return s*(1.-s)*(2.+t*(1.-2.*s));}
        case 4u: {return (2.-t*t)*0.3989422804*exp(-0.5*t*t);}
        case 5u: {
            let k=0.7978845608;
            let z=0.044715*t*t;
            let f=tanh(k*t*(1.+z));
            let d=k*(1.+3.*z);
            return (1.-f*f)*(d+3.*k*z-t*f*d*d);
        }
        case 8u: {return select(first,0.,t>0.);}
        case 9u: {return select(a*first*(1.-first),0.,a*t>b);}
        case 10u: {
            let f=tanh(softplus(t));
            let s=sigmoid(t);
            return (1.-f*f)*s*(2.+t*(1.-s-2.*f*s));
        }
        case 12u: {return select(0.,1./3.,abs(t)<3.);}
        case 13u: {return first*(first-1.);}
        case 14u: {return -2.*sign(t)*first/(1.+abs(t));}
        case 17u: {return 2.;}
        case 18u: {return -0.25/(v*t);}
        case 19u,49u: {return first;}
        case 20u,46u,47u: {return -first/t;}
        case 21u,22u: {return -v;}
        case 23u: {return -2.*first/t;}
        case 24u: {return -1.5*first/t;}
        case 29u: {return select(first/a,0.,t>0.);}
        case 45u: {return first*0.69314718056;}
        case 48u: {return -first*first;}
        case 50u: {return 2.*first*v;}
        case 51u: {return -2.*t*first*first;}
        case 52u,53u: {return v;}
        case 54u: {return -2.*t*first;}
        case 55u,56u: {return t*first*first*first;}
        case 57u,58u: {return -t*first*first*first;}
        case 59u: {return 2.*t*first*first;}
        case 62u: {return 2.*tanh(t)*(1.-first);}
        case 63u: {
            if a==0. || a==1. {return 0.;}
            return a*(a-1.)*power(t,a-2.);
        }
        // Affine and piecewise-affine operations have zero local curvature.
        default: {return 0.;}
    }
}

fn compose(left:vec3f,right:vec3f,op:u32)->vec3f {
    let a=left.x;
    let b=right.x;
    let z=pair(a,b,op);
    let first=pair_grad(a,b,1.,op);
    let d=left.y;
    let e=right.y;
    let slope=dot(first,vec2f(d,e));
    var h=dot(first,vec2f(left.z,right.z));
    switch op {
        case 34u: {h+=2.*d*e;}
        case 35u: {h-=2.*slope*e/b;}
        case 61u: {if a!=0. || b!=0. {h-=2.*slope*(a*d+b*e)/(a*a+b*b);}}
        case 64u,65u: {h+=select(1.,0.69314718056,op==65u)*first.x*first.y*(d-e)*(d-e);}
        case 66u: {h+=(d*d+e*e-slope*slope)/z;}
        default: {}
    }
    return vec3f(z,slope,h);
}

@compute @workgroup_size(128)
fn curvature(@builtin(global_invocation_id) gid:vec3u) {
    let i=gid.x+gid.y*65535u*128u;
    if i>=p.count {return;}
    var slots:array<vec3f,9>;
    slots[0]=vec3f(x[i],1.,0.);
    for(var j=0u;j<p.rank;j++){
        let id=p.dims[j/4u][j%4u];
        let op=id&255u;
        let a=slots[(id>>8u)&255u];
        let b=id>>16u;
        if b!=0u {
            slots[j+1u]=compose(a,slots[b-1u],op);
        } else {
            let c=bitcast<f32>(p.left[j/4u][j%4u]);
            let d=bitcast<f32>(p.right[j/4u][j%4u]);
            let v=select(scalar(a.x,false,op,c,d),extra[i],j+1u==p.rank);
            let f=pullback(a.x,v,1.,op,c,d);
            slots[j+1u]=vec3f(v,f*a.y,f*a.z+second(a.x,v,f,op,c,d)*a.y*a.y);
        }
    }
    result[i]=slots[p.rank].y;
    value_grad[i]=slots[p.rank].z*y[i];
}
