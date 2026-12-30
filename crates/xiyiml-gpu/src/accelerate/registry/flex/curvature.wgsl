// Directional derivative of the surrogate slope. The discrete threshold
// and the piecewise masks use the same local branch as the first VJP.
fn curvature(z: f32, slope: f32) -> f32 {
    let a=p.alpha;
    let r=abs(z);
    let s=sign(z);
    switch p.surrogate {
        case 0u: {return -a * slope * tanh(0.5*a*z);}
        case 1u: {
            let k=a*1.5707963267948966;
            return -2.0*k*k*z*slope/(1.0+k*k*z*z);
        }
        case 3u: {return -2.0*s*slope/(1.0+r);}
        case 5u: {return -2.0*a*tanh(a*z)*slope;}
        case 6u: {return select(0.0,-a*a*s,a*r<1.0);}
        case 7u: {return -s*a*slope;}
        case 8u: {return -2.0*a*s*slope/(1.0+a*r);}
        case 9u: {return -s*slope*slope;}
        case 10u: {return -2.0*a*a*z*slope;}
        case 12u: {
            var sum:f32=0.0;
            for(var j=0u; j<p.terms; j++) {
                let k=(2.0*f32(j)+1.0)*a;
                sum-=k*sin(k*z);
            }
            return sum*p.beta;
        }
        case 13u: {
            if z<0.0 {return -a*slope*tanh(0.5*a*z);}
            return -slope/(1.0+z);
        }
        case 14u: {return -a*p.beta*s*slope/(1.0+p.beta*r);}
        case 16u: {return select(0.0,-s*slope*slope, r>0.0 && slope<a);}
        case 17u: {return select(0.0,-slope*slope,z>1.0);}
        default: {return 0.0;}
    }
}
