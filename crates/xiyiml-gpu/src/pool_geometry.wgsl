const MAXIMUM = 1u;
const INCLUDE_PAD = 2u;
const ADAPTIVE = 4u;
const LP = 8u;
const SAVE = 16u;

fn product(v:vec3u) -> u32 { return v.x*v.y*v.z; }
fn coords(id:u32, shape:vec3u) -> vec3u {
    return vec3u(id/(shape.z*shape.y)%shape.x,id/shape.z%shape.y,id%shape.z);
}
fn index3(plane:u32, pos:vec3u, shape:vec3u) -> u32 {
    return ((plane*shape.x+pos.x)*shape.y+pos.y)*shape.z+pos.z;
}
fn ceil_ratio(n:vec3u,d:vec3u) -> vec3u {
    return n/d+select(vec3u(0),vec3u(1),n%d!=vec3u(0));
}
struct Window {
    lo: vec3u, hi: vec3u,
}
fn bounds(i:vec3u) -> Window {
    if (p.flags&ADAPTIVE)!=0u {
        return Window(i*p.input/p.output,ceil_ratio((i+1u)*p.input,p.output));
    }
    let start = i*p.stride;
    let end = start+(p.kernel-1u)*p.dilation+1u;
    let shift = ceil_ratio(max(start,p.pad)-start,p.dilation)*p.dilation;
    return Window(start+shift-p.pad,min(end-p.pad,p.input));
}
fn inverse(i:vec3u) -> Window {
    if (p.flags&ADAPTIVE)!=0u {
        return Window(i*p.output/p.input,ceil_ratio((i+1u)*p.output,p.input));
    }
    let end = i+p.pad+1u;
    let extent = (p.kernel-1u)*p.dilation+1u;
    return Window(ceil_ratio(max(end,extent)-extent,p.stride),min(p.output,ceil_ratio(end,p.stride)));
}
fn denominator(i:vec3u, w:Window) -> u32 {
    if p.divisor!=0u { return p.divisor; }
    if (p.flags&INCLUDE_PAD)!=0u {
        return product(min(p.kernel,p.input+2u*p.pad-i*p.stride));
    }
    return product(w.hi-w.lo);
}
