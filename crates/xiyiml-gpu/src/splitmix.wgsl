fn mul64(a:vec2u,b:vec2u) -> vec2u {
    let lo=a.x&65535u;
    let hi=a.x>>16u;
    let x=b.x&65535u;
    let y=b.x>>16u;
    let t=hi*x+((lo*x)>>16u);
    let carry=(t>>16u)+(((t&65535u)+lo*y)>>16u);
    return vec2u(a.x*b.x,hi*y+carry+a.y*b.x+a.x*b.y);
}
fn advance(a:vec2u,n:u32) -> vec2u {
    let b=mul64(vec2u(n,0u),vec2u(0x7f4a7c15u,0x9e3779b9u));
    return a+b+vec2u(0u,u32(a.x+b.x<a.x));
}
fn mix(z:vec2u,s:u32) -> vec2u {
    return z^vec2u((z.x>>s)|(z.y<<(32u-s)),z.y>>s);
}
fn random_bits(a:vec2u) -> vec2u {
    let b=mul64(mix(a,30u),vec2u(0x1ce4e5b9u,0xbf58476du));
    let c=mul64(mix(b,27u),vec2u(0x133111ebu,0x94d049bbu));
    return mix(c,31u);
}
