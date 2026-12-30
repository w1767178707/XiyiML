fn rounded(x:f32, rounding:u32)->f32 {
    // Explicitly round to the destination mantissa. Some Vulkan drivers fold
    // an adjacent pack2x16float/unpack2x16float pair into an identity.
    if rounding==1u {
        let v=bitcast<u32>(x);
        let mag=v & 0x7fffffffu;
        let sign=v & 0x80000000u;
        if mag>0x7f800000u {return bitcast<f32>(0x7fc00000u);}
        if mag<(113u<<23u) {
            let sub=round(abs(x)*16777216.)/16777216.;
            return bitcast<f32>(sign|bitcast<u32>(sub));
        }
        let r=(mag+0xfffu+((mag>>13u)&1u)) & 0xffffe000u;
        return bitcast<f32>(sign|select(r,0x7f800000u,r>=(143u<<23u)));
    }
    if rounding==2u {
        let bits=bitcast<u32>(x);
        if (bits & 0x7fffffffu)>0x7f800000u {return bitcast<f32>(0x7fc00000u);}
        return bitcast<f32>((bits+0x7fffu+((bits>>16u)&1u)) & 0xffff0000u);
    }
    return x;
}
