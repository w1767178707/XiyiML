fn encode_e4m3(bits:u32,scale:u32)->u32 {
    if scale==255u {return 127u;}
    let s=(bits>>24u)&128u;
    var e=i32((bits>>23u)&255u);
    var mantissa=bits & 0x7fffffu;
    if e==0 {
        if mantissa==0u {return s;}
        let shift=23u-firstLeadingBit(mantissa);
        mantissa=(mantissa<<shift)&0x7fffffu;
        e=1-i32(shift);
    }
    e-=i32(scale);
    if e< -10 {return s;}
    if e< -6 {
        let sub=f32(mantissa|0x800000u)*bitcast<f32>(u32(e+113)<<23u);
        return s|u32(round(sub));
    }
    let v=(u32(e+7)<<23u)|mantissa;
    return s|min(126u,(v+0x7ffffu+((v>>20u)&1u))>>20u);
}

fn fp8(byte:u32, encoding:u32)->f32 {
    let magnitude=byte & 127u;
    let sign=(byte & 128u)<<24u;
    var bits=0u;
    if encoding==0u {
        bits=(120u<<23u)+(magnitude<<20u);
        if magnitude<8u { bits=bitcast<u32>(f32(magnitude)*0.001953125); }
        if magnitude==127u { bits=0x7fc00000u; }
    } else {
        bits=(112u<<23u)+(magnitude<<21u);
        if magnitude<4u { bits=bitcast<u32>(f32(magnitude)*0.0000152587890625); }
        if magnitude>=124u { bits=0x7f800000u|((magnitude & 3u)<<21u); }
    }
    return bitcast<f32>(bits|sign);
}
