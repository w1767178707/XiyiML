struct Params {
    count: u32, words: u32, fill: u32, lo: u32,
    hi: u32, pad0: u32, pad1: u32, pad2: u32,
}
@group(0) @binding(0) var<uniform> cfg: Params;
@group(0) @binding(1) var<storage,read_write> data: array<u32>;

@compute @workgroup_size(128)
fn write_words(@builtin(global_invocation_id) id: vec3u) {
    let i=id.x + id.y*65535u*128u;
    if i>=cfg.count {return;}
    let j=i*cfg.words;
    if cfg.fill!=0u {
        data[j]=cfg.lo;
        if cfg.words==2u {data[j+1u]=cfg.hi;}
        return;
    }
    let lo=data[j];
    if cfg.words==1u {
        if lo>0x80000000u && lo<=0xff800000u {data[j]=0u;}
    } else {
        let hi=data[j+1u];
        let negative=hi>0x80000000u || (hi==0x80000000u && lo!=0u);
        let numeric=hi<0xfff00000u || (hi==0xfff00000u && lo==0u);
        if negative && numeric {data[j]=0u; data[j+1u]=0u;}
    }
}
