// Grid metadata and indirect records use u32 words for both tensor types.
struct Params { n:u32, mode:u32, words:u32, pad:u32 }
@group(0) @binding(0) var<uniform> cfg:Params;
@group(0) @binding(1) var<storage,read> input:array<u32>;
@group(0) @binding(2) var<storage,read_write> dst:array<u32>;
@group(0) @binding(3) var<storage,read> grids:array<vec2u>;
@group(0) @binding(4) var<storage,read_write> indirect:array<u32>;

@compute @workgroup_size(128)
fn copy_values(@builtin(global_invocation_id) id:vec3u) {
    let i=id.x + id.y*65535u*128u;
    if i<cfg.n {dst[i+cfg.words]=input[i+cfg.mode];}
}

// One thread per gate. dst[0] counts iterations. dst[1] holds
// 0 running, 1 stopped, 2 invalid predicate, or 3 exhausted.
@compute @workgroup_size(1)
fn gate() {
    var run=dst[1]==0u;
    if cfg.mode>=5u {
        // Only a successfully stopped forward pass can seed or differentiate.
        // Mode 5 selects the actual final state, mode 6 the executed prefix.
        run=dst[1]==1u && select(dst[0]>cfg.pad,dst[0]==cfg.pad,cfg.mode==5u);
    } else if run && cfg.mode!=0u {
        let high=input[cfg.words-1u];
        let clean=cfg.words==1u || input[0]==0u;
        let yes=clean && high==select(0x3f800000u,0x3ff00000u,cfg.words==2u);
        let no=clean && (high & 0x7fffffffu)==0u;
        if !yes && !no {
            dst[1]=2u;
            run=false;
        } else if cfg.mode<=2u {
            run=select(no,yes,cfg.mode==1u);
            if run {dst[0]=1u;}
        } else if !yes {
            run=false;
            dst[1]=1u;
        } else if cfg.mode==4u {
            run=false;
            dst[1]=3u;
        } else {
            dst[0]+=1u;
        }
    }
    for(var i=0u; i<cfg.n; i++) {
        indirect[3u*i]=select(0u,grids[i].x,run);
        indirect[3u*i+1u]=grids[i].y;
        indirect[3u*i+2u]=1u;
    }
}

// Lexicographic IEEE-754 comparison. Canonicalize both zeros before
// ordering the words, and never interpret a NaN as less than a number.
fn ordered(hi:u32,lo:u32)->vec2u {
    if ((hi&0x7fffffffu)|lo)==0u {return vec2u(0x80000000u,0u);}
    if (hi&0x80000000u)!=0u {return ~vec2u(hi,lo);}
    return vec2u(hi^0x80000000u,lo);
}
@compute @workgroup_size(1)
fn less() {
    let wide=cfg.words==2u;
    let hi=input[cfg.words-1u];
    let lo=select(0u,input[0],wide);
    let inf=select(0x7f800000u,0x7ff00000u,wide);
    let mag=hi&0x7fffffffu;
    let numeric=mag<inf || (mag==inf && lo==0u);
    let a=ordered(hi,lo);
    let b=ordered(cfg.n,cfg.mode);
    let yes=numeric && (a.x<b.x || (a.x==b.x && a.y<b.y));
    let one=select(0x3f800000u,0x3ff00000u,wide);
    if wide {dst[0]=0u;}
    dst[cfg.words-1u]=select(0u,one,yes);
}

@group(0) @binding(1) var<storage,read_write> reset:array<u32>;
@compute @workgroup_size(128)
fn clear_values(@builtin(global_invocation_id) id:vec3u) {
    let i=id.x+id.y*65535u*128u;
    if i<cfg.n {reset[i]=0u;}
}

// Prefix masks select complete trailing blocks. Use the raw IEEE words so
// selecting F64 never narrows either the mask or the chosen values.
@group(0) @binding(3) var<storage,read> route_first:array<u32>;
@group(0) @binding(4) var<storage,read> route_other:array<u32>;
fn positive_at(i:u32)->bool {
    let offset=(i/cfg.mode)*cfg.words;
    let high=input[offset+cfg.words-1u];
    let low=select(0u,input[offset],cfg.words==2u);
    let inf=select(0x7f800000u,0x7ff00000u,cfg.words==2u);
    return (high|low)!=0u && (high<inf || (high==inf && low==0u));
}
@compute @workgroup_size(128)
fn route_select(@builtin(global_invocation_id) id:vec3u) {
    let i=id.x + id.y*65535u*128u;
    if i<cfg.n {dst[i]=select(route_other[i],route_first[i],positive_at(i));}
}
@compute @workgroup_size(128)
fn route_split(@builtin(global_invocation_id) id:vec3u) {
    let i=id.x + id.y*65535u*128u;
    if i<cfg.n {
        let yes=positive_at(i);
        let v=route_first[i];
        dst[i]=select(0u,v,yes);
        indirect[i]=select(v,0u,yes);
    }
}

// Each lane may stop once. Only the final predicate needs a scalar, so
// combine live bits locally before updating the loop gate's IEEE value.
@group(0) @binding(4) var<storage,read_write> has_live:array<atomic<u32>>;
var<workgroup> group_live:atomic<u32>;
@compute @workgroup_size(128)
fn active_lanes(@builtin(global_invocation_id) id:vec3u,
                @builtin(local_invocation_index) lane:u32) {
    let i=id.x + id.y*65535u*128u;
    let one=select(0x3f800000u,0x3ff00000u,cfg.words==2u);
    if i<cfg.n {
        let high=(i+1u)*cfg.words-1u;
        // Mode 2 replays this dispatch with the same mask buffer. Each
        // invocation owns one high word. Initial +0 means not yet tested,
        // +1 means live, and -0 means permanently stopped. Both zeros
        // select the old state. Word access preserves the sign exactly.
        let replay=cfg.pad==2u;
        let stopped=0x80000000u;
        var eligible=cfg.pad==0u || route_first[high]!=0u;
        if replay {eligible=dst[high]!=stopped;}
        let yes=eligible && positive_at(i);
        if cfg.words==2u {dst[high-1u]=0u;}
        dst[high]=select(select(0u,stopped,replay),one,yes);
        if yes {atomicStore(&group_live,1u);}
    }
    workgroupBarrier();
    if lane==0u && atomicLoad(&group_live)!=0u {
        atomicStore(&has_live[cfg.words-1u],one);
    }
}
