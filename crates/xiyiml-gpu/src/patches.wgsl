struct Layout {
    h:u32, w:u32, oh:u32, ow:u32,
    kh:u32, kw:u32, dh:u32, dw:u32,
    sh:u32, sw:u32, ph:u32, pw:u32,
    count:u32, pad0:u32, pad1:u32, pad2:u32,
}
@group(0) @binding(0) var<uniform> p:Layout;
@group(0) @binding(1) var<storage,read> src:array<PatchReal>;
@group(0) @binding(2) var<storage,read_write> dst:array<PatchReal>;

@compute @workgroup_size(128)
fn unfold(@builtin(global_invocation_id) id:vec3u) {
    let i=id.x+id.y*65535u*128u;
    if i>=p.count {return;}
    let col=i/(p.oh*p.ow);
    let plane=col/(p.kh*p.kw);
    let y=(i/p.ow%p.oh)*p.sh+(col/p.kw%p.kh)*p.dh;
    let x=(i%p.ow)*p.sw+(col%p.kw)*p.dw;
    var value:PatchReal=0.;
    if y>=p.ph && x>=p.pw && y-p.ph<p.h && x-p.pw<p.w {
        value=src[(plane*p.h+(y-p.ph))*p.w+(x-p.pw)];
    }
    dst[i]=value;
}

// Only taps in the interval can have their window origin on the spatial grid.
fn tap_start(position:u32,windows:u32,stride:u32,dilation:u32)->u32 {
    let last=(windows-1u)*stride;
    if position<=last {return 0u;}
    return (position-last-1u)/dilation+1u;
}

// A single lane gathers each pixel in kernel order, including overlapping patches.
@compute @workgroup_size(128)
fn fold(@builtin(global_invocation_id) id:vec3u) {
    let i=id.x+id.y*65535u*128u;
    if i>=p.count {return;}
    let plane=i/(p.h*p.w);
    let y=i/p.w%p.h+p.ph;
    let x=i%p.w+p.pw;
    let first_y=tap_start(y,p.oh,p.sh,p.dh);
    let first_x=tap_start(x,p.ow,p.sw,p.dw);
    let last_y=min(y/p.dh,p.kh-1u);
    let last_x=min(x/p.dw,p.kw-1u);
    var value:PatchReal=0.;
    for(var ky=first_y;ky<=last_y;ky++){
        let row=y-ky*p.dh;
        if row%p.sh!=0u {continue;}
        let base=(plane*p.kh+ky)*p.kw;
        for(var kx=first_x;kx<=last_x;kx++){
            let col=x-kx*p.dw;
            if col%p.sw==0u {
                value+=src[((base+kx)*p.oh+row/p.sh)*p.ow+col/p.sw];
            }
        }
    }
    dst[i]=value;
}
