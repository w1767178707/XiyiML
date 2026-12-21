struct Params {
    batch:u32, channels:u32, h:u32, w:u32,
    filters:u32, rows:u32, cols:u32, kh:u32,
    kw:u32, sy:u32, sx:u32, py:u32,
    px:u32, dy:u32, dx:u32, cin:u32,
    cout:u32, groups:u32, bias:u32, kind:u32,
    h3:u32, rows3:u32, kh3:u32, sz:u32, pz:u32, dz:u32,
}
@group(0) @binding(0) var<uniform> p: Params;

fn block(g:vec3u) -> u32 { return g.y*65535u+g.x; }

fn source(base:u32,pixel:u32,tap:u32) -> ConvReal {
    let stride = p.kh*p.kw;
    let y = (pixel/p.cols)*p.sy + (tap%stride/p.kw)*p.dy - p.py;
    let x = (pixel%p.cols)*p.sx + (tap%p.kw)*p.dx - p.px;
    if y>=p.h || x>=p.w { return 0.; }
    return read_value(base + (tap/stride*p.h+y)*p.w+x);
}

fn emit(n:u32,out_channel:u32,pixel:u32,value:ConvReal) {
    let area=p.rows*p.cols;
    var v=value;
    if p.bias!=0u { v+=bias[out_channel]; }
    if p.kind==1u { v=max(v,0.); }
    write_value((n*p.filters+out_channel)*area+pixel,v);
}

@compute @workgroup_size(128)
fn conv(@builtin(workgroup_id) g:vec3u, @builtin(local_invocation_index) lane:u32) {
    let id=block(g)*128u+lane;
    let area=p.rows*p.cols;
    let n=id/area/p.filters;
    if n>=p.batch {return;}
    let out_channel=id/area%p.filters;
    let pixel=id%area;
    let base=(n*p.channels + out_channel/p.cout*p.cin)*p.h*p.w;
    let size=p.cin*p.kh*p.kw;
    var sum:ConvReal=0.;
    for(var k=0u;k<size;k++) {
        sum+=source(base,pixel,k)*b[out_channel*size+k];
    }
    emit(n,out_channel,pixel,sum);
}


@compute @workgroup_size(128)
fn conv_dx(@builtin(workgroup_id) g:vec3u, @builtin(local_invocation_index) lane:u32) {
    let id=block(g)*128u+lane;
    let ch=id/(p.h*p.w);
    let n=ch/p.channels;
    if n>=p.batch {return;}
    let c=ch%p.channels;
    let x=id%p.w+p.px;
    let y=id/p.w%p.h+p.py;
    let out_channel=c/p.cin*p.cout;
    let area=p.rows*p.cols;
    let kernel=p.kh*p.kw;
    var sum:ConvReal=0.;
    for (var r=0u;r<p.kh;r++) {
        if y<r*p.dy {break;}
        let row=y-r*p.dy;
        if row%p.sy!=0u || row/p.sy>=p.rows {continue;}
        for(var s=0u;s<p.kw;s++) {
            if x<s*p.dx {break;}
            let col=x-s*p.dx;
            if col%p.sx!=0u || col/p.sx>=p.cols {continue;}
            let pos=(n*p.filters+out_channel)*area+row/p.sy*p.cols+col/p.sx;
            let tap=(out_channel*p.cin+c%p.cin)*kernel+r*p.kw+s;
            for(var j=0u;j<p.cout;j++){
                sum+=read_value(pos+j*area)*b[tap+j*p.cin*kernel];
            }
        }
    }
    if p.bias!=0u { sum+=bias[c]; }
    if p.kind==1u { sum=max(sum,0.); }
    write_value(id,sum);
}

var<workgroup> partial:array<ConvReal,128>;
fn write_sum(index:u32,lane:u32,sum:ConvReal) {
    partial[lane]=sum;
    workgroupBarrier();
    for(var step=64u;step>0u;step/=2u) {
        if lane<step {partial[lane]+=partial[lane+step];}
        workgroupBarrier();
    }
    if lane==0u {write_value(index,partial[0]);}
}

@compute @workgroup_size(128)
fn conv_dw(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32){
    let id=block(g);
    let size=p.cin*p.kh*p.kw;
    let out_channel=id/size;
    if out_channel>=p.filters {return;}
    let area=p.rows*p.cols;
    var sum:ConvReal=0.;
    for(var j=lane;j<p.batch*area;j+=128u){
        let n=j/area;
        let pix=j%area;
        let base=(n*p.channels + out_channel/p.cout*p.cin)*p.h*p.w;
        sum+=source(base,pix,id%size)*b[(n*p.filters+out_channel)*area+pix];
    }
    write_sum(id,lane,sum);
}

@compute @workgroup_size(128)
fn conv_db(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32){
    let f=block(g);
    let channels=select(p.filters,p.channels,p.kind==2u);
    if f>=channels {return;}
    let area=select(p.rows*p.cols,p.h*p.w,p.kind==2u);
    var sum:ConvReal=0.;
    for(var j=lane;j<p.batch*area;j+=128u){
        sum+=read_value((j/area*channels+f)*area+j%area);
    }
    write_sum(f,lane,sum);
}

// Volume kernels flatten depth into the stored row count. h3, rows3 and kh3
// are the heights of one plane in the input, output and kernel.
fn volume_value(base:u32, pixel:u32, tap:u32) -> ConvReal {
    let plane = p.kh3*p.kw;
    let z = (pixel/(p.cols*p.rows3))*p.sz + (tap/plane%(p.kh/p.kh3))*p.dz - p.pz;
    let y = (pixel/p.cols%p.rows3)*p.sy + (tap/p.kw%p.kh3)*p.dy - p.py;
    let x = (pixel%p.cols)*p.sx + (tap%p.kw)*p.dx - p.px;
    if z>=p.h/p.h3 || y>=p.h3 || x>=p.w { return 0.; }
    let channel = tap/(p.kh*p.kw);
    return read_value(base + (channel*p.h + z*p.h3+y)*p.w+x);
}

@compute @workgroup_size(128)
fn conv_volume(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32) {
    let id = block(g)*128u+lane;
    let area = p.rows*p.cols;
    let n = id/area/p.filters;
    if n>=p.batch {return;}
    let f = id/area%p.filters;
    let pixel = id%area;
    let base = (n*p.channels + f/p.cout*p.cin)*p.h*p.w;
    let size = p.cin*p.kh*p.kw;
    var sum:ConvReal = 0.;
    for (var k=0u;k<size;k++) {
        sum += volume_value(base,pixel,k)*b[f*size+k];
    }
    emit(n,f,pixel,sum);
}

@compute @workgroup_size(128)
fn conv_volume_dx(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32) {
    let id = block(g)*128u+lane;
    let channel = id/(p.h*p.w);
    let n = channel/p.channels;
    if n>=p.batch {return;}
    let c = channel%p.channels;
    let x = id%p.w+p.px;
    let y = id/p.w%p.h3+p.py;
    let z = id/p.w%p.h/p.h3+p.pz;
    let f = c/p.cin*p.cout;
    let area = p.rows*p.cols;
    let kernel = p.kh*p.kw;
    var sum:ConvReal = 0.;
    for (var t=0u;t<p.kh/p.kh3;t++) {
        if z<t*p.dz { break; }
        let depth = z-t*p.dz;
        if depth%p.sz!=0u || depth/p.sz>=p.rows/p.rows3 {continue;}
        for (var r=0u;r<p.kh3;r++) {
            if y<r*p.dy { break; }
            let row = y-r*p.dy;
            if row%p.sy!=0u || row/p.sy>=p.rows3 {continue;}
            for(var s=0u;s<p.kw;s++) {
                if x<s*p.dx {break;}
                let col = x-s*p.dx;
                if col%p.sx!=0u || col/p.sx>=p.cols {continue;}
                let pixel = (depth/p.sz*p.rows3+row/p.sy)*p.cols+col/p.sx;
                let pos = (n*p.filters+f)*area+pixel;
                let tap = (f*p.cin+c%p.cin)*kernel+(t*p.kh3+r)*p.kw+s;
                for(var j=0u;j<p.cout;j++) {
                    sum += read_value(pos+j*area)*b[tap+j*p.cin*kernel];
                }
            }
        }
    }
    if p.bias!=0u {sum+=bias[c];}
    if p.kind==1u {sum=max(sum,0.);}
    write_value(id,sum);
}

@compute @workgroup_size(128)
fn conv_volume_dw(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32) {
    let id=block(g);
    let size=p.cin*p.kh*p.kw;
    let f=id/size;
    if f>=p.filters {return;}
    let area=p.rows*p.cols;
    var sum:ConvReal=0.;
    for(var j=lane;j<p.batch*area;j+=128u) {
        let n=j/area;
        let pix=j%area;
        let base=(n*p.channels + f/p.cout*p.cin)*p.h*p.w;
        sum+=volume_value(base,pix,id%size)*b[(n*p.filters+f)*area+pix];
    }
    write_sum(id,lane,sum);
}
