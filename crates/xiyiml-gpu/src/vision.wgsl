struct Params {
    batch:u32, channels:u32, h:u32, w:u32,
    filters:u32, rows:u32, cols:u32, kh:u32,
    kw:u32, sy:u32, sx:u32, py:u32,
    px:u32, dy:u32, dx:u32, cin:u32,
    cout:u32, groups:u32, bias:u32, kind:u32,
    h3:u32, rows3:u32, kh3:u32, sz:u32, pz:u32, dz:u32,
}
@group(0) @binding(0) var<uniform> p: Params;
// These two bindings also exchange exact indices between max-pool passes.
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
@group(0) @binding(2) var<storage, read> a: array<u32>;
@group(0) @binding(3) var<storage, read> b: array<f32>;
@group(0) @binding(4) var<storage, read> bias: array<f32>;

fn block(g:vec3u) -> u32 { return g.y*65535u+g.x; }
fn read_value(i:u32) -> f32 { return bitcast<f32>(a[i]); }
fn write_value(i:u32,v:f32) { dst[i]=bitcast<u32>(v); }
fn source(base:u32,pixel:u32,tap:u32) -> f32 {
    let stride = p.kh*p.kw;
    let y = (pixel/p.cols)*p.sy + (tap%stride/p.kw)*p.dy - p.py;
    let x = (pixel%p.cols)*p.sx + (tap%p.kw)*p.dx - p.px;
    if y>=p.h || x>=p.w { return 0.; }
    return read_value(base + (tap/stride*p.h+y)*p.w+x);
}

fn emit(n:u32,out_channel:u32,pixel:u32,value:f32) {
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
    var sum=0.;
    for(var k=0u;k<size;k++) {
        sum+=source(base,pixel,k)*b[out_channel*size+k];
    }
    emit(n,out_channel,pixel,sum);
}

// Reuse each sample across four filters without generating spatial taps.
@compute @workgroup_size(128)
fn conv_point(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32){
    let i=block(g)*128u+lane;
    let area=p.rows*p.cols;
    let packet=i/area;
    let n=packet/(p.filters/4u);
    if n>=p.batch {return;}
    let f=(packet%(p.filters/4u))*4u;
    let pix=i%area;
    let base=(n*p.channels+f/p.cout*p.cin)*area+pix;
    var sums=vec4f(0.);
    for(var k=0u;k<p.cin;k++){
        let w=f*p.cin+k;
        sums+=read_value(base+k*area)*vec4f(b[w],b[w+p.cin],b[w+2u*p.cin],b[w+3u*p.cin]);
    }
    if p.bias!=0u {sums+=vec4f(bias[f],bias[f+1u],bias[f+2u],bias[f+3u]);}
    if p.kind==1u {sums=max(sums,vec4f(0.));}
    let pos=(n*p.filters+f)*area+pix;
    write_value(pos,sums.x);
    write_value(pos+area,sums.y);
    write_value(pos+2u*area,sums.z);
    write_value(pos+3u*area,sums.w);
}

@group(0) @binding(1) var<storage, read_write> output4: array<vec4f>;
@group(0) @binding(2) var<storage, read> input4: array<vec4f>;
@group(0) @binding(3) var<storage, read> weights4: array<vec4f>;

fn emit4(pos: u32, channel: u32, value: vec4f) {
    var v = value;
    if p.bias != 0u { v += vec4f(bias[channel]); }
    if p.kind == 1u { v = max(v, vec4f(0.)); }
    output4[pos] = v;
}

fn accumulate_point(sum: vec4f, x: mat4x4f, w: vec4f) -> vec4f {
    return sum + x[0]*w.x + x[1]*w.y + x[2]*w.z + x[3]*w.w;
}

// Each lane computes four filters at four adjacent pixels.
fn point4(i: u32, reverse: bool) {
    let inputs = select(p.cin, p.cout, reverse);
    let outputs = select(p.cout, p.cin, reverse);
    let channels = select(p.channels, p.filters, reverse);
    let output_channels = select(p.filters, p.channels, reverse);
    let area = p.rows*p.cols/4u;
    let packet = i/area;
    let n = packet/(output_channels/4u);
    if n >= p.batch { return; }
    let f = packet*4u%output_channels;
    let first = f/outputs*inputs;
    let pixel = i%area;
    let base = (n*channels+first)*area+pixel;
    var sums = mat4x4f();
    let depth = inputs/4u;
    for (var k=0u; k<depth; k++) {
        let j = base+k*4u*area;
        let x = mat4x4f(input4[j], input4[j+area], input4[j+2u*area], input4[j+3u*area]);
        let stride = select(depth, outputs/4u, reverse);
        let w = select(f*depth+k, (first+k*4u)*stride+f%outputs/4u, reverse);
        var weights = mat4x4f(weights4[w], weights4[w+stride], weights4[w+2u*stride], weights4[w+3u*stride]);
        if reverse { weights = transpose(weights); }
        sums[0] = accumulate_point(sums[0], x, weights[0]);
        sums[1] = accumulate_point(sums[1], x, weights[1]);
        sums[2] = accumulate_point(sums[2], x, weights[2]);
        sums[3] = accumulate_point(sums[3], x, weights[3]);
    }
    let pos = (n*output_channels+f)*area+pixel;
    emit4(pos, f, sums[0]);
    emit4(pos+area, f+1u, sums[1]);
    emit4(pos+2u*area, f+2u, sums[2]);
    emit4(pos+3u*area, f+3u, sums[3]);
}

@compute @workgroup_size(128)
fn conv_point4(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) lane: u32) {
    point4(block(g)*128u+lane, false);
}

@compute @workgroup_size(128)
fn conv_point4_dx(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) lane: u32) {
    point4(block(g)*128u+lane, true);
}

// One input per group. Read a vector and its two halo values for each row.
fn depth3(i: u32, reverse: bool) {
    let width = p.w/4u;
    let area = p.h*width;
    let plane = i/area;
    let channels = select(p.filters, p.channels, reverse);
    if plane >= p.batch*channels { return; }
    let f = plane%channels;
    let row = i/width%p.h;
    let col = i%width;
    let base = plane/select(p.cout, p.cin, reverse)*area+col;
    var sum = vec4f(0.);
    for (var r=0u; r<3u; r++) {
        let y = row+select(r, 2u-r, reverse)-1u;
        if y >= p.h { continue; }
        let j = base+y*width;
        let mid = input4[j];
        var west = 0.;
        var east = 0.;
        if col > 0u { west = input4[j-1u].w; }
        if col+1u < width { east = input4[j+1u].x; }
        let left = vec4f(west, mid.xyz);
        let right = vec4f(mid.yzw, east);
        let tap = f*9u+r*3u;
        sum += select(left, right, reverse)*b[tap];
        sum += mid*b[tap+1u];
        sum += select(right, left, reverse)*b[tap+2u];
    }
    emit4(i, f, sum);
}

@compute @workgroup_size(128)
fn conv_depth3(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) lane: u32) {
    depth3(block(g)*128u+lane, false);
}

@compute @workgroup_size(128)
fn conv_depth3_dx(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) lane: u32) {
    depth3(block(g)*128u+lane, true);
}

// Implicit im2col. The 32x16 output tile shares both input taps and filters.
var<workgroup> taps:array<array<f32,32>,8>;
var<workgroup> filters:array<array<f32,17>,8>;
@compute @workgroup_size(16,8)
fn conv_tiled(@builtin(workgroup_id) g:vec3u, @builtin(local_invocation_id) t:vec3u) {
    let tile=block(g);
    let area=p.rows*p.cols;
    let tiles=(area+31u)/32u;
    let per_group=(p.cout+15u)/16u;
    let group=tile/tiles/per_group;
    if group>=p.batch*p.groups {return;}
    let n=group/p.groups;
    let first=tile/tiles%per_group*16u;
    let f=(group%p.groups)*p.cout+first;
    let pix=(tile%tiles)*32u+t.x;
    let taps_per_filter=p.cin*p.kh*p.kw;
    let base=group*p.cin*p.h*p.w;
    let lane=t.y*16u+t.x;
    let row=lane/8u;
    let col=lane%8u;
    var acc=vec4f(0.);
    for(var k=0u;k<taps_per_filter;k+=8u) {
        var weight=0.;
        if first+row<p.cout && k+col<taps_per_filter {
            weight=b[(f+row)*taps_per_filter+k+col];
        }
        filters[col][row]=weight;
        var pair=vec2f(0.);
        if k+t.y<taps_per_filter {
            if pix<area {pair.x=source(base,pix,k+t.y);}
            if pix+16u<area {pair.y=source(base,pix+16u,k+t.y);}
        }
        taps[t.y][t.x]=pair.x;
        taps[t.y][t.x+16u]=pair.y;
        workgroupBarrier();
        for(var j=0u;j<8u;j++) {
            let samples=vec2f(taps[j][t.x],taps[j][t.x+16u]);
            let w=vec2f(filters[j][t.y],filters[j][t.y+8u]);
            acc+=samples.xyxy*w.xxyy;
        }
        workgroupBarrier();
    }
    if first+t.y<p.cout {
        if pix<area {emit(n,f+t.y,pix,acc.x);}
        if pix+16u<area {emit(n,f+t.y,pix+16u,acc.y);}
    }
    if first+t.y+8u<p.cout {
        if pix<area {emit(n,f+t.y+8u,pix,acc.z);}
        if pix+16u<area {emit(n,f+t.y+8u,pix+16u,acc.w);}
    }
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
    var sum=0.;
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

// Same-padded 3x3, unit stride. Each lane accumulates four neighboring
// pixels for each of two filters. Input gradients use the flipped OIHW taps.
var<workgroup> kernel3: array<array<f32, 17>, 9>;

fn apply3(g: vec3u, t: vec3u, transpose: bool) {
    let tile = block(g);
    let pixels = p.w * p.h;
    let slices = pixels / 64u;
    let inputs = select(p.cin, p.cout, transpose);
    let outputs = select(p.cout, p.cin, transpose);
    let first = tile / slices * 16u;
    let group = first / outputs;
    if group >= p.batch * p.groups { return; }
    let pixel = tile % slices * 64u + t.x * 4u;
    let row = pixel / p.w;
    let col = pixel % p.w;
    let channel0 = first % (outputs * p.groups);
    let lane = t.y * 16u + t.x;
    var lo = vec4f(0.);
    var hi = vec4f(0.);
    for (var k = 0u; k < inputs; k++) {
        for (var i = lane; i < 144u; i += 128u) {
            let tap = i % 9u;
            let off = i / 9u;
            let f = channel0 + off;
            let w = select((f * inputs + k) * 9u + tap,
                           ((group % p.groups * inputs + k) * outputs + f % outputs) * 9u + 8u - tap, transpose);
            kernel3[tap][off] = b[w];
        }
        workgroupBarrier();
        for (var r = 0u; r < 3u; r++) {
            let y = row + r - 1u;
            if y >= p.h { continue; }
            let idx = (group * inputs + k) * pixels + y * p.w + col;
            var west = 0.;
            var east = 0.;
            if col != 0u { west = read_value(idx - 1u); }
            if col + 4u < p.w { east = read_value(idx + 4u); }
            let mid = vec4f(read_value(idx), read_value(idx+1u), read_value(idx+2u), read_value(idx+3u));
            let left = vec4f(west, mid.xyz);
            let right = vec4f(mid.yzw, east);
            let offset = r * 3u;
            lo += left * kernel3[offset][t.y];
            lo += mid * kernel3[offset+1u][t.y];
            lo += right * kernel3[offset+2u][t.y];
            hi += left * kernel3[offset][t.y+8u];
            hi += mid * kernel3[offset+1u][t.y+8u];
            hi += right * kernel3[offset+2u][t.y+8u];
        }
        workgroupBarrier();
    }
    if p.bias != 0u {
        lo += vec4f(bias[channel0+t.y]);
        hi += vec4f(bias[channel0+t.y+8u]);
    }
    if p.kind == 1u {
        lo = max(lo,vec4f(0.));
        hi = max(hi,vec4f(0.));
    }
    let dest = (first + t.y) * pixels + pixel;
    for (var j = 0u; j < 4u; j++) {
        write_value(dest+j, lo[j]);
        write_value(dest+8u*pixels+j, hi[j]);
    }
}

@compute @workgroup_size(16,8)
fn conv3(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_id) t:vec3u) {
    apply3(g,t,false);
}

@compute @workgroup_size(16,8)
fn conv3_dx(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_id) t:vec3u) {
    apply3(g,t,true);
}

var<workgroup> dw_row: array<vec3f, 128>;
@compute @workgroup_size(128)
fn conv3_dw(@builtin(workgroup_id) g:vec3u, @builtin(local_invocation_index) lane:u32) {
    let id = block(g);
    let f = id / 3u / p.cin;
    if f >= p.filters { return; }
    let channel = f / p.cout * p.cin + id / 3u % p.cin;
    let pixels = p.h * p.w;
    let extra_x = (p.channels - 1u) * pixels;
    let extra_dy = (p.filters - 1u) * pixels;
    let advance_x = 128u + 128u / pixels * extra_x;
    let advance_dy = 128u + 128u / pixels * extra_dy;
    let step = (128u % pixels) / p.w;
    let column = 128u % p.w;
    let delta = id % 3u - 1u;
    var x = lane % p.w;
    var y = lane / p.w % p.h;
    var src = channel * pixels + lane + lane / pixels * extra_x + delta * p.w;
    var dy = f * pixels + lane + lane / pixels * extra_dy;
    var sum = vec3f(0.);
    // Keep the 128-lane reduction order of conv_dw without inner-loop divides.
    for (var j = lane; j < p.batch * pixels; j += 128u) {
        if y + delta < p.h {
            var vals = vec3f(0., read_value(src), 0.);
            if x != 0u { vals.x = read_value(src - 1u); }
            if x + 1u < p.w { vals.z = read_value(src + 1u); }
            sum += vals * b[dy];
        }
        x += column;
        y += step + select(0u, 1u, x >= p.w);
        x -= select(0u, p.w, x >= p.w);
        src += advance_x + select(0u, extra_x, y >= p.h);
        dy += advance_dy + select(0u, extra_dy, y >= p.h);
        y -= select(0u, p.h, y >= p.h);
    }
    dw_row[lane] = sum;
    workgroupBarrier();
    for (var step = 64u; step>0u; step/=2u) {
        if lane < step { dw_row[lane] += dw_row[lane+step]; }
        workgroupBarrier();
    }
    if lane == 0u {
        write_value(id*3u,dw_row[0].x);
        write_value(id*3u+1u,dw_row[0].y);
        write_value(id*3u+2u,dw_row[0].z);
    }
}

@compute @workgroup_size(128)
fn max_pool2_dx(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32) {
    let id=block(g)*128u+lane;
    if id >= p.batch*p.channels*p.rows*p.cols { return; }
    let base = id/p.cols*2u*p.w;
    let x = id%p.cols*2u;
    let best = winner(base,vec2u(0u,2u),vec2u(x,x+2u));
    let d = b[id];
    for (var j=0u; j<2u; j++) {
        let i=base+x+j*p.w;
        write_value(i,select(0.,d,i==best));
        write_value(i+1u,select(0.,d,i+1u==best));
    }
}

var<workgroup> partial:array<f32,128>;
fn write_sum(index:u32,lane:u32,sum:f32) {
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
    var sum=0.;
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
    var sum=0.;
    for(var j=lane;j<p.batch*area;j+=128u){
        sum+=read_value((j/area*channels+f)*area+j%area);
    }
    write_sum(f,lane,sum);
}

// Volume kernels flatten depth into the stored row count. h3, rows3 and kh3
// are the heights of one plane in the input, output and kernel.
fn volume_value(base:u32, pixel:u32, tap:u32) -> f32 {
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
    var sum = 0.;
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
    var sum = 0.;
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
    var sum=0.;
    for(var j=lane;j<p.batch*area;j+=128u) {
        let n=j/area;
        let pix=j%area;
        let base=(n*p.channels + f/p.cout*p.cin)*p.h*p.w;
        sum+=volume_value(base,pix,id%size)*b[(n*p.filters+f)*area+pix];
    }
    write_sum(id,lane,sum);
}

fn ceil_ratio(v:u32,d:u32) -> u32 {return v/d+select(0u,1u,v%d!=0u);}

// Kind bits: maximum, count padding, adaptive, save winner indices.
fn bounds(o:u32,input:u32,output:u32,k:u32,s:u32,pad:u32)->vec2u {
    if (p.kind&4u)!=0u {
        return vec2u(o*input/output,ceil_ratio((o+1u)*input,output));
    }
    let begin=o*s;
    return vec2u(max(begin,pad)-pad,min(begin+k-pad,input));
}

fn inverse(i:u32,input:u32,output:u32,k:u32,s:u32,pad:u32)->vec2u {
    if (p.kind&4u)!=0u {
        return vec2u(i*output/input,ceil_ratio((i+1u)*output,input));
    }
    let end=i+pad+1u;
    return vec2u(ceil_ratio(max(end,k)-k,s),min(output,ceil_ratio(end,s)));
}

fn winner(base:u32,yr:vec2u,xr:vec2u)->u32{
    var best=base+yr.x*p.w+xr.x;
    var peak=read_value(best);
    for(var y=yr.x;y<yr.y;y++) {
        for(var x=xr.x;x<xr.y;x++){
            let id=base+y*p.w+x;
            let v=read_value(id);
            if v>peak || (bitcast<u32>(v)&0x7fffffffu)>0x7f800000u {
                best=id;
                peak=v;
            }
        }
    }
    return best;
}

fn divisor(yr:vec2u,xr:vec2u)->f32 {
    return select(f32((yr.y-yr.x)*(xr.y-xr.x)), f32(p.kh*p.kw), (p.kind&2u)!=0u);
}

@compute @workgroup_size(128)
fn pool(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32){
    let id=block(g)*128u+lane;
    let plane=id/(p.rows*p.cols);
    if plane>=p.batch*p.channels {return;}
    let base=plane*p.h*p.w;
    let yr=bounds(id/p.cols%p.rows,p.h,p.rows,p.kh,p.sy,p.py);
    let xr=bounds(id%p.cols,p.w,p.cols,p.kw,p.sx,p.px);
    if (p.kind&1u)!=0u {
        let best=winner(base,yr,xr);
        dst[id]=select(a[best],best,(p.kind&8u)!=0u);
    } else {
        var sum=0.;
        for(var y=yr.x;y<yr.y;y++){
            for(var x=xr.x;x<xr.y;x++){
                sum+=read_value(base+y*p.w+x);
            }
        }
        write_value(id,sum/divisor(yr,xr));
    }
}

@compute @workgroup_size(128)
fn pool_dx(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32){
    let id=block(g)*128u+lane;
    let plane=id/(p.h*p.w);
    if plane>=p.batch*p.channels {return;}
    let rows=inverse(id/p.w%p.h,p.h,p.rows,p.kh,p.sy,p.py);
    let cols=inverse(id%p.w,p.w,p.cols,p.kw,p.sx,p.px);
    var sum=0.;
    for(var y=rows.x;y<rows.y;y++) {
        let yr=bounds(y,p.h,p.rows,p.kh,p.sy,p.py);
        for(var x=cols.x;x<cols.y;x++) {
            let xr=bounds(x,p.w,p.cols,p.kw,p.sx,p.px);
            let idx=(plane*p.rows+y)*p.cols+x;
            let d=b[idx];
            if (p.kind&1u)!=0u {
                if a[idx]==id {sum+=d;}
            }else{sum+=d/divisor(yr,xr);}
        }
    }
    write_value(id,sum);
}
