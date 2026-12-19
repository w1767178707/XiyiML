struct Params {
    queries:u32, keys:u32, depth:u32, width:u32,
    scale:f32, diagonal:i32, blocks:u32, indirect:u32,
    stride:u32, mask_row:u32, mask_col:u32, mask_head:u32,
}
@group(0) @binding(0) var<uniform> p: Params;
override interleaved: u32 = 0u;
fn head_stride() -> u32 { return select(1u,p.stride,interleaved!=0u); }
@group(0) @binding(1) var<storage, read> queries: array<f32>;
@group(0) @binding(2) var<storage, read> keys: array<f32>;
@group(0) @binding(3) var<storage, read> values: array<f32>;
@group(0) @binding(4) var<storage, read> offsets: array<u32>;
@group(0) @binding(5) var<storage, read_write> output: array<f32>;

@group(0) @binding(6) var<storage, read> bias:array<f32>;
override masked: u32 = 0u;
fn mask_base(head:u32) -> u32 {
    if (p.mask_head & 0x40000000u) != 0u {
        let h = p.mask_head & 0x3fffffffu;
        let plane = select(head % h, head / h, p.mask_head >= 0x80000000u);
        return plane * select(1u,p.queries,p.mask_row != 0u) * select(1u,p.keys,p.mask_col != 0u);
    }
    if p.mask_head >= 0x80000000u {
        return offsets[(p.mask_head & 0x7fffffffu) + head];
    }
    return head * p.mask_head;
}

var<workgroup> q: array<array<f32,17>,64>;
// The transposed K panel becomes a row-major V panel once all logits have been read.
var<workgroup> kv: array<f32,2112>;
var<workgroup> scores: array<array<f32,32>,16>;

@compute @workgroup_size(16,16)
fn attention(@builtin(workgroup_id) tile: vec3u, @builtin(local_invocation_id) lane: vec3u) {
    let x = lane.x;
    let y = lane.y;
    let head = tile.y / p.blocks;
    let col = (tile.y % p.blocks) * 64u + x;
    let row = tile.x * 16u + y;
    var q_start = head*p.queries*p.depth;
    var k_start = head*p.keys*p.depth;
    var v_start = head*p.keys*p.width;
    var dst = head*p.queries*p.width;
    if head_stride() > 1u {
        let batch = head / head_stride() * head_stride();
        let h = head % head_stride();
        q_start = (batch*p.queries+h)*p.depth;
        k_start = (batch*p.keys+h)*p.depth;
        v_start = (batch*p.keys+h)*p.width;
        dst = (batch*p.queries+h)*p.width;
    } else if p.indirect == 1u {
        q_start = offsets[head*3u];
        k_start = offsets[head*3u+1u];
        v_start = offsets[head*3u+2u];
    } else if p.indirect>1u {
        k_start = (head/p.indirect)*p.keys*p.depth;
        v_start = (head/p.indirect)*p.keys*p.width;
    }
    let limit = u32(clamp(i32(row)+p.diagonal+1,0,i32(p.keys)));
    let end = u32(clamp(i32(min(tile.x*16u+16u,p.queries))+p.diagonal,0,i32(p.keys)));
    var acc = vec4f(0.);
    var sum = 0.;
    var peak = -3.402823466e+38f;
    for (var start = 0u; start < end; start += 32u) {
        var dot_product = vec2f(0.);
        for (var base = 0u; base < p.depth; base += 64u) {
            for (var d = x; d < 64u; d += 16u) {
                let feature = base+d;
                if start == 0u || p.depth > 64u {
                    var a = 0.;
                    if row < p.queries && feature < p.depth {
                        a = queries[q_start+row*head_stride()*p.depth+feature];
                    }
                    q[d][y] = a;
                }
                for (var j=y; j<32u; j+=16u) {
                    var b = 0.;
                    if start+j < end && feature < p.depth {
                        b = keys[k_start+(start+j)*head_stride()*p.depth+feature];
                    }
                    kv[d*33u+j] = b;
                }
            }
            workgroupBarrier();
            for (var d = 0u; d < min(64u,p.depth-base); d++) {
                let idx = d*33u + x;
                dot_product += q[d][y] * vec2f(kv[idx],kv[idx+16u]);
            }
            workgroupBarrier();
        }

        let cols = vec2u(start+x,start+x+16u);
        var valid = cols < vec2u(limit);
        var scaled = dot_product*p.scale;
        if masked!=0u {
            let addr = mask_base(head)+min(row,p.queries-1u)*p.mask_row;
            let bc = min(cols,vec2u(p.keys-1u))*p.mask_col;
            let b = vec2f(bias[addr+bc.x],bias[addr+bc.y]);
            scaled += b;
            valid = valid & (bitcast<vec2u>(b)!=vec2u(0xff800000u));
        }
        let logits = select(vec2f(-3.402823466e+38f),scaled,valid);
        scores[y][x] = max(logits.x,logits.y);
        for (var j=y; j<32u; j+=16u) {
            for (var c=0u; c<64u; c+=16u) {
                var v = 0.;
                if start+j < end && col+c < p.width {
                    v = values[v_start+(start+j)*head_stride()*p.width+col+c];
                }
                kv[j*64u+x+c] = v;
            }
        }
        workgroupBarrier();
        var next = peak;
        for (var j=0u; j<16u; j++) { next = max(next,scores[y][j]); }
        let correction = exp(peak-next);
        peak = next;
        let weights = select(vec2f(0.),exp(logits-vec2f(peak)),valid);
        workgroupBarrier();
        scores[y][x] = weights.x;
        scores[y][x+16u] = weights.y;
        workgroupBarrier();
        sum *= correction;
        acc *= correction;
        for (var j=0u; j<32u; j++) {
            let w = scores[y][j];
            let idx = j*64u + x;
            sum += w;
            acc += w*vec4f(kv[idx],kv[idx+16u],kv[idx+32u],kv[idx+48u]);
        }
        workgroupBarrier();
    }
    if row < p.queries {
        if sum > 0. { acc /= sum; }
        for (var c=0u; c<4u; c++) {
            if col+c*16u < p.width {
                output[dst+row*head_stride()*p.width+col+c*16u] = acc[c];
            }
        }
    }
}

// Each of the 128 lanes contracts two query rows with four keys at a time.
// Reuse the transposed key panel for the row-major values of this tile.
@group(0) @binding(1) var<storage,read> queries4:array<vec4f>;
@group(0) @binding(2) var<storage,read> keys4:array<vec4f>;
@group(0) @binding(3) var<storage,read> values4:array<vec4f>;
@group(0) @binding(5) var<storage,read_write> output4:array<vec4f>;
var<workgroup> tile_peak:array<array<vec2f,8>,16>;
var<workgroup> q64:array<array<vec2f,16>,64>;
var<workgroup> panel:array<vec4f,512>;
// Four extra pairs separate rows of a warp across shared-memory banks.
var<workgroup> w:array<array<vec2f,36>,16>;

// Group consecutive features and values to expose independent memory operations
// without changing the order of either reduction.
fn key_step(d:u32, x:u32, y:u32, sums:mat4x2f)->mat4x2f {
    let a=q64[d][y];
    let b=panel[d*8u+((x+d)%8u)];
    return sums+mat4x2f(a*b.x,a*b.y,a*b.z,a*b.w);
}

struct Mix { total:vec2f, rows:mat4x4f }
fn value_step(j:u32,x:u32,y:u32,m:Mix)->Mix {
    let a=w[y][j];
    let l=panel[j*16u+x];
    let r=panel[j*16u+x+8u];
    return Mix(m.total+a,m.rows+mat4x4f(a.x*l,a.x*r,a.y*l,a.y*r));
}

struct Logits { value:vec2f, valid:vec2<bool> }
fn logits64(dots:vec2f, col:u32, rows:vec2u, head:u32, limit:vec2i)->Logits {
    var valid = vec2i(i32(col))<limit;
    var scaled = dots*p.scale;
    if masked!=0u {
        let addr = mask_base(head)+min(col,p.keys-1u)*p.mask_col;
        let b = vec2f(bias[addr+rows.x*p.mask_row],bias[addr+rows.y*p.mask_row]);
        scaled += b;
        valid = valid & (bitcast<vec2u>(b)!=vec2u(0xff800000u));
    }
    return Logits(select(vec2f(-3.402823466e+38f),scaled,valid),valid);
}

fn key_step8(f:u32, x:u32, y:u32, input:mat4x2f)->mat4x2f {
    var dots=input;
    dots = key_step(f+0u,x,y,dots);
    dots = key_step(f+1u,x,y,dots);
    dots = key_step(f+2u,x,y,dots);
    dots = key_step(f+3u,x,y,dots);
    dots = key_step(f+4u,x,y,dots);
    dots = key_step(f+5u,x,y,dots);
    dots = key_step(f+6u,x,y,dots);
    dots = key_step(f+7u,x,y,dots);
    return dots;
}

fn value_step8(f:u32, x:u32, y:u32, input:Mix)->Mix {
    var mix=input;
    mix = value_step(f+0u,x,y,mix);
    mix = value_step(f+1u,x,y,mix);
    mix = value_step(f+2u,x,y,mix);
    mix = value_step(f+3u,x,y,mix);
    mix = value_step(f+4u,x,y,mix);
    mix = value_step(f+5u,x,y,mix);
    mix = value_step(f+6u,x,y,mix);
    mix = value_step(f+7u,x,y,mix);
    return mix;
}

@compute @workgroup_size(8,16)
fn attention64(@builtin(workgroup_id) grid:vec3u, @builtin(local_invocation_id) tid:vec3u, @builtin(local_invocation_index) lane:u32) {
    // Schedule the longest causal tiles first across heads to balance the work.
    var tile = grid.xy;
    if p.diagonal < i32(p.keys) {
        tile = vec2u((p.queries-1u)/32u-grid.y,grid.x);
    }
    let x = tid.x;
    let y = tid.y;
    let first = tile.x*32u;
    var q_start = tile.y*p.queries*64u;
    var k_start = tile.y*p.keys*64u;
    var v_start = k_start;
    var out_start = q_start;
    if p.stride>1u {
        let head=tile.y%p.stride;
        q_start=((tile.y-head)*p.queries+head)*64u;
        k_start=((tile.y-head)*p.keys+head)*64u;
        v_start=k_start;
        out_start=q_start;
    } else if p.indirect == 1u {
        q_start = offsets[tile.y*3u];
        k_start = offsets[tile.y*3u+1u];
        v_start = offsets[tile.y*3u+2u];
    } else if p.indirect > 1u {
        k_start = (tile.y/p.indirect)*p.keys*64u;
        v_start = k_start;
    }
    let rows = min(vec2u(first+y,first+y+16u),vec2u(p.queries-1u));
    let limit = min(vec2i(i32(first+y)+p.diagonal+1)+vec2i(0,16),vec2i(i32(p.keys)));
    let end = u32(clamp(i32(min(first+32u,p.queries))+p.diagonal,0,i32(p.keys)));
    for (var j=x; j<16u; j+=8u) {
        let left = queries4[q_start/4u+rows.x*p.stride*16u+j];
        let right = queries4[q_start/4u+rows.y*p.stride*16u+j];
        q64[j*4u][y]=vec2f(left.x,right.x);
        q64[j*4u+1u][y]=vec2f(left.y,right.y);
        q64[j*4u+2u][y]=vec2f(left.z,right.z);
        q64[j*4u+3u][y]=vec2f(left.w,right.w);
    }
    var peak = vec2f(-3.402823466e+38f);
    var mix = Mix(vec2f(0.),mat4x4f());
    for (var base = 0u;base<end;base += 32u) {
        // Transpose four keys in registers before sharing them across query rows.
        let d=(lane%16u)*4u;
        let j=lane/16u;
        let row=min(vec4u(base+j)+vec4u(0u,8u,16u,24u),vec4u(end-1u));
        let k=vec4u(k_start/4u+d/4u)+row*(p.stride*16u);
        let vectors=transpose(mat4x4f(keys4[k.x],keys4[k.y],keys4[k.z],keys4[k.w]));
        for(var i=0u;i<4u;i++){
            panel[(d+i)*8u+((j+d+i)%8u)]=vectors[i];
        }
        // Fetch values while computing Q.K, then recycle the key panel.
        let v=vec4u(v_start/4u+d/4u)+row*(p.stride*16u);
        let vals=mat4x4f(values4[v.x],values4[v.y],values4[v.z],values4[v.w]);
        workgroupBarrier();
        var dots=mat4x2f();
        dots = key_step8(0u,x,y,dots);
        dots = key_step8(8u,x,y,dots);
        dots = key_step8(16u,x,y,dots);
        dots = key_step8(24u,x,y,dots);
        dots = key_step8(32u,x,y,dots);
        dots = key_step8(40u,x,y,dots);
        dots = key_step8(48u,x,y,dots);
        dots = key_step8(56u,x,y,dots);
        workgroupBarrier();
        let a=logits64(dots[0],base+x,rows,tile.y,limit);
        let b=logits64(dots[1],base+x+8u,rows,tile.y,limit);
        let c=logits64(dots[2],base+x+16u,rows,tile.y,limit);
        let e=logits64(dots[3],base+x+24u,rows,tile.y,limit);
        tile_peak[y][x] = max(max(max(a.value,b.value),c.value),e.value);
        panel[lane]=vals[0];
        panel[lane+128u]=vals[1];
        panel[lane+256u]=vals[2];
        panel[lane+384u]=vals[3];
        workgroupBarrier();
        var next = peak;
        for (var i = 0u; i<8u; i++) { next = max(next,tile_peak[y][i]); }
        let correction = exp(peak-next);
        peak = next;
        w[y][x] = select(vec2f(0.),exp(a.value-next),a.valid);
        w[y][x+8u] = select(vec2f(0.),exp(b.value-next),b.valid);
        w[y][x+16u] = select(vec2f(0.),exp(c.value-next),c.valid);
        w[y][x+24u] = select(vec2f(0.),exp(e.value-next),e.valid);
        workgroupBarrier();
        mix.total*=correction;
        mix.rows[0]*=correction.x;
        mix.rows[1]*=correction.x;
        mix.rows[2]*=correction.y;
        mix.rows[3]*=correction.y;
        mix = value_step8(0u,x,y,mix);
        mix = value_step8(8u,x,y,mix);
        mix = value_step8(16u,x,y,mix);
        mix = value_step8(24u,x,y,mix);
        workgroupBarrier();
    }
    let den = select(vec2f(1.),mix.total,mix.total>vec2f(0.));
    let dst = out_start/4u+(first+y)*p.stride*16u+x;
    if first+y>=p.queries { return; }
    output4[dst] = mix.rows[0]/den.x;
    output4[dst+8u] = mix.rows[1]/den.x;
    if first+y+16u>=p.queries { return; }
    output4[dst+256u*p.stride] = mix.rows[2]/den.y;
    output4[dst+256u*p.stride+8u] = mix.rows[3]/den.y;
}
