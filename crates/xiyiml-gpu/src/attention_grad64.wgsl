// Full 32 x 32 score tiles, width 64. The operands fit entirely in shared memory.
var<workgroup> q_tile: array<array<vec4f, 33>, 16>;
var<workgroup> k_tile: array<array<vec4f, 33>, 16>;
@group(0) @binding(4) var<storage,read> q4: array<vec4f>;
@group(0) @binding(5) var<storage,read> k4: array<vec4f>;
@group(0) @binding(6) var<storage,read> v4: array<vec4f>;
@group(0) @binding(7) var<storage,read> dy4: array<vec4f>;

fn dot_step(s:mat4x2f, i:u32, tid:vec3u) -> mat4x2f {
    var sums=s;
    let r0=k_tile[i][tid.x];
    let r1=k_tile[i][tid.x+16u];
    let l0=q_tile[i][tid.y];
    let l1=q_tile[i][tid.y+8u];
    let l2=q_tile[i][tid.y+16u];
    let l3=q_tile[i][tid.y+24u];
    for (var j=0u; j<4u; j++) {
        let pair=vec2f(r0[j],r1[j]);
        sums[0]+=l0[j]*pair;
        sums[1]+=l1[j]*pair;
        sums[2]+=l2[j]*pair;
        sums[3]+=l3[j]*pair;
    }
    return sums;
}

fn dots(a:u32, b:u32, tid:vec3u, diff:bool) -> mat4x2f {
    for (var i=tid.y; i<32u; i+=8u) {
        let j=i*head_stride()*16u+tid.x;
        if diff {
            q_tile[tid.x][i]=dy4[a+j];
            k_tile[tid.x][i]=v4[b+j];
        } else {
            q_tile[tid.x][i]=q4[a+j];
            k_tile[tid.x][i]=k4[b+j];
        }
    }
    workgroupBarrier();
    var sums=mat4x2f();
    for (var i=0u; i<16u; i+=4u) {
        sums=dot_step(sums,i,tid);
        sums=dot_step(sums,i+1u,tid);
        sums=dot_step(sums,i+2u,tid);
        sums=dot_step(sums,i+3u,tid);
    }
    return sums;
}

@compute @workgroup_size(16,8)
fn scores64(@builtin(workgroup_id) g:vec3u, @builtin(local_invocation_id) tid:vec3u) {
    let block=g.x+g.y*65535u;
    let head=block/p.tiles;
    if head>=p.heads{return;}
    let qi=(block%p.tiles)/(p.n/32u)*32u;
    let ki=(block%(p.n/32u))*32u;
    if i32(ki)>=i32(p.first+qi+32u)+p.diag{return;}
    let qoff=(p.first+qi)*head_stride()*16u;
    let koff=ki*head_stride()*16u;
    let qk=dots(start(head,0u)/4u+qoff, start(head,1u)/4u+koff, tid, false);
    workgroupBarrier();
    let ov=dots(base_row(head,p.m)*16u+qoff, start(head,2u)/4u+koff, tid, true);
    for (var i=0u; i<4u; i++) {
        let row=qi+tid.y+i*8u;
        let idx=(head*p.rows+row)*p.n+ki+tid.x;
        var value=qk[i]*p.scale;
        if p.mask_mode==1u {
            let addr=mask_base(head)+(p.first+row)*p.mask_row+(ki+tid.x)*p.mask_col;
            value+=vec2f(bias[addr],bias[addr+16u*p.mask_col]);
        }
        prob[idx]=value.x;
        prob[idx+16u]=value.y;
        delta[idx]=ov[i].x;
        delta[idx+16u]=ov[i].y;
    }
}

// Each warp shares a 16 x 64 strip across four output rows per lane.
@group(0) @binding(4) var<storage,read> src4:array<vec4f>;
@group(0) @binding(5) var<storage,read_write> dst4:array<vec4f>;
@group(0) @binding(1) var<storage,read_write> prob4:array<vec4f>;
@group(0) @binding(2) var<storage,read_write> delta4:array<vec4f>;
var<workgroup> scores4:array<array<vec4f,9>,32>;
var<workgroup> other:array<array<vec4f,16>,32>;

fn update64(acc:mat4x4f, tid:vec3u, k:u32) -> mat4x4f {
    let a=scores4[k][tid.y];
    let b=other[k][tid.x];
    return acc+mat4x4f(a.x*b,a.y*b,a.z*b,a.w*b);
}

fn grad64(g:vec3u, tid:vec3u, lane:u32, mode:u32) {
    let block=g.x+g.y*65535u;
    if block>=p.tiles*p.heads{return;}
    let trans=mode!=0u;
    // Distribute long causal tiles across heads first. dQ is longest at the end.
    let causal=p.diag<i32(p.n);
    let head=select(block/p.tiles,block%p.heads,causal);
    let inner=select(p.n,p.rows,trans);
    let index=block/p.heads;
    let r=select(block%p.tiles,select(p.tiles-1u-index,index,trans),causal)*32u;
    let end=select(u32(clamp(i32(p.first+r+32u)+p.diag,0,i32(inner))),inner,trans);
    let begin=select(0u,u32(clamp(i32(r)-p.diag-i32(p.first),0,i32(inner)))&~15u,trans);
    var src=start(head,1u)/4u;
    if mode==1u {src=start(head,0u)/4u+p.first*head_stride()*16u;}
    if mode==2u {src=(base_row(head,p.m)+p.first*head_stride())*16u;}
    let a0=head*p.rows*p.n;
    let col=lane%8u*4u;
    let row=lane/8u;
    var sums=mat4x4f();
    for (var base=begin; base<end; base+=16u) {
        let tile=base&16u;
        let pos=src+(base+tid.y)*head_stride()*16u+tid.x;
        other[tile+tid.y][tid.x]=src4[pos];
        other[tile+tid.y+8u][tid.x]=src4[pos+8u*head_stride()*16u];
        if trans {
            let idx=(a0+(base+row)*p.n+r+col)/4u;
            if mode==2u {
                scores4[tile+row][lane%8u]=prob4[idx];
            } else {
                scores4[tile+row][lane%8u]=delta4[idx];
            }
        } else {
            let idx=(a0+(r+tid.y*4u)*p.n+base+tid.x)/4u;
            let j=tid.x%4u;
            scores4[tile+tid.x][tid.y]=vec4f(delta4[idx][j],delta4[idx+p.n/4u][j],delta4[idx+2u*p.n/4u][j],delta4[idx+3u*p.n/4u][j]);
        }
        workgroupBarrier();
        sums=update64(sums,tid,tile+0u);
        sums=update64(sums,tid,tile+1u);
        sums=update64(sums,tid,tile+2u);
        sums=update64(sums,tid,tile+3u);
        sums=update64(sums,tid,tile+4u);
        sums=update64(sums,tid,tile+5u);
        sums=update64(sums,tid,tile+6u);
        sums=update64(sums,tid,tile+7u);
        sums=update64(sums,tid,tile+8u);
        sums=update64(sums,tid,tile+9u);
        sums=update64(sums,tid,tile+10u);
        sums=update64(sums,tid,tile+11u);
        sums=update64(sums,tid,tile+12u);
        sums=update64(sums,tid,tile+13u);
        sums=update64(sums,tid,tile+14u);
        sums=update64(sums,tid,tile+15u);
    }
    let dst=select(base_row(head,p.m)+p.first*head_stride(),base_row(head,p.n),trans);
    for(var i=0u;i<4u;i++){
        let idx=(dst+(r+tid.y*4u+i)*head_stride())*16u+tid.x;
        var x=sums[i];
        if trans && p.first!=0u {x+=dst4[idx];}
        dst4[idx]=x;
    }
}

@compute @workgroup_size(16,8)
fn query_grad64(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_id) tid:vec3u,@builtin(local_invocation_index) lane:u32){
    grad64(g,tid,lane,0u);
}
@compute @workgroup_size(16,8)
fn key_grad64(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_id) tid:vec3u,@builtin(local_invocation_index) lane:u32){
    grad64(g,tid,lane,1u);
}
@compute @workgroup_size(16,8)
fn value_grad64(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_id) tid:vec3u,@builtin(local_invocation_index) lane:u32){
    grad64(g,tid,lane,2u);
}
