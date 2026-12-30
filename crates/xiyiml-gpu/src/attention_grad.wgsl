struct Params {
    m:u32, n:u32, d:u32, width:u32,
    scale:f32, diag:i32, indirect:u32, heads:u32,
    first:u32, rows:u32, tiles:u32, stride:u32,
    mask_row:u32, mask_col:u32, mask_head:u32, mask_mode:u32,
}
@group(0) @binding(0) var<uniform> p: Params;
override interleaved: u32 = 0u;
// The dropout path needs P on its own, before the value product.
override probabilities_only: u32 = 0u;
fn head_stride() -> u32 { return select(1u,p.stride,interleaved!=0u); }
@group(0) @binding(1) var<storage,read_write> prob:array<f32>;
@group(0) @binding(2) var<storage,read_write> delta:array<f32>;
@group(0) @binding(3) var<storage,read> offsets:array<u32>;

fn base_row(head:u32,rows:u32)->u32 {
    if head_stride()==1u {return head*rows;}
    return (head/head_stride())*head_stride()*rows+head%head_stride();
}

fn start(head:u32, index:u32)->u32{
    if head_stride()>1u {
        return base_row(head,select(p.n,p.m,index==0u))*select(p.d,p.width,index==2u);
    }
    if p.indirect==1u {return offsets[3u*head+index];}
    if index==0u {return head*p.m*p.d;}
    return (head/max(1u,p.indirect))*p.n*select(p.d,p.width,index==2u);
}

@group(0) @binding(4) var<storage,read> q:array<f32>;
@group(0) @binding(5) var<storage,read> k:array<f32>;
@group(0) @binding(6) var<storage,read> v:array<f32>;
@group(0) @binding(7) var<storage,read> dy:array<f32>;

@group(0) @binding(8) var<storage,read> bias:array<f32>;
override masked: u32 = 0u;
override directional: u32 = 0u;
fn mask_base(head:u32) -> u32 {
    if (p.mask_head & 0x40000000u) != 0u {
        let h = p.mask_head & 0x3fffffffu;
        let plane = select(head % h, head / h, p.mask_head >= 0x80000000u);
        return plane * select(1u,p.m,p.mask_row != 0u) * select(1u,p.n,p.mask_col != 0u);
    }
    if p.mask_head >= 0x80000000u {
        return offsets[(p.mask_head & 0x7fffffffu) + head];
    }
    return head * p.mask_head;
}

var<workgroup> left:array<array<f32,33>,16>;
var<workgroup> right:array<array<f32,33>,16>;

fn product(a:u32,b:u32,qi:u32,ki:u32,lane:u32,tid:vec3u,da:bool,db:bool)->array<vec2f,4> {
    let w=select(p.d,p.width,da && db);
    var sums:array<vec2f,4>;
    for(var base=0u;base<w;base+=16u){
        for(var i=lane;i<512u;i+=128u){
            let j=i/16u;
            let t=i%16u;
            var x=0.;
            var y=0.;
            if base+t<w {
                if qi+j<p.rows {
                    let idx=a+(p.first+qi+j)*head_stride()*w+base+t;
                    if da {x=dy[idx];}else{x=q[idx];}
                }
                if ki+j<p.n {
                    let idx=b+(ki+j)*head_stride()*w+base+t;
                    if db {y=v[idx];}else{y=k[idx];}
                }
            }
            left[t][j]=x;
            right[t][j]=y;
        }
        workgroupBarrier();
        for(var i=0u;i<16u;i++){
            let pair=vec2f(right[i][tid.x],right[i][tid.x+16u]);
            sums[0]+=left[i][tid.y]*pair;
            sums[1]+=left[i][tid.y+8u]*pair;
            sums[2]+=left[i][tid.y+16u]*pair;
            sums[3]+=left[i][tid.y+24u]*pair;
        }
        workgroupBarrier();
    }
    return sums;
}

@compute @workgroup_size(16,8)
fn scores(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_id) tid:vec3u,@builtin(local_invocation_index) lane:u32){
    let block=g.x+g.y*65535u;
    let head=block/p.tiles;
    if head>=p.heads{return;}
    let cols=(p.n+31u)/32u;
    let qi=(block%p.tiles)/cols*32u;
    let ki=(block%cols)*32u;
    if i32(ki)>=i32(p.first+qi+32u)+p.diag{return;}
    let a=start(head,0u);
    let b=start(head,1u);
    let qk=product(a,b,qi,ki,lane,tid,false,false);
    var ov:array<vec2f,4>;
    if directional!=0u {
        // JVP binds (dK,dQ) in place of (V,dY). Reuse the same row
        // normalization and scale for dQ K^T + Q dK^T.
        let left_term=product(a,b,qi,ki,lane,tid,true,false);
        let right_term=product(a,b,qi,ki,lane,tid,false,true);
        for(var i=0u;i<4u;i++){ov[i]=left_term[i]+right_term[i];}
    } else if probabilities_only==0u {
        ov=product(base_row(head,p.m)*p.width,start(head,2u),qi,ki,lane,tid,true,true);
    }
    for(var i=0u;i<4u;i++){
        let row=qi+tid.y+8u*i;
        if row<p.rows {
            for(var j=0u;j<2u;j++){
                let col=ki+tid.x+16u*j;
                if col<p.n && i32(col)<=i32(p.first+row)+p.diag {
                    let idx=(head*p.rows+row)*p.n+col;
                    var score=qk[i][j]*p.scale;
                    if masked!=0u || ((directional!=0u || probabilities_only!=0u) && p.mask_mode==1u){
                        let addr=mask_base(head)+(p.first+row)*p.mask_row+col*p.mask_col;
                        score+=bias[addr];
                    } else if p.mask_mode>1u && col>row && col<p.n-(p.mask_mode-1u) {
                        score=bitcast<f32>(0xff800000u);
                    }
                    prob[idx]=score;
                    if probabilities_only==0u {delta[idx]=ov[i][j];}
                }
            }
        }
    }
}

var<workgroup> reduce:array<vec2f,128>;
fn aggregate(x:vec2f,lane:u32,peak:bool)->vec2f{
    reduce[lane]=x;
    workgroupBarrier();
    for(var step=64u;step>0u;step>>=1u){
        if lane<step{
            let a=reduce[lane];
            let b=reduce[lane+step];
            reduce[lane]=select(a+b,max(a,b),peak);
        }
        workgroupBarrier();
    }
    let ans=reduce[0];
    workgroupBarrier();
    return ans;
}

// Cache scores and dY.V in registers when the row fits in eight waves of loads.
fn normalize_cached(base:u32,lane:u32,limit:u32,visible:u32){
    var peak=-3.402823466e+38f;
    var probs:array<f32,8>;
    var deltas:array<f32,8>;
    for(var k=0u; k<8u; k++){
        let i=lane+k*128u;
        if i<limit{
            probs[k]=prob[base+i];
            if probabilities_only==0u {deltas[k]=delta[base+i];}
            peak=max(peak,probs[k]);
        }
    }
    peak=aggregate(vec2f(peak),lane,true).x;
    var acc=vec2f(0.);
    for(var k=0u; k<8u; k++){
        let i=lane+k*128u;
        let w=select(0.,exp(probs[k]-peak),i<limit);
        probs[k]=w;
        acc+=w*vec2f(1.,deltas[k]);
    }
    let totals=aggregate(acc,lane,false);
    let inv=1./select(1.,totals.x,totals.x>0.);
    let mean=totals.y*inv;
    for(var k=0u; k<8u; k++){
        let i=lane+k*128u;
        if i<visible {
            let w=probs[k]*inv;
            prob[base+i]=w;
            if probabilities_only==0u {delta[base+i]=w*(deltas[k]-mean)*p.scale;}
        }
    }
}

@compute @workgroup_size(128)
fn normalize(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32){
    let row=g.x+g.y*65535u;
    if row>=p.rows*p.heads{return;}
    let limit=u32(clamp(i32(p.first+row%p.rows)+p.diag+1,0,i32(p.n)));
    let base=row*p.n;
    // Each 32-row dQ group reads up to the tile diagonal. dK/dV read 32-column groups.
    let last=p.first+((row%p.rows)&~31u)+32u;
    let end=u32(clamp(i32(last)+p.diag,0,i32(p.n)));
    // A short final dK/dV panel can read all columns when its starting row is clamped.
    let visible=select(p.n,min((end+31u)&~31u,p.n),p.rows%16u==0u && probabilities_only==0u && directional==0u);
    if p.n<=1024u {
        normalize_cached(base,lane,limit,visible);
        return;
    }
    var peak=-3.402823466e+38f;
    for(var i=lane;i<limit;i+=128u){peak=max(peak,prob[base+i]);}
    peak=aggregate(vec2f(peak),lane,true).x;
    var acc=vec2f(0.);
    for(var i=lane;i<limit;i+=128u){
        let w=exp(prob[base+i]-peak);
        prob[base+i]=w;
        acc.x+=w;
        if probabilities_only==0u {acc.y+=w*delta[base+i];}
    }
    let totals=aggregate(acc,lane,false);
    let inv=1./select(1.,totals.x,totals.x>0.);
    let mean=totals.y*inv;
    for(var i=lane;i<visible;i+=128u){
        let idx=base+i;
        if i<limit{
            let w=prob[idx]*inv;
            prob[idx]=w;
            if probabilities_only==0u {delta[idx]=w*(delta[idx]-mean)*p.scale;}
        }else{
            prob[idx]=0.;
            if probabilities_only==0u {delta[idx]=0.;}
        }
    }
}

// The VJP entry points use one matrix operand each.
@group(0) @binding(4) var<storage,read> matrix:array<f32>;
@group(0) @binding(5) var<storage,read_write> grad:array<f32>;

var<workgroup> panel:array<array<vec4f,8>,16>;
fn step(i:u32,tid:vec3u,sums:mat2x4f)->mat2x4f {
    let l=vec2f(left[i][tid.y],left[i][tid.y+16u]);
    let r=panel[i][tid.x];
    return sums+mat2x4f(l.x*r, l.y*r);
}
fn gradient(g:vec3u,tid:vec3u,lane:u32,mode:u32){
    let block=g.x+g.y*65535u;
    let head=block/p.tiles;
    if head>=p.heads{return;}
    let trans=mode!=0u;
    let w=select(p.d,p.width,mode==2u);
    let rows=select(p.rows,p.n,trans);
    let inner=select(p.n,p.rows,trans);
    let cols=(w+31u)/32u;
    let r=(block%p.tiles)/cols*32u;
    let c=(block%cols)*32u;
    var src=start(head,1u);
    if mode==1u{src=start(head,0u)+p.first*head_stride()*p.d;}
    if mode==2u{src=(base_row(head,p.m)+p.first*head_stride())*p.width;}
    // dQ only reads visible keys. dK and dV start at the first query that can see this tile.
    let end=select(u32(clamp(i32(p.first+r+32u)+p.diag,0,i32(inner))),inner,trans);
    let begin=select(0u,u32(clamp(i32(r)-p.diag-i32(p.first),0,i32(inner)))&~15u,trans);
    var sums=mat2x4f();
    for(var base=begin;base<end;base+=16u){
        for(var ii=0u;ii<512u;ii+=128u){
            let i=lane+ii;
            let t=i%16u;
            let j=i/16u;
            var x=0.;
            // Read adjacent keys even for dK and dV. Transpose in shared memory.
            let a=select(t,i/32u,trans);
            let b=select(j,i%32u,trans);
            if r+b<rows && base+a<inner {
                let idx=head*p.rows*p.n+select((r+b)*p.n+base+a,(base+a)*p.n+r+b,trans);
                if mode==2u {x=prob[idx];} else {x=delta[idx];}
            }
            left[a][b]=x;
        }
        var y=vec4f(0.);
        let col=c+tid.x*4u;
        if base+tid.y<inner && col<w {
            let addr=src+(base+tid.y)*head_stride()*w+col;
            if col+3u<w {
                y=vec4f(matrix[addr],matrix[addr+1u],matrix[addr+2u],matrix[addr+3u]);
            }else{
                for(var j=0u;j<w-col;j++){y[j]=matrix[addr+j];}
            }
        }
        panel[tid.y][tid.x]=y;
        workgroupBarrier();
        for(var i=0u;i<16u;i+=8u){
            sums=step(i+0u,tid,sums);
            sums=step(i+1u,tid,sums);
            sums=step(i+2u,tid,sums);
            sums=step(i+3u,tid,sums);
            sums=step(i+4u,tid,sums);
            sums=step(i+5u,tid,sums);
            sums=step(i+6u,tid,sums);
            sums=step(i+7u,tid,sums);
        }
        workgroupBarrier();
    }
    let dst=select(base_row(head,p.m)+p.first*head_stride(),base_row(head,p.n),trans);
    for(var i=0u;i<2u;i++){
        let row=r+tid.y+16u*i;
        if row<rows {
            for(var j=0u;j<4u;j++){
                let col=c+tid.x*4u+j;
                if col<w {
                    let idx=(dst+row*head_stride())*w+col;
                    var x=sums[i][j];
                    if trans && p.first>0u{x+=grad[idx];}
                    grad[idx]=x;
                }
            }
        }
    }
}

@compute @workgroup_size(8,16)
fn query_grad(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_id) tid:vec3u,@builtin(local_invocation_index) lane:u32){
    gradient(g,tid,lane,0u);
}
@compute @workgroup_size(8,16)
fn key_grad(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_id) tid:vec3u,@builtin(local_invocation_index) lane:u32){
    gradient(g,tid,lane,1u);
}
@compute @workgroup_size(8,16)
fn value_grad(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_id) tid:vec3u,@builtin(local_invocation_index) lane:u32){
    gradient(g,tid,lane,2u);
}


// Both adjoints share one row reduction. A fully masked row has P=dP=0.
@group(0) @binding(3) var<storage,read> probability:array<f32>;
@group(0) @binding(4) var<storage,read> tangent:array<f32>;
@group(0) @binding(5) var<storage,read> seed:array<f32>;
@group(0) @binding(6) var<storage,read> dseed:array<f32>;

@compute @workgroup_size(128)
fn softmax_pullback(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32) {
    let row=g.x+g.y*65535u;
    if row>=p.m {return;}
    let base=row*p.n;
    var acc=vec2f(0.);
    for(var col=lane;col<p.n;col+=128u){
        let i=base+col;
        acc+=vec2f(probability[i]*seed[i],tangent[i]*seed[i]+probability[i]*dseed[i]);
    }
    let projection=aggregate(acc,lane,false);
    for(var col=lane;col<p.n;col+=128u){
        let i=base+col;
        let residual=vec2f(seed[i],dseed[i])-projection;
        prob[i]=p.scale*probability[i]*residual.x;
        delta[i]=p.scale*(tangent[i]*residual.x+probability[i]*residual.y);
    }
}
