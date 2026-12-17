struct Layout {count:u32, width:u32, height:u32, mode:u32}
@group(0) @binding(0) var<uniform> p:Layout;
@group(0) @binding(1) var<storage,read> x:array<f32>;
@group(0) @binding(2) var<storage,read_write> y:array<f32>;

fn horizontal(i:u32, left:u32, right:u32)->vec2f {
    let v=x[i];
    let near=vec2f(x[i-left],x[i+right]);
    let pair=vec2f(near.x*0.25+v*0.75,v*0.75+near.y*0.25);
    return select(vec2f(v),pair,vec2u(left,right)!=vec2u(0u));
}

@compute @workgroup_size(128)
fn resize_double(@builtin(global_invocation_id) gid:vec3u){
    let i=gid.x+gid.y*65535u*128u;
    if i>=p.count { return; }
    let w=p.width;
    let row=i/w;
    let col=i-row*w;
    let j=(row*2u*w+col)*2u;
    let k=j+2u*w;
    if p.mode==2u {
        y[i]=(x[j]+x[k])+(x[j+1u]+x[k+1u]);
        return;
    }
    var top=vec2f(x[i]);
    var bottom=top;
    if p.mode==1u {
        let r=row%p.height;
        let a=select(0u,1u,col>0u);
        let b=select(0u,1u,col+1u<w);
        let centre=horizontal(i,a,b);
        top=centre;
        bottom=centre;
        if r>0u {top=horizontal(i-w,a,b)*0.25+centre*0.75;}
        if r+1u<p.height {bottom=centre*0.75+horizontal(i+w,a,b)*0.25;}
    }
    y[j]=top.x; y[j+1u]=top.y;
    y[k]=bottom.x; y[k+1u]=bottom.y;
}
