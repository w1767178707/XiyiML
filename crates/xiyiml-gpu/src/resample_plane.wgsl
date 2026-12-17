struct Layout {count:u32, width:u32, height:u32, cols:u32, rows:u32, vertical_first:u32}
@group(0) @binding(0) var<uniform> p:Layout;
@group(0) @binding(1) var<storage,read> x:array<f32>;
@group(0) @binding(2) var<storage,read> tx:array<u32>;
@group(0) @binding(3) var<storage,read> ty:array<u32>;
@group(0) @binding(4) var<storage,read_write> y:array<f32>;

@compute @workgroup_size(256)
fn resample_plane(@builtin(global_invocation_id) gid:vec3u) {
    let i=gid.x+gid.y*65535u*256u;
    if i>=p.count {return;}
    let u=i%p.cols;
    let v=i/p.cols%p.rows;
    let base=i/(p.cols*p.rows)*p.width*p.height;
    let x0=tx[u];let x1=tx[u+1u];
    let y0=ty[v];let y1=ty[v+1u];
    var value=0.;
    if p.vertical_first==0u {
        for(var b=y0;b<y1;b+=2u){
            let row=base+ty[b]*p.width;
            var sum=0.;
            for(var a=x0;a<x1;a+=2u){sum+=x[row+tx[a]]*bitcast<f32>(tx[a+1u]);}
            value+=sum*bitcast<f32>(ty[b+1u]);
        }
    } else {
        for(var a=x0;a<x1;a+=2u){
            let col=base+tx[a];
            var sum=0.;
            for(var b=y0;b<y1;b+=2u){sum+=x[col+ty[b]*p.width]*bitcast<f32>(ty[b+1u]);}
            value+=sum*bitcast<f32>(tx[a+1u]);
        }
    }
    y[i]=value;
}
