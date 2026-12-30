alias GridReal = f64;
fn nonfinite(v:f64)->bool {return !real_finite(v);}
fn is_nan(v:f64)->bool {return v!=v;}

// Build the transpose of the sampling map once for all channels. Integer
// links collect overlapping taps without floating-point scatter or locks.
struct Edge { next:u32, weight:f64 }
@group(0) @binding(4) var<storage, read> dx:array<f64>;
@group(0) @binding(5) var<storage, read> dgrid:array<f64>;
@group(0) @binding(6) var<storage, read> dy:array<f64>;
@group(0) @binding(7) var<storage, read_write> heads:array<atomic<u32>>;
@group(0) @binding(8) var<storage, read_write> edges:array<Edge>;

// The gather pass needs only the cotangent, links and output.
@group(0) @binding(1) var<storage, read> grad:array<f64>;
@group(0) @binding(2) var<storage, read> first:array<u32>;
@group(0) @binding(4) var<storage, read> links:array<Edge>;

fn direction(point:u32) -> vec3<f64> {
    let i=point*cfg.dim;
    if cfg.dim==2u {return vec3<f64>(dgrid[i],dgrid[i+1u],0.);}
    return vec3<f64>(dgrid[i],dgrid[i+1u],dgrid[i+2u]);
}
fn slopes(a:Tap,b:Tap,z:Tap)->vec3<f64>{
    return vec3<f64>(a.slope*b.weight*z.weight,a.weight*b.slope*z.weight,a.weight*b.weight*z.slope);
}
fn second(axis_coord:vec2<f64>,i:u32)->f64{
    if cfg.taps!=4u {return 0.;}
    let t=abs((axis_coord.x-floor(axis_coord.x))-(f64(i)-1.));
    return select(7.5-4.5*t,7.5*t-4.5,t<=1.)*axis_coord.y*axis_coord.y;
}
fn taps_z()->u32{return select(1u,cfg.taps,cfg.dim==3u);}
fn degree()->u32{return taps_z()*cfg.taps*cfg.taps;}

@compute @workgroup_size(128)
fn grid_apply(@builtin(global_invocation_id) gid:vec3u){
    let id=gid.x+gid.y*65535u*128u;
    let plane=id/cfg.out_plane;
    if plane>=cfg.batch*cfg.channels {return;}
    let point=plane/cfg.channels*cfg.out_plane+id%cfg.out_plane;
    let ax=axis(point*cfg.dim,cfg.w,false);
    let ay=axis(point*cfg.dim+1u,cfg.h,false);
    var sum:f64=0.;
    var d=vec3<f64>(0.);
    if cfg.unused!=0u {d=direction(point);}
    for(var k=0u;k<taps_z();k++){
        let z=depth(point,k,false);
        if z.index>=cfg.d{continue;}
        for(var j=0u;j<cfg.taps;j++){
            let b=tap(ay,j,cfg.h);
            if b.index>=cfg.h{continue;}
            for(var i=0u;i<cfg.taps;i++){
                let a=tap(ax,i,cfg.w);
                if a.index>=cfg.w{continue;}
                let pos=plane*cfg.in_plane+(z.index*cfg.h+b.index)*cfg.w+a.index;
                let w=a.weight*b.weight*z.weight;
                if cfg.unused!=0u {sum+=dx[pos]*w+x[pos]*dot(slopes(a,b,z),d);}
                else {sum+=x[pos]*w;}
            }
        }
    }
    if cfg.taps==4u && (nonfinite(ax.x)||nonfinite(ay.x)){sum=f64(bitcast<f32>(0x7fc00000u));}
    dst[id]=sum;
}

@compute @workgroup_size(128)
fn grid_reverse(@builtin(global_invocation_id) gid:vec3u){
    let point=gid.x+gid.y*65535u*128u;
    let batch=point/cfg.out_plane;
    if batch>=cfg.batch{return;}
    let ax=axis(point*cfg.dim,cfg.w,true);
    let ay=axis(point*cfg.dim+1u,cfg.h,true);
    var total=vec3<f64>(0.);
    var d=vec3<f64>(0.);
    if cfg.unused!=0u {d=direction(point);}
    for(var k=0u;k<taps_z();k++){
        let z=depth(point,k,true);
        if z.index>=cfg.d{continue;}
        for(var j=0u;j<cfg.taps;j++){
            let b=tap(ay,j,cfg.h);
            if b.index>=cfg.h{continue;}
            for(var i=0u;i<cfg.taps;i++){
                let a=tap(ax,i,cfg.w);
                if a.index>=cfg.w{continue;}
                let pos=(z.index*cfg.h+b.index)*cfg.w+a.index;
                let slope=slopes(a,b,z);
                var dslope=vec3<f64>(0.);
                var weight=a.weight*b.weight*z.weight;
                if cfg.unused!=0u {
                    weight=dot(slope,d);
                    let xy=a.slope*b.slope*z.weight;
                    let xz=a.slope*b.weight*z.slope;
                    let yz=a.weight*b.slope*z.slope;
                    dslope=vec3<f64>(second(ax,i)*b.weight*d.x+xy*d.y+xz*d.z,
                        xy*d.x+second(ay,j)*a.weight*d.y+yz*d.z,xz*d.x+yz*d.y);
                }
                let node=((point*taps_z()+k)*cfg.taps+j)*cfg.taps+i;
                let prev=atomicExchange(&heads[batch*cfg.in_plane+pos],node+1u);
                edges[node]=Edge(prev,weight);
                if cfg.taps==1u {continue;}
                for(var c=0u;c<cfg.channels;c++){
                    let plane=batch*cfg.channels+c;
                    let at=plane*cfg.in_plane+pos;
                    let g=dy[plane*cfg.out_plane+point%cfg.out_plane];
                    if cfg.unused!=0u {total+=g*(dx[at]*slope+x[at]*dslope);}
                    else {total+=g*x[at]*slope;}
                }
            }
        }
    }
    if cfg.taps==4u && (nonfinite(ax.x)||nonfinite(ay.x)){total=vec3<f64>(f64(bitcast<f32>(0x7fc00000u)));}
    for(var t=0u;t<cfg.dim;t++){dst[point*cfg.dim+t]=total[t];}
}

@compute @workgroup_size(128)
fn grid_gather(@builtin(global_invocation_id) gid:vec3u){
    let id=gid.x+gid.y*65535u*128u;
    let plane=id/cfg.in_plane;
    if plane>=cfg.batch*cfg.channels {return;}
    var next=first[plane/cfg.channels*cfg.in_plane+id%cfg.in_plane];
    var sum:f64=0.;
    while next!=0u {
        let node=next-1u;
        let edge=links[node];
        let point=node/degree()%cfg.out_plane;
        sum+=grad[plane*cfg.out_plane+point]*edge.weight;
        next=edge.next;
    }
    dst[id]=sum;
}
