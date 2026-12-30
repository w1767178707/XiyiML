// Each invocation walks one row. Product recurrences use no division, even
// when one or more zero factors appear in a prefix.
struct Params { rows:u32, width:u32, stride:u32, log_mode:u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> dx: array<f32>;
@group(0) @binding(3) var<storage, read> y: array<f32>;
@group(0) @binding(4) var<storage, read_write> tangent: array<f32>;
@group(0) @binding(5) var<storage, read> adj: array<f32>;
@group(0) @binding(6) var<storage, read> dadj: array<f32>;
@group(0) @binding(7) var<storage, read_write> grad: array<f32>;
@group(0) @binding(8) var<storage, read_write> dgrad: array<f32>;

fn partials(i:u32) -> vec2f {
    let a=y[i-p.stride];
    let b=x[i];
    if p.log_mode==0u {return vec2f(b,a);}
    let z=exp(vec2f(a,b)-max(a,b));
    return z/(z.x+z.y);
}
fn base_for(row:u32) -> u32 {
    return (row/p.stride)*p.width*p.stride+row%p.stride;
}
@compute @workgroup_size(128)
fn forward(@builtin(global_invocation_id) id:vec3u) {
    let row=id.x+id.y*65535u*128u;
    if row>=p.rows {return;}
    let base=base_for(row);
    var d=dx[base];
    tangent[base]=d;
    for(var k=1u;k<p.width;k++){
        let i=base+k*p.stride;
        let a=partials(i);
        d=a.x*d+a.y*dx[i];
        tangent[i]=d;
    }
}
@compute @workgroup_size(128)
fn reverse(@builtin(global_invocation_id) id:vec3u) {
    let row=id.x+id.y*65535u*128u;
    if row>=p.rows {return;}
    let base=base_for(row);
    var carry=vec2f(0.);
    for(var k=p.width-1u;k>0u;k--){
        let i=base+k*p.stride;
        let g=vec2f(adj[i],dadj[i])+carry;
        let a=partials(i);
        let prev=tangent[i-p.stride];
        var da=vec2f(dx[i],prev);
        if p.log_mode!=0u {
            let change=a.x*a.y*(prev-dx[i]);
            da=vec2f(change,-change);
        }
        grad[i]=a.y*g.x;
        dgrad[i]=a.y*g.y+da.y*g.x;
        carry=vec2f(a.x*g.x,a.x*g.y+da.x*g.x);
    }
    grad[base]=adj[base]+carry.x;
    dgrad[base]=dadj[base]+carry.y;
}
