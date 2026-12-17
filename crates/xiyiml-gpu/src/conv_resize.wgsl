struct Params {
    count:u32, h:u32, w:u32, rows:u32,
    cols:u32, channels:u32, filters:u32, cin:u32,
    cout:u32, has_bias:u32, relu:u32, linear:u32,
    top:i32, left:i32, border:u32, fill:f32,
}
@group(0) @binding(0) var<uniform> p:Params;
@group(0) @binding(1) var<storage,read> input_image:array<f32>;
@group(0) @binding(2) var<storage,read> weight:array<f32>;
@group(0) @binding(3) var<storage,read> bias:array<f32>;
@group(0) @binding(4) var<storage,read_write> image_out:array<f32>;

fn border(i:i32,n:i32)->i32 {
    if i>=0 && i<n {return i;}
    switch p.border{
        case 1u:{return select(2*n-i-2,-i,i<0);}
        case 2u:{return clamp(i,0,n-1);}
        case 3u:{return select(i-n,i+n,i<0);}
        default:{return -1;}
    }
}

@compute @workgroup_size(128)
fn conv_resize(@builtin(global_invocation_id) id:vec3u){
    let i=id.x+id.y*65535u*128u;
    if i>=p.count{return;}
    let row=i/p.cols;
    let plane=row/p.rows;
    let y=border(i32(row%p.rows)-p.top,i32(2u*p.h));
    let x=border(i32(i%p.cols)-p.left,i32(2u*p.w));
    if x<0 || y<0 {image_out[i]=p.fill;return;}
    let f=plane%p.filters;
    let n=plane/p.filters;
    let area=p.h*p.w;
    let start=(n*p.channels+(f/p.cout)*p.cin)*area;
    let a=u32(y)/2u*p.w;
    let b=u32(x)/2u;
    let c=u32(clamp(y/2+select(-1,1,y%2==1),0,i32(p.h)-1))*p.w;
    let d=u32(clamp(x/2+select(-1,1,x%2==1),0,i32(p.w)-1));
    var z=vec4f(0.);
    for(var k=0u;k<p.cin;k++){
        let q=start+k*area;
        var v=vec4f(input_image[q+a+b]);
        if p.linear!=0u {
            v.y=input_image[q+a+d];
            v.z=input_image[q+c+b];
            v.w=input_image[q+c+d];
        }
        z+=v*weight[f*p.cin+k];
    }
    if p.has_bias!=0u {z+=vec4f(bias[f]);}
    if p.relu!=0u {z=max(z,vec4f(0.));}
    if p.linear==0u {image_out[i]=z.x;return;}
    let pair=select(z.xz*0.75+z.yw*0.25,z.xz,b==d);
    image_out[i]=select(pair.x*0.75+pair.y*0.25,pair.x,a==c);
}
