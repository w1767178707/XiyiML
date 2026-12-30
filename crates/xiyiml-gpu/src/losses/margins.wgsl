struct Params {
    n:u32, classes:u32, power:u32, weighted:u32,
    pad:vec2u, margin:ClassReal, factor:ClassReal,
}
@group(0) @binding(0) var<uniform> p:Params;
@group(0) @binding(1) var<storage,read> scores:array<ClassReal>;
@group(0) @binding(2) var<storage,read> labels:array<u32>;
@group(0) @binding(3) var<storage,read> weights:array<ClassReal>;
@group(0) @binding(4) var<storage,read_write> values:array<ClassReal>;
@group(0) @binding(5) var<storage,read_write> grad:array<ClassReal>;
@group(0) @binding(6) var<storage,read_write> present:array<u32>;

@compute @workgroup_size(256)
fn loss(@builtin(workgroup_id) id:vec3u,@builtin(local_invocation_index) lane:u32){
    let row=(id.x+65535u*id.y)*256u+lane;
    if row>=p.n {return;}
    let offset=row*p.classes;
    let multi=p.power==0u;
    for(var c=0u;c<p.classes;c++){
        grad[offset+c]=0.0;
        if multi {present[offset+c]=0u;}
    }
    var start=row;
    var count=1u;
    if multi {
        start=offset;
        count=0u;
        for(var i=0u;i<p.classes;i++){
            let y=labels[offset+i];
            if y==0xffffffffu {break;}
            present[offset+y]=1u;
            count++;
        }
    }
    var total:ClassReal=0.0;
    for(var k=0u;k<count;k++){
        let y=labels[start+k];
        let w=select(1.0,weights[y],p.weighted!=0u)/ClassReal(p.classes);
        for(var c=0u;c<p.classes;c++){
            if c==y || (multi && present[offset+c]!=0u) {continue;}
            let d=p.margin-scores[offset+y]+scores[offset+c];
            if d>0.0 {
                total+=w*select(d,d*d,p.power==2u);
                let g=w*p.factor*select(1.0,2.0*d,p.power==2u);
                grad[offset+c]+=g;
                grad[offset+y]-=g;
            }
        }
    }
    values[row]=total;
}
