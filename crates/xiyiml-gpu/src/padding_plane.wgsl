struct Plane {
    count:u32, width:u32, cols:u32, height:u32, kind:u32, fill:f32, rows:u32,
    start_x:i32, nx:i32, left:i32, start_y:i32, ny:i32, top:i32, vertical_first:u32,
    depth:u32, layers:u32, front:i32,
}
@group(0) @binding(0) var<uniform> plane:Plane;
@group(0) @binding(1) var<storage,read> x:array<f32>;
@group(0) @binding(2) var<storage,read_write> y:array<f32>;

fn border(q:i32,n:i32)->i32{
    switch plane.kind {
        case 1u: {return min(abs(q),2*n-2-q);}
        case 2u: {return clamp(q,0,n-1);}
        case 3u: {return select(select(q,q-n,q>=n),q+n,q<0);}
        default: {return select(-1,q,q>=0 && q<n);}
    }
}
@compute @workgroup_size(256)
fn pad_plane(@builtin(global_invocation_id) id:vec3u) {
    let i=id.x+id.y*65535u*256u;
    if i>=plane.count {return;}
    let row=i/plane.cols;
    let col=i-row*plane.cols;
    let u=border(i32(col)-plane.left,plane.nx);
    let batch=row/plane.rows;
    let v=border(i32(row-batch*plane.rows)-plane.top,plane.ny);
    if u<0 || v<0 { y[i]=plane.fill;return; }
    var slice=batch;
    if plane.depth!=0u {
        let w=border(i32(batch%plane.layers)-plane.front,i32(plane.depth));
        if w<0 {y[i]=plane.fill;return;}
        slice=batch/plane.layers*plane.depth+u32(w);
    }
    let line=slice*plane.height+u32(v+plane.start_y);
    y[i]=x[line*plane.width+u32(u+plane.start_x)];
}

// Inverse positions in increasing order. Replication uses a contiguous range.
fn positions(t:i32,n:i32,left:i32,len:i32)->vec4i {
    let q=t+left;
    switch plane.kind {
        case 1u: {
            return vec4i(select(-1,left-t,t>0),q,select(-1,left+2*n-2-t,t<n-1),3);
        }
        case 2u: {
            let first=select(max(0,q),0,t==0);
            let last=select(min(q,len-1),len-1,t==n-1);
            return vec4i(first,0,0,max(0,last-first+1));
        }
        case 3u: {return vec4i(q-n,q,q+n,3);}
        default: {return vec4i(q,0,0,1);}
    }
}

fn sum_line(base:u32,stride:u32,loc:vec4i,len:u32)->f32 {
    var acc=0.;
    if u32(loc.x)<len {acc+=x[base+u32(loc.x)*stride];}
    if u32(loc.y)<len {acc+=x[base+u32(loc.y)*stride];}
    if u32(loc.z)<len {acc+=x[base+u32(loc.z)*stride];}
    return acc;
}

@compute @workgroup_size(256)
fn pad_plane_grad(@builtin(global_invocation_id) id:vec3u) {
    let i=id.x+id.y*65535u*256u;
    if i>=plane.count {return;}
    let row=i/plane.width;
    let u=i32(i-row*plane.width)-plane.start_x;
    let batch=row/plane.height;
    let v=i32(row-batch*plane.height)-plane.start_y;
    if u<0 || v<0 || u>=plane.nx || v>=plane.ny {y[i]=0.;return;}
    let base=batch*plane.rows*plane.cols;
    let cols=i32(plane.cols);
    let rows=i32(plane.rows);
    if plane.kind==0u {
        let a=u+plane.left;
        let b=v+plane.top;
        if a<0 || b<0 || a>=cols || b>=rows {y[i]=0.;return;}
        y[i]=x[base+u32(b)*plane.cols+u32(a)];
        return;
    }
    let sx=positions(u,plane.nx,plane.left,cols);
    let sy=positions(v,plane.ny,plane.top,rows);
    let vertical=plane.vertical_first!=0u;
    let inner=select(sx,sy,vertical);
    let outer=select(sy,sx,vertical);
    let stride=select(1u,plane.cols,vertical);
    let pitch=select(plane.cols,1u,vertical);
    var sum=0.;
    if plane.kind==2u {
        for(var j=0;j<outer.w;j++){
            let at=base+u32(outer.x+j)*pitch;
            var acc=0.;
            for(var k=0;k<inner.w;k++){acc+=x[at+u32(inner.x+k)*stride];}
            sum+=acc;
        }
    } else {
        let outer_len=select(plane.rows,plane.cols,vertical);
        let inner_len=select(plane.cols,plane.rows,vertical);
        if u32(outer.x)<outer_len {sum+=sum_line(base+u32(outer.x)*pitch,stride,inner,inner_len);}
        if u32(outer.y)<outer_len {sum+=sum_line(base+u32(outer.y)*pitch,stride,inner,inner_len);}
        if u32(outer.z)<outer_len {sum+=sum_line(base+u32(outer.z)*pitch,stride,inner,inner_len);}
    }
    y[i]=sum;
}

// For reflection and wrapping, positions() returns up to three locations.
// Replication instead gives a contiguous range, including singleton axes.
fn position(loc:vec4i, offset:i32)->u32 {
    if plane.kind==2u {return u32(loc.x+offset);}
    return u32(loc[offset]);
}

@compute @workgroup_size(256)
fn pad_volume_grad(@builtin(global_invocation_id) id:vec3u) {
    let i=id.x+id.y*65535u*256u;
    if i>=plane.count {return;}
    let row=i/plane.width;
    let layer=row/plane.height;
    let pitch=plane.cols*plane.rows;
    let base=layer/plane.depth*plane.layers*pitch;
    let sx=positions(i32(i%plane.width),plane.nx,plane.left,i32(plane.cols));
    let sy=positions(i32(row%plane.height),plane.ny,plane.top,i32(plane.rows));
    let sz=positions(i32(layer%plane.depth),i32(plane.depth),plane.front,i32(plane.layers));
    var sum=0.;
    for(var a=0;a<sx.w;a++){
        let col=position(sx,a);
        if col>=plane.cols {continue;}
        var column=0.;
        for(var b=0;b<sy.w;b++){
            let r=position(sy,b);
            if r>=plane.rows {continue;}
            let at=base+r*plane.cols+col;
            var line=0.;
            for(var c=0;c<sz.w;c++){
                let z=position(sz,c);
                if z<plane.layers {line+=x[at+z*pitch];}
            }
            column+=line;
        }
        sum+=column;
    }
    y[i]=sum;
}
