struct Params {
    width:u32, stride:u32, groups:u32, op:u32,
    eps:f32, weight:u32, bias:u32, correction:u32,
}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage,read> input_values: array<f32>;
@group(0) @binding(2) var<storage,read> aux: array<f32>;
@group(0) @binding(3) var<storage,read> bias: array<f32>;
@group(0) @binding(4) var<storage,read_write> result: array<f32>;
var<workgroup> partial: array<f32,128>;

fn reduce_lane(lane:u32,value:f32,mode:u32)->f32{
    partial[lane]=value;
    workgroupBarrier();
    for (var step=64u;step>0u;step>>=1u){
        if lane<step {
            let rhs=partial[lane+step];
            let lhs=partial[lane];
            if (mode==2u || mode==3u) && (lhs!=lhs || rhs!=rhs) {partial[lane]=lhs+rhs;}
            else if mode==2u {partial[lane]=max(lhs,rhs);}
            else if mode==3u {partial[lane]=min(lhs,rhs);}
            else {partial[lane]=lhs+rhs;}
        }
        workgroupBarrier();
    }
    let total=partial[0];
    workgroupBarrier();
    return total;
}

@compute @workgroup_size(128)
fn rows(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32){
    let row=g.x+g.y*65535u;
    if row>=p.groups {return;}
    let base=(row/p.stride)*p.width*p.stride+row%p.stride;
    let n=f32(p.width);
    if p.op==18u || p.op==19u {
        var carry=0.;
        for (var start=0u;start<p.width;start+=128u) {
            let j=start+lane;
            let idx=base+select(j,p.width-1u-j,p.op==19u)*p.stride;
            var value=0.;
            if j<p.width {value=input_values[idx];}
            partial[lane]=value;
            workgroupBarrier();
            for(var step=1u;step<128u;step*=2u){
                if lane>=step {value+=partial[lane-step];}
                workgroupBarrier();
                partial[lane]=value;
                workgroupBarrier();
            }
            if j<p.width {result[idx]=value+carry;}
            carry+=partial[127];
            workgroupBarrier();
        }
        return;
    }
    if p.op==13u || p.op==14u {
        var matches=0.;
        for(var j=lane;j<p.width;j+=128u){
            if input_values[base+j*p.stride]==bias[row] {matches+=1.;}
        }
        let count=reduce_lane(lane,matches,0u);
        for(var j=lane;j<p.width;j+=128u){
            let i=base+j*p.stride;
            result[i]=select(0.,aux[row]/count,input_values[i]==bias[row]);
        }
        return;
    }
    if p.op==17u {
        for(var j=lane;j<p.width;j+=128u){
            let i=base+j*p.stride;
            result[i]=aux[row]*exp(input_values[i]-bias[row]);
        }
        return;
    }
    let soft=p.op==20u || p.op==4u || p.op==5u || p.op==12u;
    let norm=p.op==6u || p.op==7u;
    let centered=p.op==6u || p.op==10u || p.op==11u || p.op==15u || p.op==16u;
    var pivot=0.;
    if centered {pivot=input_values[base];}
    let mode=select(select(p.op,2u,soft),3u,p.op==20u);
    var local=0.;
    if mode==2u || mode==3u {local=input_values[base];}
    for (var j=lane;j<p.width;j+=128u) {
        let idx=base+j*p.stride;
        let a=input_values[idx];
        switch mode {
            case 2u:{local=select(max(local,a),local+a,local!=local || a!=a);}
            case 3u:{local=select(min(local,a),local+a,local!=local || a!=a);}
            case 7u:{local+=a*a;}
            case 8u,21u:{local+=a*aux[idx];}
            case 9u:{local+=aux[idx];}
            default:{local+=a-pivot;}
        }
    }
    let total=reduce_lane(lane,local,mode);
    if p.op<4u {
        if lane==0u {result[row]=select(total,total/n,p.op==1u);}
        return;
    }
    let mean=select(0.,total/n,centered);
    if p.op==15u || p.op==16u {
        if p.width==p.correction {
            for(var j=lane;j<p.width;j+=128u){
                let i=base+j*p.stride;
                let infinite = p.op==15u && (input_values[i]-pivot)!=mean;
                result[i] = aux[row] * bitcast<f32>(select(0x7fc00000u, 0x7f800000u, infinite));
            }
            return;
        }
        var scale=aux[row]/f32(p.width-p.correction);
        if p.op==15u {scale*=2.;} else {scale=select(scale/bias[row],0.,bias[row]==0.);}
        for(var j=lane;j<p.width;j+=128u){
            let i=base+j*p.stride;
            result[i]=scale*((input_values[i]-pivot)-mean);
        }
        return;
    }
    var denominator=total;
    if soft || centered {
        var acc=0.;
        for (var j=lane;j<p.width;j+=128u) {
            let x=input_values[base+j*p.stride];
            if soft {acc+=exp(select(x-total,total-x,p.op==20u));}
            else {let a=(x-pivot)-mean;acc+=a*a;}
        }
        denominator=reduce_lane(lane,acc,0u);
    }
    if p.op==12u {
        if lane==0u {result[row]=select(total+log(denominator),total,abs(total)>3.4028234e38);}
        return;
    }
    if p.op==10u || p.op==11u {
        var variance=denominator/f32(p.width-p.correction);
        if p.width==p.correction {
            variance=bitcast<f32>(select(0x7fc00000u,0x7f800000u,denominator>0.));
        }
        if lane==0u {result[row]=select(variance,sqrt(variance),p.op==11u);}
        return;
    }
    var inverse=1.;
    if norm {inverse=inverseSqrt(denominator/n+p.eps);}
    for (var j=lane;j<p.width;j+=128u) {
        let idx=base+j*p.stride;
        let x=input_values[idx];
        var v=0.;
        switch p.op {
            case 20u:{v=exp(total-x)/denominator;}
            case 21u:{v=x*(total-aux[idx]);}
            case 4u:{v=exp(x-total)/denominator;}
            case 5u:{v=(x-total)-log(denominator);}
            case 8u:{v=x*(aux[idx]-total);}
            case 9u:{v=aux[idx]-exp(x)*total;}
            default:{
                v=((x-pivot)-mean)*inverse;
                if p.weight!=0u {v*=aux[j];}
                if p.bias!=0u {v+=bias[j];}
            }
        }
        result[idx]=v;
    }
}

// Each lane owns one strided sequence. The reverse recurrence never divides by a prefix.
@compute @workgroup_size(128)
fn ordered_rows(@builtin(global_invocation_id) id:vec3u) {
    let row=id.x+id.y*65535u*128u;
    if row>=p.groups {return;}
    let base=(row/p.stride)*p.width*p.stride+row%p.stride;
    if p.op==26u {
        let peak=bias[row];
        var found=false;
        for(var k=0u;k<p.width;k++){
            let i=base+k*p.stride;
            let v=input_values[i];
            let take=!found && (v==peak || (v!=v && peak!=peak));
            result[i]=select(0.,aux[row],take);
            found=found || take;
        }
        return;
    }
    if p.op==22u || p.op==23u {
        var acc=input_values[base];
        result[base]=acc;
        for(var k=1u;k<p.width;k++){
            let i=base+k*p.stride;
            let v=input_values[i];
            if p.op==22u {
                acc*=v;
            } else {
                let peak=max(acc,v);
                let m=select(peak,0.,abs(peak)==bitcast<f32>(0x7f800000u));
                acc=m+log(exp(acc-m)+exp(v-m));
            }
            result[i]=acc;
        }
        return;
    }
    var carry=0.;
    for(var k=p.width-1u;k>0u;k--){
        let i=base+k*p.stride;
        let seed=aux[i]+carry;
        let prev=bias[i-p.stride];
        let x=input_values[i];
        if p.op==24u {
            result[i]=seed*prev;
            carry=seed*x;
        }else{
            let peak=max(prev,x);
            let m=select(peak,0.,abs(peak)==bitcast<f32>(0x7f800000u));
            let a=exp(prev-m);
            let b=exp(x-m);
            let norm=seed/(a+b);
            result[i]=norm*b;
            carry=norm*a;
        }
    }
    result[base]=aux[base]+carry;
}
