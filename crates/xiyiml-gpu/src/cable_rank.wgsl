// The loss seed may be orthogonal to an entire nullspace. Only invoke
// these rank tests when strict row dominance could not certify regularity.

// Symmetric tree with arbitrary signed membrane diagonals. A zero leaf
// pivot with a nonzero parent edge need not be singular: eliminate that
// leaf and its parent as an invertible 2x2 block. A second such leaf of
// the same parent would make their two equations linearly dependent.
fn tree_singular(diag:u32, gain:u32, tmp:u32) -> bool {
    for(var i=0u;i<p.n;i++){
        let j=i*p.batch;
        let d=work[diag+j]-work[gain+j];
        if !finite(d) {return true;}
        work[tmp+j]=d;
    }
    for(var k=p.n;k>0u;k--){
        let i=k-1u;
        let j=i*p.batch;
        let d=work[tmp+j];
        let parent=index_of(topology[3u*i]);
        if parent==0xffffffffu {
            if finite(d) && singular_pivot(d,work[diag+j]) {return true;}
            continue;
        }
        let link=coefficient(3u*i+2u);
        let a=tmp+parent*p.batch;
        if !finite(d) {
            // A child already paired this node. Removing the block
            // leaves its upstream conductance on the parent diagonal.
            if finite(work[a]) {work[a]+=link;}
        } else if singular_pivot(d+link,max(link,work[diag+j])) {
            if !finite(work[a]) || link==0.0 {return true;}
            work[a]=nan_value();
        } else if finite(work[a]) {
            work[a]+=d*(link/(d+link));
            if !finite(work[a]) {return true;}
        }
    }
    return false;
}

fn block_singular(start:u32, width:u32, diag:u32, gain:u32, cross:u32, base:u32) -> bool {
    let n=index_of(topology[start]);
    let count=index_of(topology[start+1u]);
    if n*n>width {return true;}
    let nodes=start+2u;
    for(var i=0u;i<n*n;i++){result[base+i]=0.0;}
    for(var i=0u;i<n;i++){
        let node=index_of(topology[nodes+2u*i]);
        let parent=index_of(topology[nodes+2u*i+1u]);
        let j=node*p.batch;
        result[base+i*n+i]+=work[diag+j]-work[gain+j];
        if parent!=0xffffffffu {
            let link=coefficient(3u*node+2u);
            result[base+i*n+i]+=link;
            result[base+parent*n+parent]+=link;
            result[base+i*n+parent]-=link;
            result[base+parent*n+i]-=link;
        }
    }
    for(var i=0u;i<count;i++){
        let at=nodes+2u*n+3u*i;
        let e=index_of(topology[at]);
        let pre=index_of(topology[at+1u]);
        let post=index_of(topology[at+2u]);
        result[base+pre*n+post]-=work[cross+e*p.batch];
    }
    // Normalize each row before partial pivoting. Work in the transpose
    // since columns of the voltage Jacobian correspond to presynaptic nodes.
    for(var i=0u;i<n;i++){
        let row=base+i*n;
        var scale=work[diag+index_of(topology[nodes+2u*i])*p.batch];
        for(var j=0u;j<n;j++){scale=max(scale,abs(result[row+j]));}
        if !(scale>0.0 && finite(scale)){return true;}
        for(var j=0u;j<n;j++){result[row+j]/=scale;}
    }
    for(var i=0u;i<n;i++){
        let row=base+i*n;
        var pivot=row;
        var peak=abs(result[row+i]);
        for(var j=i+1u;j<n;j++){
            let pos=base+j*n;
            let v=abs(result[pos+i]);
            if v>peak {peak=v;pivot=pos;}
        }
        if singular_pivot(peak,1.0) {return true;}
        if pivot!=row {
            for(var k=i;k<n;k++){
                let x=result[row+k];
                result[row+k]=result[pivot+k];
                result[pivot+k]=x;
            }
        }
        for(var j=i+1u;j<n;j++){
            let pos=base+j*n;
            let v=result[pos+i]/result[row+i];
            if v==0.0 {continue;}
            for(var k=i+1u;k<n;k++){result[pos+k]-=v*result[row+k];}
        }
    }
    return false;
}

fn singular_feedback(lane:u32,diag:u32,gain:u32,cross:u32,tmp:u32) -> bool {
    var directed=false;
    for(var i=0u;i<p.s;i++){
        if work[cross+i*p.batch]!=0.0 {directed=true;break;}
    }
    if !directed {return tree_singular(diag,gain,tmp);}
    let stride=state_len()+10u*p.n+p.s+select(0u,3u*p.n+p.s,learn_geometry);
    let extra=arrayLength(&result)/p.batch-stride;
    if extra==0u {return false;}
    let base=p.batch*stride+lane*extra;
    let end=arrayLength(&topology)-1u;
    var cursor=end-index_of(topology[end]);
    while cursor<end {
        if block_singular(cursor,extra,diag,gain,cross,base) {return true;}
        cursor+=2u+2u*index_of(topology[cursor])+3u*index_of(topology[cursor+1u]);
    }
    return false;
}
