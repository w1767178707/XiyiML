// Double-precision transcendental functions for Vulkan. Requires hh_real64.
fn inf64()->f64 { return f64(bitcast<f32>(0x7f800000u)); }
fn nan64()->f64 { return f64(bitcast<f32>(0x7fc00000u)); }

// Naga emits ordered comparisons, including !=. Only inspect the NaN
// class here: double-to-single conversion preserves it even on overflow.
fn isnan64(v:f64)->bool {
    return (bitcast<u32>(f32(v))&0x7fffffffu)>0x7f800000u;
}

fn log64(x:f64)->f64 {
    if x==0.0 {return -inf64();}
    if x<0.0 {return nan64();}
    if !real_finite(x) {return x;}
    // Avoid the optional SHADER_INT64 needed by frexp(f64). Each
    // multiplication by a power of two is exact (including subnormals).
    var m=x;
    var n=f64(0);
    // At most 17 shifts suffice for 2^-1074. Bound each step so a driver
    // flushing denormals cannot leave a workgroup spinning on zero.
    for(var i=0u;i<17u && m<0.00390625;i++){m*=18446744073709551616.0;n-=64.0;}
    for(var i=0u;i<16u && m>=256.0;i++) {m*=5.42101086242752217e-20;n+=64.0;}
    for(var i=0u;i<8u && m<0.0625;i++) {m*=256.0;n-=8.0;}
    for(var i=0u;i<8u && m>=16.0;i++) {m*=0.00390625;n+=8.0;}
    for(var i=0u;i<5u && m<0.7071067811865475244;i++) {m*=2.0;n-=1.0;}
    for(var i=0u;i<5u && m>=1.4142135623730950488;i++) {m*=0.5;n+=1.0;}
    let t=(m-1.0)/(m+1.0);
    var r:f64=0.0;
    for(var j=23i;j>=1;j-=2){r=1.0/f64(j)+t*t*r;}
    return n*0.6931471803691238+(n*1.9082149292705877e-10+2.0*t*r);
}
fn pow64(x:f64,p:f64)->f64 {
    if p==0.0 {return 1.0;}
    if p==1.0 {return x;}
    if p==2.0 {return x*x;}
    if p==0.5 {return sqrt(x);}
    if x==0.0 {return select(0.0,inf64(),p<0.0);}
    if x<0.0 && p!=trunc(p) {return nan64();}
    let v=real_exp(log64(abs(x))*p);
    return select(v,-v,x<0.0 && p!=2.0*trunc(0.5*p));
}
fn expm1_64(x:f64)->f64 {
    if abs(x)>0.0625 {return real_exp(x)-1.0;}
    var sum:f64=1.0;
    for(var i=10i;i>=2;i--){sum=1.0+x*sum/f64(i);}
    return x*sum;
}
fn log1p64(x:f64)->f64 {
    let v=1.0+x;
    if v==1.0 {return x;}
    if v<=0.0 || !real_finite(v) {return log64(v);}
    return log64(v)*(x/(v-1.0));
}
fn tanh64(x:f64)->f64 {
    let t=expm1_64(-2.0*abs(x));
    return -sign(x)*t/(2.0+t);
}
fn logistic64(x:f64)->f64 {
    let t=real_exp(-abs(x));
    return select(t,1.0,x>=0.0)/(1.0+t);
}
fn softplus64(x:f64)->f64 {
    return max(x,0.0)+log1p64(real_exp(-abs(x)));
}
// Rational interpolation of erfc(x)*exp(x*x) on [0,27.25]. Solve
// P(x)=erfcx(x)*Q(x) at the 38 Chebyshev roots with Q(0)=1.
// Positive coefficients avoid cancellation. Evaluate both polynomials
// together, with one division instead of a per-lane continued fraction.
fn scaled_erfc64(x:f64)->f64 {
    var pq=R2(0.0,1.2532975762104467e-09);
    pq=pq*x+R2(7.070974375835843e-10,4.431470355530939e-08);
    pq=pq*x+R2(2.500189414391228e-08,8.244460504866774e-07);
    pq=pq*x+R2(4.647903251628792e-07,1.0447181536758585e-05);
    pq=pq*x+R2(5.8816900533996795e-06,9.968124874455963e-05);
    pq=pq*x+R2(5.6007080602850757e-05,0.0007537901115569266);
    pq=pq*x+R2(0.00042235218504209127,0.004653229075148208);
    pq=pq*x+R2(0.0025975313450495373,0.023871788575478163);
    pq=pq*x+R2(0.013259947955077084,0.10285699000928356);
    pq=pq*x+R2(0.05675950250850927,0.3742476785908014);
    pq=pq*x+R2(0.20472060756403496,1.1514385725965943);
    pq=pq*x+R2(0.6224807883765288,2.988499802710268);
    pq=pq*x+R2(1.5898488403000839,6.503164088891543);
    pq=pq*x+R2(3.3831587504273815,11.740231054580901);
    pq=pq*x+R2(5.916403820718389,17.30053186515732);
    pq=pq*x+R2(8.320328100616232,20.307894446280784);
    pq=pq*x+R2(9.091061908120663,18.28805672183346);
    pq=pq*x+R2(7.2831965628375475,11.87849447205794);
    pq=pq*x+R2(3.8303244959851552,4.95870366308067);
    pq=pq*x+R2(1.0,1.0);
    return pq.x/pq.y;
}

fn erfc_pos64(x:f64)->f64 {
    if x>27.25 {return 0.0;}
    return real_exp(-x*x)*scaled_erfc64(x);
}
fn atan64(x:f64)->f64 {
    let inv=abs(x)>1.0;
    let u=select(abs(x),1.0/abs(x),inv);
    let mid=u>0.414213562373095;
    let v=select(u,(u-1.0)/(u+1.0),mid);
    var sum:f64=0.0;
    for(var i=43i;i>0;i-=2){sum=1.0/f64(i)-v*v*sum;}
    let a=select(f64(0.0),0.7853981633974483096,mid)+sum*v;
    return sign(x)*select(a,1.5707963267948966192-a,inv);
}
fn sincos64(x:f64)->R2 {
    let n=round(x*0.636619772367581343);
    let t=(x-n*1.57079632673412561417)-n*6.07710050650619224932e-11;
    let z=-t*t;
    var s=R2(1.0);
    for(var j=18i;j>=2;j-=2){
        let a=f64(j);
        s=R2(1.0)+s*z/(a*R2(a+1.0,a-1.0));
    }
    let k=n-4.0*floor(n*0.25);
    let v=select(R2(t*s.x,s.y),R2(s.y,-t*s.x),k==1.0 || k==3.0);
    return select(v,-v,k>=2.0);
}


// Equal infinities must survive addition in log space without inf-inf.
fn logadd64(a:f64,b:f64,k:f64)->f64 {
    if a==b && !real_finite(a) {return a;}
    if isnan64(a) || isnan64(b) {return nan64();}
    return max(a,b)+softplus64(-abs(a-b)*k)/k;
}
