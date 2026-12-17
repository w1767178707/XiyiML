struct Config {
    steps:u32, width:u32, rows:u32, taps:u32, eta:u32, theta:u32, refractory:u32, initial:u32,
    rate:u32, surrogate:u32, alpha:f32, detach:u32, terminal:u32, beta:f32, terms:u32, resting:f32,
    threshold:f32, track:u32, pad:vec2u,
}
@group(0) @binding(0) var<uniform> p:Config;
fn lags()->u32 {return max(p.eta,p.theta);}
fn y0()->u32 {return p.taps-1u;}
fn age_index()->u32 {return y0()+lags();}
struct Event {row:u32, delta:f32}
