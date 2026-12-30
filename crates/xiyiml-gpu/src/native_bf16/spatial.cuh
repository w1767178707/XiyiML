// Matrix rows are NHW, columns are channels. The logical patch order
// [channel, ky, kx] matches the contiguous weight layout [out, in, kh, kw].
struct Route {
    u32 op, x, rhs, rows, cols;
    u32 h, w, oh, ow, kh, kw, sh, sw, ph, pw, dh, dw;
    bool binary() const { return op >= 3 && op <= 5; }
    bool patch() const {
        return op == 1 && (kh != 1 || kw != 1 || sh != 1 || sw != 1 || ph || pw);
    }
};
static_assert(sizeof(Route) == 17 * sizeof(u32));

struct View {
    bf* data;
    u32 rows, cols, pitch;
    View(Matrix& v) : data(v.data.p), rows(v.rows), cols(v.cols), pitch(v.pitch) {}
};

struct State {
    Matrix value, grad;
    u32 activation, groups = 1;
    // Nonzero for tile-aligned groups only. The direct kernel has no workspace.
    u32 tile_channels = 0;
    bool direct() const { return groups>1 && !tile_channels; }
    std::unique_ptr<Matrix> patch;
    State(u32 m, u32 n, u32 act=0) : value(m,n), grad(m,n), activation(act) {}
};

struct Destination {
    bf* grad;
    const bf* value;
    u32 kind;
    bool add;
    Destination(State& s, bool sum)
        : grad(s.grad.data.p), value(s.value.data.p), kind(s.activation), add(sum) {}

    __device__ void write(u32 i, float g, Status* status) const {
        if (kind) g *= adjoint(__bfloat162float(value[i]), kind);
        if (add) g = accumulate(g, grad[i], status);
        grad[i] = rounded(g, status);
    }
};

// Inverse of im2col indexing. Invalid coordinates denote zero padding.
__device__ u32 patch_row(Route r, u32 p, u32 k) {
    const u32 x = (p % r.ow)*r.sw + (k % r.kw)*r.dw - r.pw;
    const u32 y = (p / r.ow % r.oh)*r.sh + (k / r.kw % r.kh)*r.dh - r.ph;
    const u32 row = (p / (r.oh*r.ow)*r.h + y)*r.w + x;
    return x < r.w && y < r.h ? row : UINT32_MAX;
}

// Each group's [C/G, kh, kw] reduction is independently padded to a
// complete tile. Unused lanes must be cleared when reusing dColumns.
__global__ void unfold(Route r, View input, View col, u32 groups) {
    const u32 i = blockIdx.x * Block + threadIdx.x;
    const u32 p = i / col.pitch, j = i % col.pitch;
    if (p >= col.rows || j >= col.cols) return;
    const u32 stride = col.cols/groups;
    const u32 k = j % stride;
    const u32 c = k/(r.kh*r.kw);
    const u32 row = patch_row(r,p,k);
    const u32 width = input.cols/groups;
    const u32 channel = (j/stride)*width + c;
    col.data[i] = row < input.rows && c < width
        ? input.data[row*input.pitch+channel] : __float2bfloat16(0.f);
}

// Direct grouped/depthwise convolution keeps OIHW weights compact. No
// zero-filled cross-group tiles or im2col workspace. Accumulate in F32.
__global__ void grouped_forward(Route r, View input, View weight, View out,
                                u32 groups, u32 kind, const bf* bias, Status* status) {
    const u32 i = blockIdx.x * Block + threadIdx.x;
    const u32 p = i / out.pitch, j = i % out.pitch;
    if (p >= out.rows || j >= out.cols) return;
    const u32 first = (j / (out.cols/groups)) * (input.cols/groups);
    float sum = 0.f;
    for (u32 k = 0; k < weight.cols; ++k) {
        const u32 row = patch_row(r,p,k);
        if (row >= input.rows) continue;
        const u32 c = first + k/(r.kh*r.kw);
        sum = fmaf(__bfloat162float(input.data[row*input.pitch+c]),
                   __bfloat162float(weight.data[j*weight.pitch+k]),sum);
    }
    if (bias) {
        // PyTorch's NCHW depthwise path fuses bias. Other convolutions
        // materialize a BF16 result before applying the broadcast bias.
        if (input.cols != groups) sum = __bfloat162float(rounded(sum,status));
        sum += __bfloat162float(bias[j]);
    }
    if (!isfinite(sum)) atomicExch(&status->failed,1u);
    out.data[i] = rounded(activate(sum,kind),status);
}

__global__ void grouped_weight(Route r, View input, View dy, View dw, u32 groups,
                               bool add, Status* status) {
    const u32 j = blockIdx.x / dw.cols, k = blockIdx.x % dw.cols;
    const u32 c = (j / (dy.cols/groups)) * (input.cols/groups) + k/(r.kh*r.kw);
    float sum = 0.f;
    for (u32 p = threadIdx.x; p < dy.rows; p += Block) {
        const u32 row = patch_row(r,p,k);
        if (row < input.rows)
            sum = fmaf(__bfloat162float(input.data[row*input.pitch+c]),
                       __bfloat162float(dy.data[p*dy.pitch+j]),sum);
    }
    float total = block_sum(sum);
    if (threadIdx.x == 0) {
        const u32 i = j*dw.pitch+k;
        if (add) total = accumulate(total, dw.data[i], status);
        dw.data[i] = rounded(total,status);
    }
}

// Gather overlapping patch gradients in a fixed order in F32. One owner
// per input element avoids atomics and premature rounding of partial sums.
__global__ void fold(Route r, View input, View col, Destination dst, Status* status,
                     u32 groups, View weight, bool direct, const float* wide) {
    const u32 i = blockIdx.x * Block + threadIdx.x;
    const u32 p = i / input.pitch, channel = i % input.pitch;
    if (p >= input.rows || channel >= input.cols) return;
    const u32 x = p % r.w + r.pw;
    const u32 y = p / r.w % r.h + r.ph;
    const u32 base = p / (r.w*r.h)*r.oh;
    float sum = 0.f;
    for (u32 ky = 0; ky < r.kh && ky*r.dh <= y; ++ky) {
        const u32 sy = y - ky*r.dh;
        if (sy % r.sh || sy/r.sh >= r.oh) continue;
        for (u32 kx = 0; kx < r.kw && kx*r.dw <= x; ++kx) {
            const u32 sx = x - kx*r.dw;
            if (sx % r.sw || sx/r.sw >= r.ow) continue;
            const u32 row = (base + sy/r.sh)*r.ow + sx/r.sw;
            const u32 width = input.cols/groups;
            const u32 k = ((channel%width)*r.kh + ky)*r.kw + kx;
            if (!direct) {
                const u32 offset = (channel/width)*(col.cols/groups);
                const u32 index = row*col.pitch+offset+k;
                sum += wide ? wide[index] : __bfloat162float(col.data[index]);
            } else {
                const u32 count = col.cols/groups, start = (channel/width)*count;
                for (u32 j = start; j < start+count; ++j)
                    sum = fmaf(__bfloat162float(col.data[row*col.pitch+j]),
                               __bfloat162float(weight.data[j*weight.pitch+k]),sum);
            }
        }
    }
    dst.write(i, sum, status);
}

// Flatten must restore the public NCHW order before applying dense weights.
template<bool Backward>
__global__ void flatten(View x, View y, bool image, Destination dst, Status* status) {
    const u32 i = blockIdx.x * Block + threadIdx.x;
    const u32 n = i / y.pitch, j = i % y.pitch;
    if (n >= y.rows || j >= y.cols) return;
    const u32 area = x.rows / y.rows;
    const u32 src = image ? (n*area + j%area)*x.pitch + j/area
                          : (n*area + j/x.cols)*x.pitch + j%x.cols;
    if constexpr (Backward) dst.write(src, __bfloat162float(y.data[i]), status);
    else y.data[i] = x.data[src];
}

__global__ void combine(u32 op, const bf* a, const bf* b, View out, Status* status) {
    const u32 i = blockIdx.x * Block + threadIdx.x;
    if (i/out.pitch >= out.rows || i%out.pitch >= out.cols) return;
    const float x = __bfloat162float(a[i]);
    const float y = b ? __bfloat162float(b[i]) : 0.f;
    const float z = op==3 ? x+y : op==4 ? x-y : op==5 ? x*y : activate(x,op-5);
    out.data[i] = rounded(z, status);
}

__global__ void propagate(u32 op, const bf* dy, const bf* other, Destination dst, Status* status) {
    const u32 i = blockIdx.x * Block + threadIdx.x;
    float g = __bfloat162float(dy[i]);
    if (op==4) g = -g;
    if (op==5) g *= __bfloat162float(other[i]);
    dst.write(i, g, status);
}
