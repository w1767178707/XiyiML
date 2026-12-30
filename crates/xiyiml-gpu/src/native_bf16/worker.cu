// Private binary protocol for native_bf16.rs. Build with tools/build_native_bf16.py.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <vector>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

namespace wm = nvcuda::wmma;
using bf = __nv_bfloat16;
using u32 = uint32_t;
constexpr int Tile = 16;
constexpr int Block = 256;
struct Status { u32 failed; float loss; };

static void check(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

static void require(bool valid, const char* why) {
    if (!valid) throw std::runtime_error(why);
}

static void write_bytes(const void* src, size_t bytes) {
    require(std::fwrite(src, 1, bytes, stdout) == bytes, "output closed");
}

static void word(u32 n) { write_bytes(&n, 4); }

static void text(const char* s) {
    word(static_cast<u32>(std::strlen(s)));
    write_bytes(s, std::strlen(s));
}

template<class T> struct Buffer {
    T* p = nullptr;
    explicit Buffer(size_t count) { check(cudaMalloc(&p, count * sizeof(T))); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { cudaFree(p); }
};

static u32 padded(u32 n) {
    require(n && n <= INT32_MAX, "invalid dimension");
    return (n + Tile - 1) / Tile * Tile;
}

static size_t capacity(u32 m, u32 n) {
    const uint64_t area = uint64_t(padded(m)) * padded(n);
    require(area <= INT32_MAX, "matrix exceeds device indexing limit");
    return static_cast<size_t>(area);
}

// All matrices are row-major with zero-filled tail rows and columns.
// The pipe transports logical values only, without tile padding.
struct Matrix {
    u32 rows, cols, height, pitch;
    Buffer<bf> data;

    Matrix(u32 m, u32 n) : rows(m), cols(n), height(padded(m)), pitch(padded(n)),
                           data(capacity(m, n)) {
        check(cudaMemset(data.p, 0, bytes()));
    }
    size_t bytes() const { return size_t(height) * pitch * sizeof(bf); }
    void upload() {
        std::vector<uint16_t> buf(size_t(rows) * cols);
        require(std::fread(buf.data(), sizeof(uint16_t), buf.size(), stdin) == buf.size(),
                "incomplete tensor");
        for (uint16_t bits : buf)
            require((bits & 0x7f80u) != 0x7f80u, "non-finite BF16 input");
        check(cudaMemcpy2D(data.p, pitch * sizeof(bf), buf.data(), cols * sizeof(bf),
                           cols * sizeof(bf), rows, cudaMemcpyHostToDevice));
    }
    void download() const {
        std::vector<uint16_t> buf(size_t(rows) * cols);
        check(cudaMemcpy2D(buf.data(), cols * sizeof(bf), data.p, pitch * sizeof(bf),
                           cols * sizeof(bf), rows, cudaMemcpyDeviceToHost));
        write_bytes(buf.data(), buf.size() * sizeof(uint16_t));
    }
};

__device__ bf rounded(float value, Status* status) {
    bf result = __float2bfloat16_rn(value);
    if (!isfinite(__bfloat162float(result))) atomicExch(&status->failed, 1u);
    return result;
}

// Match addition of two BF16 adjoints even when one producer fuses the
// addition into its store. Each branch crosses the same precision boundary.
__device__ float accumulate(float contribution, bf previous, Status* status) {
    return __bfloat162float(rounded(contribution,status)) + __bfloat162float(previous);
}

// The backward pass uses the rounded output retained on device.
__device__ float activate(float x, u32 kind) {
    if (kind == 1) return x < 0.f ? 0.f : x;
    if (kind == 2) return tanhf(x);
    if (kind == 3) return 1.f / (1.f + expf(-x));
    return x;
}

__device__ float adjoint(float y, u32 kind) {
    if (kind == 1) return y > 0.f ? 1.f : 0.f;
    if (kind == 2) return 1.f - y*y;
    if (kind == 3) return y*(1.f-y);
    return 1.f;
}

// One warp computes one 16 x 16 output tile. A column-major load of
// row-major storage implements the transposes in Y = XW^T and dW = dY^T X.
template<bool TA, bool TB>
__global__ void linear_tile(const bf* a, const bf* b, bf* c,
                            u32 lda, u32 ldb, u32 n, u32 k, Status* status,
                            u32 channels, bool convolution, float* columns,
                            u32 rows, u32 cols, u32 kind, const bf* aux, bool add) {
    using Left = std::conditional_t<TA, wm::col_major, wm::row_major>;
    using Right = std::conditional_t<TB, wm::col_major, wm::row_major>;
    wm::fragment<wm::matrix_a, Tile, Tile, Tile, bf, Left> x;
    wm::fragment<wm::matrix_b, Tile, Tile, Tile, bf, Right> y;
    wm::fragment<wm::accumulator, Tile, Tile, Tile, float> z;
    wm::fill_fragment(z, 0.0f);
    const u32 row = blockIdx.x / (n / Tile) * Tile;
    const u32 col = blockIdx.x % (n / Tile) * Tile;
    // X and Y interleave groups across each row. W stacks groups by
    // output channel. A tile never straddles a group boundary.
    u32 right = col;
    if (channels) {
        if constexpr (TB) {                // X_g W_g^T
            a += (col/channels)*k;
        } else if constexpr (TA) {         // dY_g^T X_g
            b += (row/channels)*n;
        } else {                           // dY_g W_g
            const u32 start = (col/ldb)*channels;
            a += start;
            b += start*ldb;
            right = col%ldb;
        }
    }
    for (u32 d = 0; d < k; d += Tile) {
        wm::load_matrix_sync(x, a + (TA ? d*lda + row : row*lda + d), lda);
        wm::load_matrix_sync(y, b + (TB ? right*ldb + d : d*ldb + right), ldb);
        wm::mma_sync(z, x, y, z);
    }
    __shared__ __align__(32) float tile[Tile * Tile];
    wm::store_matrix_sync(tile, z, Tile, wm::mem_row_major);
    __syncthreads();
    for (u32 i = threadIdx.x; i < Tile * Tile; i += 32) {
        const u32 r = row + i / Tile, j = col + i % Tile;
        const u32 offset = r * n + j;
        float value = tile[i];
        if constexpr (TB) { // Forward. Padding must stay zero even with bias or sigmoid.
            if (r < rows && j < cols) {
                if (aux) {
                    if (convolution) value = __bfloat162float(rounded(value,status));
                    value += __bfloat162float(aux[j]);
                }
                if (!isfinite(value)) atomicExch(&status->failed, 1u);
                value = activate(value, kind);
            } else value = 0.f;
        } else if constexpr (!TA) { // dX. Fuse the preceding layer's activation VJP.
            if (kind) value *= adjoint(__bfloat162float(aux[offset]), kind);
        }
        if constexpr (!TA && !TB) {
            // Overlapping windows can cancel. Keep dColumns in F32 until
            // fold has accumulated every contribution to each input.
            if (columns) {
                columns[offset] = value;
                if (!isfinite(value)) atomicExch(&status->failed,1u);
                continue;
            }
        }
        if (add) value = accumulate(value, c[offset], status);
        c[offset] = rounded(value, status);
    }
}

template<bool TA, bool TB>
static void product(const Matrix& a, const Matrix& b, Matrix& c, Status* status,
                    u32 kind = 0, const bf* aux = nullptr, bool add = false,
                    u32 channels = 0, bool convolution = false, float* columns = nullptr) {
    const u32 k = TA ? a.height : TB ? b.pitch : channels ? channels : a.pitch;
    linear_tile<TA, TB><<<(c.height / Tile) * (c.pitch / Tile), 32>>>(
        a.data.p, b.data.p, c.data.p, a.pitch, b.pitch, c.pitch, k, status,
        channels, convolution, columns, c.rows, c.cols, kind, aux, add);
    check(cudaGetLastError());
}

__device__ float block_sum(float value) {
    __shared__ float sums[Block];
    sums[threadIdx.x] = value;
    for (u32 d = Block / 2; d; d /= 2) {
        __syncthreads();
        if (threadIdx.x < d) sums[threadIdx.x] += sums[threadIdx.x + d];
    }
    return threadIdx.x == 0 ? sums[0] : 0.f;
}

__global__ void residual(const bf* y, const bf* target, bf* dy, float divisor,
                         float* partial, Status* status, u32 kind) {
    const u32 i = blockIdx.x * Block + threadIdx.x;
    const float diff = __bfloat162float(y[i]) - __bfloat162float(target[i]);
    dy[i] = rounded(diff * (2.0f / divisor) * adjoint(__bfloat162float(y[i]), kind), status);
    const float sum = block_sum(diff * diff);
    if (threadIdx.x == 0) partial[blockIdx.x] = sum;
}

// Finalize in a fixed order and divide once. This avoids both a global
// floating atomic per block and repeated rounding of normalized partials.
__global__ void finish_mse(const float* partial, u32 blocks, float divisor, Status* status) {
    float sum = 0.f;
    for (u32 i = threadIdx.x; i < blocks; i += Block) sum += partial[i];
    const float total = block_sum(sum);
    if (threadIdx.x == 0) {
        status->loss = total / divisor;
        if (!isfinite(total)) status->failed = 1;
    }
}

__global__ void update(bf* w, const bf* dw, float rate, Status* status) {
    const u32 i = blockIdx.x * Block + threadIdx.x;
    w[i] = rounded(fmaf(-rate, __bfloat162float(dw[i]), __bfloat162float(w[i])), status);
}

// One block per output channel. No floating-point atomics or host reductions.
__global__ void sum_bias(const bf* dy, bf* db, u32 rows, u32 pitch, Status* status, bool add) {
    float sum = 0.f;
    for (u32 i = threadIdx.x; i < rows; i += Block)
        sum += __bfloat162float(dy[i * pitch + blockIdx.x]);
    float total = block_sum(sum);
    if (threadIdx.x == 0) {
        if (add) total = accumulate(total, db[blockIdx.x], status);
        db[blockIdx.x] = rounded(total, status);
    }
}

#include "optimizer.cuh"
#include "spatial.cuh"

using Layers = std::vector<std::unique_ptr<Layer>>;
// A graph holds device pointers to the current batch, never its values.
// Capture only one step. The transaction boundary and the sticky failure
// flag span all launches, including the last partial group requested.
struct TrainingGraph {
    cudaGraphExec_t executable = nullptr;
    float rate = 0.f;

    TrainingGraph() = default;
    TrainingGraph(const TrainingGraph&) = delete;
    TrainingGraph& operator=(const TrainingGraph&) = delete;
    ~TrainingGraph() { if (executable) cudaGraphExecDestroy(executable); }

    void reset() {
        if (executable) check(cudaGraphExecDestroy(executable));
        executable = nullptr;
    }
    template<class Step>
    void run(u32 count, float lr, Step step) {
        // Avoid a capture for an isolated update or a changing schedule.
        if ((!executable || rate != lr) && count < 8) {
            for (u32 i = 0; i < count; ++i) step();
            return;
        }
        if (!executable || rate != lr) {
            reset();
            // The build selects the per-thread default stream for all CUDA
            // calls, including kernel launches and synchronous transfers.
            check(cudaStreamBeginCapture(nullptr, cudaStreamCaptureModeThreadLocal));
            cudaGraph_t graph = nullptr;
            try {
                step();
            } catch (...) {
                cudaStreamEndCapture(nullptr, &graph);
                if (graph) cudaGraphDestroy(graph);
                throw;
            }
            check(cudaStreamEndCapture(nullptr, &graph));
            const auto status = cudaGraphInstantiate(&executable, graph, 0);
            cudaGraphDestroy(graph);
            check(status);
            rate = lr;
        }
        for (u32 i = 0; i < count; ++i) check(cudaGraphLaunch(executable, nullptr));
    }
};

// A batch owns every pointer captured in its execution graph except the
// parameters and optimizer buffers. Replacing any of those resets the graph.
static u32 extent(u32 n, u32 k, u32 pad, u32 stride, u32 dilation) {
    const uint64_t length = uint64_t(n) + 2ull*pad;
    const uint64_t span = uint64_t(k-1)*dilation + 1;
    require(n && k && stride && dilation && length >= span && length <= UINT32_MAX,
            "invalid convolution extent");
    return static_cast<u32>((length-span)/stride + 1);
}

struct Batch {
    std::vector<u32> key;
    std::vector<Route> routes;
    std::vector<std::unique_ptr<State>> states;
    Matrix target;
    Buffer<float> partial;
    // The reverse pass consumes one dColumns matrix at a time.
    std::unique_ptr<Buffer<float>> columns;
    TrainingGraph graph;

    // The prefix describes the external input. Every subsequent record
    // describes a value, including its logical output shape.
    static constexpr size_t route_words = sizeof(Route) / sizeof(u32);
    static std::vector<Route> decode(const std::vector<u32>& key) {
        std::vector<Route> program((key.size()-2)/route_words);
        std::memcpy(program.data(), key.data()+2, program.size()*sizeof(Route));
        return program;
    }

    Batch(std::vector<u32> descriptor, const Layers& layers)
        : key(std::move(descriptor)), routes(decode(key)),
          target(routes.back().rows, routes.back().cols),
          partial(capacity(target.rows,target.cols)/Block) {
        states.push_back(std::make_unique<State>(key[0],key[1]));
        size_t next = 0;
        uint64_t patch_bytes = 0, max_columns = 0;
        constexpr uint64_t grouped_budget = 64ull << 20;
        for (const Route& r : routes) {
            require(r.x < states.size() && r.op <= 8, "invalid graph edge");
            Matrix& x = states[r.x]->value;
            u32 kind = 0, groups = 1;
            if (r.op <= 1) {
                require(r.rhs==next++ && r.rhs<layers.size(), "invalid parameter order");
                Layer& l = *layers[r.rhs];
                kind = l.activation;
                require(r.cols == l.w.value.rows, "projection output mismatch");
                if (r.op==0) {
                    require(x.rows==r.rows && x.cols==l.w.value.cols, "linear input mismatch");
                } else {
                    require(extent(r.h,r.kh,r.ph,r.sh,r.dh)==r.oh &&
                            extent(r.w,r.kw,r.pw,r.sw,r.dw)==r.ow, "convolution size mismatch");
                    const uint64_t hw = uint64_t(r.h)*r.w;
                    require(hw<=x.rows && x.rows%hw==0 && uint64_t(r.oh)*r.ow<=r.rows &&
                            (x.rows/hw)*r.oh*r.ow==r.rows && uint64_t(r.kh)*r.kw<=l.w.value.cols &&
                            l.w.value.cols%(r.kh*r.kw)==0, "convolution kernel mismatch");
                    const u32 width = l.w.value.cols/(r.kh*r.kw);
                    groups = x.cols/width;
                    require(groups && x.cols%width==0 && r.cols%groups==0,
                            "convolution group mismatch");
                }
            } else if (r.op == 2) {
                require(r.rows && x.rows%r.rows==0 && x.rows*x.cols==uint64_t(r.rows)*r.cols,
                        "flatten size mismatch");
            } else {
                require(x.rows==r.rows && x.cols==r.cols, "pointwise input mismatch");
                if (r.binary()) {
                    require(r.rhs<states.size() && states[r.rhs]->value.rows==r.rows &&
                            states[r.rhs]->value.cols==r.cols, "branch input mismatch");
                } else kind = r.op-5;
            }
            auto y = std::make_unique<State>(r.rows,r.cols,kind);
            y->groups = groups;
            if (r.op==1) {
                const Matrix& w = layers[r.rhs]->w.value;
                if (groups==1) {
                    if (r.patch()) y->patch = std::make_unique<Matrix>(r.rows,w.cols);
                } else if (x.cols>groups && (r.cols/groups)%Tile==0) {
                    const bool pack = r.patch() || w.cols!=w.pitch;
                    const uint64_t width = uint64_t(w.pitch)*groups;
                    // Count all saved BF16 patches and a single F32 workspace
                    // against one batch-wide limit. Aligned 1x1 is zero-copy.
                    if (!pack) {
                        y->tile_channels = r.cols/groups;
                    } else if (w.cols>=Tile && width<=grouped_budget/y->value.height) {
                        const uint64_t count = width*y->value.height;
                        const uint64_t saved = patch_bytes + count*sizeof(bf);
                        const uint64_t scratch = count > max_columns ? count : max_columns;
                        if (saved + scratch*sizeof(float) <= grouped_budget) {
                            y->patch = std::make_unique<Matrix>(r.rows,static_cast<u32>(width));
                            y->tile_channels = r.cols/groups;
                            patch_bytes = saved;
                            max_columns = scratch;
                        }
                    }
                }
            }
            states.push_back(std::move(y));
        }
        require(next==layers.size(), "missing parameters in graph");
        if (max_columns) columns = std::make_unique<Buffer<float>>(max_columns);
    }
};

static u32 blocks(const Matrix& t) { return t.height*t.pitch/Block; }

struct Model {
    std::vector<std::unique_ptr<Parameter>> parameters;
    Layers layers;
    Options optimizer;
    Buffer<Status> result{1};
    Buffer<Clock> clock{2};
    std::unique_ptr<Batch> batch;

    void append(u32 n, u32 k, u32 flags, bool tied) {
        require(!batch && flags <= 31 && layers.size()<UINT32_MAX, "invalid layer settings");
        u32 refs[2] = {};
        if (tied) require(std::fread(refs, sizeof(u32), 2, stdin)==2, "incomplete shared layer");
        const auto index = static_cast<u32>(layers.size());
        auto resolve = [&](bool bias, u32 rows, u32 cols, bool train) -> Parameter* {
            const u32 ref = refs[bias];
            if (!ref) {
                parameters.push_back(std::make_unique<Parameter>(rows,cols,train,index));
                return parameters.back().get();
            }
            require(ref<=index, "invalid shared parameter index");
            Layer& owner = *layers[ref-1];
            Parameter* p = bias ? owner.bias : &owner.w;
            require(p && p->value.rows==rows && p->value.cols==cols && bool(p->saved)==train,
                    "incompatible shared parameter");
            p->last = index;
            return p;
        };
        auto* w = resolve(false,n,k,!(flags&8));
        auto* b = flags&1 ? resolve(true,1,n,!(flags&16)) : nullptr;
        layers.emplace_back(new Layer{*w,b,(flags>>1)&3});
    }

    void configure(u32 kind) {
        require(kind<=3, "invalid optimizer");
        float config[4];
        require(std::fread(config, sizeof(float), 4, stdin)==4, "incomplete optimizer settings");
        optimizer = {kind,config[0],config[1],config[2],config[3]};
        reset(false);
    }

    void reset(bool upload) {
        if (batch) batch->graph.reset();
        check(cudaMemset(clock.p,0,sizeof(Clock)));
        for (auto& p : parameters) {
            if (upload) p->value.upload();
            p->reset(optimizer.kind);
        }
    }

    void restore(u32 kind) {
        configure(kind); // Invalidates captures before replacing optimizer buffers.
        Clock restored{};
        require(std::fread(&restored.step,sizeof(restored.step),1,stdin)==1,"missing step");
        check(cudaMemcpy(clock.p,&restored,sizeof(Clock),cudaMemcpyHostToDevice));
        for (auto& p : parameters) p->state(true);
    }

    void bind(bool explicit_graph, u32 n) {
        std::vector<u32> descriptor;
        if (explicit_graph) {
            require(n>2 && (n-2)%Batch::route_words==0, "invalid graph descriptor");
            descriptor.resize(n);
            require(std::fread(descriptor.data(),sizeof(u32),n,stdin)==n, "incomplete graph");
        } else {
            descriptor.reserve(2+layers.size()*Batch::route_words);
            descriptor = {n,layers.front()->w.value.cols};
            for (u32 i=0; i<layers.size(); ++i) {
                descriptor.insert(descriptor.end(),{0,i,i,n,layers[i]->w.value.rows});
                descriptor.resize(descriptor.size()+Batch::route_words-5);
            }
        }
        if (!batch || batch->key != descriptor) {
            batch.reset();
            batch = std::make_unique<Batch>(std::move(descriptor), layers);
        }
        batch->states.front()->value.upload();
        batch->target.upload();
    }

    void forward(Batch& b, Status* s) {
        for (size_t i=0; i<b.routes.size(); ++i) {
            const Route& r = b.routes[i];
            State& x = *b.states[r.x];
            State& y = *b.states[i+1];
            if (r.op <= 1) {
                Layer& l = *layers[r.rhs];
                if (y.patch) {
                    unfold<<<blocks(*y.patch),Block>>>(r,x.value,*y.patch,y.groups);
                    check(cudaGetLastError());
                }
                const bf* bias = l.bias ? l.bias->value.data.p : nullptr;
                if (y.direct())
                    grouped_forward<<<blocks(y.value),Block>>>(r,x.value,l.w.value,y.value,
                                                              y.groups,l.activation,bias,s);
                else
                    product<false,true>(y.patch ? *y.patch : x.value, l.w.value, y.value, s,
                                        l.activation,bias,false,y.tile_channels,r.op==1);
            } else if (r.op==2) {
                flatten<false><<<blocks(y.value),Block>>>(x.value,y.value,r.h!=0,Destination(x,false),s);
            } else {
                const bf* other = r.binary() ? b.states[r.rhs]->value.data.p : nullptr;
                combine<<<blocks(y.value),Block>>>(r.op,x.value.data.p,other,y.value,s);
            }
            check(cudaGetLastError());
        }
    }

    void backward(Batch& b, bool train, float rate, Status* s) {
        State& last = *b.states.back();
        Matrix& y = last.value;
        const u32 groups = blocks(y);
        const float count = float(y.rows * y.cols);
        residual<<<groups, Block>>>(y.data.p, b.target.data.p, last.grad.data.p, count,
                                    b.partial.p, s, last.activation);
        check(cudaGetLastError());
        finish_mse<<<1, Block>>>(b.partial.p, groups, count, s);
        if (train && optimizer.kind>=2) advance<<<1,1>>>(clock.p,optimizer);
        check(cudaGetLastError());

        // The first consumer overwrites its parent's adjoint, later consumers
        // accumulate. Capture the flags, never a previous batch's gradients.
        std::vector<unsigned char> written(b.states.size());
        for (size_t i=b.routes.size(); i-- > 0;) {
            const Route& r = b.routes[i];
            State& x = *b.states[r.x];
            State& out = *b.states[i+1];
            Matrix& dy = out.grad;
            const bool need = r.x || !train;
            const bool add = written[r.x];
            written[r.x] = true;
            if (r.op==2) {
                if (need) flatten<true><<<blocks(dy),Block>>>(x.value,dy,r.h!=0,Destination(x,add),s);
            } else if (r.op>=3) {
                const bool multiply = r.op==5;
                if (need) propagate<<<blocks(dy),Block>>>(multiply ? 5 : 3,dy.data.p,
                    multiply ? b.states[r.rhs]->value.data.p : nullptr,Destination(x,add),s);
                if (r.binary() && (r.rhs || !train)) {
                    State& z = *b.states[r.rhs];
                    propagate<<<blocks(dy),Block>>>(r.op,dy.data.p,x.value.data.p,Destination(z,written[r.rhs]),s);
                    written[r.rhs]=true;
                }
            } else {
                Layer& l = *layers[r.rhs];
                // Reverse order: overwrite on last use, accumulate earlier
                // uses, update once after the first use has consumed W.
                if (!train || l.w.saved) {
                    const bool accumulate = l.w.last != r.rhs;
                    if (out.direct())
                        grouped_weight<<<l.w.grad.rows*l.w.grad.cols,Block>>>(
                            r,x.value,dy,l.w.grad,out.groups,accumulate,s);
                    else
                        product<true,false>(dy,out.patch ? *out.patch : x.value,l.w.grad,s,
                                            0,nullptr,accumulate,out.tile_channels);
                }
                if (l.bias && (!train || l.bias->saved))
                    sum_bias<<<dy.cols,Block>>>(dy.data.p,l.bias->grad.data.p,dy.rows,dy.pitch,
                                                s,l.bias->last!=r.rhs);
                if (need && (out.patch || out.direct())) {
                    float* wide = out.patch && out.tile_channels ? b.columns->p : nullptr;
                    if (out.patch)
                        product<false,false>(dy,l.w.value,*out.patch,s,0,nullptr,false,
                                             out.tile_channels,false,wide);
                    fold<<<blocks(x.value),Block>>>(r,x.value,out.patch ? *out.patch : dy,
                        Destination(x,add),s,out.groups,l.w.value,out.direct(),wide);
                } else if (need) {
                    product<false,false>(dy,l.w.value,x.grad,s,x.activation,x.value.data.p,add,out.tile_channels);
                }
                if (train) {
                    if (l.w.saved && l.w.first==r.rhs) l.w.step(rate,s,optimizer,clock.p);
                    if (l.bias && l.bias->saved && l.bias->first==r.rhs) l.bias->step(rate,s,optimizer,clock.p);
                }
            }
            check(cudaGetLastError());
        }
    }

    void checkpoint(bool restore) {
        if (optimizer.kind>=2) transfer(clock.p,clock.p+1,sizeof(Clock),restore);
        for (auto& p : parameters) p->checkpoint(restore);
    }

    void compute(u32 op, u32 steps, float rate) {
        require(batch != nullptr, "no batch");
        Batch& b = *batch;
        Status* s = result.p;
        const bool train = op == 3;
        if (train) {
            require(steps > 0 && std::isfinite(rate) && rate > 0, "invalid training settings");
            checkpoint(false);
        }
        check(cudaMemset(s, 0, sizeof(Status)));
        auto step = [&] {
            forward(b,s);
            if (op != 6) backward(b, train, rate, s);
        };
        if (train) b.graph.run(steps, rate, step);
        else step();
        Status state;
        check(cudaMemcpy(&state, s, sizeof(state), cudaMemcpyDeviceToHost));
        if (state.failed || !std::isfinite(state.loss)) {
            if (train) checkpoint(true);
            // Failed products may leave NaNs even in padded lanes (Inf*0).
            // Partial writes in unfold, fold and flatten must see clean tails.
            for (const auto& state : b.states) {
                for (auto* m : {&state->grad, state->patch.get()}) if (m)
                    check(cudaMemsetAsync(m->data.p, 0, m->bytes()));
            }
            // A shared kernel can be used by both WMMA and direct grouped
            // routes. The latter overwrites only logical gradient lanes.
            for (auto& p : parameters)
                check(cudaMemsetAsync(p->grad.data.p, 0, p->grad.bytes()));
            word(1);
            text("non-finite result, no weight update committed");
            return;
        }
        word(0);
        if (op != 6) write_bytes(&state.loss, sizeof(float));
        if (!train) b.states.back()->value.download();
        if (op == 4) {
            b.states.front()->grad.download();
            for (auto& p : parameters) p->grad.download();
        }
    }
};

int main(int argc, char** argv) {
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    try {
        write_bytes("XBF6", 4);
        require(argc == 2, "expected one CUDA ordinal");
        int ordinal;
        const char* end = argv[1] + std::strlen(argv[1]);
        const auto parsed = std::from_chars(argv[1], end, ordinal);
        require(parsed.ec == std::errc{} && parsed.ptr == end && ordinal >= 0, "invalid CUDA ordinal");
        check(cudaSetDevice(ordinal));
        cudaDeviceProp props{};
        check(cudaGetDeviceProperties(&props, ordinal));
        require(props.major >= 8, "BF16 Tensor Cores require compute capability 8.0 or higher");
        word(0);
        text(props.name);
        Model net;
        for (;;) {
            require(std::fflush(stdout) == 0, "output closed");
            u32 h[3];
            const size_t length = std::fread(h, 1, sizeof(h), stdin);
            if (!length && std::feof(stdin)) return 0;
            require(length == sizeof(h), "incomplete request");
            const u32 op = h[0] & 255;
            if (op == 1 || op == 10) {
                net.append(h[1], h[2], h[0] >> 8, op == 10);
                word(0);
                continue;
            }
            require(!net.layers.empty(), "no weights");
            switch (h[0]) {
                case 2: case 7:
                    net.bind(h[0]==7,h[1]);
                    word(0);
                    break;
                case 8:
                    net.configure(h[1]);
                    word(0);
                    break;
                case 9:
                    net.reset(true);
                    word(0);
                    break;
                case 5:
                    word(0);
                    for (auto& p : net.parameters) p->value.download();
                    break;
                case 13:
                    require(net.batch!=nullptr, "no batch");
                    word(0);
                    for (size_t i=0; i<net.batch->routes.size(); ++i)
                        if (net.batch->routes[i].op<=1)
                            word(net.batch->states[i+1]->direct() ? 1 : 0);
                    break;
                case 11:
                    word(0);
                    for (auto& p : net.parameters) p->state(false);
                    break;
                case 12:
                    net.restore(h[1]);
                    word(0);
                    break;
                case 3: case 4: case 6: {
                    float rate;
                    std::memcpy(&rate, &h[2], sizeof(rate));
                    net.compute(h[0], h[1], rate);
                    break;
                }
                default: throw std::runtime_error("unknown request");
            }
        }
    } catch (const std::exception& e) {
        word(2);
        text(e.what());
        std::fflush(stdout);
        return 1;
    }
}
