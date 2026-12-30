// Optimizer state belongs to each trainable parameter, never to a batch.
// Rollback includes both F32 moments and the bias correction clock.
struct Options {
    u32 kind = 0;  // SGD, momentum, Adam, AdamW
    float beta1 = 0, beta2 = 0, epsilon = 1, decay = 0;
};

struct Clock {
    unsigned long long step;
    float inv1, inv_sqrt2;
};

__global__ void advance(Clock* clock, Options cfg) {
    const float t = float(++clock->step);
    clock->inv1 = 1.f / (1.f - powf(cfg.beta1, t));
    clock->inv_sqrt2 = 1.f / sqrtf(1.f - powf(cfg.beta2, t));
}

__global__ void optimize(bf* w, const bf* dw, float rate, Status* status,
                          float* moments, Options cfg, const Clock* clock) {
    const u32 i = blockIdx.x * Block + threadIdx.x;
    float value = __bfloat162float(w[i]);
    float grad = __bfloat162float(dw[i]);
    const bool adam = cfg.kind >= 2;
    float m = fmaf(cfg.beta1, moments[i], adam ? (1.f-cfg.beta1)*grad : grad);
    moments[i] = m;
    if (adam) {
        float& v = moments[i + gridDim.x * Block];
        v = fmaf(cfg.beta2, v, ((1.f-cfg.beta2)*grad)*grad);
        if (!isfinite(v)) atomicExch(&status->failed, 1u);
        m = m * clock->inv1 / (sqrtf(v) * clock->inv_sqrt2 + cfg.epsilon);
        if (cfg.kind == 3) value *= 1.f - rate * cfg.decay;
    }
    w[i] = rounded(fmaf(-rate, m, value), status);
}

struct Moments {
    Buffer<float> current, saved;
    size_t bytes;
    explicit Moments(size_t n) : current(n), saved(n), bytes(n*sizeof(float)) {
        check(cudaMemset(current.p, 0, bytes));
    }
};

static void transfer(void* data, void* saved, size_t bytes, bool restore) {
    check(cudaMemcpyAsync(restore ? data : saved, restore ? saved : data, bytes,
                          cudaMemcpyDeviceToDevice));
}

struct Parameter {
    u32 first, last; // Inclusive layer indices in forward order.
    Matrix value, grad;
    std::unique_ptr<Matrix> saved;
    std::unique_ptr<Moments> moments;
    Parameter(u32 n, u32 k, bool train, u32 owner) : first(owner), last(owner), value(n,k), grad(n,k) {
        value.upload();
        if (train) saved = std::make_unique<Matrix>(n,k);
    }
    void reset(u32 kind) {
        moments.reset();
        if (kind && saved)
            moments = std::make_unique<Moments>(capacity(value.rows,value.cols) * (kind == 1 ? 1 : 2));
    }
    void checkpoint(bool restore) {
        if (!saved) return;
        transfer(value.data.p, saved->data.p, value.bytes(), restore);
        if (moments) transfer(moments->current.p, moments->saved.p, moments->bytes, restore);
    }
    void step(float rate, Status* s, Options cfg, Clock* clock) {
        const u32 blocks = value.height * value.pitch / Block;
        if (moments)
            optimize<<<blocks, Block>>>(value.data.p, grad.data.p, rate, s,
                                        moments->current.p, cfg, clock);
        else
            update<<<blocks, Block>>>(value.data.p, grad.data.p, rate, s);
        check(cudaGetLastError());
    }
    // Send only logical lanes. The saved rollback planes are transient and
    // will be replaced before the next update.
    void state(bool upload) {
        if (upload) value.upload();
        else value.download();
        if (!moments) return;
        const size_t stride = size_t(value.height) * value.pitch;
        const size_t width = value.cols * sizeof(float);
        std::vector<float> host(size_t(value.rows) * value.cols);
        for (size_t offset = 0; offset < moments->bytes/sizeof(float); offset += stride) {
            float* plane = moments->current.p + offset;
            if (upload) {
                require(std::fread(host.data(), sizeof(float), host.size(), stdin)==host.size(),
                        "incomplete optimizer state");
                check(cudaMemcpy2D(plane,value.pitch*sizeof(float),host.data(),width,
                                   width,value.rows,cudaMemcpyHostToDevice));
            } else {
                check(cudaMemcpy2D(host.data(),width,plane,value.pitch*sizeof(float),
                                   width,value.rows,cudaMemcpyDeviceToHost));
                write_bytes(host.data(),host.size()*sizeof(float));
            }
        }
    }
};

struct Layer {
    Parameter& w;
    Parameter* bias;
    u32 activation;
};
