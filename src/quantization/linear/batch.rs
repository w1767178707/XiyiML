// Native 4-row × 16-output tiles for the measured batched Linear shape.
// Each centered input/weight is an integer of magnitude <= 255. At K=128
// every partial sum has magnitude <= 8,323,200, below 2^24, so F32 FMA
// represents the exact integer dot. Requantization uses the original F64
// expression and rounding order. Larger K must establish its own bound.
const K: usize = 128;
const N: usize = 256;
const ROWS: usize = 4;
const COLS: usize = 16;
const _: () = assert!(K * 255 * 255 <= 1 << 24);

pub(super) fn supports(k: usize, n: usize, inputs: usize) -> bool {
    cfg!(target_feature = "fma") && k == K && n == N && inputs == 32 * K
}

pub(super) fn pack(weights: &[i16]) -> Vec<[f32; COLS]> {
    let mut packed = vec![[0.; COLS]; K * N / COLS];
    for (channel, row) in weights.as_chunks::<K>().0.iter().enumerate() {
        let start = channel / COLS * K;
        for (dst, &w) in packed[start..start + K].iter_mut().zip(row) {
            dst[channel % COLS] = f32::from(w);
        }
    }
    packed
}

pub(super) fn run(
    x: &[i16],
    weights: &[[f32; COLS]],
    scale: f64,
    scales: &[f64],
    bias: &[f64],
    output: &mut [f64],
) {
    for (rows, dst) in x
        .as_chunks::<{ ROWS * K }>()
        .0
        .iter()
        .zip(output.as_chunks_mut::<{ ROWS * N }>().0)
    {
        let mut inputs = [[0f32; K]; ROWS];
        for (row, src) in inputs.iter_mut().zip(rows.as_chunks::<K>().0) {
            for (a, &q) in row.iter_mut().zip(src) {
                *a = f32::from(q);
            }
        }
        for (block, kernel) in weights.as_chunks::<K>().0.iter().enumerate() {
            let mut sums = [[0.0; COLS]; ROWS];
            for (i, ws) in kernel.iter().enumerate() {
                for (s, row) in sums.iter_mut().zip(&inputs) {
                    let a = row[i];
                    for (p, &w) in s.iter_mut().zip(ws) {
                        *p = a.mul_add(w, *p);
                    }
                }
            }
            let start = block * COLS;
            for (row, sums) in dst.as_chunks_mut::<N>().0.iter_mut().zip(sums) {
                for (j, s) in sums.into_iter().enumerate() {
                    row[start + j] = f64::from(s) * scale * scales[start + j] + bias[start + j];
                }
            }
        }
    }
}
