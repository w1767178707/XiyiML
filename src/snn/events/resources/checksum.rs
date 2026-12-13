use std::io::{self, Read};

const K: [u32; 64] = [
    0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613, 0xfd469501,
    0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193, 0xa679438e, 0x49b40821,
    0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d, 0x2441453, 0xd8a1e681, 0xe7d3fbc8,
    0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed, 0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a,
    0xfffa3942, 0x8771f681, 0x6d9d6122, 0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70,
    0x289b7ec6, 0xeaa127fa, 0xd4ef3085, 0x4881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665,
    0xf4292244, 0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
    0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb, 0xeb86d391,
];
const SHIFT: [u32; 16] = [7, 12, 17, 22, 5, 9, 14, 20, 4, 11, 16, 23, 6, 10, 15, 21];

fn block(state: &mut [u32; 4], chunk: &[u8; 64]) {
    let words = std::array::from_fn::<_, 16, _>(|i| {
        u32::from_le_bytes(chunk[4 * i..4 * i + 4].try_into().unwrap())
    });
    let [mut a, mut b, mut c, mut d] = *state;
    for (i, k) in K.into_iter().enumerate() {
        let (f, j) = match i {
            0..16 => ((b & c) | (!b & d), i),
            16..32 => ((d & b) | (!d & c), (5 * i + 1) % 16),
            32..48 => (b ^ c ^ d, (3 * i + 5) % 16),
            _ => (c ^ (b | !d), 7 * i % 16),
        };
        let v = a
            .wrapping_add(f)
            .wrapping_add(k)
            .wrapping_add(words[j])
            .rotate_left(SHIFT[(i / 16) * 4 + i % 4]);
        (a, b, c, d) = (d, b.wrapping_add(v), b, c)
    }
    for (v, k) in state.iter_mut().zip([a, b, c, d]) {
        *v = v.wrapping_add(k)
    }
}

pub(super) fn digest(mut input: impl Read) -> io::Result<String> {
    let mut state = [0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476];
    let mut buf = [0u8; 32768];
    let mut pending = 0;
    let mut bits = 0u64;
    loop {
        let count = match input.read(&mut buf[pending..]) {
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            result => result?,
        };
        if count == 0 {
            break;
        }
        bits = bits.wrapping_add((count * 8) as u64);
        let used = pending + count;
        let (blocks, tail) = buf[..used].as_chunks::<64>();
        for c in blocks {
            block(&mut state, c)
        }
        pending = tail.len();
        buf.copy_within(used - pending..used, 0);
    }
    let end = if pending < 56 { 64 } else { 128 };
    buf[pending] = 0x80;
    buf[pending + 1..end - 8].fill(0);
    buf[end - 8..end].copy_from_slice(&bits.to_le_bytes());
    for c in buf[..end].as_chunks::<64>().0 {
        block(&mut state, c)
    }
    Ok(state
        .iter()
        .map(|n| format!("{:08x}", n.swap_bytes()))
        .collect())
}
