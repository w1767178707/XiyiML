use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use xiyiml::datasets::archive::{Value, open, open_with_limit};

struct File(PathBuf);
impl File {
    fn new(samples: &[&[u8]]) -> Self {
        static N: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "xiyi-archive-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        let mut out = b"XIYIDAT1".to_vec();
        for sample in samples {
            out.extend((sample.len() as u64).to_le_bytes());
            out.extend_from_slice(sample);
        }
        out.extend(0u64.to_le_bytes());
        fs::write(&path, out).unwrap();
        Self(path)
    }
}
impl Drop for File {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

#[test]
fn nested_samples_keep_int_precision_and_tensor_shape() {
    let mut row = vec![b'T'];
    row.extend(2u64.to_le_bytes());
    row.push(b'I');
    row.extend(i64::MAX.to_le_bytes());
    row.push(b'A');
    row.extend(7u64.to_le_bytes());
    row.extend(b"float32");
    row.extend(2u64.to_le_bytes());
    row.extend(1u64.to_le_bytes());
    row.extend(2u64.to_le_bytes());
    row.extend(8u64.to_le_bytes());
    row.extend(0.5f32.to_le_bytes());
    row.extend((-0.25f32).to_le_bytes());
    let input = File::new(&[&row, b"N"]);
    let mut rows = open(&input.0).unwrap();
    let Value::Tuple(pair) = rows.next().unwrap().unwrap() else {
        panic!()
    };
    assert_eq!(pair[0], Value::Integer(i64::MAX));
    let Value::Array(array) = &pair[1] else {
        panic!()
    };
    assert_eq!(array.shape(), [1, 2]);
    assert_eq!(array.tensor().unwrap().data(), [0.5, -0.25]);
    assert_eq!(rows.next().unwrap().unwrap(), Value::Null);
    assert!(rows.next().is_none());
}

#[test]
fn malformed_shapes_lengths_and_missing_footer_fail() {
    for sample in [
        &b"?"[..],
        b"B\x03",
        b"Ntrailing",
        b"D\xff\xff\xff\xff\xff\xff\xff\xff",
    ] {
        let x = File::new(&[sample]);
        let mut r = open(&x.0).unwrap();
        assert!(r.next().unwrap().is_err());
        assert!(r.next().is_none());
    }
    let x = File::new(&[b"N"]);
    assert!(open_with_limit(&x.0, 0).unwrap().next().unwrap().is_err());
    fs::OpenOptions::new()
        .write(true)
        .open(&x.0)
        .unwrap()
        .set_len(17)
        .unwrap();
    let mut r = open(&x.0).unwrap();
    assert_eq!(r.next().unwrap().unwrap(), Value::Null);
    assert!(r.next().unwrap().is_err());
}
