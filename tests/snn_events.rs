use xiyiml::{
    DType, Result, Tensor,
    snn::{Neuron, NeuronConfig, events::*},
};

#[test]
fn nmnist_polarity_duplicates_windows_and_weight_gradients() -> Result<()> {
    let data = [
        1, 2, 0x80, 0, 1, 1, 2, 0x80, 0, 1, 1, 2, 0, 0, 3, 0, 240, 0, 0, 0, 3, 1, 0, 0, 5,
    ];
    let stream = EventStream::parse(&data, EventFormat::NMnist)?;
    assert_eq!(stream.dimensions(), (34, 34));
    assert_eq!(stream.events()[3].time, 8197);
    assert_eq!(stream.window(1, 3)?.events().len(), 2);
    let frames = stream.frames(Binning::Time(2), DType::F32)?;
    assert_eq!(frames.shape(), [2, 2, 34, 34]);
    assert_eq!(frames.data()[34 * 34 + 2 * 34 + 1], 2.);
    assert_eq!(frames.sum()?.item()?, 4.);
    let w = Tensor::parameter(vec![1., 2., 3., 4.], [4])?;
    let x = stream.weighted_frames(Binning::Duration(4100), &w)?;
    x.square()?.sum()?.backward()?;
    assert_eq!(w.grad().unwrap(), [6., 6., 6., 8.]);
    let y = Neuron::integrate_and_fire(NeuronConfig::default())?.multi_step(&x)?;
    assert_eq!(y.sum()?.item()?, 3.);
    assert!(EventStream::parse(&data[..19], EventFormat::NMnist).is_err());
    Ok(())
}
#[test]
fn cifar10dvs_addresses_and_timestamp_wrap() -> Result<()> {
    let mut bytes = b"#!AER-DAT2.0\r\n# test\r\n".to_vec();
    for (a, t) in [(0x0305u32, u32::MAX - 1), (0x0406, 2)] {
        bytes.extend(a.to_be_bytes());
        bytes.extend(t.to_be_bytes());
    }
    let s = EventStream::parse(&bytes, EventFormat::Cifar10Dvs)?;
    assert_eq!(
        s.events()[0],
        Event {
            x: 124,
            y: 125,
            positive: false,
            time: u32::MAX as u64 - 1
        }
    );
    assert_eq!(s.events()[1].time, (1 << 32) + 2);
    assert!(s.events()[1].positive);
    assert_eq!(
        s.frames(Binning::Duration(2), DType::F32)?.shape(),
        [3, 2, 128, 128]
    );
    bytes.pop();
    assert!(EventStream::parse(&bytes, EventFormat::Cifar10Dvs).is_err());
    Ok(())
}

#[test]
fn gesture_skips_padding_and_invalid_entries_and_checks_header() -> Result<()> {
    let mut data = b"#!AER-DAT3.1\r\n#!END-HEADER\r\n".to_vec();
    let address = (17 << 17) | (29 << 2) | 3;
    for v in [1u32, 8, 4, 2, 3, 2, 1, address, 7, 0, 9, 123, 123] {
        data.extend(v.to_le_bytes());
    }
    let parse = |bytes: &[u8]| EventStream::parse(bytes, EventFormat::Dvs128Gesture);
    assert_eq!(
        parse(&data)?.events(),
        [Event {
            time: (2 << 31) + 7,
            x: 17,
            y: 29,
            positive: true
        }]
    );
    data.pop();
    assert!(parse(&data).is_err());
    for end in 1..28 {
        assert!(parse(&[0; 28][..end]).is_err());
    }
    Ok(())
}

#[test]
fn binning_handles_empty_segments_endpoints_and_overflow() -> Result<()> {
    let e = Event {
        time: 0,
        x: 1,
        y: 2,
        positive: false,
    };
    assert!(EventStream::new(1, 3, vec![e]).is_err());
    let last = Event {
        time: u64::MAX,
        ..e
    };
    assert!(EventStream::new(2, 3, vec![last, e]).is_err());
    let s = EventStream::new(2, 3, vec![e, e, last])?;
    let sparse = s.frames(Binning::Count(4), DType::F64)?;
    assert_eq!(
        sparse.reshape(&[4, 12])?.sum_dim(1, false)?.data(),
        [0., 0., 0., 3.]
    );
    assert_eq!(
        s.frames(Binning::Time(3), DType::F64)?
            .reshape(&[3, 12])?
            .sum_dim(1, false)?
            .data(),
        [2., 0., 1.]
    );
    assert_eq!(
        s.frames(Binning::Count(2), DType::F64)?
            .reshape(&[2, 12])?
            .sum_dim(1, false)?
            .data(),
        [1., 2.]
    );
    assert_eq!(
        s.window(5, 6)?
            .frames(Binning::Count(3), DType::F64)?
            .sum()?
            .item()?,
        0.
    );
    for bins in [
        Binning::Time(usize::MAX),
        Binning::Duration(1),
        Binning::Count(0),
    ] {
        assert!(s.frames(bins, DType::F64).is_err());
    }
    let dense = EventStream::new(2, 3, vec![e; 257])?;
    assert!(dense.frames(Binning::Time(1), DType::BF16).is_err());
    Ok(())
}
