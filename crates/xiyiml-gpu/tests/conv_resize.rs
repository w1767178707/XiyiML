use xiyiml::{
    DType, Result, Tensor,
    nn::{self, ForwardGraph, InterpolationMode as I, Module, PaddingMode as P},
    no_grad,
    random::Rng,
};
use xiyiml_gpu::Gpu;
#[test]
#[ignore = "requires hardware Vulkan compute"]
fn inference_fusion_checks_users_and_layout() -> Result<()> {
    let gpu = Gpu::new()?;
    for (channels, groups, mode, pad, relu, bias, size, branch) in [
        (1, 1, I::Bilinear, P::Reflect, true, true, [10, 14], false),
        (
            3,
            1,
            I::NearestExact,
            P::Replicate,
            false,
            false,
            [10, 14],
            false,
        ),
        (
            4,
            2,
            I::Nearest,
            P::Constant(0.7),
            true,
            false,
            [10, 14],
            false,
        ),
        (2, 1, I::Bilinear, P::Circular, true, true, [10, 14], false),
        (8, 1, I::Bilinear, P::Reflect, true, true, [10, 14], false),
        (3, 1, I::Bilinear, P::Reflect, false, true, [9, 17], false),
        (1, 1, I::Bilinear, P::Reflect, false, true, [10, 14], true),
    ] {
        let mut cfg = nn::ConvNdConfig::new(channels, 8, [1, 1]);
        cfg.groups = groups;
        cfg.bias = bias;
        let layer = nn::ConvNd::new(cfg, &mut Rng::new(47))?;
        layer.to_dtype(DType::F32)?;
        let input = Tensor::from_f32_values(
            (0..70 * channels)
                .map(|i| (i as f32 * 0.19).cos())
                .collect(),
            vec![2, channels, 5, 7],
        )?;
        let mut g = ForwardGraph::new();
        let h = g.apply(g.input(), &layer)?;
        let h = if relu { g.relu(h)? } else { h };
        let r = g.interpolate(h, &size, mode, false)?;
        let p = g.pad(r, &[1, 2, 2, 1], pad)?;
        if branch {
            let other = g.interpolate(h, &size, mode, false)?;
            let q = g.pad(other, &[1, 2, 2, 1], pad)?;
            g.add(p, q)?;
        }
        let host = no_grad(|| g.forward(&input))?;
        let fast = gpu.accelerate_graph(&g)?;
        assert_eq!(
            fast.fusion_report().conv_resize_candidates,
            usize::from(!branch)
        );
        let device = fast.predict(&input)?;
        assert_eq!(device.shape(), host.shape());
        for (a, b) in host.data().into_iter().zip(device.data()) {
            assert!((a - b).abs() < 2e-6, "{mode:?} {a} != {b}");
        }
    }
    Ok(())
}
