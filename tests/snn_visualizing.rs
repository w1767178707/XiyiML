use std::{
    fs,
    time::{SystemTime, UNIX_EPOCH},
};
use xiyiml::{Result, Tensor, snn::visualizing::*};

fn opts() -> PlotOptions<'static> {
    PlotOptions {
        title: "希夷 & <input> \"v\" 's'",
        ..Default::default()
    }
}

fn checked(svg: &Svg) -> &str {
    let s = svg.as_str();
    assert!(s.starts_with("<svg xmlns=\"http://www.w3.org/2000/svg\""));
    assert!(s.ends_with("</svg>"));
    assert_eq!(s.matches("<svg ").count(), s.matches("</svg>").count());
    assert_eq!(s.matches("<g ").count(), s.matches("</g>").count());
    assert!(!s.contains("NaN"));
    s
}

#[test]
fn raster_positions_means_escaping_and_file_output() -> Result<()> {
    let spikes = Tensor::parameter(vec![1., 0., 0., 0., 1., 1., 0., 1.], [4, 2])?;
    let svg = plot_1d_spikes(&spikes, opts())?;
    let s = checked(&svg);
    assert!(s.contains("希夷 &amp; &lt;input&gt; &quot;v&quot; &apos;s&apos;"));
    assert!(!s.contains("<input>"));
    assert_eq!(s.matches("data-rate=\"0.5\"").count(), 2);
    assert!(s.contains("M171.250 84.700v165.600M536.250 84.700v165.600"));
    assert!(spikes.grad().is_none());
    let path = std::env::temp_dir().join(format!(
        "xiyiml-raster-{}-{}.svg",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    svg.save(&path)?;
    let saved = fs::read_to_string(&path)?;
    fs::remove_file(&path)?;
    assert_eq!(saved, s);
    let plain = plot_1d_spikes(
        &spikes,
        PlotOptions {
            firing_rate_title: None,
            ..opts()
        },
    )?;
    assert!(!checked(&plain).contains("data-rate"));
    Ok(())
}

#[test]
fn membrane_and_raster_share_the_same_simulation_step_centers() -> Result<()> {
    let v = Tensor::new(vec![-0.2, 0.6, 1.2, 0.1], [4])?;
    let spikes = Tensor::new(vec![0., 0., 1., 0.], [4])?;
    let hard = plot_one_neuron_v_s(&v, &spikes, 1., Some(0.), opts())?;
    let s = checked(&hard);
    assert!(s.contains("threshold 1"));
    assert!(s.contains("reset 0"));
    assert!(s.contains("606.250,84.000"));
    assert!(s.contains("M606.250 402v65"));
    let soft = plot_one_neuron_v_s(&v, &spikes, 1., None, opts())?;
    assert!(!checked(&soft).contains("reset "));
    assert!(plot_one_neuron_v_s(&v, &spikes.narrow(0, 1, 3)?, 1., None, opts()).is_err());
    Ok(())
}

#[test]
fn matrix_orientation_and_per_channel_grid_share_no_implicit_normalization() -> Result<()> {
    let m = Tensor::new(vec![0., 1., 0., 0., 1., 1.], [3, 2])?;
    let svg = plot_2d_heatmap(
        &m,
        PlotOptions {
            colorbar_label: None,
            ..opts()
        },
    )?;
    let s = checked(&svg);
    assert!(s.contains(r##"<rect x="0" y="0" width="2" height="1" fill="#440154"/>"##));
    assert!(s.contains(r##"<rect x="2" y="0" width="1" height="1" fill="#fde725"/>"##));
    assert!(s.contains(r##"<rect x="1" y="1" width="1" height="1" fill="#440154"/>"##));
    let heatmap = plot_2d_heatmap(&m, opts())?;
    assert!(checked(&heatmap).contains("magnitude"));
    let features = plot_2d_feature_map(&m.reshape(&[2, 1, 3])?, 1, 2, 2, opts())?;
    let s = checked(&features);
    assert!(s.contains(r#"viewBox="0 0 10 3""#));
    assert!(s.contains("translate(1 1)"));
    assert!(s.contains("translate(6 1)"));
    assert!(s.contains("#ffffff") && s.contains("#000000"));
    let cuboids = plot_2d_bar_in_3d(&m.add_scalar(-0.5)?, opts())?;
    let s = checked(&cuboids);
    assert_eq!(s.matches("<title>(").count(), 6);
    assert!(s.contains("(1, 2) 0.5"));
    assert!(s.contains("(0, 0) -0.5"));
    Ok(())
}

#[test]
fn polarity_channels_share_pixels_and_time_series_loop() -> Result<()> {
    let frames = Tensor::new(vec![1., 0., 0., 2., 1., 0., 1., 0.], [2, 2, 1, 2])?;
    let first = event_frames(&frames.select(0, 0)?, 25)?;
    let s = checked(&first);
    assert!(!s.contains("<animate"));
    assert!(s.contains("#00ff00") && s.contains("#0000ff"));
    let movie = event_frames(&frames, 25)?;
    let s = checked(&movie);
    assert_eq!(s.matches("<animate").count(), 2);
    assert!(s.contains("#00ffff"));
    assert!(s.contains("begin=\"25ms\" dur=\"50ms\""));
    Ok(())
}

#[test]
fn rejects_nonfinite_inconsistent_and_empty_input() -> Result<()> {
    let m = Tensor::ones(&[2, 3])?;
    assert!(plot_1d_spikes(&m.scale(2.)?, opts()).is_err());
    assert!(plot_2d_heatmap(&m, PlotOptions { width: 0, ..opts() }).is_err());
    assert!(plot_2d_heatmap(&Tensor::new(vec![f64::NAN], [1, 1])?, opts()).is_err());
    assert!(plot_2d_heatmap(&Tensor::zeros(&[0, 2])?, opts()).is_err());
    assert!(plot_2d_feature_map(&m.unsqueeze(0)?, 1, 2, 0, opts()).is_err());
    assert!(plot_2d_feature_map(&m.unsqueeze(0)?, 1, 1, usize::MAX, opts()).is_err());
    assert!(plot_2d_bar_in_3d(&m.unsqueeze(0)?, opts()).is_err());
    assert!(event_frames(&m, 25).is_err());
    assert!(event_frames(&m.reshape(&[2, 1, 3])?, 0).is_err());
    assert!(event_frames(&m.neg()?.reshape(&[2, 1, 3])?, 25).is_err());
    Ok(())
}
