use super::super::graph::Layer;
use super::{Signal, StageKind, TemporalGraph, check_eval};
use crate::{
    Result, Tensor,
    nn::{self, Module, Sequential, TransformerActivation},
};

#[derive(Default, Debug, Copy, Clone)]
pub struct EncoderMasks<'a> {
    pub mask: Option<&'a Tensor>,
    pub padding: Option<&'a Tensor>,
    pub causal: bool,
}

impl<'a> TemporalGraph<'a> {
    pub fn sequential(model: &'a Sequential) -> Result<Self> {
        let mut graph = Self::new(1)?;
        let input = graph.input(0)?;
        graph.trace_sequence("", input, model)?;
        Ok(graph)
    }
    pub fn encoder(model: &'a nn::TransformerEncoder, masks: EncoderMasks<'a>) -> Result<Self> {
        let mut graph = Self::new(1)?;
        graph.trace_encoder("encoder", graph.input(0)?, model, masks)?;
        Ok(graph)
    }
    /// Inputs are target increments followed by memory increments.
    pub fn decoder(model: &'a nn::TransformerDecoder, masks: nn::DecoderMasks<'a>) -> Result<Self> {
        let mut graph = Self::new(2)?;
        graph.trace_decoder("decoder", graph.input(0)?, graph.input(1)?, model, masks)?;
        Ok(graph)
    }
    /// Inputs are source increments followed by target increments.
    pub fn transformer(
        model: &'a nn::Transformer,
        src: EncoderMasks<'a>,
        tgt: nn::DecoderMasks<'a>,
    ) -> Result<Self> {
        check_eval(model)?;
        let mut graph = Self::new(2)?;
        let memory = graph.trace_encoder("encoder", graph.input(0)?, &model.encoder, src)?;
        graph.trace_decoder("decoder", graph.input(1)?, memory, &model.decoder, tgt)?;
        Ok(graph)
    }
    fn trace_sequence(
        &mut self,
        prefix: &str,
        mut x: Signal,
        seq: &'a Sequential,
    ) -> Result<Signal> {
        check_eval(seq)?;
        for (i, (name, _)) in seq.iter_named().enumerate() {
            x = self.trace_layer(format!("{prefix}{name}"), x, Layer::Child(seq, i))?;
        }
        Ok(x)
    }
    pub(in crate::snn::conversion) fn trace_layer(
        &mut self,
        name: String,
        x: Signal,
        layer: Layer<'a>,
    ) -> Result<Signal> {
        let module = layer.module();
        check_eval(module)?;
        if let Some(seq) = layer.get::<Sequential>() {
            return self.trace_sequence(&format!("{name}."), x, seq);
        }
        if let Some(res) = layer.get::<nn::Residual<Sequential>>() {
            let y = self.trace_sequence(&format!("{name}.branch."), x, &res.branch)?;
            return self.add(name, x, y);
        }
        if let Some(enc) = layer.get::<nn::TransformerEncoder>() {
            return self.trace_encoder(&name, x, enc, Default::default());
        }
        if let Some(enc) = layer.get::<nn::TransformerEncoderLayer>() {
            return self.trace_encoder_layer(&name, x, enc, Default::default());
        }
        if let Some(fused) = layer.get::<nn::LinearRelu>() {
            let y = self.layer(format!("{name}.linear"), x, &fused.linear)?;
            return self.apply(name, &[y], StageKind::Other, |v| v[0].relu());
        }
        let (kind, bias) = if let Some(linear) = layer.get::<nn::Linear>() {
            (StageKind::Linear, linear.bias.clone())
        } else if let Some(conv) = layer.get::<nn::Conv2d>() {
            let bias = conv
                .bias
                .as_ref()
                .map(|b| b.reshape(&[1, b.numel(), 1, 1]))
                .transpose()?;
            (StageKind::Conv2d, bias)
        } else if layer.get::<nn::LayerNorm>().is_some() {
            (StageKind::LayerNorm, None)
        } else if layer.get::<nn::Gelu>().is_some() || layer.get::<nn::GeluTanh>().is_some() {
            (StageKind::Gelu, None)
        } else if layer.get::<nn::MultiheadAttention>().is_some() {
            (StageKind::Attention, None)
        } else {
            (StageKind::Other, None)
        };
        let signal = self.apply(name, &[x], kind, move |v| module.forward(&v[0]))?;
        self.tracked.extend(module.parameters());
        self.tracked
            .extend(module.named_buffers().into_iter().map(|(_, t)| t));
        self.stages.last_mut().expect("emitted stage").bias = bias;
        Ok(signal)
    }
    pub fn add(&mut self, name: impl Into<String>, a: Signal, b: Signal) -> Result<Signal> {
        self.apply(name, &[a, b], StageKind::Other, |s| s[0].add(&s[1]))
    }
    pub fn attention(
        &mut self,
        name: impl Into<String>,
        qkv: [Signal; 3],
        model: &'a nn::MultiheadAttention,
        masks: EncoderMasks<'a>,
    ) -> Result<Signal> {
        check_eval(model)?;
        let result = self.apply(name, &qkv, StageKind::Attention, move |s| {
            model.forward_qkv(&s[0], &s[1], &s[2], masks.mask, masks.padding, masks.causal)
        })?;
        self.tracked.extend(model.parameters());
        self.tracked
            .extend([masks.mask, masks.padding].into_iter().flatten().cloned());
        Ok(result)
    }
    fn mlp(
        &mut self,
        path: &str,
        x: Signal,
        activation: TransformerActivation,
        first: &'a nn::Linear,
        second: &'a nn::Linear,
    ) -> Result<Signal> {
        let h = self.layer(format!("{path}.linear1"), x, first)?;
        let name = format!("{path}.activation");
        let z = match activation {
            TransformerActivation::Relu => {
                self.apply(name, &[h], StageKind::Other, |s| s[0].relu())?
            }
            TransformerActivation::Gelu => {
                self.apply(name, &[h], StageKind::Gelu, |s| s[0].gelu())?
            }
            TransformerActivation::Custom(f) => {
                self.apply(name, &[h], StageKind::Other, move |s| f(&s[0]))?
            }
        };
        self.layer(format!("{path}.linear2"), z, second)
    }
    fn trace_encoder(
        &mut self,
        name: &str,
        mut x: Signal,
        encoder: &'a nn::TransformerEncoder,
        masks: EncoderMasks<'a>,
    ) -> Result<Signal> {
        check_eval(encoder)?;
        for (i, l) in encoder.layers.iter().enumerate() {
            x = self.trace_encoder_layer(&format!("{name}.layers.{i}"), x, l, masks)?;
        }
        if let Some(norm) = &encoder.norm {
            x = self.layer(format!("{name}.norm"), x, norm)?
        }
        Ok(x)
    }
    pub(super) fn trace_encoder_layer(
        &mut self,
        name: &str,
        mut x: Signal,
        l: &'a nn::TransformerEncoderLayer,
        masks: EncoderMasks<'a>,
    ) -> Result<Signal> {
        check_eval(l)?;
        let c = l.config();
        for (stage, norm) in [(1, &l.norm1), (2, &l.norm2)] {
            let n = format!("{name}.norm{stage}");
            let h = if c.norm_first {
                self.layer(n.clone(), x, norm)?
            } else {
                x
            };
            let y = if stage == 1 {
                self.attention(format!("{name}.self_attn"), [h; 3], &l.self_attn, masks)?
            } else {
                self.mlp(name, h, c.activation, &l.linear1, &l.linear2)?
            };
            x = self.add(format!("{name}.residual{stage}"), x, y)?;
            if !c.norm_first {
                x = self.layer(n, x, norm)?
            }
        }
        Ok(x)
    }
    fn trace_decoder(
        &mut self,
        prefix: &str,
        mut x: Signal,
        memory: Signal,
        decoder: &'a nn::TransformerDecoder,
        masks: nn::DecoderMasks<'a>,
    ) -> Result<Signal> {
        check_eval(decoder)?;
        let target = EncoderMasks {
            mask: masks.target_mask,
            padding: masks.target_padding,
            causal: masks.causal,
        };
        let cross = EncoderMasks {
            mask: masks.memory_mask,
            padding: masks.memory_padding,
            causal: false,
        };
        for (i, l) in decoder.layers.iter().enumerate() {
            let name = format!("{prefix}.layers.{i}");
            let c = l.config();
            for (stage, norm) in [(1, &l.norm1), (2, &l.norm2), (3, &l.norm3)] {
                let n = format!("{name}.norm{stage}");
                let h = if c.norm_first {
                    self.layer(n.clone(), x, norm)?
                } else {
                    x
                };
                let y = match stage {
                    1 => {
                        self.attention(format!("{name}.self_attn"), [h; 3], &l.self_attn, target)?
                    }
                    2 => self.attention(
                        format!("{name}.cross_attn"),
                        [h, memory, memory],
                        &l.cross_attn,
                        cross,
                    )?,
                    _ => self.mlp(&name, h, c.activation, &l.linear1, &l.linear2)?,
                };
                x = self.add(format!("{name}.residual{stage}"), x, y)?;
                if !c.norm_first {
                    x = self.layer(n, x, norm)?
                }
            }
        }
        if let Some(norm) = &decoder.norm {
            x = self.layer(format!("{prefix}.norm"), x, norm)?
        }
        Ok(x)
    }
}
