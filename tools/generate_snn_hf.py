"""Generate tiny local CPU parity fixtures using transformers==4.57.3 (no downloads)."""
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import load_file
from transformers import Qwen2Config, Qwen2ForCausalLM

from transformers import RobertaConfig, RobertaForSequenceClassification, ViTConfig, ViTForImageClassification

from snn_bridge import export_qwen2, export_hf_classifier

ROOT = Path(__file__).resolve().parent.parent / "tests" / "fixtures"
ROOT.mkdir(exist_ok=True)
IDS = torch.tensor([[1, 5, 2, 4]])
COMMON = dict(hidden_size=8, intermediate_size=12, num_hidden_layers=1, num_attention_heads=2)


def fixture(name, model, export, expected):
    path = ROOT / f"snn_hf_{name}.safetensors"
    with TemporaryDirectory() as tmp:
        model.save_pretrained(tmp, max_shard_size="1KB")
        export(tmp, path)
        direct = Path(tmp) / "direct.safetensors"
        export(model, direct)
        first, second = load_file(path), load_file(direct)
        assert first.keys() == second.keys()
        for key, weight in first.items():
            torch.testing.assert_close(weight, second[key], rtol=0, atol=0)
    path.with_suffix(".txt").write_text(" ".join(map(str, expected.flatten().tolist())) + chr(10), encoding="utf-8")


@torch.no_grad()
def generate():
    torch.set_num_threads(1)
    torch.manual_seed(37)
    qwen = Qwen2ForCausalLM(Qwen2Config(
        **COMMON, vocab_size=11, num_key_value_heads=1, tie_word_embeddings=True,
        max_position_embeddings=32, attn_implementation="eager",
    )).eval()
    fixture("qwen2", qwen, export_qwen2, qwen(IDS).logits)
    vit = ViTForImageClassification(ViTConfig(
        **COMMON, image_size=4, patch_size=2, num_channels=3, num_labels=3, attn_implementation="eager",
    )).eval()
    pixels = torch.arange(48).view(1, 3, 4, 4).float() / 32
    fixture("vit", vit, export_hf_classifier, vit(pixels).logits)
    roberta = RobertaForSequenceClassification(RobertaConfig(
        **COMMON, vocab_size=11, max_position_embeddings=32, num_labels=3, pad_token_id=1,
        attn_implementation="eager",
    )).eval()
    ids = torch.tensor([[0, 5, 2, 1], [0, 1, 2, 6]])
    fixture("roberta", roberta, export_hf_classifier, roberta(ids, attention_mask=ids.ne(1)).logits)


if __name__ == "__main__":
    generate()
