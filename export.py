"""Merge LoRA into the model, export to ONNX and shrink it for the browser. CPU only.
.venv-export/bin/python export.py runs/gpu/headline-smol135-hard --bits 4 8
Writes <run>/onnx/{fp32,q4,q8}.onnx. Input: token ids of one text, shape (1, n). Output: the head's scores."""
import argparse
import json
import shutil
from pathlib import Path

import train as T  # turns the GPU off

import onnx
import torch
from onnxruntime.quantization.matmul_nbits_quantizer import DefaultWeightOnlyQuantConfig, MatMulNBitsQuantizer
from onnxruntime.quantization.quant_utils import QuantFormat
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
from transformers import AutoModel


class OneText(torch.nn.Module):
    def __init__(self, backbone, head):
        super().__init__()
        self.backbone, self.head = backbone, head

    def forward(self, ids):
        h = self.backbone(input_ids=ids, use_cache=False).last_hidden_state
        return self.head(h[:, -1])


def merged(run):
    a = json.loads((run / "summary.json").read_text())["args"]
    base = AutoModel.from_pretrained(a["model"], revision=a["revision"], dtype=torch.float32, attn_implementation="eager")
    m = T.Scorer(get_peft_model(base, LoraConfig(r=a["rank"], lora_alpha=2 * a["rank"], target_modules="all-linear")),
                 1 if a["task"] == "headline" else len(T.COUNTRIES))
    c = torch.load(run / ("best.pt" if (run / "best.pt").exists() else "checkpoint.pt"), map_location="cpu", weights_only=False)
    set_peft_model_state_dict(m.backbone, {k: v.float() for k, v in c["lora"].items()})
    m.head.load_state_dict(c["head"])
    return OneText(m.backbone.merge_and_unload(), m.head).eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--bits", type=int, nargs="*", default=[4, 8])
    ap.add_argument("--block", type=int, default=32)
    a = ap.parse_args()
    torch.set_num_threads(3)
    out = a.run / "onnx"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir()
    m = merged(a.run)
    ids = torch.randint(5, 1000, (1, 24))
    n = torch.export.Dim("n", min=2, max=512)
    torch.onnx.export(m, (ids,), out / "fp32.onnx", input_names=["ids"], output_names=["scores"], dynamic_shapes={"ids": {1: n}},
                      dynamo=True, opset_version=21, external_data=False)
    del m
    for bits in a.bits:
        cfg = DefaultWeightOnlyQuantConfig(block_size=a.block, is_symmetric=True, accuracy_level=4, bits=bits, quant_format=QuantFormat.QOperator,
                                           op_types_to_quantize=("MatMul", "Gather"))
        q = MatMulNBitsQuantizer(onnx.load(out / "fp32.onnx"), algo_config=cfg)
        q.process()
        q.model.save_model_to_file(str(out / f"q{bits}.onnx"), use_external_data_format=False)
    print({f.name: f"{f.stat().st_size / 1e6:.0f} MB" for f in sorted(out.glob("*.onnx"))})
    (out / "fp32.onnx").unlink()  # large, and quick to make again


if __name__ == "__main__":
    main()
