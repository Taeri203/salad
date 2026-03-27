"""SALAD v3.0 WebUI — Gradio 기반 대화 인터페이스."""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import gradio as gr
from salad.model import SALADModel

CKPT_PATH = os.environ.get("SALAD_CKPT", "checkpoints/phase25_best.pt")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

model: SALADModel | None = None
model_info: dict = {}


def load_model():
    global model, model_info
    m = SALADModel()
    ckpt = torch.load(CKPT_PATH, map_location=DEVICE, weights_only=False)
    m.load_state_dict(ckpt["model_state_dict"])
    m = m.to(DEVICE)
    m.eval()
    model = m
    model_info = {
        "epoch": ckpt.get("epoch", "?"),
        "loss": ckpt.get("loss", 0),
        "params": m.param_count(),
    }


def respond(message, history):
    if not message.strip():
        return ""
    response, n_iters = model.generate(message, device=DEVICE)
    return f"{response}\n\n_(순환 {n_iters}회)_"


load_model()

demo = gr.ChatInterface(
    fn=respond,
    title="SALAD v3.0 대화 테스트",
    description=(
        f"**체크포인트**: `{CKPT_PATH}` | "
        f"**epoch**: {model_info['epoch']} | "
        f"**loss**: {model_info['loss']:.4f} | "
        f"**params**: {model_info['params']} | "
        f"**device**: {DEVICE}"
    ),
    examples=["안녕하세요", "코딩이 뭐야", "오늘 날씨 어때", "1 더하기 1은?", "좋아하는 음식이 뭐야"],
)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
