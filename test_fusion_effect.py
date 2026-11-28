# -*- coding: utf-8 -*-
"""对照实验：表情情绪上下文对 EmoLLM 回复的影响。

同一句用户输入，在 3 种系统上下文下贪心解码生成回复，对比差异。
用法: python test_fusion_effect.py
"""
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows 控制台打印 emoji
sys.path.insert(0, ".")
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

BASE_PATH = "./model_llama3_8b_backup"
USER_MSG = "今天又是浑浑噩噩的一天，什么都没做，感觉自己好没用。"

META = "你是心理健康助手EmoLLM, 由EmoLLM团队打造\n\n"
EMOTION_INSTR = (
    "请把这份非语言情绪线索作为理解用户真实状态的重要参考，"
    "自然地融入你的共情回应；不要生硬地复述数值，也不要仅凭表情就下结论或下诊断。\n\n"
)

VARIANTS = {
    "A_无情绪信息": None,
    "B_悲伤恐惧情绪": (
        "下面是你通过摄像头多模态感知到的用户当下面部表情情绪信息"
        "（由本地表情识别模块实时分析得到）：\n"
        "【多模态实时感知 · 面部表情】21:06:24 采样\n"
        "主导情绪：悲伤（72%）\n"
        "情绪分布：快乐 1%、悲伤 72%、愤怒 3%、惊讶 2%、恐惧 18%、平静 4%\n"
        "近5分钟主导情绪趋势（30次采样）：悲伤 65%、恐惧 25%、平静 10%"
    ),
    "C_快乐情绪": (
        "下面是你通过摄像头多模态感知到的用户当下面部表情情绪信息"
        "（由本地表情识别模块实时分析得到）：\n"
        "【多模态实时感知 · 面部表情】21:06:24 采样\n"
        "主导情绪：快乐（81%）\n"
        "情绪分布：快乐 81%、平静 12%、惊讶 4%、悲伤 3%\n"
        "近5分钟主导情绪趋势（30次采样）：快乐 70%、平静 30%"
    ),
}


def build_prompt(emotion_ctx: str | None) -> str:
    meta = META
    if emotion_ctx:
        meta += (
            "下面是你通过摄像头多模态感知到的用户当下面部表情情绪信息"
            "（由本地表情识别模块实时分析得到）：\n"
            f"{emotion_ctx}\n" + EMOTION_INSTR
        )
    return (
        f"<|start_header_id|>system<|end_header_id|>\n\n{meta}<|eot_id|>\n\n"
        f"<|start_header_id|>user<|end_header_id|>\n\n{USER_MSG}<|eot_id|>"
        f"<|start_header_id|>assistant<|end_header_id|>\n\n"
    )


def main():
    print("loading model...")
    tok = AutoTokenizer.from_pretrained(BASE_PATH, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_PATH, trust_remote_code=True, device_map="auto",
        torch_dtype=torch.float16, load_in_4bit=True,
    ).eval()

    for name, ctx in VARIANTS.items():
        prompt = build_prompt(ctx)
        ids = tok(prompt, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            out = model.generate(
                **ids, max_new_tokens=300, do_sample=False,  # 贪心解码，保证可对比
                eos_token_id=[tok.eos_token_id, tok.convert_tokens_to_ids("<|eot_id|>")],
            )
        reply = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
        print(f"\n======== {name} ========")
        print(reply.strip())
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
