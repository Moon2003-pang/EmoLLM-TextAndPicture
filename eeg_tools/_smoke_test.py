# -*- coding: utf-8 -*-
"""
P0-1 最小验证脚本：验证 eeg_tools 在 emollm 环境可运行。
对一个 MODMA .mat 文件输出: MDD 概率 + FAA 类对称性指标 + PSD。
注意: T3.2 通道映射是"占位版"（MODMA 128 导无通道名，取前若干行凑数），
     数值本身无生理意义，仅验证代码链路。真实映射属 P0-2。
用法: conda activate emollm
      cd E:\BCI\MDDagent\EmoLLM-main
      python -m eeg_tools._smoke_test
"""
import os
import numpy as np
import scipy.io as sio
import scipy.signal as signal

from eeg_tools.registerData import registerData
from eeg_tools.healthMDD import healthMDDModel
from eeg_tools.windowInfo import compute_symmetry, compute_psd

MAT_PATH = os.path.join(
    r"E:\BCI\数据集\MODMA\854301_EEG_128Channels_Resting_Lanzhou_2015",
    r"EEG_128channels_resting_lanzhou_2015",
    "02010002rest 20150416 1017..mat",
)

CONFIG_TARGET_FS = 256  # healthMDD 训练采样率
CONFIG = {
    "fs": CONFIG_TARGET_FS,
    "prior knowledge": {
        "freq_bands": {
            "delta": [0.5, 4], "theta": [4, 8], "alpha": [8, 13],
            "beta": [13, 30], "gamma": [30, 70],
        }
    },
}


def load_modma_mat(path):
    mat = sio.loadmat(path)
    sig_key = [k for k in mat if not k.startswith("__") and mat[k].ndim == 2
               and mat[k].shape[0] >= 128][0]
    sig = mat[sig_key].astype(np.float64)          # (129, T)
    fs = int(np.squeeze(mat["samplingRate"])) if "samplingRate" in mat else None
    return sig, fs, sig_key


def main():
    print("=" * 60)
    print("[T3.1] 读取 MODMA .mat ...")
    sig, fs, key = load_modma_mat(MAT_PATH)
    print(f"  变量名: {key}, 形状: {sig.shape}, 采样率: {fs} Hz")
    print(f"  时长: {sig.shape[1] / fs:.1f} s")

    # 重采样到 256 Hz（与 healthMDD 训练设定一致，同原管线 preprocessing 的做法）
    if fs != CONFIG_TARGET_FS:
        n_target = int(round(sig.shape[1] * CONFIG_TARGET_FS / fs))
        sig = signal.resample(sig, num=n_target, axis=1)
        print(f"  [resample] {fs} Hz -> {CONFIG_TARGET_FS} Hz, 新形状: {sig.shape}")

    # ---- Test A: healthMDD（19 单极导联，占位映射） ----
    print("-" * 60)
    print("[T3.2/3.3] 占位映射 129 行 -> 19 单极导联, 注册数据")
    mono19 = sig[:19, :]                            # 占位: 取前 19 行
    registerData(mono19.astype(np.float32))

    print("[T3.4] healthMDDModel(0, 60s) -> MDD/H 概率")
    res = healthMDDModel(0, 60, CONFIG)
    for r in res[:6]:
        print("   ", r)
    probs = [r["Prob"]["MDD"] for r in res if "Prob" in r]
    if probs:
        print(f"   平均 MDD 概率: {np.mean(probs):.3f}  (共 {len(probs)} 段)")

    # ---- Test B: 对称性 + PSD（22 双极导联，占位映射） ----
    print("-" * 60)
    print("[T3.3'] 占位映射 -> 22 双极导联 (行 2i - 行 2i+1), 重新注册")
    bip22 = np.stack([sig[2 * i] - sig[2 * i + 1] for i in range(22)])
    registerData(bip22.astype(np.float32))

    print("[T3.5] compute_symmetry(额叶通道对) -> FAA 类指标")
    sym = compute_symmetry(
        [("FP1-F7", "FP2-F8"), ("FP1-F3", "FP2-F4")], 0, 30, CONFIG
    )
    for pair, v in sym.items():
        print(f"    {pair}: {v}")

    print("[T3.6] compute_psd('FP1-F7', 0-30s) -> 各频段功率")
    psd = compute_psd(["FP1-F7"], 0, 30, CONFIG)
    print("   ", psd.get("FP1-F7"))

    print("=" * 60)
    print("SMOKE TEST COMPLETE: 全部工具链路执行成功")


if __name__ == "__main__":
    main()
