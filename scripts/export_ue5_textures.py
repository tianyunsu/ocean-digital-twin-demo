# -*- coding: utf-8 -*-
"""
把 ocean_data.json 的 OI 融合结果导出成 UE5 可直接导入的贴图资产
================================================================

用途
----
给"南海/吕宋海峡 区域级小型数字孪生"UE5 开发阶段提供真正可导入引擎的贴图文件，
而不是停留在 JSON 数值层面。这是技术路线里"转换层"（数据层→渲染层之间）的
具体实现。

输出（artifacts/ue5_textures/ 或脚本同目录下的 ue5_textures/）
---------------------------------------------------------------
    temp_background_day{NN}.png   16bit 灰度，背景场温度，每天一张，30 张
    temp_analysis_day{NN}.png     16bit 灰度，融合场温度，每天一张，30 张
    flowmap_day{NN}.png           RGB8，R=东向流速(u)，G=北向流速(v)，30 张
    heightmap.png                 16bit 灰度，海底地形高程（与网页 Demo 的
                                   seafloorHeight() 保持一致，供 Landscape 导入）
    metadata.json                 每张贴图的物理值范围 + 解码公式（反归一化）

为什么用 16bit 灰度存数值，而不是直接存颜色
--------------------------------------------
UE5 里希望在 Blueprint/材质里读到"真实的温度/流速数值"（比如点选查询要显示
"23.5°C"），而不只是好看的颜色。所以这里存的是归一化后的数值，颜色映射放到
UE5 材质里用 Curve Atlas 或 Lerp 节点做，这样材质还能随时换配色方案而不用
重新导出贴图。

解码公式（在 UE5 材质/蓝图里用 Lerp 节点实现即可）：
    真实值 = 范围下限 + (像素值 / 最大像素值) * (范围上限 - 范围下限)
    16bit 灰度最大像素值 = 65535；Flow Map(RGB8) 每通道最大像素值 = 255
    具体范围见 metadata.json。

运行环境：Windows + PowerShell，直接：
    python export_ue5_textures.py
依赖 Pillow（已在环境中）、numpy。
"""

from __future__ import annotations

import json
import os

import numpy as np
from PIL import Image

TEMP_MIN, TEMP_MAX = 15.0, 29.0   # °C，贴图编码范围
VEL_MIN, VEL_MAX = -1.0, 1.0      # m/s，Flow Map 编码范围，可按实际流速量级调整
HEIGHT_MIN, HEIGHT_MAX = -24.0, -2.0  # 地形高程编码范围（与合成地形一致）


def save_gray16(arr: np.ndarray, path: str, vmin: float, vmax: float) -> None:
    norm = np.clip((arr - vmin) / (vmax - vmin), 0, 1)
    img16 = (norm * 65535).astype(np.uint16)
    Image.fromarray(img16, mode="I;16").save(path)


def save_flowmap_rgb8(u: np.ndarray, v: np.ndarray, path: str, vmin: float, vmax: float) -> None:
    nu = np.clip((u - vmin) / (vmax - vmin), 0, 1)
    nv = np.clip((v - vmin) / (vmax - vmin), 0, 1)
    rgb = np.zeros((*u.shape, 3), dtype=np.uint8)
    rgb[..., 0] = (nu * 255).astype(np.uint8)
    rgb[..., 1] = (nv * 255).astype(np.uint8)
    Image.fromarray(rgb, mode="RGB").save(path)


def smoothstep(e0: float, e1: float, t: np.ndarray) -> np.ndarray:
    t = np.clip((t - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def seafloor_height(x: np.ndarray, z: np.ndarray) -> np.ndarray:
    """与网页 Demo（index.html）里的 seafloorHeight(x, z) 保持完全一致，
    确保 UE5 地形和网页效果参考看起来是同一片海区。"""
    shelf, trench = -3, -24
    t = smoothstep(-25, 25, x)
    base = shelf + t * (trench - shelf)
    base += 1.6 * np.sin(x * 0.15) * np.cos(z * 0.12) + 0.9 * np.sin(x * 0.4 + z * 0.3)
    base += -4.5 * np.exp(-((x - 2) ** 2) / 80)
    return base


def main() -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(here, "ocean_data.json")
    out_dir = os.path.join(here, "ue5_textures")
    os.makedirs(out_dir, exist_ok=True)

    data = json.load(open(data_path, encoding="utf-8"))
    x_grid = np.array(data["x_grid"])
    z_grid = np.array(data["z_grid"])
    T_bg = np.array(data["T_background"])
    T_an = np.array(data["T_analysis"])
    U_an = np.array(data["U_analysis"])
    V_an = np.array(data["V_analysis"])
    days = data["days"]

    for day in range(days):
        save_gray16(T_bg[day], os.path.join(out_dir, f"temp_background_day{day:02d}.png"), TEMP_MIN, TEMP_MAX)
        save_gray16(T_an[day], os.path.join(out_dir, f"temp_analysis_day{day:02d}.png"), TEMP_MIN, TEMP_MAX)
        save_flowmap_rgb8(U_an[day], V_an[day], os.path.join(out_dir, f"flowmap_day{day:02d}.png"), VEL_MIN, VEL_MAX)

    xx, zz = np.meshgrid(np.linspace(-50, 50, 257), np.linspace(-50, 50, 257))
    h = seafloor_height(xx, zz)
    save_gray16(h, os.path.join(out_dir, "heightmap.png"), HEIGHT_MIN, HEIGHT_MAX)

    meta = {
        "grid": {
            "x_min": float(x_grid.min()), "x_max": float(x_grid.max()),
            "z_min": float(z_grid.min()), "z_max": float(z_grid.max()),
            "nx": len(x_grid), "nz": len(z_grid),
        },
        "days": days,
        "temp_range_degC": [TEMP_MIN, TEMP_MAX],
        "velocity_range_mps": [VEL_MIN, VEL_MAX],
        "heightmap_range_m": [HEIGHT_MIN, HEIGHT_MAX],
        "decode_formula": (
            "真实值 = 范围下限 + (像素值/最大像素值) * (范围上限-范围下限)；"
            "16bit灰度最大像素值=65535，Flow Map(RGB8)单通道最大像素值=255"
        ),
    }
    json.dump(meta, open(os.path.join(out_dir, "metadata.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    n_files = len(os.listdir(out_dir))
    print(f"已导出 {n_files} 个文件到 {out_dir}")


if __name__ == "__main__":
    main()
