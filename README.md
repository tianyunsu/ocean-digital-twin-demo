# 南海/吕宋海峡 温盐流 区域数字孪生 —— OI 融合 + 网页 3D 效果参考

面向"海洋数字孪生"方向的毕业论文技术预研：用 Python 实际运行最优插值（OI）算法融合
背景场与观测数据，再用一个网页版 3D 场景展示"接下来要在 UE5 里做成什么样子"。

**在线效果**：<https://tianyunsu.github.io/ocean-digital-twin-demo/>

## 目录结构

```
index.html                        # 网页版 3D 效果参考（Three.js），用法见下文
ocean_data.json                   # 30 天 OI 融合结果（供 index.html 加载）
scripts/
  ocean_oi_fusion_demo.py         # 单日 OI 融合示例：讲解 OI 公式 + 留一法交叉验证
  ocean_oi_fusion_timeseries.py   # 30 天时序版：生成 ocean_data.json 的脚本
  export_ue5_textures.py          # 把 ocean_data.json 转换成 UE5 可导入的贴图资产
```

## 这个仓库解决什么问题

南海/吕宋海峡区域数字孪生的典型技术路线分三层：

1. **数据融合层**：把再分析/气候态背景场和 Argo/浮标等散点观测，通过最优插值（OI）
   融合成更接近真实的分析场。`scripts/` 下的两个 OI 脚本实现了这一层，公式和参数都有注释。
2. **转换层**：把融合结果转换成可视化引擎能读取的网格/贴图数据（`ocean_data.json`
   是网页端用的数据产出；`export_ue5_textures.py` 是面向 UE5 的贴图产出）。
3. **渲染/交互层**：在 UE5 里用 Landscape + Volume Material + Niagara 粒子/Ribbon
   把数据渲染成可交互的数字孪生场景。本仓库的 `index.html` 先用网页技术（Three.js）
   做了一版效果参考，验证"数据长什么样、交互逻辑怎么设计"，再对照着去 UE5 里实现。

## 网页 Demo 使用方法

打开 <https://tianyunsu.github.io/ocean-digital-twin-demo/> 后：

| 操作 | 效果 |
|---|---|
| 鼠标拖拽 | 旋转视角 |
| 鼠标滚轮 | 缩放 |
| 右上角按钮（自由视角 / 俯视 / 侧视剖面） | 切换预设机位 |
| 左下角色标 | 海表温度 / 水深 的颜色含义 |
| 底部时间轴滑块 + 播放按钮 | 按天播放 30 天的温度场与流场演变（涡旋会随时间漂移） |
| 鼠标点击场景中任意位置 | 弹出该点的"背景场温度 vs 融合场温度 vs 流速/流向"数值，用来直观对比 OI 融合前后的差异 |

页面里的三层半透明色块是"温度分层切片"（模拟温跃层垂向结构：海表/中层/深层），
悬浮在顶部的波浪层是海面示意，发光的密集丝线是洋流流线（参考 NASA SVS
《Perpetual Ocean》的视觉风格），海底是示意地形。页面底部还有一张
"本页要素 → 建议的 UE5 实现方式"的对照表，可以直接当 UE5 开发的任务清单。

## 数据是怎么来的

`scripts/ocean_oi_fusion_timeseries.py` 对 30 天的合成背景场 + 每天 40 个散点观测，
逐日实际运行一次最优插值（Gaspari-Cohn 局地化协方差，局地化半径 150km，背景误差
标准差 1.0°C），输出每天的背景场/融合场网格（温度 + 东向/北向流速），保存成
`ocean_data.json`。这些参数是经过网格搜索和留一法交叉验证调过的（融合后 RMSE
相比背景场平均改善约 50~60%）。

`scripts/ocean_oi_fusion_demo.py` 是更简单的单日版本，适合先读这个理解 OI 的
基本原理，再看时序版。

## 如何复现 / 替换成真实数据

本地跑：

```powershell
python scripts\ocean_oi_fusion_timeseries.py
```

会在同目录重新生成 `ocean_data.json`。要接入真实数据，把脚本里的
`background_T` / `true_T` / `true_UV`（合成背景场和真值）换成从 CMEMS GLORYS
或其他再分析产品读取的数据，把随机生成的 `obs_lon/obs_lat/obs_T/obs_U/obs_V`
换成经质控后的 Argo/浮标实测数据，其余 OI 代码可以原样复用。

## UE5 贴图导出（面向正式 UE5 开发阶段）

`scripts/export_ue5_textures.py` 把 `ocean_data.json` 转换成可以直接导入 UE5 的贴图资产：

- `temp_background_day00~29.png` / `temp_analysis_day00~29.png` —— 16bit 灰度温度贴图
- `flowmap_day00~29.png` —— RGB8 流场贴图（R=东向流速，G=北向流速）
- `heightmap.png` —— 16bit 灰度地形高程图（与网页版地形函数一致）
- `metadata.json` —— 每类贴图的物理值范围与反归一化解码公式

运行方式：

```powershell
python scripts\export_ue5_textures.py
```

会在仓库同目录生成 `ue5_textures/` 文件夹（92 个文件）。具体怎么在 UE5 里用这些贴图搭建
地形、温度分层材质、Niagara 洋流流线等，见配套的《UE5 具体搭建步骤清单》文档（学生本地任务书附件，未收录进本仓库）。

## 技术路线图（给论文/任务书用）

数据层（再分析 + 质控观测）→ 融合层（OI/EnOI）→ 转换层（网格→贴图/体数据）→
渲染层（UE5 Landscape / Volume Material / Niagara）→ 交互层（时间轴、点选查询）。
