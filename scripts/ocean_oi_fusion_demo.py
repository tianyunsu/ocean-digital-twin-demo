# -*- coding: utf-8 -*-
"""
海洋温盐场 轻量级最优插值 (Optimal Interpolation, OI) 数据融合示例
====================================================================

用途
----
给"南海东北部 / 吕宋海峡 区域级数字孪生 Demo"的数据融合层提供一个
可以直接运行、也可以逐步替换为真实数据的最优插值实现。不涉及完整
4D-Var / EnKF，公式和实现都保持在几十行 numpy 代码的量级，方便学生
在这个基础上改造成毕业论文的方法论章节。

核心公式
--------
    x_a = x_b + K (y - H x_b)
    K   = B_go (B_oo + R)^-1

    x_b   : 背景场（再分析 / 气候态），规则格点
    y     : 观测值（Argo / 浮标等，经 OceanQC 质控后）
    H     : 观测算子，这里用双线性插值把格点场采样到观测位置
    B_go  : 格点 - 观测点之间的背景误差协方差
    B_oo  : 观测点之间的背景误差协方差
    R     : 观测误差协方差（对角阵）

协方差模型使用 Gaspari-Cohn 五阶分段多项式（紧支撑型），用参数 L
(局地化影响半径, 单位 km) 控制同化影响范围——这也是 EnOI / 业务化同
化系统里最常用的协方差局地化方案。

本脚本做了什么
--------------
1. 生成一个"合成试验"（synthetic case）：背景场是一个光滑的大尺度场
   （模拟再分析/气候态，缺少涡旋细节），真值场 = 背景场 + 一个背景场
   没有分辨出来的中尺度暖涡；观测 = 在真值场上随机撒点 + 观测噪声
   （模拟 Argo/浮标采样到了涡旋，但背景场没有）。
2. 实现 Gaspari-Cohn 局地化 + OI 分析，把观测信息融合进背景场。
3. 用留一法交叉验证 (leave-one-out) 和整场 RMSE 两种方式，定量验证
   "融合后比融合前更接近真值"。
4. 画出背景场 / 真值场 / 融合场 / 增量场 四联图，保存为 PNG。
5. 把融合结果另存为 .npz，供后续"转换层"脚本读取、烘焙成 UE5 可用
   的贴图/体数据。

如何替换成真实数据
------------------
把 build_synthetic_case() 换成：
    - 背景场：从 CMEMS GLORYS / 中心自有再分析产品的 netCDF 读取某一天
      某一层的温度场（需要 xarray + netCDF4，本沙箱未验证是否可用，
      建议在学生本地环境或中心服务器上装好这两个库后替换）。
    - 观测：读取经 OceanQC 质控后的 Argo/浮标 CSV，字段至少包含
      lon, lat, 观测值, 观测误差估计。
其余 OI / 验证 / 绘图 / 导出代码可以原样复用。

运行环境
--------
Windows + PowerShell 下，直接：
    python ocean_oi_fusion_demo.py
不需要 bash 环境，也不依赖 scipy / xarray（全部用 numpy 手写插值）。
"""

from __future__ import annotations

import numpy as np
import matplotlib

matplotlib.use("Agg")  # 无显示环境下也能保存图片
import matplotlib.pyplot as plt

# 让图里的中文正常显示（Windows 下也可以换成"Microsoft YaHei"/"SimHei"）
plt.rcParams["font.sans-serif"] = ["AR PL UMing CN", "SimHei", "Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False


# ----------------------------------------------------------------------
# 1. Gaspari-Cohn 局地化协方差函数
# ----------------------------------------------------------------------
def gaspari_cohn(z: np.ndarray) -> np.ndarray:
    """
    Gaspari-Cohn (1999) 五阶分段多项式紧支撑协方差函数。
    z = distance / c，相关性在 z=2 处衰减到 0（即支撑半径 = 2c）。
    """
    z = np.abs(z)
    out = np.zeros_like(z, dtype=float)

    m1 = z <= 1.0
    z1 = z[m1]
    out[m1] = (-0.25 * z1**5 + 0.5 * z1**4 + 0.625 * z1**3
               - (5.0 / 3.0) * z1**2 + 1.0)

    m2 = (z > 1.0) & (z <= 2.0)
    z2 = z[m2]
    with np.errstate(divide="ignore", invalid="ignore"):
        out[m2] = ((1.0 / 12.0) * z2**5 - 0.5 * z2**4 + 0.625 * z2**3
                   + (5.0 / 3.0) * z2**2 - 5.0 * z2 + 4.0
                   - (2.0 / 3.0) / z2)
    return out


def lonlat_to_km(lon1, lat1, lon2, lat2, lat_ref_deg: float) -> np.ndarray:
    """
    小范围区域（几度 x 几度）用等距圆柱近似换算成公里距离，足够用于
    局地化半径计算，不需要上 haversine 大圆距离公式。
    """
    km_per_deg_lat = 111.0
    km_per_deg_lon = 111.0 * np.cos(np.deg2rad(lat_ref_deg))
    dx = (lon1 - lon2) * km_per_deg_lon
    dy = (lat1 - lat2) * km_per_deg_lat
    return np.sqrt(dx**2 + dy**2)


# ----------------------------------------------------------------------
# 2. 观测算子 H：双线性插值（纯 numpy 实现，不依赖 scipy）
# ----------------------------------------------------------------------
def bilinear_interp(lon_grid: np.ndarray, lat_grid: np.ndarray,
                     field_2d: np.ndarray,
                     lon_pts: np.ndarray, lat_pts: np.ndarray) -> np.ndarray:
    """
    field_2d: shape (n_lat, n_lon)，lon_grid/lat_grid 为升序 1D 坐标。
    返回在 (lon_pts, lat_pts) 处双线性插值得到的值。
    """
    nlon, nlat = len(lon_grid), len(lat_grid)
    dlon = lon_grid[1] - lon_grid[0]
    dlat = lat_grid[1] - lat_grid[0]

    ix = np.clip(((lon_pts - lon_grid[0]) / dlon).astype(int), 0, nlon - 2)
    iy = np.clip(((lat_pts - lat_grid[0]) / dlat).astype(int), 0, nlat - 2)
    fx = (lon_pts - lon_grid[ix]) / dlon
    fy = (lat_pts - lat_grid[iy]) / dlat

    f00 = field_2d[iy, ix]
    f10 = field_2d[iy, ix + 1]
    f01 = field_2d[iy + 1, ix]
    f11 = field_2d[iy + 1, ix + 1]
    return (f00 * (1 - fx) * (1 - fy) + f10 * fx * (1 - fy)
            + f01 * (1 - fx) * fy + f11 * fx * fy)


# ----------------------------------------------------------------------
# 3. OI 核心：给定背景场 + 观测，返回融合（分析）场
# ----------------------------------------------------------------------
def optimal_interpolation(lon_grid, lat_grid, background_2d,
                           obs_lon, obs_lat, obs_val, obs_err_var,
                           bg_err_var: float, L_km: float):
    """
    返回:
        analysis_2d      : 融合后的格点场，shape 同 background_2d
        analysis_err_var  : 每个格点的分析误差方差（相对于背景误差方差的降低）
    """
    lat_ref = float(np.mean(lat_grid))
    lon_mesh, lat_mesh = np.meshgrid(lon_grid, lat_grid)  # (n_lat, n_lon)
    grid_lon_flat = lon_mesh.ravel()
    grid_lat_flat = lat_mesh.ravel()

    c = L_km / 2.0  # Gaspari-Cohn 支撑半径 = 2c = L_km

    # 格点 <-> 观测点 距离
    dist_go = lonlat_to_km(grid_lon_flat[:, None], grid_lat_flat[:, None],
                            obs_lon[None, :], obs_lat[None, :], lat_ref)
    B_go = bg_err_var * gaspari_cohn(dist_go / c)  # (n_grid, n_obs)

    # 观测点 <-> 观测点 距离
    dist_oo = lonlat_to_km(obs_lon[:, None], obs_lat[:, None],
                            obs_lon[None, :], obs_lat[None, :], lat_ref)
    B_oo = bg_err_var * gaspari_cohn(dist_oo / c)  # (n_obs, n_obs)

    R = np.diag(obs_err_var)  # (n_obs, n_obs)

    # 背景场在观测点处的值 = H x_b
    Hxb = bilinear_interp(lon_grid, lat_grid, background_2d, obs_lon, obs_lat)
    innovation = obs_val - Hxb

    # 增益矩阵 K = B_go (B_oo + R)^-1
    K = B_go @ np.linalg.inv(B_oo + R)  # (n_grid, n_obs)

    xb_flat = background_2d.ravel()
    xa_flat = xb_flat + K @ innovation

    # 分析误差方差（假设 diag(B_gg) = bg_err_var，即格点自协方差为背景误差方差）
    analysis_var_flat = bg_err_var - np.einsum("ij,ij->i", K, B_go)

    analysis_2d = xa_flat.reshape(background_2d.shape)
    analysis_err_var_2d = analysis_var_flat.reshape(background_2d.shape)
    return analysis_2d, analysis_err_var_2d


# ----------------------------------------------------------------------
# 4. 合成试验数据：模拟"背景场缺涡旋，观测采到了涡旋"的典型场景
# ----------------------------------------------------------------------
def build_synthetic_case(seed: int = 42):
    rng = np.random.default_rng(seed)

    # 区域：吕宋海峡附近，0.1 度分辨率
    lon_grid = np.arange(118.0, 123.0 + 1e-9, 0.1)
    lat_grid = np.arange(18.0, 23.0 + 1e-9, 0.1)
    lon_mesh, lat_mesh = np.meshgrid(lon_grid, lat_grid)

    # 背景场（气候态/再分析月平均思路）：大尺度温度梯度，随纬度降温
    background = 29.0 - 0.6 * (lat_mesh - 18.0)

    # 真值场 = 背景场 + 背景场未分辨的中尺度暖涡 + 小尺度噪声
    eddy_lon, eddy_lat, eddy_amp, eddy_scale = 120.5, 20.5, 2.2, 0.5
    eddy = eddy_amp * np.exp(
        -((lon_mesh - eddy_lon) ** 2 + (lat_mesh - eddy_lat) ** 2)
        / (2 * eddy_scale**2)
    )
    truth = background + eddy + rng.normal(0, 0.05, size=background.shape)

    # 观测：在区域内随机撒 28 个点（模拟 Argo+浮标+调查断面的稀疏采样）
    n_obs = 40  # 参数敏感性扫描后采用的折中方案（与 ocean_oi_fusion_timeseries.py 保持一致）
    obs_lon = rng.uniform(118.3, 122.7, n_obs)
    obs_lat = rng.uniform(18.3, 22.7, n_obs)
    true_at_obs = bilinear_interp(lon_grid, lat_grid, truth, obs_lon, obs_lat)
    obs_noise_std = 0.15  # 观测误差标准差 (°C)
    obs_val = true_at_obs + rng.normal(0, obs_noise_std, n_obs)
    obs_err_var = np.full(n_obs, obs_noise_std**2)

    return dict(
        lon_grid=lon_grid, lat_grid=lat_grid,
        background=background, truth=truth,
        obs_lon=obs_lon, obs_lat=obs_lat,
        obs_val=obs_val, obs_err_var=obs_err_var,
    )


# ----------------------------------------------------------------------
# 5. 留一法交叉验证：量化"融合是否真的改善了精度"
# ----------------------------------------------------------------------
def leave_one_out_cv(case: dict, bg_err_var: float, L_km: float):
    lon_grid, lat_grid = case["lon_grid"], case["lat_grid"]
    background = case["background"]
    obs_lon, obs_lat = case["obs_lon"], case["obs_lat"]
    obs_val, obs_err_var = case["obs_val"], case["obs_err_var"]
    n_obs = len(obs_val)

    bg_errors, an_errors = [], []
    for i in range(n_obs):
        keep = np.arange(n_obs) != i
        analysis_2d, _ = optimal_interpolation(
            lon_grid, lat_grid, background,
            obs_lon[keep], obs_lat[keep], obs_val[keep], obs_err_var[keep],
            bg_err_var, L_km,
        )
        bg_at_i = bilinear_interp(lon_grid, lat_grid, background,
                                   obs_lon[i:i + 1], obs_lat[i:i + 1])[0]
        an_at_i = bilinear_interp(lon_grid, lat_grid, analysis_2d,
                                   obs_lon[i:i + 1], obs_lat[i:i + 1])[0]
        bg_errors.append(bg_at_i - obs_val[i])
        an_errors.append(an_at_i - obs_val[i])

    rmse_bg = float(np.sqrt(np.mean(np.square(bg_errors))))
    rmse_an = float(np.sqrt(np.mean(np.square(an_errors))))
    return rmse_bg, rmse_an


# ----------------------------------------------------------------------
# 6. 绘图与导出
# ----------------------------------------------------------------------
def plot_results(case: dict, analysis_2d: np.ndarray, out_png: str):
    lon_grid, lat_grid = case["lon_grid"], case["lat_grid"]
    background, truth = case["background"], case["truth"]
    obs_lon, obs_lat, obs_val = case["obs_lon"], case["obs_lat"], case["obs_val"]
    extent = [lon_grid[0], lon_grid[-1], lat_grid[0], lat_grid[-1]]

    vmin = min(background.min(), truth.min(), analysis_2d.min())
    vmax = max(background.max(), truth.max(), analysis_2d.max())

    fig, axes = plt.subplots(2, 2, figsize=(11, 9))

    def show_field(ax, field, title, vmin_=vmin, vmax_=vmax, cmap="RdYlBu_r",
                   show_obs=False):
        im = ax.imshow(field, origin="lower", extent=extent,
                        vmin=vmin_, vmax=vmax_, cmap=cmap, aspect="auto")
        if show_obs:
            ax.scatter(obs_lon, obs_lat, c=obs_val, cmap=cmap,
                       vmin=vmin_, vmax=vmax_, edgecolors="k", s=40,
                       linewidths=0.8, label="观测点")
            ax.legend(loc="upper right", fontsize=8)
        ax.set_title(title)
        ax.set_xlabel("经度 (°E)")
        ax.set_ylabel("纬度 (°N)")
        fig.colorbar(im, ax=ax, shrink=0.85)

    show_field(axes[0, 0], case["background"], "① 背景场（再分析/气候态，未分辨涡旋）")
    show_field(axes[0, 1], case["truth"], "② 合成真值场（含中尺度暖涡） + 观测点",
               show_obs=True)
    show_field(axes[1, 0], analysis_2d, "③ OI 融合后分析场")
    diff = analysis_2d - background
    im = axes[1, 1].imshow(diff, origin="lower", extent=extent,
                            cmap="coolwarm",
                            vmin=-abs(diff).max(), vmax=abs(diff).max(),
                            aspect="auto")
    axes[1, 1].scatter(obs_lon, obs_lat, c="k", s=12, marker="x")
    axes[1, 1].set_title("④ 分析增量 = 融合场 - 背景场")
    axes[1, 1].set_xlabel("经度 (°E)")
    axes[1, 1].set_ylabel("纬度 (°N)")
    fig.colorbar(im, ax=axes[1, 1], shrink=0.85)

    fig.suptitle("南海/吕宋海峡 温度场 轻量级 OI 融合示例（合成数据）", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def save_for_downstream(case: dict, analysis_2d: np.ndarray,
                         analysis_err_var_2d: np.ndarray, out_npz: str):
    """
    保存融合结果，供"转换层"脚本读取后烘焙成 UE5 可用的贴图/体数据。
    真实项目里建议改存为 NetCDF（xarray.Dataset.to_netcdf），这里为了
    不依赖额外库，先用 numpy 的 .npz 格式占位。
    """
    np.savez(
        out_npz,
        lon_grid=case["lon_grid"], lat_grid=case["lat_grid"],
        background=case["background"], truth=case["truth"],
        analysis=analysis_2d, analysis_err_var=analysis_err_var_2d,
        obs_lon=case["obs_lon"], obs_lat=case["obs_lat"],
        obs_val=case["obs_val"],
    )


# ----------------------------------------------------------------------
# 7. 主流程
# ----------------------------------------------------------------------
def main():
    case = build_synthetic_case()

    # 关键超参数：背景误差方差、局地化半径，真实项目里需要用历史数据统计标定
    bg_err_var = 1.0**2   # 背景场误差标准差 ~1.0°C（参数敏感性扫描后采用的折中方案）
    L_km = 150.0          # 局地化影响半径 ~150km，可根据区域涡旋尺度调整

    analysis_2d, analysis_err_var_2d = optimal_interpolation(
        case["lon_grid"], case["lat_grid"], case["background"],
        case["obs_lon"], case["obs_lat"], case["obs_val"], case["obs_err_var"],
        bg_err_var, L_km,
    )

    # 验证 1：整场 RMSE（因为是合成数据，才可以这样直接算，真实数据做不到这步）
    rmse_bg_field = float(np.sqrt(np.mean((case["background"] - case["truth"]) ** 2)))
    rmse_an_field = float(np.sqrt(np.mean((analysis_2d - case["truth"]) ** 2)))

    # 验证 2：留一法交叉验证（真实数据也能做，推荐作为论文里的主验证手段）
    rmse_bg_cv, rmse_an_cv = leave_one_out_cv(case, bg_err_var, L_km)

    print("=" * 60)
    print("OI 融合效果验证（南海/吕宋海峡 合成试验）")
    print("=" * 60)
    print(f"[整场 RMSE  vs 合成真值]   背景场: {rmse_bg_field:.3f} °C  "
          f"->  融合场: {rmse_an_field:.3f} °C  "
          f"(改善 {100*(1-rmse_an_field/rmse_bg_field):.1f}%)")
    print(f"[留一法交叉验证 RMSE]      背景场: {rmse_bg_cv:.3f} °C  "
          f"->  融合场: {rmse_an_cv:.3f} °C  "
          f"(改善 {100*(1-rmse_an_cv/rmse_bg_cv):.1f}%)")
    print("=" * 60)

    out_png = "artifacts/ocean_oi_fusion_demo_result.png"
    out_npz = "artifacts/ocean_oi_fusion_demo_result.npz"
    plot_results(case, analysis_2d, out_png)
    save_for_downstream(case, analysis_2d, analysis_err_var_2d, out_npz)
    print(f"结果图已保存: {out_png}")
    print(f"融合结果已保存（供后续转换成 UE5 贴图用）: {out_npz}")


if __name__ == "__main__":
    main()
