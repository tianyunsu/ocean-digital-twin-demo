# -*- coding: utf-8 -*-
"""
30 天南海东北部/吕宋海峡 OI 融合时序数据生成脚本
==================================================

用途
----
给 ue5_digital_twin_preview/index.html 的网页 3D 演示提供"真实计算"的温度场
与流场数据：不是手写的解析公式，而是对每一天的合成背景场 + 散点观测，实际
运行一次最优插值（OI，复用 ocean_oi_fusion_demo.py 的核心公式）得到的数值
网格，温度场额外计算了背景场 vs 融合场的 RMSE 改善率。

输出
----
artifacts/ue5_digital_twin_preview/ocean_data.json，字段：
    x_grid, z_grid      : 网格坐标（与网页场景的 x/z 坐标系对齐，-50..50）
    days                : 天数 (30)
    T_background / T_analysis : 每天的温度网格（2D 数组，[天][纬度行][经度列]）
    U_background / U_analysis : 每天的东向流速网格
    V_background / V_analysis : 每天的北向流速网格
    rmse_bg_mean_degC / rmse_analysis_mean_degC : 30 天平均 RMSE（相对合成真值）

如何替换成真实数据
------------------
把 background_T / background_U / background_V 换成从 CMEMS GLORYS 等再分析
产品读取的逐日场，把 obs_lon/obs_lat/obs_T/obs_U/obs_V 换成 OceanQC 质控后
的 Argo/浮标/调查数据，其余 OI 代码可以原样复用。

运行环境：Windows + PowerShell，直接：
    python ocean_oi_fusion_timeseries.py
不依赖 scipy / xarray / netCDF4。
"""

from __future__ import annotations

import json
import os

import numpy as np


# ----------------------------------------------------------------------
# 1. 复用 ocean_oi_fusion_demo.py 的核心 OI 函数
# ----------------------------------------------------------------------
def gaspari_cohn(z: np.ndarray) -> np.ndarray:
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
    km_per_deg_lat = 111.0
    km_per_deg_lon = 111.0 * np.cos(np.deg2rad(lat_ref_deg))
    dx = (lon1 - lon2) * km_per_deg_lon
    dy = (lat1 - lat2) * km_per_deg_lat
    return np.sqrt(dx**2 + dy**2)


def bilinear_interp(lon_grid, lat_grid, field_2d, lon_pts, lat_pts):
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


def optimal_interpolation(lon_grid, lat_grid, background_2d,
                           obs_lon, obs_lat, obs_val, obs_err_var,
                           bg_err_var: float, L_km: float):
    lat_ref = float(np.mean(lat_grid))
    lon_mesh, lat_mesh = np.meshgrid(lon_grid, lat_grid)
    g_lon, g_lat = lon_mesh.ravel(), lat_mesh.ravel()
    c = L_km / 2.0

    dist_go = lonlat_to_km(g_lon[:, None], g_lat[:, None],
                            obs_lon[None, :], obs_lat[None, :], lat_ref)
    B_go = bg_err_var * gaspari_cohn(dist_go / c)

    dist_oo = lonlat_to_km(obs_lon[:, None], obs_lat[:, None],
                            obs_lon[None, :], obs_lat[None, :], lat_ref)
    B_oo = bg_err_var * gaspari_cohn(dist_oo / c)

    R = np.diag(obs_err_var)
    Hxb = bilinear_interp(lon_grid, lat_grid, background_2d, obs_lon, obs_lat)
    innovation = obs_val - Hxb
    K = B_go @ np.linalg.inv(B_oo + R)
    xa = background_2d.ravel() + K @ innovation
    return xa.reshape(background_2d.shape)


# ----------------------------------------------------------------------
# 2. 区域设定：南海东北部/吕宋海峡，与网页 3D 场景的 x/z 坐标对齐
#    lon 118-123E -> x -50..50 ; lat 18-23N -> z -50..50
#    (x=(lon-120.5)*20, z=(lat-20.5)*20)
# ----------------------------------------------------------------------
LON0, LAT0, LON1, LAT1 = 118.0, 18.0, 123.0, 23.0
DAYS = 30
N_OBS = 40  # 参数敏感性扫描后采用的折中方案：观测密度从 26 提高到 40


def to_xz(lon, lat):
    return (lon - 120.5) * 20.0, (lat - 20.5) * 20.0


def eddy_center_lonlat(t):
    lon = 119.4 + 2.2 * (t / (DAYS - 1))
    lat = 20.5 + 0.5 * np.sin(t * 0.28)
    return lon, lat


def background_T(lat):
    return 24 + 4 * (1 - (lat - LAT0) / (LAT1 - LAT0))


def eddy_T(lon, lat, t):
    c_lon, c_lat = eddy_center_lonlat(t)
    d = lonlat_to_km(lon, lat, c_lon, c_lat, 20.5)
    return 3.0 * np.exp(-(d**2) / (2 * 55.0**2))


def true_T(lon, lat, t):
    return background_T(lat) + eddy_T(lon, lat, t)


def true_UV(lon, lat, t):
    c_lon, c_lat = eddy_center_lonlat(t)
    dx_km = (lon - c_lon) * 111.0 * np.cos(np.deg2rad(20.5))
    dy_km = (lat - c_lat) * 111.0
    r = np.sqrt(dx_km**2 + dy_km**2) + 1e-3
    v_theta = 0.55 * np.exp(-(r**2) / (2 * 95.0**2))  # m/s 量级，示意涡旋
    vx = -dy_km / r * v_theta + 0.10
    vy = dx_km / r * v_theta + 0.03
    return vx, vy


def main():
    rng = np.random.default_rng(7)
    lon_grid = np.linspace(LON0, LON1, 31)
    lat_grid = np.linspace(LAT0, LAT1, 31)
    lon_mesh, lat_mesh = np.meshgrid(lon_grid, lat_grid)

    bg_err_var_T = 1.0**2  # 参数敏感性扫描后采用的折中方案：背景误差 std 从 0.6 提高到 1.0
    bg_err_var_V = 0.12**2
    L_km = 150.0  # 局地化半径从 95km 提高到 150km（约 2.7 倍涡旋尺度），改善幅度从 ~32% 提升到 ~51%
    obs_noise_T = 0.15
    obs_noise_V = 0.04

    T_bg_all, T_an_all = [], []
    U_bg_all, U_an_all = [], []
    V_bg_all, V_an_all = [], []
    rmse_log = []

    for day in range(DAYS):
        bg_T = background_T(lat_mesh)
        bg_U = np.full_like(lon_mesh, 0.10)
        bg_V = np.full_like(lon_mesh, 0.03)

        obs_lon = rng.uniform(LON0 + 0.3, LON1 - 0.3, N_OBS)
        obs_lat = rng.uniform(LAT0 + 0.3, LAT1 - 0.3, N_OBS)
        t_T = true_T(obs_lon, obs_lat, day)
        t_vx, t_vy = true_UV(obs_lon, obs_lat, day)
        obs_T = t_T + rng.normal(0, obs_noise_T, N_OBS)
        obs_U = t_vx + rng.normal(0, obs_noise_V, N_OBS)
        obs_V = t_vy + rng.normal(0, obs_noise_V, N_OBS)
        obs_err_T = np.full(N_OBS, obs_noise_T**2)
        obs_err_V = np.full(N_OBS, obs_noise_V**2)

        an_T = optimal_interpolation(lon_grid, lat_grid, bg_T, obs_lon, obs_lat,
                                      obs_T, obs_err_T, bg_err_var_T, L_km)
        an_U = optimal_interpolation(lon_grid, lat_grid, bg_U, obs_lon, obs_lat,
                                      obs_U, obs_err_V, bg_err_var_V, L_km)
        an_V = optimal_interpolation(lon_grid, lat_grid, bg_V, obs_lon, obs_lat,
                                      obs_V, obs_err_V, bg_err_var_V, L_km)

        T_bg_all.append(bg_T); T_an_all.append(an_T)
        U_bg_all.append(bg_U); U_an_all.append(an_U)
        V_bg_all.append(bg_V); V_an_all.append(an_V)

        truth_grid_T = true_T(lon_mesh, lat_mesh, day)
        rmse_bg = float(np.sqrt(np.mean((bg_T - truth_grid_T) ** 2)))
        rmse_an = float(np.sqrt(np.mean((an_T - truth_grid_T) ** 2)))
        rmse_log.append((rmse_bg, rmse_an))

    rmse_log = np.array(rmse_log)
    print(f"温度场 RMSE 均值: 背景 {rmse_log[:, 0].mean():.3f}°C -> "
          f"融合 {rmse_log[:, 1].mean():.3f}°C "
          f"(改善 {100 * (1 - rmse_log[:, 1].mean() / rmse_log[:, 0].mean()):.1f}%)")

    x_grid, _ = to_xz(lon_grid, np.full_like(lon_grid, 20.5))
    _, z_grid = to_xz(np.full_like(lat_grid, 120.5), lat_grid)

    def round_grid_list(arr_list, nd=3):
        return [np.round(a, nd).tolist() for a in arr_list]

    data = {
        "x_grid": np.round(x_grid, 2).tolist(),
        "z_grid": np.round(z_grid, 2).tolist(),
        "days": DAYS,
        "T_background": round_grid_list(T_bg_all, 2),
        "T_analysis": round_grid_list(T_an_all, 2),
        "U_background": round_grid_list(U_bg_all, 3),
        "U_analysis": round_grid_list(U_an_all, 3),
        "V_background": round_grid_list(V_bg_all, 3),
        "V_analysis": round_grid_list(V_an_all, 3),
        "rmse_bg_mean_degC": round(float(rmse_log[:, 0].mean()), 3),
        "rmse_analysis_mean_degC": round(float(rmse_log[:, 1].mean()), 3),
    }

    out_path = os.path.join(os.path.dirname(__file__), "ocean_data.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    print(f"已保存: {out_path} ({os.path.getsize(out_path) / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
