#!/usr/bin/env python3
"""Write simulation_runs.csv, one row per simulation TS0117 onwards: what it is, its parameters, status and result.

Parameters come from the input file of the run (runs/TSxxxx, runs/Old/TSxxxx) or its case in cases/; rupture speeds from
runs/TSxxxx/analysis (median of events 3 to last). A row whose run folder is gone keeps its earlier content; only the
data location is updated, so the script can be rerun after old runs are moved away.
Usage: make_run_table.py
"""
from pathlib import Path
import csv
import json
import math
import re
import statistics
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[1]; RUNS = ROOT / "runs"; OUT = ROOT / "simulation_runs.csv"
sys.path.insert(0, str(ROOT / "scripts"))
COLUMNS = ["序號", "系列", "這個模擬的重點", "狀態", "摩擦律", "fault", "正向力_MPa", "mu_s", "mu_k", "Dc_um", "RSF_a", "RSF_b", "E_GPa", "Poisson", "網格_mm",
           "末端幾何", "加載板空隙_mm", "加載速率_mm/s", "固體阻尼_s", "邊界阻尼_倍", "事件數", "破裂速度_m/s", "破裂速度/Cs", "結果與備註", "輸入檔", "資料位置"]
g = lambda x: f"{x:.6g}" if isinstance(x, float) else str(x)

# ---- LSW runs without a run folder here: case file, gap, events, status, speed (m/s), note (docs/note.md)
F1 = "不在 T7（在 F1 或 GB200 執行）"
LSW = {
    384: ("lsw_0114_normal_stress_16mpa", None, 1, "完成（不可用）", 910, "舊 0114 復原；尾端 creep 區不物理，資料已刪除"),
    386: ("lsw_q4_h05_chamfer_gap7_mus030_muk030", 7, 1, "完成", 2579, "單次事件；supershear"),
    387: ("lsw_q4_h05_chamfer_gap7_mus030_muk045", 7, 1, "完成", None, "單次事件；75–425 mm 為 1410–1510 m/s，y ≈ 458 mm 出現子破裂"),
    388: ("lsw_q4_h05_chamfer_gap7_mus030_muk060", 7, 1, "完成", 1477, "單次事件；全程 sub-Rayleigh"),
    389: ("lsw_q4_h2_fillet10lead_gap7_mus030_muk003", 7, 1, "完成", 2569, "單次事件；圓角 R = 10 與倒角結果一致"),
    390: ("lsw_q4_h2_fillet20lead_gap7_mus030_muk003", 7, 1, "完成", 2560, "單次事件；圓角 R = 20 與倒角結果一致"),
    391: ("lsw_q4_h1_fillet10lead_gap0_mus025_muk015_ev1", 0, 5, "完成", 1415, "第 4 次事件；穩定 sub-Rayleigh"),
    392: ("lsw_q4_h1_fillet10lead_gap0_mus025_muk015_ev1", 2, 5, "完成", 1467, "第 4 次事件；sub-Rayleigh；窗口太短，第 3 次沒有破裂"),
    393: ("lsw_q4_h1_fillet10lead_gap0_mus025_muk015_ev1", 3, 5, "完成", None, "第 2 次 1475（sub）、第 4 次 2509 m/s（supershear）；窗口太短"),
    394: ("lsw_q4_h1_fillet10lead_gap0_mus025_muk015_ev1", 4, 5, "完成", None, "第 2 次 2564（supershear）、第 4 次 1462 m/s（sub）；窗口太短"),
    395: ("lsw_q4_h1_fillet10lead_gap0_mus025_muk015_ev1", 5, 5, "完成", 2557, "第 4 次事件；supershear；窗口太短"),
    396: ("lsw_q4_h1_fillet10lead_gap0_mus025_muk015_ev1", 7, 5, "完成", 2634, "第 4 次事件；supershear；窗口太短"),
    397: ("lsw_q4_h1_chamfer_gap0_mus080_muk060_ev1", 0, 16, "完成", 1454, "第 2 次 supershear，第 10 次起穩定 sub-Rayleigh"),
    398: ("lsw_q4_h1_chamfer_gap0_mus045_muk023_ev1", 0, 16, "完成", 1429, "穩定 sub-Rayleigh"),
    399: ("lsw_q4_h1_chamfer_gap0_mus045_muk023_ev1", 4, 16, "完成", 2486, "第 2 次起全部 supershear"),
    400: ("lsw_q4_h1_chamfer_gap0_sn6_mus045_muk028_ev1", 4, 16, "完成", 2477, "第 2 次起全部 supershear"),
    401: ("lsw_q4_h1_chamfer_gap0_sn6_mus045_muk028_dc9p3_ev1", 4, 16, "取消", None, "由 TS0402、0403 取代"),
    402: ("lsw_q4_h1_chamfer_gap0_t0242_rate20_ev1", 4, 10, "完成", 1461, "第 2 次 supershear，之後穩定 sub-Rayleigh"),
    403: ("lsw_q4_h1_chamfer_gap0_t0242_rate5_ev1", 4, 10, "完成", 1461, "與 TS0402 相同：加載速率不影響"),
}
E_H = {423: ("mu", "2.78", 440), 424: ("mu", "4.86", 441), 425: ("mu", "6.94", 442), 426: ("gc", "2.78", 443), 427: ("gc", "4.86", 444), 428: ("gc", "6.94", 445),
       429: ("mugc", "2.78", 446), 430: ("mugc", "4.86", 447), 431: ("dc5", "6.94", 448), 432: ("dc6p5", "6.94", 449), 433: ("dc8", "6.94", 450)}
SERIES = [  # first, last, series, purpose
    (384, 384, "LSW 舊模型復原", "均勻正向力 16 MPa 重跑 0114"), (386, 388, "LSW μk/μs 掃描（單次事件）", "μk/μs = 0.10、0.15、0.20"), (389, 390, "LSW 末端圓角（單次事件）", "與倒角比較"),
    (391, 396, "LSW 加載板空隙掃描（多次事件）", "空隙 0、2、3、4、5、7 mm"), (397, 398, "LSW 多次事件，空隙 0", "週期性"), (399, 403, "LSW 對照 T0242（倒角）", "空隙 4 mm"),
    (404, 406, "LSW 末端幾何比較（kt = E/h）", "三種末端幾何比較"), (407, 411, "LSW 正向力掃描 20 mm/s（kt = E/h）", "圓角 R = 4"), (412, 417, "LSW 正向力掃描 5 mm/s（kt = E/h）", "加載速率對照"),
    (418, 422, "LSW 正向力掃描，倒角（kt = E/h）", "末端幾何對照"), (423, 433, "LSW 摩擦參數掃描（kt = E/h）", "未完成"), (434, 439, "LSW 正向力掃描，無阻尼", "完整 fault 基準"),
    (440, 442, "LSW 摩擦參數掃描", "實驗的 μs、μk，Dc 9.3 µm"), (443, 445, "LSW 摩擦參數掃描", "固定 μ，破裂能固定"), (446, 447, "LSW 摩擦參數掃描", "實驗的 μs、μk，破裂能固定"), (448, 450, "LSW Dc 掃描", "找 supershear 分界（6.94 MPa）"),
    (451, 453, "LSW 0.5 mm 網格驗證", "對照 TS0434、0437、0439"), (454, 459, "LSW 短 fault，無阻尼", "對照 TS0434–0439"), (460, 465, "LSW 固體阻尼", "對照 TS0434–0439"), (466, 471, "LSW 固體阻尼，短 fault", "對照 TS0454–0459"),
    (472, 477, "LSW 固體＋邊界阻尼", "對照 TS0434–0439"), (478, 483, "LSW 固體＋邊界阻尼，短 fault", "對照 TS0454–0459")]
RSF = [(117, 127, "RSF 早期正式模擬"), (128, 143, "RSF 加載端 a、b 掃描"), (144, 159, "RSF 加載速率掃描"), (160, 175, "RSF 末端 a、b 掃描"), (176, 191, "RSF 加載 ramp 時間掃描"), (192, 207, "RSF 末端倒角深度掃描"),
       (208, 223, "RSF 正向位移傾斜 ±10%"), (224, 239, "RSF 正向位移傾斜 10–20%"), (240, 255, "RSF 正向力掃描"), (256, 271, "RSF 末端過渡長度掃描"), (272, 287, "RSF Xc 掃描"), (288, 303, "RSF 加載端 a、b 掃描（無倒角）"),
       (304, 319, "RSF 加載速率掃描（校準破裂能）"), (320, 335, "RSF 預應力掃描"), (336, 351, "RSF 成核掃描（a × ramp）"), (352, 367, "RSF 移動塊延伸長度掃描"), (368, 383, "RSF 時間步收斂（延伸 × dt）")]
EARLY = {117: "Xc 5 mm 校準後第一個正式 run", 118: "位移 2.22 mm、29 ms ramp", 119: "位移 2.45 mm；改成全 fault 破裂才停", 120: "正向加載改為全顯式", 121: "ramp 43 ms；末端 VS 40 mm", 122: "ramp 57 ms；末端低強度、強 VS",
         123: "ramp 75 ms；末端與中段同為 VW", 124: "末端過渡 100 mm", 125: "末端改為接近中性的 VS", 126: "末端倒角 20 × 5 mm", 127: "與 TS0126 相同，GB200 測試"}


def span(table, n):
    return next((row[2:] for row in table if row[0] <= n <= row[1]), None)


def speed_of_sound(m):
    return math.sqrt(m["young_modulus"] / (2 * (1 + m["poisson_ratio"])) / m["density"]) * 1e-3


def location(n):
    r = f"TS{n:04d}"
    if (RUNS / r).is_dir():
        return f"runs/{r}" if any((RUNS / r).glob("ev*/data/simulation.h5")) else f"runs/{r}（只剩分析結果）"
    return f"runs/Old/{r}" if (RUNS / "Old" / r).is_dir() else None


def lsw_row(n, case, source, gap=None):
    s, f, m = case["solver"], case["friction"], case["material"]; short = bool(s.get("moving_fault_cut_along")); sn = float(s["normal_stress_override"])
    if s.get("moving_leading_chamfer_along_fault"):
        end = f"倒角 {s['moving_leading_chamfer_along_fault']:g} × {s['moving_leading_chamfer_perpendicular']:g} mm"
    elif s.get("moving_leading_fault_fillet_radius"):
        end = f"圓角 R = {s['moving_leading_fault_fillet_radius']:g} mm"
    else:
        end = "兩端切角 100 × 20 mm" if short else "直角"
    if s.get("fault_end_refinement_size"):
        end += f"，端點網格 {s['fault_end_refinement_size']:g} mm"
    gap = s.get("shear_loading_face_gap") if gap is None else gap
    return {"序號": f"TS{n:04d}", "摩擦律": "LSW", "fault": "短 300 mm" if short else "完整 500 mm", "正向力_MPa": g(round(sn * 500 / 300, 4) if short else sn), "mu_s": g(f["mu_s"]), "mu_k": g(f["mu_k"]),
            "Dc_um": g(round(1e3 * f["d_c"], 3)), "E_GPa": g(m["young_modulus"] / 1e3), "Poisson": g(round(m["poisson_ratio"], 4)), "網格_mm": g(float(s["mesh_size"])), "末端幾何": end,
            "加載板空隙_mm": "" if gap is None else g(float(gap)), "加載速率_mm/s": g(float(s["shear_post_ramp_rate"])) if "shear_post_ramp_rate" in s else "",
            "固體阻尼_s": g(s.get("stiffness_damping_time", 0)), "邊界阻尼_倍": g(float(s.get("boundary_damping_normal", 0))), "輸入檔": source, "_cs": speed_of_sound(m)}


def rsf_row(n, case, source):
    L, r, k, m = case["loading"], case["rsf"], case["numerics"], case["material"]; mv = case["geometry"]["moving"]
    peak = math.pi / 2 * (L["shear_displacement_final"] - L["shear_displacement_initial"] - L.get("prestress_shear_displacement", 0)) / L["shear_ramp_time"]; i = (n - 128) % 16
    vary = {128: f"加載端 a = {r['loading']['a']:.4g}、b = {r['loading']['b']:.4g}", 144: f"最大加載速率 {peak:.3g} mm/s（ramp {1e3 * L['shear_ramp_time']:.4g} ms）",
            160: f"末端 a = {r['leading']['a']:.4g}、b = {r['leading']['b']:.4g}", 176: f"ramp {1e3 * L['shear_ramp_time']:.4g} ms", 192: f"倒角深度 {mv.get('leading_chamfer_perpendicular', 0):.4g} mm",
            208: f"正向位移倍率 加載端 {L.get('normal_displacement_loading_fraction', 1):.4g}、末端 {L.get('normal_displacement_leading_fraction', 1):.4g}", 240: f"正向力 {L['normal_stress_reference']:g} MPa",
            256: f"末端過渡長度 {r.get('leading_transition_length', r['transition_length']):.4g} mm", 272: f"Xc = {3.6 + 0.2 * i:.1f} mm（Dc = {1e3 * r['middle']['dc']:.4g} µm）", 320: f"正規化預應力 {r.get('target_normalized_prestress', 0):.3g}",
            336: f"a = {r['middle']['a']:.4g}、ramp {1e3 * L['shear_ramp_time']:.4g} ms", 352: f"延伸 {mv.get('loading_extension_length', 0):g} mm", 368: f"延伸 {mv.get('loading_extension_length', 0):g} mm、dt = {1e9 * k['time_step']:g} ns"}
    vary[224], vary[288], vary[304] = vary[208], vary[128], vary[144]
    first = next(row[0] for row in RSF if row[0] <= n <= row[1]); ch = mv.get("leading_chamfer_along_fault", 0), mv.get("leading_chamfer_perpendicular", 0)
    return {"序號": f"TS{n:04d}", "這個模擬的重點": EARLY[n] if n < 128 else vary[first], "摩擦律": "RSF", "fault": "完整 500 mm", "正向力_MPa": g(float(L["normal_stress_reference"])), "Dc_um": g(round(1e3 * r["middle"]["dc"], 4)),
            "RSF_a": g(r["middle"]["a"]), "RSF_b": g(round(r["middle"]["b"], 6)), "E_GPa": g(m["young_modulus"] / 1e3), "Poisson": g(m["poisson_ratio"]), "網格_mm": g(float(k["mesh_size"])),
            "末端幾何": f"倒角 {ch[0]:g} × {ch[1]:g} mm" if ch[0] and ch[1] else "直角", "加載速率_mm/s": f"{peak:.4g}（最大值）", "固體阻尼_s": "0", "邊界阻尼_倍": "0", "事件數": "1", "輸入檔": source}


def focus(n, row):
    """The value that sets this run apart from its neighbours."""
    if n in (389, 390, 404, 405, 406):
        return row["末端幾何"]
    if n in (397, 398, 399, 400, 401):
        return f"μs/μk = {row['mu_s']}/{row['mu_k']}，{row['正向力_MPa']} MPa"
    if n in (402, 403):
        return f"{row['加載速率_mm/s']} mm/s"
    return f"Dc {row['Dc_um']} µm" if 448 <= n <= 450 else f"{row['正向力_MPa']} MPa"


def rsf_status(n):
    s = RUNS / f"Old/TS{n:04d}/status.json"
    if s.exists():
        return {"complete": "完成", "failed": "失敗", "checkpointed": "中斷"}.get(json.loads(s.read_text())["status"], "?"), ""
    if n <= 287:
        return "?", ""
    if n <= 303:
        return "沒有執行紀錄", "只有案例檔，找不到執行成功的紀錄"
    if n <= 335:
        return "完成", {True: "約 2600 m/s，可能受預應力切換影響，不採用"}.get(n >= 320, "")
    return ("完成", "沒有出現完整自持的高速破裂") if n <= 367 else ("已送出，結果未確認", "GB200 job 457463")


def main():
    old = {}
    if OUT.exists():
        with open(OUT, encoding="utf-8-sig", newline="") as fh:
            old = {r["序號"]: r for r in csv.DictReader(fh)}
    read = lambda p: tomllib.loads(Path(p).read_text()); rows = []
    from make_cp2800_cases import run_list, case as cp_case
    planned = {int(r["run"][2:]): r for r in run_list()}
    for n in range(117, max(planned) + 1):
        name = f"TS{n:04d}"; here = location(n); row = None
        if n < 384:
            own = RUNS / f"Old/{name}/input/case.toml"; found = sorted((ROOT / "cases").glob(f"rsf_{n:04d}_*.toml"))
            src = own if own.exists() else found[0]
            row = rsf_row(n, read(src), f"cases/{found[0].name}" if found else str(src.relative_to(ROOT)))
            row["系列"] = span(RSF, n)[0]; row["狀態"], row["結果與備註"] = rsf_status(n)
            if row["狀態"] == "?" or (name in old and not own.exists() and n <= 287):
                row = old.get(name, row)
        elif n == 385:
            row = {"序號": name, "系列": "（沒有紀錄）", "狀態": "沒有紀錄", "結果與備註": "程式與文件裡都找不到這個序號"}
        elif n in LSW:
            stem, gap, events, status, v, note = LSW[n]; row = lsw_row(n, read(ROOT / f"cases/{stem}.toml"), f"cases/{stem}.toml", gap)
            row.update({"系列": span(SERIES, n)[0], "這個模擬的重點": span(SERIES, n)[1], "狀態": status, "事件數": str(events), "結果與備註": note})
            if n in (389, 390) or 397 <= n <= 403: row["這個模擬的重點"] = focus(n, row) + "；" + span(SERIES, n)[1]
            if n in range(391, 397): row["這個模擬的重點"] = f"空隙 {gap} mm"
            if n in (386, 387, 388): row["這個模擬的重點"] = f"μk/μs = {float(row['mu_k']) / float(row['mu_s']):.2f}"
            if v: row["破裂速度_m/s"], row["破裂速度/Cs"] = str(v), f"{v / row['_cs']:.2f}"
        elif n in E_H:
            v, sn, new = E_H[n]; src = f"cases/sn_friction/lsw_q4_h1_fillet4ref05_gap4_{v}_sn{sn}_rate20_ev1.toml"; row = lsw_row(n, read(ROOT / src), src)
            row.update({"系列": span(SERIES, n)[0], "這個模擬的重點": f"改用 kt = 10E/h 重送為 TS{new:04d}", "狀態": "取消", "事件數": "0", "結果與備註": "跑約 7 小時後取消" if n == 423 else "沒有開始"})
        elif n in planned:
            p = planned[n]; row = lsw_row(n, tomllib.loads(cp_case("restart", p["fault"], p["sigma_n"], p["mu_s"], p["mu_k"], p["dc_um"], p["damping"], p["h"], name)), "scripts/make_cp2800_cases.py")
            why = {"normal stress": "正向力掃描，摩擦係數同 T0242 條件", "damping check": "邊界阻尼對照", "D_c check": "Dc 對照", "mesh check": "0.5 mm 網格驗證", "mu_s range": f"μs {p['mu_s']:g}（範圍掃描，T0242 條件）", "mu_k range": f"μk {p['mu_k']:g}（範圍掃描，T0242 條件）",
                   "D_c range": "範圍掃描，T0242 條件", "D_c range at the T0245 condition": "範圍掃描，T0245 條件", "D_c range at the T0244 condition": "範圍掃描，T0244 條件",
                   "sigma_n scan": f"正向力掃描，Dc {p['dc_um']:g} µm，" + ("摩擦係數同 T0242 條件" if "T0242" in p["why"] else "實測摩擦係數（隨正向力改變）"),
                   "D_c grows as the root of sigma_n": "Dc 隨正向力的平方根增加（6.94 MPa 為 9.3 µm），實測摩擦係數", "D_c grows with sigma_n": "Dc 隨正向力增加，實測摩擦係數", "0.5 mm": "0.5 mm 網格，實測摩擦係數"}
            job = n + (59332 if n <= 507 else 59333 if n <= 527 else 59363) if n <= 600 else f"{59966 + 2 * (n - 601)} → {59967 + 2 * (n - 601)}"
            if n in (506, 507): job = f"{job} → {n + 59458}"
            row.update({"系列": "LSW 新材料（Vp 2800、Vs 1400 m/s）", "這個模擬的重點": ("邊界阻尼 %g 倍；" % p["damping"] if "damping" in p["why"] else f"Dc {p['dc_um']:g} µm；" if "D_c" in p["why"] else f"{p['sigma_n']:g} MPa；") + ("短 fault；" if p["fault"] == "short" else "完整 fault；")
                        + why.get(p["why"].split(";")[0], p["why"].replace(" condition", " 條件（由荷重比反算 μ）")), "狀態": "排隊中",
                        "事件數": str(p["events"]), "結果與備註": f"zinfandel job {job}"})
        else:
            f = RUNS / name / "ev1.toml"
            if not f.exists() or not any((RUNS / name).glob("ev*/.verified")):   # moved away: keep the earlier row
                row = old.get(name)
                if row is None:
                    continue
            else:
                case = read(f); row = lsw_row(n, case, f"runs/{name}/ev1.toml"); done = len(list((RUNS / name).glob("ev*/.verified")))
                row.update({"系列": span(SERIES, n)[0], "這個模擬的重點": focus(n, row) + "；" + span(SERIES, n)[1], "狀態": "完成", "事件數": str(done)})
        if n >= 404 and here:                       # speed from the run's own analysis
            e = RUNS / name / f"analysis/events_{name}.csv"
            if e.exists():
                with open(e, newline="") as fh:
                    ev = [(int(r["event"]), float(r["rupture_speed_m_s"])) for r in csv.DictReader(fh) if r["rupture_speed_m_s"]]
                v = [x for k, x in ev if k >= 3]
                if v and "_cs" in row:
                    med = statistics.median(v); row["破裂速度_m/s"], row["破裂速度/Cs"] = f"{med:.0f}", f"{med / row['_cs']:.2f}"
                    fast = [k for k, x in ev if k >= 2 and x > 1.05 * row["_cs"]]
                    row["結果與備註"] = {446: "起裂附近不規則；應變片算出為 0.90 Cs", 449: "在 sub-Rayleigh 與 supershear 之間切換，第 3、4、6、8 次為 supershear"}.get(
                        n, "短 fault 前緣先快後慢，單一平均值只供參考" if "短" in row["fault"] else "supershear" if len(fast) == len(ev) - 1 else ("sub-Rayleigh" + (f"；第 {'、'.join(map(str, fast))} 次 supershear" if fast else "")))
        row["資料位置"] = here or ("尚未產生" if n in planned else F1 if 304 <= n <= 403 and n not in (384, 385, 401) else "無" if n in E_H or n in (384, 385, 401) or 288 <= n <= 303 else "已不在 T7")
        rows.append({c: row.get(c, "") for c in COLUMNS})
    with open(OUT, "w", encoding="utf-8-sig", newline="") as fh:   # BOM: Excel shows the Chinese headers
        w = csv.DictWriter(fh, COLUMNS); w.writeheader(); w.writerows(rows)
    print(f"wrote {len(rows)} runs to {OUT}")


if __name__ == "__main__":
    main()
