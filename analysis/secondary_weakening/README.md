# 剪應力降到最低的時機：短 fault 對完整 fault（2026-12-27）

圖 `minimum_timing`；表 `gauges.csv`（每次事件 × 應變片）、`fault_nodes.csv.gz`（每次事件 × 斷層節點）。時間單位 µs，除非另註都從起裂算起；事件 3 到 8。
主要用固體＋邊界阻尼（長 TS0472–0477、短 TS0478–0483），無阻尼與 0.5 mm 網格作對照。材料為舊參數。

重做：`extract.py OUT_DIR TSxxxx ...`（讀 h5，每個 run 約 20 s、300 MB）→ `measure.py OUT_DIR` → `plot_minimum_timing.py OUT_DIR`。各時間的定義在 `measure.py` 開頭。

- `pulse_end`、`tau_min`：與實驗 `local_slip_*.csv` 同定義。模型滑動期間 τ 幾乎是平的，所以 `tau_min` 的時間沒有意義；`pulse_end` 時斷層只滑了約一半，不是滑動停止。
- `dip`：起裂後 0.4–1.0 ms 內的最低點（20 kHz 低通），也就是滑動停止後的第一個低谷。完整 fault 的 y = 400 mm 沒有明顯低谷，不要用。
- `arrest`：滑移達到 1.5 ms 時的 95%。靠近末端（完整 > 340 mm、短 > 340 mm）有後續小滑動，數值會偏晚。
- `damping_check.py` → `damping_check.csv`：三組阻尼在前緣到達後 100 → 300 µs 的 τ/σn 變化（要先抽取 36 個 1 mm run）。
- `overshoot.py`、`decay.py`：overshoot 的時機、深度與衰減速率，模型對 T0244／T0245／T0242。
