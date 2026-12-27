# 短 fault、固體阻尼、邊界阻尼的比較（2026-12-26）

材料為舊參數（E 7.662 GPa、ν 0.2、Cs 1668 m/s、CR 1519 m/s）；μs/μk 0.465/0.265、Dc 9.3 µm、20 mm/s、1 mm 網格。

| fault | 無阻尼 | 固體（β 3e-8 s） | 固體＋邊界（法向 1 × ρcp） |
|---|---|---|---|
| 長 fault 500 mm，σn 2/3/4/6/7/8 | TS0434–0439 | TS0460–0465 | TS0472–0477 |
| 短 fault 300 mm，同 σn | TS0454–0459 | TS0466–0471 | TS0478–0483 |

0.5 mm 網格：TS0451（σn 2）、TS0452（6）、TS0453（8），長 fault、無阻尼、各 6 次事件。

每個 run 取第 3 次以後事件的中位數。實驗為 T0244（2.78 MPa）、T0245（4.86）、T0242（6.94）的 run3，中位數與四分位距。

## 圖

每張圖都是兩欄、小圖同樣大小（`../figstyle.py`）。綠 = 模擬完整 fault、橘 = 模擬短 fault、藍 = 實驗。阻尼用深淺和標記區分：淺色圓 = 無阻尼、中間菱形 = 固體、深色三角 = 固體＋邊界。

- `damping_long_fault`：完整 fault 三組與實驗，對正向力。
- `damping_short_fault`：短 fault 三組（還沒有實驗）。
- `short_vs_long_fault`：短、完整 fault 對照。
- `local_speed_along_fault`：沿 fault 的局部破裂速度。短 fault 要看這張：前緣先快後慢，單一平均速度會誤導。起裂點附近的值不可靠，超出縱軸的部分不畫。
- `records_7MPa`：σn 7 的加載與應變片紀錄，含 T0242。實驗曲線的起點平移到模型的事件前應力，只能比變化量。
- `mesh_1_vs_0p5mm`：1 mm 與 0.5 mm 逐事件比較（完整 fault、無阻尼）。
- `damping_and_rupture`（`damping_and_rupture.py`）：阻尼會不會改變破裂。1 mm、舊材料、事件 3 以後。
  - 完整 fault：破裂速度只變 0–3%、破裂時間 1–2%；滑移少 15–19%，事件後荷重高約 20%。
  - 短 fault：6 MPa 以下速度大致不變（2 MPa 快 14%）；7–8 MPa 由 0.75–0.76 變成 0.96–1.20 Cs（中段 200–300 mm），因為已接近 supershear 臨界。只加固體阻尼時，8 MPa 也會翻轉。
  - 原因不是震盪帶到下一次（每次事件都從靜止開始），而是無邊界阻尼時斷層在震盪中反覆滑動，占整次滑移的 4–9%，改變了下一次的起始應力。有 1 倍邊界阻尼時為 0。
- `gauge_jitter`（`gauge_jitter.py`、`gauge_jitter.csv`）：離 fault 1 mm 處的曲線在高正向力時抖動，是數值造成的。完整 fault、100 kHz 以上，無阻尼由 2 MPa 的 0.05% σn 增到 8 MPa 的 0.28%，斷層面上約 0.01%；8 MPa 時 0.5 mm 網格為 0.19%，固體阻尼為 0.03%。前緣處的尖峰在有阻尼時仍有 1–3%。

## 表

`summary_model.csv`（每個 run）、`events_all_runs.csv`（每次事件）、`summary_experiment.csv`、`local_speed_along_fault.csv`、
`model_ringing.csv` 與 `experiment_ringing.csv`（各頻帶、各時間窗的震盪）。

## 重做

`experiment_ringing.py`（實驗，唯讀）→ `model_records.py`（讀 h5，慢；讀過的 run 會重用 `runs/TSxxxx/analysis/curves_TSxxxx.pkl`）→ `compare_damping.py`（表）→ `plot_figures.py`（圖，只讀表和小檔，不需要模擬輸出）。
要先有 `runs/TSxxxx/analysis`（`runs/analysis-scripts/make_run_notebook.py --run`）。
`gauge_jitter.py`、`damping_check.py`（三組阻尼在前緣到達後 100 → 300 µs 的 τ/σn 變化）讀 `../secondary_weakening/extract.py` 的抽取檔。

阻尼對滑移弱化第一個低點的影響（6–8 MPa、同一位置 175–290 mm，短 fault ÷ 完整 fault 的滑移量）：無阻尼 0.80、固體 0.81、固體＋邊界 0.96。`secondary_weakening` 只用固體＋邊界這一組。
