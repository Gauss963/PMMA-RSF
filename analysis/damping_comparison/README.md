# 短 fault、固體阻尼、邊界阻尼的比較（2026-12-26）

材料為舊參數（E 7.662 GPa、ν 0.2、Cs 1668 m/s、CR 1519 m/s）；μs/μk 0.465/0.265、Dc 9.3 µm、20 mm/s、1 mm 網格。

| | 無阻尼 | 固體（β 3e-8 s） | 固體＋邊界（法向 1 × ρcp） |
|---|---|---|---|
| 長 fault 500 mm，σn 2/3/4/6/7/8 | TS0434–0439 | TS0460–0465 | TS0472–0477 |
| 短 fault 300 mm，同 σn | TS0454–0459 | TS0466–0471 | TS0478–0483 |

0.5 mm 網格：TS0451（σn 2）、TS0452（6）、TS0453（8），長 fault、無阻尼、各 6 次事件。

每個 run 取第 3 次以後事件的中位數。實驗為 T0244（2.78 MPa）、T0245（4.86）、T0242（6.94）的 run3，中位數與四分位距。

## 圖

- `damping_long_fault`：長 fault 三組與實驗，對正向力。
- `damping_short_fault`：短 fault 三組（還沒有實驗）。
- `short_vs_long_fault`：短、長 fault 對照。
- `local_speed_along_fault`：沿 fault 的局部破裂速度。短 fault 要看這張：前緣先快後慢，單一平均速度會誤導。
- `records_7MPa`：σn 7 的加載與應變片紀錄，含 T0242。實驗曲線的起點平移到模型的事件前應力，只能比變化量。
- `mesh_1_vs_0p5mm`：1 mm 與 0.5 mm 逐事件比較。

## 表

`summary_model.csv`（每個 run）、`events_all_runs.csv`（每次事件）、`summary_experiment.csv`、`local_speed_along_fault.csv`、
`model_ringing.csv` 與 `experiment_ringing.csv`（各頻帶、各時間窗的震盪）。

## 重做

`experiment_ringing.py`（實驗，唯讀）→ `model_records.py`（讀 h5，慢；設 `TS_CACHE` 可重用）→ `compare_damping.py`（表與圖）。
要先有 `runs/TSxxxx/analysis`（`runs/analysis-scripts/make_run_notebook.py --run`）。
