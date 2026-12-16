# PMMA-RSF / Tatva 專案完整 AI 交接紀錄

編寫日期：2026-10-07，Asia/Taipei。這是研究、工程、計算資源及失敗經驗的交接文件，不是新模擬的執行授權。

**交接原則：先讀本文件，再讀實際 run 的 input / metadata / stats，最後才修改或提交。不要因為舊文件写了 current、sim-ready、passed 或 full rupture，就把它當作今天已確認的狀態。**

本文件根據本對話可見的使用者歷史、現存程式與 TOML、Git 紀錄、已保存分析紀錄、SCEC 驗證文件，以及本輪本機唯讀盤點整理。歷史對話並未包含每次 assistant 回覆、每個 dump 或每次排程輸出；無法恢復的細節必須承認未知，不可補造。為避免摘要丟失數字，附錄保留 333 個現存 TOML 的完整解析參數、171 個本機 run 的小型 metadata、21 份原始研究紀錄及 active branch 的 Git 歷史。

## 快速導覽

文件很長是刻意保留原始證據；AI 不必一次載入全文。先讀第0、19、20、22節掌握現在任務，再按問題讀研究章節，最後以附錄查精確參數與原始紀錄。附錄A不是每個run的結果報告，附錄C不是HPC即時狀態。

- [0. 最先讀：現在在哪裡、下一步是什麼](#handoff-section-0)
- [1. 使用者的研究目標、實驗對照與工作偏好](#handoff-section-1)
- [2. 證據層級與本文件閱讀方式](#handoff-section-2)
- [3. 現行幾何、材料、單位、離散與邊界](#handoff-section-3)
- [4. 程式架構與容易改錯的入口](#handoff-section-4)
- [5. 最早 Tatva/LSW notebook 時代：需求與改動歷程](#handoff-section-5)
- [6. SCEC TPV101/TPV102：驗證史與限制](#handoff-section-6)
- [7. RSF law、CZM校準與不能混淆的參數](#handoff-section-7)
- [8. RSF移入PMMA、quasi-static、GPU及TS0117–TS0127](#handoff-section-8)
- [9. GB200環境與TS0128–TS0303多輪掃描](#handoff-section-9)
- [10. 慢rupture、CZM差異與TS0304–TS0335](#handoff-section-10)
- [11. TS0336–TS0351：continuous RSF成核掃描與定量結果](#handoff-section-11)
- [12. 關鍵數值錯誤、修正版本與對歷史結果的限制](#handoff-section-12)
- [13. TS0352–TS0367：moving-block unloaded extension](#handoff-section-13)
- [14. TS0368–TS0383：短程時間/精度收斂，最新GPU campaign](#handoff-section-14)
- [15. 圖與分析：完整需求沿革及現在的語意](#handoff-section-15)
- [16. HPC操作、資料搬運與安全恢复](#handoff-section-16)
- [17. Zinfandel CPU/MPI分支與本機未提交static研究](#handoff-section-17)
- [18. 舊檔、資料庫、文獻與實驗對照在哪裡](#handoff-section-18)
- [19. 本次LSW壓力控制：實作、驗證與估時細節](#handoff-section-19)
- [20. 當前唯一提交阻礙：F1 Wallet / Slurm不一致](#handoff-section-20)
- [21. 已知失敗與診斷索引：不要再重踩](#handoff-section-21)
- [22. 下一個AI的具體接手順序](#handoff-section-22)
- [23. 仍待釐清/不得過度宣稱的研究問題](#handoff-section-23)
- [24. 本次文件工作範圍與品質檢查](#handoff-section-24)
- [Appendix A. Complete Committed Case Input Inventory](#handoff-appendix-a)
- [Appendix B. Original Research Records (Dated Evidence)](#handoff-appendix-b)
- [Appendix C. Local Run Metadata Audit](#handoff-appendix-c)
- [Appendix D. Active Branch Commit History](#handoff-appendix-d)

<a id="handoff-section-0"></a>

## 0. 最先讀：現在在哪裡、下一步是什麼

### 0.1 最新任務，不是再次 RSF 大掃描

使用者最新的模擬任務是：**恢復舊 run 0114 的 LSW 設定，只將 normal loading 改成真正的均勻 16 MPa traction/stress BC，在 F1 CPU 上用 MPI 跑；先確認實作及估時，再送正式 job。**

目前狀態：

- 設定檔、獨立 LSW entry point、MPI 元素積分、rank-zero HDF5/checkpoint、比較工具及 Slurm 腳本已實作。
- 本機 50 個 PMMA cases regression + 2 個新增 LSW tests 通過。
- F1 小網格 4-rank/serial 一致性通過；MPI checkpoint/resume 的 10 個比較陣列完全一致。
- F1 正式 1 mm Tri3 網格的 serial 短計時完成；以 1 rank、8 threads 推估完整 normal+shear 約 **9.28 小時**，不是完整 MPI 實測。
- F1 7 ranks x 8 threads 啟動失敗是 CPU package 綁定問題，不是模擬數值失敗。已改為測 8x7、14x4、28x2，但補測尚未排入。
- **正式 production 沒有提交成功，沒有新的正式 job ID，TS0384 尚未保留/使用。** 下一個可用 ID 必須重查，不能假定永遠是 TS0384。
- 阻礙是 F1 帳務查詢與 Slurm 提交檢查結果不一致，詳見第 20 節。不要再次告訴使用者「確定是沒錢，請儲值」。
- 本次使用者只要求完整交接文件；不要因為讀到舊「直接送 job」就於本次交接工作自行重送、取消或刪 dump。

### 0.2 原始 research 主線尚未完成

RSF 主線想得到乾淨、由 loading end 向 leading edge、停止 actuator 後仍由儲存能量維持的完整高速 rupture。目前**不能宣稱找到已驗證的最終解**。

- 舊 LSW 0114 是使用者喜歡的行為參考，不代表其自訂尾端 creep law 已獲得充分文獻支持。
- TS0271、TS0278 在早期掃描中外觀較合意，但其 loading-stop、front 定義與後續外功需另外檢驗。
- TS0319 有約 220 m/s 的使用者觀察，但大量剪力外功在首次 loading-end 500 mm/s 事件之後才輸入。
- TS0320–TS0335 的約 2600 m/s 前緣，伴隨人工 prestress/state handoff，不能直接用來宣稱自然 supershear。
- TS0336–TS0351、TS0352–TS0367 都未證明乾淨完整的自持高速破裂。
- TS0368–TS0383 是已提交的短程 dt/precision 收斂診斷；最後可確認 submission 為 job **457463**。本輪沒有查它的最終結果；原本 10/1 截止時間已經過去，不能再當成未來 deadline。

### 0.3 版本與路徑陷阱

| 用途 | 路徑/版本 | 注意 |
| --- | --- | --- |
| 使用者指定文件、舊本機主資料夾 | `/Volumes/Gauss-T7/tatva` | checkout 是 `zinfandel-ts0126`、`c309f21`；不是最新 RSF sweep/LSW MPI source |
| 本交接文件 | `/Volumes/Gauss-T7/tatva/docs/ForAgent.md` | 原檔空白，本次填寫；保留在使用者指定位置 |
| 最新開發工作樹 | `/Users/b09501028/.codex/worktrees/rsf-loading-rate-sweep-0919/tatva` | branch `codex/lsw0114-stress-mpi`，HEAD `36fb3a7` |
| 最近 main 的 remote-tracking ref | `origin/main` | 本輪本機 ref 為 `7b210060a597de49182695a1d013320559f4dc20`；沒有假稱重新 fetch 遠端最新 |
| 本機名叫 main 的 branch | `main` | 本輪仍停在 `d82bbc2`；**名稱 main 不等於最新** |
| 此聊天 app 原始 cwd | `/Users/b09501028/.codex/worktrees/f3bf/tatva` | 舊 `codex/ts0118-tuning`，不要在此誤改新的 sweep |
| F1 一般分析 checkout | `/work1/gauss112/tatva` | 後處理及已搬到 F1 的 run；不要以舊本機 checkout 覆蓋 |
| F1 本次 LSW MPI 獨立 checkout | `/work1/gauss112/PMMA-LSW-MPI` | 已同步 `36fb3a7`，detached worktree；不干擾一般 RSF 分析環境 |
| NANO4 主 checkout | `/work/gauss112/tatva` | GPU 計算，主要 runs 根目錄；上線後重新確認 git SHA |
| Git origin | `git@github.com:Gauss963/PMMA-RSF.git` | 目前 project repository |
| Git upstream | `https://github.com/smec-ethz/tatva.git` | 核心上游；不要無測試直接覆蓋本地 friction/PMMA |

最新 LSW branch 尚未 merge main。過去使用者曾要求最終 merge main、精簡完整 commits；目前不可把「已 push branch」誤說成「已 merge」。

<a id="handoff-section-1"></a>

## 1. 使用者的研究目標、實驗對照與工作偏好

### 1.1 真正要解的物理問題

實驗是 PMMA 雙塊體 fault，使用者要研究 rupture、近斷層 shear stress fluctuation、永久 stress drop、破裂速度、cohesive zone 與能量分配。摩擦 law 不是論文主要創新，因此不希望靠拼湊 constitutive equation 才得到理想的破裂外觀。

想要的現象是：

1. 由 loading end（原始 `y=0`）成核，向 `+y` 传播。
2. 前面可以有合理的成核/加速段，中段形成乾淨的穩定 front。
3. 不要 leading edge（`y=500`）獨立成核後反向 rupture，也不要前進 front 中途停住再被 actuator 推走。
4. 最終整個有效 fault 都要滑動，不能靠尾段完全鎖住來「抑制反向破裂」。
5. rupture 發展時 shear displacement ramp 至少應接近結束，最好 actuator 已停止，避免持續輸入顯著外功。
6. 希望有足夠的彈性儲能支持 autonomous rupture，但動能不要因過量位移/衝擊任意放大。
7. 必須能以文獻、SCEC 驗證、數值收斂與可重現輸出回應投稿質疑。

### 1.2 實驗與幾何用語

- `loading end` 是原始 fault 的 `y=0`。
- `leading edge` 是原始 fault 的 `y=500 mm`。
- moving block 外側施加剪力的 named boundary 叫 **`moving-block-right`**，實際是底邊 `y=0`，沿 **+y** 推。不要從英文 right 猜成 `x=200` 的 fault 面。
- 使用者曾多次糾正錯誤的 shear displacement 邊界：**只是把原本施力的那一個面，換成同方向指定位移；不是在 interface 上，也不是 moving-block-back 上指定位移。**
- `moving-block-back` 是 normal-loading 面，原矩形的 `x=0`，normal 向 +x。
- 真實實驗曾在尾端放 plastic wrap，讓尾端比較容易 creep 並釋放局部 stress concentration。這是邊界/接觸物理動機，不是自動授權任意創造 creep law。
- 容許 geometric chamfer、系統彈性等有實體意義的修改，但每個新物理介入要能與控制組區分。

### 1.3 工作與資源偏好

- 用繁體中文說明，對核心物理及失敗原因要具體，不要只說「調參看看」。
- 使用者不喜歡反覆排很久後立刻 fail；預先測試依賴、GPU/CPU 架構、checkpoint、輸出與 queue 規則。
- 大量 sweep 在 GB200-r1 用 **剛好 16 組，1 GPU 1 run，彼此獨立，無 MPI**。不要第 17 組混入同一次 16-GPU 正式 sweep。
- PMMA LSW/F1 的 MPI 是另外一個明確授權的任務，不可拿「GB200 不要 MPI」誤套到它。
- GPU 只跑模擬和輕量統計，不畫動畫、不存動畫 PNG。使用者會搬 dump 到 F1，再要求畫全套圖。
- 使用者說「所有圖，動畫不要、動畫 frame 也不要」時，要跑完整分析套件，不是只重畫 μ map。
- 單一不適用/失敗分析應留下原因，繼續其他分析；不能把例外吞掉後說全部成功，也不要動不動重跑整個 job。
- 圖現在要期刊風格，不是早期 PPT/slide 風格；PNG/PDF 通常兩者都要；尤其 PDF 是重要交付。
- CSV/JSON 等分析資料原則上放 `stats/`。現有一部分舊分析仍輸出到 `Plot/`，不要假稱已全部搬好。
- 曾接受 800 GB–1 TB、1.2 TB、後來 1.4 TB dump 預算；**每次必須辨識是單 run 還是 16 組合計**。近期16組掃描1.4TB是合計。
- 不要以大量抽樣悄悄犧牲時間解析度來解 RAM 問題；優先 stream、分塊、暫存、分離 bulk/interface cadence。
- 自動命名正式新 run 為 `TS0117` 起的 `TS####`，沒有描述後綴；早期 `TS0017`/`TS00126` 是使用者後來修正的命名/輸入筆誤。
- 舊檔清理只對當次明確授權的目標；不能把過去「檔案已搬走可刪」當永久刪除授權。
- 保留使用者未提交工作。本輪發現 `statics/` 是未追蹤的近期工作，不得覆蓋/清除。

<a id="handoff-section-2"></a>

## 2. 證據層級與本文件閱讀方式

依可信來源排序：實跑 `input/case.toml` / `resolved_case.json` / HDF5 attrs / integer steps > run-specific stats與log >對應Git source>帶日期研究文件>使用者肉眼描述>未執行計畫。

「完成」至少分四種：Slurm COMPLETED、simulation status complete、analysis complete、物理結果符合需求。四者不等价。

附錄內容：

- **A：333 份 TOML 完整參數清單**。每組列完整 dotted-key baseline，其他 case 列相對該 baseline 的所有變動，包含輸出和非物理欄位。可重建所有解析值，沒有只挑幾個變數。
- **B：21 份原始研究文件全文**，保留當時計算、測試和規劃，供比對；舊 pending 不代表現在 pending。
- **C：171 個本機 TS0117–TS0287 run 的 status、job/時間、主要 summary、actual-input hash 及與最新對應 source case 的差異**。只讀小檔；沒有掃 TB 級 HDF5。匹配的 actual-input 解析欄位均與 active source case 一致。
- **D：Git commit 時序**，讓下一位能定位實作修正，不把不同版本混算。

本輪沒有重新測量過去每組 rupture、重跑 SCEC、或上線刷新每個 HPC job 的最終狀態。因此舊結果以來源日期與可確認範圍呈現。

<a id="handoff-section-3"></a>

## 3. 現行幾何、材料、單位、離散與邊界

### 3.1 未倒角、未延長的基本幾何

| 物件 | x [mm] | y [mm] | 尺寸 |
| --- | --- | --- | --- |
| Moving block | 0–200 | 0–500 | 200 x 500 mm |
| Stationary block | 200–345 | 0–550 | 145 x 550 mm |
| Fault | 200 | 0–500 | 長 500 mm |
| Normal-loading face | 0 | 0–500 | moving-block-back |
| Shear-loading face | 0–200 | 0 | moving-block-right，指定 +y 位移 |
| Stationary far normal constraint | 345 | 0–550 | stationary-block-front，ux=0 |
| Stationary stop face | 200–345 | 550 | stationary-block-left，uy=0 |

2D plane strain，兩個 block 的 contact nodes 不合併，成對施加接觸；與後述 `statics/` bonded calculation 不同。

材料：E=7662 MPa，ν=0.2，ρ=1.148e-9 tonne/mm³；G=3192.5 MPa，約 Cs=1668 m/s、CR=1520 m/s、Cp=2723 m/s。精確值應由 `material_wave_speeds` 根據當 run 材料算，不從截圖標籤抄。500 mm 的 shear-wave transit 約0.300 ms。

單位基本上為 mm、s、MPa。速度輸入多為 mm/s，圖上的 rupture speed 常為 m/s；mm/ms 數值上等於 m/s。`500 mm/s` 是 0.5 m/s 的局部 slip rate，絕不是500m/s front speed。CZM helper 多採 SI Pa/m/J m^-2，轉換時特別注意1000倍差異。

2D energy/reaction 為 unit out-of-plane thickness 的量。N mm 轉 J 為1e-3；要與50mm厚實驗總能量比較需乘厚度，不能將 per-thickness energy 當整體J。

### 3.2 小變形與幾何非線性

目前 bulk 使用 `eps=0.5*(grad_u+grad_u.T)`、線彈性 isotropic stress，固定 reference mesh/operator。不是 updated-Lagrangian 或 finite-strain 幾何非線性。接觸/摩擦非線性存在，但不能因此稱開了 geometric nonlinearity。

使用者曾提出 geometric nonlinearity 能否減少端部集中；那是提案，不是已完成實驗。幾何非線性不保證降低 stress concentration，也不是 fully dynamics 的禁止選項；如要測需另外定義 strain measure、接觸法線更新及驗證，不可只換圖上的變形座標。

### 3.3 元素、dt 與 frame

- 舊0114復原採1mm Tri3；現代RSF production主線採0.5mm Q4，約1,443,584 displacement DOFs。
- Q4是四節點雙線性四邊形，不是二階元素。使用者早期問過二階元素，現有PMMA模型未因此改成高階接觸/二階元素；不可將四邊形與二階混淆。
- 本輪active Tatva core 的 `tatva/element/base.py` 確實有Line3、Tri6、Quad8，亦有Line2、Tri3、Quad4、Tetrahedron4、Hexahedron8。因此不能說「Tatva完全沒有二階元素」；但PMMA structured mesh、lumped mass、boundary/contact matching及high-order接觸驗證並未隨之完成，不能僅改element class就稱可直接升級。
- Q4是否更精準應依同DOF/成本收斂比較，不是形狀本身保證。
- lumped mass explicit leapfrog/half-step velocity；normal penalty與摩擦投影限制dt。
- stability檢查包括 `dt_bulk` 與 `dt_contact`，取較小值。`time_step_override` 超過assembled limit會拒絕，不可繞過。
- 常用contact penalty由E/h決定；LSW復原明確kn=76620、kt=7662。
- `operator_batch_size`改積分工作分塊，不是減少元素或物理降階；數值roundoff與平行reduction順序仍需一致性測試。
- 指定frames是目標，actual cadence由整數integration steps、可用steps、phase端點、omit-initial、rounded interval決定。不能用requested frames當真實時間格點。
- 正確時間優先 `integer_step * dt`。float32長時間反覆加dt會產生running-time偏差；高頻診斷後來明確用整數steps。
- 常用normal40ms/ramp20ms。shear是另外phase，time plots要明確absolute、shear-relative、local-tip-relative。
- dump bulk frame與高頻interface frame已分離。增加interface cadence不等於增加integrator解析度，dt變小也不代表dump自動變密。
- 後期發現局部 `V*dt/Dc`大到0.61–2.90，CFL穩定不等於constitutive/time accuracy，這正是TS0368收斂測試動機。

<a id="handoff-section-4"></a>

## 4. 程式架構與容易改錯的入口

| 模組/腳本 | 功能與注意 |
| --- | --- |
| `scripts/run_case.py` | 現代RSF TOML入口；preflight/run-dir/resume/walltime；不要用舊notebook helper啟動新sweep |
| `tatva/pmma/config.py` | dataclasses、TOML解析、輸入驗證；舊未寫normal mode的TOML預設displacement以保留歷史 |
| `tatva/pmma/model.py` | standalone幾何、材料、friction/loading model，不再依賴Akantu輸入 |
| `tatva/pmma/profiles.py` | 三段a/b/Dc/f0、half-cosine、零transition step、steady calibration |
| `tatva/pmma/estimate.py` | DOF、steps、bulk/interface/probe raw容量預估 |
| `tatva/pmma/runner.py` | 建config/model、atomic run ID、storage gate、snapshot、signal/checkpoint/status |
| `tatva/pmma/dynamics.py` | mesh、BC、contact、LSW/RSF、explicit、HDF5/checkpoint；仍很大，不能假稱已完全拆乾淨 |
| `tatva/pmma/integration_probes.py` | every-step loading-end資料、bounded host buffer、resume valid row |
| `tatva/pmma/plotting.py` | 共用期刊風格 |
| `tatva/friction.py` | LSW、VWS、SCEC regularized RSF、ageing與log-speed implicit solve |
| `tatva/pmma/lsw.py` | 新LSW專用input轉RunConfig，不經RSF calibration |
| `tatva/pmma/mpi.py` | 本次F1 element partition + packed allreduce；不是完整GPU domain decomposition |
| `scripts/run_lsw_case.py` | 本次LSW壓力控制entry point，獨立於RSF case loader |
| `scripts/compare_lsw_mpi.py` | mesh/time/10個arrays一致性與resume比較 |
| `CohesiveZoneModel/` | Xc、Gamma、LSW/RSF對應、理論near-tip stress；使用者要求要commit的有效研究code |
| `scripts/postprocess_velocity_weakening_run.py` | 單run全套基本+擴充後處理；不自動畫動畫 |
| `scripts/run_velocity_weakening_analysis_suite.py` | 延續0114的stress-slip、profile、near-fault、permanentdrop等 |
| `scripts/analysis_orchestration.py` | per-task error/status與missing-only，不讓一張不適用圖殺整批 |
| `scripts/generate_*_cases.py` | deterministic 16-case generator；先用 `--check`，不要手改16個再忘generator |
| `scripts/analyze_rsf_*_sweep.py` | 各次sweep專用定量metrics，不等於一般plotter |

現行run layout：`runs/TS####/input/{case.toml,resolved_case.json,command.txt,...}`、`data/simulation.h5`、`stats/`、`logs/`、`Plot/`、`status.json`、未完成時`checkpoint.npz`。

`status=checkpointed`不是complete；checkpoint要和HDF5一起保留。resume會比對input、dt、steps、frames等；不能拿不同dt或網格繼續舊dump。完成run通常刪checkpoint；重啟時不能只拿最後一frame displacement，因為還需要half-step velocity、theta、plastic/cumulative slip、latch flags和寫入index。

<a id="handoff-section-5"></a>

## 5. 最早 Tatva/LSW notebook 時代：需求與改動歷程

這一節主要根據本對話的使用者紀錄；早期每次assistant實作及run summary並非全可見。未在本輪找到原始數值證據的項目，不給臆測的最終值或原因。

### 5.1 Akantu轉Tatva、loading schedule與notebook同步

- 起初normal20ms ramp、40ms附近shear突然跳變再ramp，使用者要放慢。
- 要求normal phase尾段兩階段shear：先在normal-phase fraction0.75–0.99 ramp到tau_k，再從shear phase開始以指定時間ramp到tau_s。
- `tau_k_start_fraction`、`tau_k_full_fraction`是**時間排程fraction**，不是空間μs profile。曾設1.0/0.8導致前後順序反轉，要區分這類驗證錯誤。
- `shear_tau_k`與`shear_tau_s`是load target，和摩擦μk/μs不一樣。
- 需要同時更新 `velocity_weakening_workbench.ipynb`、`velocity_weakening_3d_hpc_preset.ipynb`，後來另有`-temp.ipynb`、`-Disp.ipynb`。
- 曾請確認/移除obsolete `shear_scale=2.5`；新TOML流程不應重引入舊死參數。
- run resolver曾把suffix當完整資料夾名，出現找不到`.../runs/lonormal40ms-...`；重新接舊notebook須確認RUN_NUMBER、RUN_SUFFIX、RUN_NAME precedence，不靠相似文字猜路徑。

### 5.2 空間μs與law驗證

- 最初μs由loading end的100%線性到leading end的90%，要求每run可調end fraction。
- 後來start/end都能調，例如0.8→0.9；預設都是1.0。
- run0064設定0.8×0.8應在起點得到0.64，contact_mu_disp卻顯示0.8；此類畫圖必須用**實際profile**，不從scalar μs畫假均勻值。使用者說四格y位置先不動。
- 使用者要求整理變更commit/push。
- `μs=0.8,start_fraction=0.7`使minimumμs=0.56，小於μk=0.6，確實觸發law validation。這不是「同時跑兩本notebook」導致的race，也不能刪驗證硬跑成反向weakening law。

### 5.3 normal與shear的力/位移控制

- 原normal是指定stress，後來加flag切normal-displacement，校準基準位移約0.691620986687549mm。
- 這只是對nominal16MPa的估值；old0116最終avg interface normal stress約19.54MPa，不能認為位移控制恰等於16MPa stress BC。
- 後續從run0080檢視力控制rupture，準備0081位移控制。
- 0081–0093歷次錯誤、位移變大卻無改變、邊界位置混淆；使用者明確要求**moving-block-right原施力面改成same-direction prescribed displacement**。
- 0097部分破裂及normal phase滑移；0098–0104在最低可完整破裂位移附近逐步調：2.15、2.10、2.08、2.02、2.01mm等。
- 0101附近採3ms ramp/10ms shear、7ms hold，half-cosine或smoothstep減輕速度突變；使用者接受約10–11小時計算。
- 1mm以下動畫OOM與skip_animation=False但triptych缺失是後處理問題，不可混為摩擦solver失敗。

### 5.4 LSW尾端、成核區與0114參考

- 0104观察leading edge反向前緣、疑似supershear；提出尾30mm μs降低到0.9倍並平滑接合，類比plastic wrap。
- 0105 profile怪，0106刻意空間分布太人工、仍有tail nucleus；使用者要求更乾淨μprofile、loading-end起裂。
- 0107–0109調末端tangential stiffness taper/幅度、μs小幅gradient（曾8%），仍無效；考慮末40mm creep。
- 使用者拒絕「3ms成核但10ms ramp還在推」這種外功補充；至少靠近ramp終點成核。
- 0110尾450–500mm像沒滑，0111尾段減速/未全破；希望乾淨front到y500。
- 0112、0113、0114使用者說物理參數相同，主要改frame/output；0114觀察乾淨rupture，成為長期圖與機制參考。
- 0115本想partial arrest near430mm、降低shear disp，結果看來full rupture，之後又發現reverse rupture；因此要求恢复0114。
- 曾想normal16→22MPa、μk0.45→0.6；後來明確決定沿用μk=0.45、normal回約16MPa。
- 0116 notebook是後續RSF轉換採用的loading/reference來源。**old numeric0116與後續rsf_0116 TOML不是同一摩擦模型，更不等於TS0116正式run。**

目前可重建的0114 LSW有效參數（由archived0116summary + notebook明確restore註記交叉確認）：

| 參數 | 值 |
| --- | --- |
| μs / μk | 0.8 / 0.45 |
| middle LSW Dc | 0.00629795mm |
| loading-end nucleation length / end Dc | 120mm / 0.315mm |
| tail creep plateau / transition | 10mm / 10mm |
| tail μs / μk / relaxation time | 0.8 / 0.45 / 5e-5s |
| normal phase/ramp | 40/20ms，全程undamped explicit |
| old normal BC | displacement約0.691620986687549mm |
| shear | 0→1.76mm，10ms half-cosine |
| shear observation | 30ms，含20ms hold；舊run名字`hold1ms`不可靠 |
| loading stop | y0–440內first local Dc crossing，沒有新500mm/s條件 |
| mesh/dt | 1mm Tri3，1.2492928633545953e-8s |
| saved frames | 4800normal+95000shear=99800；omit initial |

原0114資料夾名稱含`...nucleation120-dc0p315-eventstopy440-creep10-transition10-mus0p8-muk0p45-relax0p05ms-mesh1mm`。本輪archive內未找到0114自身summary/dump完整副本，因此不要聲稱直接從0114 HDF5重新驗證全部設定。

### 5.5 為何最終放棄自訂creep/Prakash-Clifton

使用者不是要研究creep本身，而是不要reverse rupture，並減少論文摩擦律的辯護負擔。曾提供Kammer相關paper希望找物理可辯護方案，後來明確說**丟棄Prakash–Clifton law**、實作RSF並先做SCEC驗證，再放到PMMA。

不能將LSW tail relaxation簡單宣稱成有某篇文獻逐式背書。要分清「一般viscoplastic/regularization有文獻」和「目前這個半拼湊終端law已被驗證」；後者未被證明。最新LSW復原是有意重建歷史控制組，不是重新推銷它作為最終可投稿RSF模型。

<a id="handoff-section-6"></a>

## 6. SCEC TPV101/TPV102：驗證史與限制

### 6.1 位置、參考與基本定義

- 本機：`/Volumes/Gauss-T7/SCEC-Code-Validation/tatva-simulation`。
- F1歷史root：`/work1/gauss112/SCEC-Code-Verification/SCEC-Code-Validation/tatva-simulation`。
- 當時Tatva MPI source：`/work1/gauss112/tatva-v0.11.4-mpi`；這是历史路徑，不表示今天仍應維持多個PMMA版本。
- 主要reference必須是SCEC `User: ke`，**Chun-Yu Ke – Spectral Boundary Integral – uguca**；不要混為EQdyna (Ke)。
- 第二重點reference：SPECFEM3D `kaneko`。另外保留FaultMod、DFM、MDSBI、BI等交叉比較。
- 公開比較站：`https://strike.scec.org/cvws/cgi-bin/cvws.cgi`。下載原資料與官方GIF不得被分析符號轉換覆寫。
- TPV101 full-space；TPV102 half-space、有free surface。
- 座標與PMMA不同：SCEC x=strike、y=depth/down-dip、z=fault-normal，fault z=0。
- SCEC normal stress慣例compression positive；部分公開reference相反，僅在comparison layer標準化normal欄，不改原檔。
- Dump符合SCEC9stations、rupture contour、15s duration、0.005s output（3001samples）；`validate_scec_dump.py`檢查格式和物理invariants。

### 6.2 由粗至細與CPU/MPI問題

- 1km長模擬只證明workflow可跑，rupture過慢，不是驗證成功。
- 500m、200m前2s向UGUCA收斂；200m center到時差約+1.634ms、early contour RMS24.227ms、耗時5.22h/RSS6.82GB，仍只有hypocentral station到達，不能替代15s。
- local100m preflight記憶體不足，約15.4GiB swap；149.425m持續swap；158.537m（慣稱160m）完成15s，134019s=37.23h。
- 160m vs UGUCA全fault arrival RMS137.6ms/bias+119.5ms/max294.7ms；vsSPECFEM3D175.5/+156.0/374.6ms。這一組是略慢，不是後來MPI錯誤造成的過早。
- 160m9station median delay35.1ms(UGUCA)、40.4ms(SPECFEM3D)；waveform median normalized RMS詳附錄VALIDATION。
- 100m half-domain約49,501,773 DOFs、16,224,000Hex8，CPU需HPC。曾52/56cores、每core约18GB配額，調operator_batch_size改善效率。
- Tatva v0.11.4提供ExchangePlan；SCEC MPI採along-strike decomposition、ghost exchange。200m1→16ranks steadyoutput80.9→12.2s且數值對照通過。
- **job1015602雖COMPLETED，物理上invalid**：MPI symmetry把normal jump也倍增，應只倍增兩個tangential分量且normal gap=0；造成最多22.6778MPa人工normal變化、off-axis早0.51–0.65s。
- 修正後validator要求σn恒120MPa；3s/500m serial-vsMPI dynamic parity跨partition驗證，再重跑100m/15s。
- operator batch4096/32768在200m contour byte-identical，不能把過早arrival歸咎於「效能優化的reduction」而忽略真正normal-gap bug。
- invalid checkpoint存archive/invalid，不能resume進正確production。

### 6.3 GPU、domain sensitivity與最終說法

- 使用者接受H200單卡約3.7h、slurm5h，後來domain擴大允許6–8h。不要沿用最初「最多2h」作現在永久限制。
- TPV101/102皆完成GPU比較，使用者後續明確確認RSF驗證成功並要求移回PMMA。
- 本地`VALIDATION.md`更新於8/11，仍寫100m待做；比後來使用者確認早。它是歷史，不可用它否定後來執行，也不能拿使用者一句確認取代論文需要的最終quantitative report。
- t>10s horizontal shear stress尾部翹起促使擴大xy domain、再加graded外圍；這是finite-domain/Lysmer反射問題，與constitutive law驗證要分開。
- 原100m TPV101半域52x39x8km，expanded60x46x8；TPV102原52x27x12，expanded60x32x12。
- expanded jobs260896/260897；DOF約67.33M/70.03M。normal120MPa、shear75MPa、Dc.02m、f0.6、V0=1e-6m/s、corea.008/b.012、farfielda.016。
- VW core30x15km，transition3km；nucleus半徑3km、25MPa shear perturbation/1s。
- 不是PML或有限厚sponge；是外表面Lysmer dashpot，normalρcpA、tangentialρcsA。TPV102 y=0保留free surface。
- graded-large保持fault/stations100m，外圍最大750m、相鄰growth≤1.05、conformingHex8。TPV101x±50,y-35..50,z0..30km、22.77Melems/69.16MDOFs；TPV102x±50,y0..50,z0..30km、20.50M/62.24M。
- shear-wave外邊界roundtrip約17.3–18.5s，設計上超過15s；P-wave與Lysmer近似仍須結果驗證，不是domain一大就自動完全無反射。
- 此輪沒有找到並重算最後graded比較改進百分比；不要編數字。完整dimensions及實作來源在附錄。
- **成功TPV不能保證所有PMMA近靜止、小a、float32數值極限都正確。** 後來已找到TPV未暴露的near-sticking projection問題，詳第12節。

<a id="handoff-section-7"></a>

## 7. RSF law、CZM校準與不能混淆的參數

### 7.1 真正production law

`rate-state-regularized`採SCEC asinh regularization與Dieterich ageing：

```text
tau = a * sigma_n * asinh[ |V|/(2 V0) * exp((f0 + b ln(V0 theta / Dc))/a) ]
dtheta/dt = 1 - |V| theta / Dc
theta_ss = Dc / |V|
```

方向由contact/momentum處理，sigma_n用compression positive。ageing用constant-V exact step，數值寫成expm1等穩定形式；這保證positive theta，不保證耦合contact/acceleration在任意dt下都精準。

`rate-state-vws`是另一個保留函式（Rezakhani等VWS形）：`f=f0+a log(1+|V|/V*)+b log(1+theta/theta*)`。**它不是目前SCEC regularizedproduction law**。`reference_state=3.3e-4s`仍在TOML/兼容接口，不代表regularizedlaw用它取代Dc/V0。

分區：VW為a-b<0；VN為a=b；VS為a-b>0。VN不是μ=0，也不保證隨意自由creep；VS不是絕不滑動。f0不是所有速度/狀態的maximum friction；μk=0.45在RSF是某個steady calibration speed的目標，不是強制截斷的殘餘下限。

### 7.2 2000與200mm/s的意義

steady logarithmic範圍近似 `mu(V2)-mu(V1)=(a-b)ln(V2/V1)`。以Vinit=V0=1e-4mm/s、f0=.8、目標μ(.Vdyn)=.45：

- 舊Vdyn=2000mm/s、a=.005→b=.025819400653936703。
- 新Vdyn=200mm/s、a=.005→b=.029123527228205267。
- Vdyn是**calibration parameter**，不是實際boundary velocity、不是slip velocity cap，更不是指定rupture speed。
- 如果只改V0但不同步f0/initial state，物理曲線可能改變；若只換reference表示卻保持同曲線，不能期待它獨立調快rupture。
- 使用者說的V_stable不一定對應某個精確field。要先查是initial_steady_velocity、dynamic_calibration_velocity還是別的stable速度；不要把口語名稱硬套成solver變數。
- rupture speed由prestress、state、幾何/有限尺寸、directeffect、fracturework、loadinghistory及數值resolution共同決定，不由RSF校準速度直接決定。

### 7.3 Xc、Dc、Lc、h*和fracture energy

`CohesiveZoneModel/Lc_estimate.py`現在以quasi-staticCZM Xc=5mm為anchor、μs.8/μk.45/σn16MPa。

```text
elastic_factor = mu*(lambda+mu)/(lambda+2mu) = E/[4(1-nu^2)]
Gamma_LSW = (tau_p-tau_r)*Dc_LSW/2
Xc = (9*pi/8)*elastic_factor*Gamma/(delta_tau^2)
Dc_LSW = Xc*(16/(9*pi))*delta_tau/elastic_factor
Lc = (8/pi)*elastic_factor*Gamma/(delta_tau^2)   [half-length]
```

Xc為完整weakening-zone長度；Lc為half-length，與實體完整patch比較應用2Lc。RSF h*（RR/RA）也須核對half/full-length convention，不能把它與Xc當同一量。

RSF用constant-velocity ageing step的breakdown work校準：

```text
W = Vdyn/Vinit
I(W) = integral_0^infinity ln[1 + (W-1) exp(-q)] dq
Gamma_RSF = sigma_n * b * Dc_RSF * I(W)
Dc_RSF = Gamma_target/(sigma_n*b*I(W))
```

該script用大W漸近形式近似I。因ageing有long logarithmic tail，equalGamma的RSFDc遠小於LSWDc。5mmanchor得到Dc_RSF≈.0003765049284695767mm；TS0278Xc4.8mm對應.0003614447313307937mm；Vdyn降到200且保持該anchorGamma後Dc≈.00042852936846183833mm。

保持b*Dc只在同W的該velocity-step校準下保持Gamma，**不等於實際事件fracture energy固定**。Normal stress變動、theta演化、localV、directovershoot等都會改實際stress-slip work。

使用者曾要求Lc採所附Nature補充資料 `41467_2022_28647_MOESM1_ESM.pdf`的算法、依Kammer & McLaskey2019估理論速度、與prescribedXc比。舊LSWfigure公式與後來CZMscript的定義修正要按版本核對。不要只因CZM估接近CR就把慢front當solver一定錯，也不要把sub-RayleighCZM branch拿來硬解supershear。

參考檔位置：`/Users/b09501028/Downloads/Kammer and McLaskey - 2019 - Fracture energy estimates from large-scale laboratory earthquakes.pdf`、`.../41467_2022_28647_MOESM1_ESM.pdf`、`.../1-s2.0-S0022509613002159-main.pdf`。本輪未重新OCR全文；引用精確equation前再讀原文。

<a id="handoff-section-8"></a>

## 8. RSF移入PMMA、quasi-static、GPU及TS0117–TS0127

### 8.1 最初RSF三段設計與架構轉換

SCEC後以0116loading為底，最初構想loading30mm強VW、中間VW、leading30mmVS、10mmhalfcosine；a/b/Dc由舊μs/μk與CZM推算。後續loadingend改VN等，是有時間演進的，不能將第一版區域和後版混用。

從巨大的legacy_velocity_weakening.py拆為pmma config/model/profiles/estimate/runner/dynamics；每次run一個資料夾、TOMLentrypoint、checkpoint。Akantu基本放棄，舊Notebook/Velocity-weakening移archive。NANO4曾有tatva-mac/tatva-v0.11.4-gpu，使用者要求整合tatva一個版本、repo改PMMA-RSF，保留Tatva上游和LGPLlicense。

### 8.2 靜力/準靜力預載的探索與問題

- 目標曾是單GPU6h內完成，normal可用relaxation/quasi-static，shear前70%也曾被提出想省時間和dump。
- 粗pilot在40–50%preload間見dynamic instability；但更嚴格以累计slip/Dc看，targetmesh20%maxslip.0103mm、30%.0171mm，已超當時Dc.00630mm。
- job260651的30%preload使corner先跨stop threshold，explicit第一步就freeze；不是只要resetvelocity就好。
- 改10%preload、剩9msexplicit、同一station同时slip≥Dc與|V|≥10mm/s、區域y10–440避corner0–6mm。job260992是這個hybrid10歷史run，後搬F1做動畫。
- 使用者不希望paper要解釋不必要quasi-dynamics，後來明确要求**normal從t=0就fullyexplicit、40msphase/20msramp、undamped、state/velocity連續**。
- relaxed/hybrid是歷史控制，不是現代TS0120後可默默恢复的預設。

### 8.3 位移/停止位置coarse pilots

曾掃1.8–3.0mm、停止位置400/420/440mm、late/noearlystop、2.36–2.44mm附近閾值、loadingb .026/.028/.030、loadingDc2/4/8倍、ramp5/6/7ms等。附錄A的53個pilot TOML逐一保留，不能把pilot當正式TSrun。

TS0118周邊另測ramp22/25.5/29ms、target1.835/1.850/1.880/1.900/2.220mm、VNlength5/30mm、a=b .002/.003/.004/.005/.0258194、Xc3.5/4/5mm、7mshold、naturalno-stop、directeffect/gamma-preserving調整。

H200 one-visible-GPU268.995s、two-visible270.888s（1.007倍），第二卡閒置：當時globalJAXoperator没有跨GPUdomain decomposition；不符合使用者要求2GPU時間≤.55倍，所以保持1GPU/run。不能把「Tatva有MPI primitive」等同「PMMA自動用滿2GPU」。

### 8.4 正式TS0117–TS0127逐次變化

| Run | 主要設置/干預 | 目的/觀察；不是全部單變數 |
| --- | --- | --- |
| TS0117 | relaxednormal3ms/ramp.5ms/damping.2ms；d2.45mm/10msramp+19mshold；dt15ns；Q4h.5 | Xc5mm calibration正式run；使用者見約11ms結束、中間不乾淨；後續降dt及慢ramp |
| TS0118 | d2.22mm、29msramp、dt10ns；仍shortrelaxednormal；loadingVN30mm | coarsepilot21.208ms成核、25.051ms stop(d2.120)、25.188ms到尾，y220停1.997ms；持續loading在助推 |
| TS0119 | d回2.45mm/29ms；stop由單y440改fullcoverage | single far-edge node會獨立動，不能当正向front到達；改y.5–499全Dc+dynamic≥500mm/s |
| TS0120 | 恢復normal40/20msundampedexplicit；d2.45/29ms | 正向改善但reverse仍在；VS30mm(a.008,b.005)、transition10mm |
| TS0121 | ramp43ms；VS40mm(a.010,b.004)、tr10mm覆蓋y458附近 | 更强VS仍reverse；bulkomitstrain，維持physicalcadence |
| TS0122 | ramp57ms；leadingf0.70,a.012,b.004、plateau50/tr50mm | 低strength+强VS企圖穩定creep卸stress；仍reverse/energy長尾，且多變數 |
| TS0123 | ramp75ms；leading完全改與middleVW相同 | 拿掉VS反而更reverse，證明VS有部分抑制；1.4TB，bulk不存velocity/strain |
| TS0124 | VS30mm恢复a.008/b.005/f0.8；leadingtr100mm、loadingtr50mm | 平滑junction但仍未根治 |
| TS0125 | 只leadinga降.006、b.005（a-b+.001） | nearVN弱VS試驗，使用者說幾乎無改善 |
| TS0126 | 恢复TS0124law、movingtail倒角along20/perp5mm | geometry試驗提前；contact結束480，coverage到479，profile仍anchored500 |
| TS0127 | 跟TS0126同physics，GB200ARM試驗 | dev環境/pilot、2hlimit等資源探索；不能因此稱另一次物理tuning |

TS0120frame36000bulk/300000interface；TS0121 53379/444828；TS0122 70759/589655；TS0123–26 83200/800000。長ramp時原本保持physicalshearcadence，後16run掃描才每組除16。

<a id="handoff-section-9"></a>

## 9. GB200環境與TS0128–TS0303多輪掃描

### 9.1 ARM與排隊/launch修正

- GB200是aarch64；x86loginconda env不能直接拿去ARMcompute。使用者指定`module load miniconda3/26.1.1`、希望tatva-gb200python3.12。
- 實際後期env path `/work/gauss112/.venvs/tatva-gb200`；x86preflight可用`/home/gauss112/.conda/envs/tatva`，不要在login執行ARMbinary。
- gb200-dev歷史規則最少1GPU/最長2h；gb200-r1最少16GPU；gb200-r2最少32GPU。這是當時手冊/使用者提供的規則，未來提交前重新查，不能假定永久不變。
- 使用者先dev setup、r1正式8h，再排queue/記憶體/依赖嘗試（323147、323205等歷史job）；不需今後再重演那些舊job。
- 多次fail後改為一GPU一run、`srun --mpi=none`，不是16rank同一物理模型。
- 獨立task要`--kill-on-bad-exit=0 --wait=0`，一個完成/失敗不能讓其餘被srun默认wait清掉。
- checkpoint signal、walltime margin、disk guard、lockfile防重複、已完成跳過、failed有完整checkpoint才resume逐步完善。
- pin已驗證JAX，不要無因升最新；近期F1isolatedJAX=.9.2，而早期ARMpin需看該env/snapshot，不從本機推。
- `XLA_PYTHON_CLIENT_MEM_FRACTION=.80`保留GPU餘裕、禁用command buffer、清理混入的LD_LIBRARY_PATH；這些是已處理OOM/CUDA依賴的launch設定，不是降解析度。
- 每組16runframe target1/16是使用者澄清的需求，不是提高16倍frames。

### 9.2 全部16-case campaign索引

| Runs | Base / 掃描量 | 固定與目的 |
| --- | --- | --- |
| TS0128–0143 | TS0126；loading(a,b)從VN(.004,.004)線性到middleVW(.005,.02581940065) | 只消除loadingVN，leading不變；每組frame1/16；保留20x5倒角 |
| TS0144–0159 | TS0126；peakloadingrate multiplier1→3線性16值，Tramp=.075/m | VN/VW/VS基礎固定；Tramp75→25ms，總shear75ms；保留倒角 |
| TS0160–0175 | TS0159速度、TS0143loading=middleVW；leadingVS→VN→VW | 首8組a .008→.005,b=.005；後8組a=.005,b升到.0258194；TS0167是VN端點；保留倒角 |
| TS0176–0191 | TS0163；Tramp25→75ms線性16值 | 總shear75ms；hold50→0ms；保留倒角 |
| TS0192–0207 | TS0163；perpdepth0→8mm線性 | 正depth along20，contactto480、stop479；零depthcontrol兩維=0、完整faultstop499 |
| TS0208–0223 | TS0163，但no-chamfer、ramp75ms；normaldisp slope±10% | loading .9→1.1、leading1.1→.9；平均multiplier1 |
| TS0224–0239 | 同前；只加abs(dip)>10%到20% | 16組不重複前一輪16組，兩輪合計32；8組.8/1.2→.8875/1.1125，8組反向1.1125/.8875→1.2/.8 |
| TS0240–0255 | no-chamfer、ramp75ms；normal改stress17→32MPa | 步1MPa；normal40/20ms，其餘TS0163law |
| TS0256–0271 | TS0240改16MPa；leadingtr100→0mm | leadingplateau30mm固定；TS0271 y470直接step，不evaluatezero-lengthcosine |
| TS0272–0287 | TS0271；CZManchorXc3.6→6.6mm，步.2 | 所有zonesDc=baseDc*Xc/5；stopslip同步；TS0279是5mmcontrol |
| TS0288–0303 | TS0271；fixedXc、loadingneutral插值 | 程式generator保留；本對話没有明確整批執行成功報告，不能憑存在TOML說完成 |
| TS0304–0319 | TS0278；Vdyn200mm/s重新b/Dc固定校準Gamma；loadingrate掃描 | nominalpeak25.66→200mm/s，piecewislog；TS0309=75msanchor；exact16 |

**重要勘誤：使用者曾問前幾次sweep是不是沒有倒角。實際源碼及本輪讀取run/input證明，TS0128–TS0191繼承20x5mm倒角（抽查TS0128、0144、0163、0176），不是無倒角。TS0192是zero-depthcontrol；TS0208之後上述normal/czm/rate系列才明確移除。** 若論文比較曾把TS0163當完整500mmcontact，要修正。不能只看名為「同TS0163」卻忘它的幾何。

### 9.3 32個normaldip與stress-control轉向

normal displacement沿y：`u_n(y)=u0*[m_load+(m_lead-m_load)*y/500]`，u0=.691620986687549mm。兩端平均1只保證prescribedmean相同，不保證faultmeanσn完全同、也不保證faultσn線性。

使用者要額外normal-end圖：moving-block正常載入邊界stress distribution，加moving side距fault5mm的normalstress分布。必須看σxx（normal於fault）及source實作，不把σyy當faultnormal。

本機32dipstatus：29complete，TS0228、TS0229、TS0232failed，錯誤皆CUDA OOM載入`jit_squeeze`CUBIN。錯誤字串括號「compiled for a different GPU?」是一般提示，不足以證明真的architecture錯；主體為CUDA_ERROR_OUT_OF_MEMORY。不要把29/32當全部32成功或repeatinput補成duplicatedsweep。

使用者之後決定normal**力控制16MPa**較合意；不要overwrite已跑TS0240（17MPa）去假裝它曾16MPa。正確16MPacontrol是TS0256，TS0271是0mmtransition尾端step且外觀合意。

<a id="handoff-section-10"></a>

## 10. 慢rupture、CZM差異與TS0304–TS0335

### 10.1 μ map速度的問題先於物理解釋

使用者先看TS0278圖認為很清楚是front，要求解釋為何遠慢於CZM。必須先問量到的是tractionpeak、velocityarrival、Dc contour還是creep contour；不能因μ顏色清楚就自動等同dynamic crack tip。

早期圖fit300–500mm含VS且噪聲firstcrossings造成鋸齒甚至负斜率，後改**200mm到VS開始之前**；TS0278 stepzone是<470mm、0.5mm網格最後469.5mm。其他有transition的case要依profilemetadata排除整段非uniform/VS區，不硬套終點。

shearramp很早停止、energycurve下降，不足以證明前緣自持。要直接積分boundary reaction×prescribeddisplacement，量在明確nucleationevent之後補了多少外功。

### 10.2 TS0304–TS0319固定校準能量loadingrate掃描

同TS0278physicalbaseline，Vdyn200、b=.029123527228205267、Dc=.00042852936846183833mm。相同2.45mmtarget與halfcosine，nominalpeak25.66到200mm/s；shear每run至少75ms且nominalramp後至少30ms觀察。stop仍採fullfaultone-Dccoverage。

每run4400bulkshear、50000interfaceshear，合計約1.18TB，低於1.4TB。曾因錯誤standaloneearly-stopcontrol變17組，使用者要求刪舊重來**16組**；TS0320舊control已退休，後來同號是prestresssweep，分析時不能把舊TS0320殘留當同case。

metrics：0.05/1Dc firstarrival、firstloadingend500mm/s、stop time/disp、VW actualrates、event後shearfacework。

TS0319留存metrics（後續review時原HDF已不在F1，沒有從dump重抽）：actualstop11.012msshearrelative、d1.5007mm、shearwork3947.13modelunits、centralpeakV18544.97mm/s。**82.67%剪力外功在firstsavedloadingend500mm/s之後**，不是「邊界早停所以完全沒有推著走」。

### 10.3 TS0320–TS0335 traction-consistent prestress：做過，但不再當基準

起因：想修state與traction不相容並增加可釋放儲能，掃initialprestress Pi。

- normal0–20msramp；20–30ms加halfcosineshearprestress、interface tangentially elastic、damped；30–40mshold。
- 40ms量localtau/σn，反解SCECRSFtheta atVinit1e-4，再resetvelocity，關damping，進入ordinaryexplicitRSF。
- Pi=(tau0/σn−mu_res)/(mu_peak−mu_res)，16值.450,.475,...,.825。
- prestressdisplacement1.57958–2.04113mm，由h100/50/20/10mm equilibriumpilot extrapolation估。
- 正式dynamic再加2.45mm/19.242255ms，peak200mm/s。
- loadingend y5–25首次V≥500mm/s且有newslip即同stepfreeze，沒有coverage。
- 每run4400bulk/50000interface；16GPU/noMPI。

使用者觀察Vr約2600m/s，接近Cp且大於Cs。可能包含廣泛statehandoff/traction不平衡與驅動瞬態，而非自然成核的物理解。Large theta並非本身錯誤：TPV初始化本就用analyticinverse；問題是PMMA是否有實驗可辯護的鎖介面prestress+瞬間constitutiveswitch。不能把「tractionconsistent」当唯一正確initialize，也不可把這個campaign改頭換面稱純continuousexplicit。

後續明確移除這個handoff與normalphase額外prestress，改TS0336系列。

<a id="handoff-section-11"></a>

## 11. TS0336–TS0351：continuous RSF成核掃描與定量結果

16組=4個a(.0025,.005,.010,.020)×4ramp(75,50,30,19.242255ms)，按row-major順序。b-a=.024123527228205267固定、bDc固定，leading30mm弱VS不動；無倒角、h.5/dt10ns、float32。

normal16MPa40/20msfullyundamped，RSF自t0持續ageing，theta0=Dc/Vinit；沒有state reset、tangentialstickhandoff或prestress。shear95ms。first y5–25 local500mm/s+slip1e-12即freeze。bulk2normal+4400shear；interface1000normal+100000shear(~.95us)。

TS0343是a=.005/ramp19.242255的TS0319stop-control，但output/觀察長度亦不同。

**2026-09-26研究結論：16組沒有一組展示所需乾淨完整自持高速rupture。**

- 全部state_reinitialized=false，phaseboundary logtheta最大變化1.85e-6，排除那次人工handoff。
- 全部測得poststop SHEAR work=0；normaltraction仍能做功。
- 200≤y<470沒有savedstation到500mm/s；centralpeak315–450mm/s，是sliprate，不是Vr。
- 即使用100mm/sfrontfit，arrival不單調，R²最高約.143；Dccontour R².004–.584，部分斜率負，不能當反向rupture證據。
- TS0336centralmediannewslip11.981um最大，但1Dcfit14m/s、R².584，只是slow evolution，不是validatedsteadyfront。
- stopdisp大多.3376–.7540mm；完整16組表在附錄原文，不省略。
- TS0343stop4.912ms、d.3731mm、work484.13、centralpeak409.12mm/s；對TS0319只拿到12.27%work、24.86%disp。
- normalphase局部maxslip約1.6–2.4um，centralmedian近0，無saved500事件；黑μbackground不能當normalphase rupture。
- 五case沒有saved500crossing但latch已觸發，因stop每10ns判、高頻output每.95us；可有unsaved單步spike，不代表stopcode必錯。
- TS0347觸發時只有單點500，幾frame內最多4points；TS0350localburst約4.98m/s未成centralfront。firstsinglepointthreshold不是成熟nucleus的validatedcriterion。
- poststoppeakkinetic / stop totalelastic+interface僅.142–.173%，但normalenergy大。TS0343以normalend以後incrementalstored作denominator約2.82%；不要拿不同denominator比較「動能很小」。

同時發現near-stickingimplicitresidual/μ輸出錯誤，下一節。

<a id="handoff-section-12"></a>

## 12. 關鍵數值錯誤、修正版本與對歷史結果的限制

### 12.1 線性速度二分無法解析幾乎黏住的RSF

原projection在[0,Vfree]用64次linear-speedbisection解 `V+A*tau(V,theta)=Vfree`。Nearsticking真root可比Vfree/2^65小數百orders，返回midpointvelocity近零但tau/μ錯。

製造解：σn16MPa、f0.8、V0=1e-4mm/s、theta=Dc/V0、A69.68641115、Vfree=A*16*.1，真μ=.1。舊64iter回μ：a.0025→.722174，a.005→.644349，a.010→.488698，a.020→.177396；V≈3.022e-18mm/s。

float64但仍linear64iter也不能解bracketingresolution問題。這與TS0336background按a呈.72/.64/.49/.17吻合。若map將μ<.6塗黑，看起來就像「已弱化/已破裂」，其實可能幾乎靜止。

修正commit **affcca3**：log-speedbisection、在logspace算strength，即使Vunderflow仍保留finiteτ。tests涵蓋manydecadesroots、residual、opencontact、SCECscale。這不是換摩擦law，也不是新完整TPV101/102validation。

velocity更新走momentumcorrection，因此確立的是implicitresidual/diagnosticconsistency錯誤；不要武斷說所有arrest都由此造成或只改μmap就修好了物理。

### 12.2 signedtraction被underflow誤歸零

logsolve後另發現diagnostic `strength*sign(corrected_velocity)`，當Vunderflow0時finite resistingtraction被抹掉。μ仍finite，而friction_strength/avgτ為0。不能從unsignedμ任意重建舊signedtraction並覆寫HDF。

TS0368前修正：用free-relative-velocity方向，而非projected-V sign。actualprojection不變；這是signed輸出修正，需要regression。TS0352–0367歷史dump未被改寫。

### 12.3 theta float32 ageing丟dt

基準theta=Dc/Vinit≈4.2852936846s，float32spacing≈4.77e-7s，10nsincrement可能完全roundback。理想40msaging對statefriction約.000271，不足證明它解釋巨大rupture差，但dt再小不能消掉這precisionfloor。

TS0368起 `rsf_state_dtype=float64`、theta/ageingdouble；bulkFEM/displacement/velocity/projection仍float32，strengthevaluationtheta cast bulkdtype。不是整個simulation全float64。Runner必須啟用JAXx64支援此state選項，不能只看shellJAX_ENABLE_X64=0就下結論沒生效。

### 12.4 時間及CUDArestart對照

- exactintegerstep定time，saved高頻不採float32累加clock。
- CPUrestart可bitwise；GPUscatter/reduction允許field-specific浮點tolerance，不把小roundoff當physicsfailure。
- cancellation敏感的signedmeantau用normalcontactstress作absolute scale；不能用接近0的均值當relative denominator。
- stopflag/actuatordisp等control狀態仍要求exact；不是把所有差異統一放寬掩飾錯誤。
- 保持scientificcriteria與softwaretolerance區分；validationpass不等於spatial/timeconvergence。

<a id="handoff-section-13"></a>

## 13. TS0352–TS0367：moving-block unloaded extension

### 13.1 使用者假說與設計

使用者認為可釋放的彈性能不足，想用向-y延伸movingblock模擬液壓系統compliance/energyreservoir；先要求docs示意圖確認，再授權0–30mm，16case，僅掃Lext，不同時掃E。

TS0352–0367對應Lext=0,2,...,30mm，baseTS0343continuousRSF。movingx0–200、y−Lext..500；stationary不變。fault仍x200,y0–500，profileanchoredoriginalcoordinates。extension **沒有normaltraction、沒有contactpairs**，不是把fault一路延長再設μ0。+y位移施於新bottom y−Lext。Lext>0時原y0成internal自由section，不再直接Dirichlet。

normalweights/contactquadrature在y0保持原半segment；不能用fullfaceweights再nodalmask，否則帶入負y段半權重。Extension必須對齊meshcell。

baranalogy單位厚度 `kext=EA/Lext`、`deltaext=F Lext/(EA)`、`Uext=F²Lext/(2EA)`。30mm、E7662、A200、F1723.738約k51080N/mm、δ.03375mm、U29.08modelunits；是舊TS0343shearincrementalstored160.27的約18%，不是全部normalstored的18%。實際2Dforce會隨length/stop改，fixeddispprotocol不保證length增加就一定有更多usableenergy。

同時所有newcases採logspeedsolver，故**TS0352才是數值修正後Lext0control**，不能只用TS0343對比後15組。

### 13.2 輸出、效能与量測

不改40msnormal、95msshear、2.45/19.242255nominalramp、first500rule、a/b/Dc、h.5/dt10ns。DOFs從1.4436M到1.4917M約+3.3%；raw總dump約1.283TB，單run78.91–81.45GB。每run2+4400bulk、1000+100000interface。

17columnhistory新增extensionelasticenergy、normalforceweightedloadingcoordinate、normalexternalforce，用以分開normalwork與shearwork。normal_displacementmode這欄force不作反力診斷；此sweep是stressmode。

每GPUproduction前有小meshbackendcheck，測載入/contactextent、近靜止strength、stop及energy；無動畫。10mincheckpoint、15hrunner/16hslurm、50GBreserve/25GBdiskguard。

### 13.3 結果：有局部幫助，仍不合格

2026-09-29從F1review，standardallplotsjob1102579（32CPU/4concurrentruns）、boundedreview1102618（4CPU）。當時allplots仍跑，不在本文件假稱今天已完整完成。review output `/work1/gauss112/tatva/reviews/TS0352_TS0367/{Plot,stats}`。

- 全16poststopshearwork0，仍有slow evolution，證明「只有持續推動才會慢rupture」不成立。
- TS0352centralmediannewslip.365um；TS0366(28mm)23.694um最大，但不是最佳已驗證物理解。
- central200–<470只有TS0360/0366各一savedstation到500mm/s，其餘0；沒有足夠coveragefitdynamicfront。
- TS0366與loadingend相連的「曾peak≥500」空間區域最遠152mm；只是spatialpeakset，不是timecoherentfront。
- TS0366leadingregion≥Dc僅49.2%，每case y500有效未滑；不是只有一個約束端點的問題。
- 正extension1Dccontours約5.9–24.7m/s、品質不同，是weakeningcontour，非確證dynamictip。
- Lext0stopdisp.4045mm，正extension約.645–.8448；shearwork542.72→約1074–1568。相同nominalramp不代表相同prestress/stopevent。
- Lext0normalmaxslip1.975um，正extension近0，因原y0約束條件變了；extension效果不只是多一段彈性能。
- TS0366Uext(stop)106.75、最大釋放40.02、totalstored最大下降246.93、整段poststopnormalwork+179.83；各extrema未同時，**不可直接相加假裝energybalance**。
- 正extensionglobalpeaksliprate26–124m/s集中y0–1mm，savedmaxVdt/Dc.61–2.90，10/15大於1；不是frontspeed，也不直接證明solverunstable，而是需精度驗證。
- 6/28mmpeak局部normalcompression約150/147MPa，相對external16MPa極高，需contactedgegap/mesh診斷。
- 16run完整energy/stop/median/front表保留附錄原文。

下一步不是盲目加長Lext，也不是挑28mm最大peak當成功；先做numericalrefinement、接觸角點與stopgeneratedwave診斷。

<a id="handoff-section-14"></a>

## 14. TS0368–TS0383：短程時間/精度收斂，最新GPU campaign

### 14.1 規劃與實作的差異

先前提議只在stop前後eventwindow存每step，正式實作改成**整段12ms shear**都存y0–30mm的61個節點。原因是Lext0有較晚的peak，不能只靠firststop附近buffer。

| Runs | Lext [mm] | dt [ns]，依run順序 |
| --- | --- | --- |
| TS0368–0371 | 0 | 10,5,2.5,1.25 |
| TS0372–0375 | 6 | 10,5,2.5,1.25 |
| TS0376–0379 | 28 | 10,5,2.5,1.25 |
| TS0380–0383 | 30 | 10,5,2.5,1.25 |

物理law、h=.5、normal40/20ms、sigma16MPa、nominalshear2.45mm/19.242255ms、first500/same slipguard完全不變。只把shear觀察窗口縮為12ms。**觀察12ms不准把19.242ms ramp壓縮成12ms**，已加prefix schedule regression。

採commoncorrections：signedfreevelocitydirection、thetafloat64、integerstepclock。全16從t0重算，不跨dt用舊checkpoint。

### 14.2 為何12ms、哪些波形要比較

F1補充診斷selected Lext0/6/28/30 savedglobalpeak在shearrelative7.57158/7.28753/7.70838/7.33978ms。正extensionpeak在actuatorstop後10.45/19.00/21.85us，Lext0peak晚2.44532ms。這促使檢查stopgeneratedunloadingwave與尖角stress，**時間接近不是causality已證明**。

比較時保留兩種時間對齊：absolute sheartime和relative stop；只eventalign可能掩蓋nucleationtiming不收斂。fixedpatch y0–1、5–25、30–150mm比較slipintegral、impulse、pulsewidth、state、matchedtimeenergy/work，不只比較每run最大那個node。

建議acceptancetarget是finesttwodt integratedslip/work/energy約5%、stoptime/disp約1%，且隨refinement有趨勢；這是研究判準，不是普遍常數。峰值若不收斂但patchintegral收斂，需辨識corner singularity，不把無限變高pointpeak當真實Vr。

### 14.3 資料格式

- bulk8normal+100shear，只存stress/displacement。
- fullinterface1000normal+120001shear，約≤.1us。
- `integration_probes/values`：每step、61stations、8float32channels（sliprate、totalcumslip、signedplasticslip、μ、signedfrictiontraction、normaloverlap、normaltraction、actualpostconstraintrelativevelocity）。精確順序讀`columns`，不要靠memory硬編index。
- `integration_probes/state`：float64theta。
- `integration_probes/history`：17energy/loading/reactionchannels，每shearstep。
- row i對應shearstep i+1，absolute=(normalsteps+i+1)*dt；velocity是postprojectionhalf-step，displacement/state fullstep，不能忽略staggering。
- capacity預配置，**只讀saved_steps之前有效rows**。中斷時後方零值不是物理資料。
- hostbuffer4096rows，checkpoint前flush，resume驗dtype/coords/dims/indices，可覆寫checkpoint後未承認的rows。
- 全16raw約.265805TB，單run8.30–29.43GB；加metadata/checkpoint仍應檢查space，不能當strictfilesystemupperbound。
- stats perrun `rsf_convergence_metrics.json`，campaign `stats/TS0368_TS0383_convergence_summary.json`。

### 14.4 真正提交紀錄與不要重複的錯誤

- pilots454886/454895因GPUrestartcomparison太嚴提前fail，未進fullmesh timing；修fieldscale，不改物理解。
- heldproduction454903因dependencyfail取消，沒有第二批正式GPU持續占用。
- pilot454906：數值mixedprecision/checkpoint通過，fullmesh normal30720steps/28.2132s、shear12640steps/16.0809s；finest預測11.5561h，25%+0.5hmargin14.9452h。
- pilot最後試圖改dependent jobtimelimit，被Slurm權限擋，batch標FAILED；**數值pilot成功和schedulerupdate失敗要分開**。
- dependent454914自動取消未啟動。
- 使用者不想等pilot/dependency，且要求10/1 00:00前結束；最後正式 **457463**（9/29 22:51台灣）gb200-r1，16GPU、無dependency、16h、runner≤15h且absdeadline前30mincheckpoint。
- 當時Slurmdeadline9/30 23:50，16hreservation最晚eligible start9/30 07:50；這不是保證排得到/全casephysicallyfinish。
- validpilotfingerprint `cb113eb923ad21fbfa7db36d9124457b5a9bfff9b0b9eb1cd101c3663b33a694`，submitcode358ce72；不再跑16份重複timingpilot。
- HEAD7b21006紀錄這次directsubmission。**此交接日期10/7，尚未讀取job457463結果。下一位先查結果，不能把舊deadline腳本原封不動重送。**

後續h.25空間refinement未被這16case取代、也沒有已驗證成功紀錄。2D h減半elements約4倍，若dt也半cost約8倍，需要另外估時/授權，不把它當16h必然可用。

<a id="handoff-section-15"></a>

## 15. 圖與分析：完整需求沿革及現在的語意

### 15.1 早期μ map與stress triptych

- run0020 `mu_eff_map.pdf`與`mu_eff_map_phase_split.pdf`曾一張40ms後滑、一張40ms前滑。使用者要求同時看code和實際圖，先出PNG再慢慢PDF。未重讀原修正diff前，不編造是某一精確indexbug。
- staticμsprofile與actualfrictioncoefficient、tractionratio、cumulativeweakening必須区分；RSF下尤其不能由色值alone標rupture。
- animation最初將sigma_yy、vonMises、sigma_xy放同張圖左至右三欄；使用者說transpose是排版意圖，但後來明確要求橫x、縱y，避免過多留白。
- 最終寬高採21:9，常用15.75×6.75in、dpi320、fps60、stresspercentile99.5、margin8。**21:9是ratio；15.75×320得到5040px，不等於保證標準3840px4K。**
- 色階要global跨frames固定，不每frame自動改造成假的stress變化。
- 0103/0104細mesh動畫OOM：使用者拒絕抽sampleframes估range，希望仍scan所有values。現版兩pass fullscan（先max再boundedhistogram），percentile是histogram近似而非下抽frames；有range cache/checkpoint。不要假称是exact allvalues排序percentile。
- 56workers慢常因sharedfilesystem讀HDF、寫海量PNG、壓縮與encode，不是RAM多就線性快。
- 現有chunkedrenderer先每chunk render、encode、保存segment+signature，再釋放PNG，最後concat；預設chunk3000，不保留所有frames。中斷可resume已核對source大小/mtime及render設定的segment。
- frameworker安全數不能固定說56永遠安全；要量每workerRSS、filesystembandwidth、CPUusage，防止每worker同時大批HDF讀取。GPUjob不做這些。

### 15.2 μ map歷次疊圖改動

- 曾依使用者要求vmin=.6、under黑色、colorbar向下triangle/arrow表示低於.6；後來使用者明確要求**暂時改回自動colorbar**。
- activecode `_automatic_mu_norm`對finitefullrangeautoscale，normal/shear共用norm，viridis。不能把舊black threshold說成現在仍是default。
- 波速guide含CS、CR、.8CR、.5CR。主圖spatial500mm、time數十ms，wave-traveltime<1%整window，所以線看起來幾乎水平；這不是.5CR應等於CR。
- 修成inset**有物理distance/time軸**的ruler，計算Δt=Δy/c；較慢.5CR travel時間是CR兩倍。Inset scale不同於主圖，不能把inset視覺斜率直接覆在主圖量速。
- 使用者不要新增獨立fit圖，直接overlay在phase_split。早先300–500mm含tailVS與斷續噪声，白鋸齒亂；後改200mm到VS之前，sparsearrivalpoints+orangefit，非所有噪声連線。
- 目前mapfit取postnormal incrementalδ=1Dc firstcrossing、10mm spatialmedian；低品質/不連貫case仍可能有數字，因此一定讀R²、coverage、frontthreshold，不用單條orange線寫paper。
- `plot_rsf_rupture_analysis.py`使用velocityarrival及多threshold診斷，和μ-map one-Dc不是同定義。TS0336/0352無dynamicfront時不准只報mapfit。
- two-normal-bulkframes的pcolormeshedges可能外推視覺時間到−20/60ms；quantitative查highrate1000normalframes，不從圖panel邊界推真正40ms。

### 15.3 近fault時間trace的演進

- 0075先選movingblock y124/250/374/450mm、fault外5mmσxy(t)，類比 `/Volumes/Gauss-T7/Experiment/src`實驗處理。
- 使用者反饋script約100GBRAM，要求不畫前面等待normal穩定階段；應按需frame/station/elementpatch讀取，不整個4Dstressarray進RAM。
- 後來比較1mm、再回5mm、15個均勻沿faultstations、PNG+PDF；0077等沿用。
- delta先扣pre-eventbaseline；baseline「理論上0」指減去同一premean後均值0，不是模擬rawstress在事件前為0。
- 0079想標rupture到時，先用moving/stationaryVonMises不連續，後要求結合μ更清楚；現代RSF需要更多velocity/state驗證，不能只用VonMises或μ特徵。
- 0114附近選steadyregion4stations，0/1/2/3/4/5mm；作stress versus `(x-x_tip)`（在本模型沿fault實為y−ytip）與time相對localarrival，參照KammerFig2。
- 0mm必須是on-fault contacttraction，不是拿最近bulkcentroid冒充0mm；正offset才用movingblockbulkσxy，記錄實際meshoffset/patch。
- 文獻三角形方向與模擬上下相反，先查tractionnormal/sign與signedbulkσxy的座標約定，不可直接歸因網格不細。
- `station median`：在同一distance、先把不同station對齊commontip-relative coordinate後，逐座標跨stations取median，不是medianstation的位置，也不是時間runningmedian。單stationwaveform仍需保留。

### 15.4 Δtau有兩種baseline，不能互相覆蓋

1. **near-tip/CZM圖**：traction-positive `Δtau=tau−tau_residual`；default residual localtip後+40到+50us平均。offfault用同orientation的bulkstress。
2. **永久stressdrop圖**：`Δtau=tau−pre_event_mean`；default localtip前−300到−200us平均，尾段baseline另估，才看得到rupture後永久下降。

Sign s由movingbulk與interfacecontact的dynamiccorrelation判斷/記錄，不能任意取abs或flip使圖「像paper」。contact與bulk不同tractionnormal，數值正負需明確。

使用者提供實驗 `full-SN009-t0142-16MPa-block11-four-trace-slide.png`，B1/B3/B5/B7有pre≈0/post負stressdrop；要求simulation觀察較長tail，而非只展示局部stressovershoot。

先試logx，因事件前負時間而使用symlog才有意義；使用者不滿后改linear `Time relative to local rupture tip`−5到+5ms讓0置中，仍保留完整linear和symlogview。最後三種都要distance用颜色表示0–5mm，和near_fault_by_station一致。

永久drop需要明確post-full-rupturelateplateau。某些partial/arrestcase沒有資格估「全fault滑動後永久drop」，应skip并記reason；普通residual-referencedlocaltrace不應被這個guard誤擋（35cb14f已修）。

Sparsebulkframe可能連+40–50us都沒frame落window；有piecewise-linear timeweightedmean、bracketingframe讀取，不要把空samplemean當0，亦不要假裝新插值恢復了沒存到的波形。

### 15.5 全套0114分析的清單

| 產品 | 入口/用途 |
| --- | --- |
| simulation_tractions / simulation_energies / history | scalarhistories、施加與實際interface/能量；不由curve外觀代替work積分 |
| contact_mu_disp | localprofile、位移/μ歷史，必須用run的實際μlaw/profile |
| mu_eff_map / mu_eff_map_phase_split | normal/shearμ map、waveinset及preVSfit |
| fault_interface_profile | law spatialprofile、Dc與lengthscales；RSF/LSW版本不要混 |
| creep_mechanism（LSW）/ rsf_mechanism（RSF） | law機制；legacyboxesoverflow曾改三段equations，現在期刊風格 |
| rupture_speed_stable_fit | stablefront到時fit、材料波速、LSW時可作CZM對照 |
| interface_stress_slip_selected_points | 多station stress-slip，選active區而非沒破tail |
| near_fault_stress_fluctuation_by_station | 4points、0–5mm、tiprelative空間waveforms |
| near_fault_stress_fluctuation_collapse | waveformcollapse、stationmedian、amplitudealongfault |
| near_fault_on_fault_triangle_zoom | 歷史新增0mmtriangle比較；不能把bulk誤當contact |
| near_fault_delta_tau_time_by_station_5mm | 名字可能保留5mm，但distance集合可含0–5；看metadata |
| near_fault_permanent_stress_drop_time_by_station_* | linear長tail、centered5ms、symlog，5mm及0to5mm兩套 |
| on_fault_slip_stress_rates_by_station | 相同4points，只on-fault，sliprate/stressrate，不加reference圖的inset或Dc標示 |
| near_fault_peak_to_peak_amplitude_along_fault_dense | 按mesh密度沿fault、0–5mm每distance的peak-to-peak，非只4points |
| normal_phase_end_normal_stress_profiles | normal即將結束時loadedface與moving-side5mmcolumnσn |

Extended suite default四點160/240/320/400mm，但若activeinterval不足會adaptive選四點；不可把它們和最早0075的124/250/374/450混為同一批。嚴格crosscase比較應固定同physicalstations或清楚標示fallback。

dense peak-to-peak圖後來加secondary-axis，畫**shear displacement真正停止那刻**的0mm/1mm vonMises、xx、yy、xy stress；使用者明確否定「破裂前一刻」時間選法。stresssnapshottime應從actualstop latch，不用nominalrampend或fixed40ms。

分析suite現有部分JSON仍在Plot（如analysis_suite_summary、near_fault metrics），而dense/新增sweep遵stats；下一位若整合路徑，應同時更新consumer/tests，不悄悄移走造成missing-only誤判。

### 15.6 Failure-tolerant不是failure-blind

現有orchestration逐task捕捉例外/returncode、核expectedoutput，寫complete/complete_with_failures。`--missing-only`按outputs是否完整跳過，不自動判舊圖是否由新code生成。因此修改畫法要針對該圖重畫，不能以missing-only保證更新。

TS0336 review時3套complete、13套complete_with_failures；91個lateplateauguard、5個timebounds問題，不是OOM。無rupture/無plateau是科學上不適用，但關鍵map/history/profile仍需生成。

全局 inspect_rupture 在任務list前仍可能因完全無contiguousinterval報錯；程式具有部分fallback不代表所有無rupturecase都已無條件可畫。LSWsuite還須核對expected RSF products與legacycreep產品名稱，詳第19.5節。不要為本次handoff順手改模擬/後處理code。

<a id="handoff-section-16"></a>

## 16. HPC操作、資料搬運與安全恢复

### 16.1 tmux與登入

- F1通常 `tmux` session `HPC`；最近有效pane `%1`，遠端路徑經`ce12209.ce.ntu.edu.tw`再ssh F1。paneID每次可能不同，先list/capture。
- NANO4為 `GPU-HPC`；曾提供 `GPU-HPC_SFTP`、`sftp -P 2222 gauss112@nano4.nchc.org.tw`加速傳檔。
- 不要將user已auth的tmux變成另一個SSH session丟掉；directbatchSSH本機→F1會被2FA擋，需用已登入pane。
- 先capture確定現在是遠端shell、不在python/less/passwordprompt，再send。不要把命令貼到未知前景程式。
- SSH閒置會timeout；使用者說「已登入」後要再確認hostname/prompt，不假設連線一直活著。
- 不在交接保存密碼、OTP、privatekey、完整token；此文件只含必要帳號/path/queue配置。

### 16.2 GPU launch與清理

gb200-r1近期使用4nodes、每node4GPU、16tasks、每task12CPU、onevisibleGPUguard、`--mem=800G`（每node）等**腳本實際內容**。較早使用者曾希望不指定mem改善queue，但後期sweep腳本已明確寫800G；不可一概說所有jobs都無memrequest。

使用者授權newrun時：先git/status+casehash、確認exact16、availabledisk、input/solverfingerprint、targetIDs不衝突，必要smoke已過後submit一次，拿到jobID再squeue。`sbatch --test-only`不是提交。

如果已存在run：complete→不重算；checkpointed→同case&checkpointresume；failed→需checkpoint+dump；running或不明status→拒overwrite。`.run_locks` +flock阻重複。

不要針對任何FAILED自動刪：先區分simulation、postprocessing、scheduleradjust、billing、GPUoom、CPUbinding。只有使用者授權刪特定失敗output才清，且保留smalllogs、case、summary/provenance。

### 16.3 F1後處理標準入口

F1script `slurm/PMMA-ANALYSIS-SWEEP-CPU.slurm`，默认hm112、32CPU、WORKERS=4 concurrentruns、24h；每run裡analysis程序sequence，BLAS/OMP各1，避免nestedoversubscription。

以下是**future operator參考**，本次不執行；換實際range後用：

```bash
cd /work1/gauss112/tatva
sbatch --export=ALL,RUN_FIRST=352,RUN_LAST=367,WORKERS=4 \
  slurm/PMMA-ANALYSIS-SWEEP-CPU.slurm
```

只重畫μ：`PMMA-MU-MAP-SWEEP-CPU.slurm`，16CPU/4workers、4h。普通allplots不importanimation；不要因user要「所有圖」順帶輸出十萬PNG。

個別補圖可用 `scripts/complete_local_stress_traces.py`，只補missing ordinaryresidualtrace，不放寬永久drop科學條件。

工作量受HDFI/O制約；F156cores約1TBhostRAM不等於56concurrentwholecases可安全。正常主線先用4caseconcurrency，實測RSS/bandwidth再增。

### 16.4 追蹤狀態/復現

查`status.json`、`stats/summary.json`、runinputSHA、latestcheckpointage、有效HDFframeindices、Slurm`sacct`，互相核對。完成完整15s、完整physicstime才是complete；deadlinecleancheckpoint不是模擬跑完。

基礎dump→plot分離後，分析來源可能是F1較新checkout、dump來自舊solver；在metrics留solvercommit與analysiscommit兩者，避免「更新畫圖code」被誤認為舊物理解已修正。

<a id="handoff-section-17"></a>

## 17. Zinfandel CPU/MPI分支與本機未提交static研究

### 17.1 Zinfandel不是目前F1分支

`/Volumes/Gauss-T7/tatva`現checkout `zinfandel-ts0126`含另一套CPU/MPI工作。source詳 `docs/ZINFANDEL_TS0126.md`（全文附錄）。

- 目標TS0126同physics、為100GBhomequota縮output，約19.906GBraw/19.010compressed。
- cpu-2g，96core512GBnode，最终64cores/128GB、16MPI×4threads、28daylimit。
- siteIntelMPI `mpi/2021.15`；不要loadopt，需清CPATH/CPLUS_INCLUDE_PATH/C_INCLUDE_PATH，避免mpi4jaxC++include_next失敗。
- 47datasetsmoke過；best96corelayout16×6=356.8s vsserial922.6s；24×4退化413.3s。
- shared64cores16×4=417.6s，比96cores慢17%但coreseconds省約22%；32×2>435s被停。
- sparsefullrun預估12–14days是當時ZinfandelRSF h.5設定，不可挪來估本次F1LSW h1約9h。
- IntelMPI不喜歡broadcastSIGUSR1；手動cancel前確定checkpointrecent，internaldeadlinecleanstop。
- 該分支舊workers仍曾写temporaryHDF後清；最新LSW MPI改rank0only，不能说兩者完全同實作。

### 17.2 statics/：本輪只讀，歸屬使用者其他工作

本機未追蹤`statics/`，含`static_shear_energy.py`、plotprofiles/deformed、results_h0.5/h1/h2、npz/PDF。檔案10/6建立，不在此次assistant改動範圍，**不可清理/覆蓋或假稱已commit**。

該模型是bonded/no-slip/no-openingfault、Q4planestrain、normal28MPa、實體厚50mm，以linearstatic求shear-loadingstoredenergy達到thesistable4.2heat估值所需位移，**不是dynamicRSF/LSWrupture**。

`u(delta)=u_A+delta*u_1`，`dU=delta*u_1^T K u_A + delta²/2*u_1^T K u_1`。normalenergybaseline排掉。Heat估層厚.02mm、patch40×200mm、rho1148kg/m³、cp(T)參數，需使用者實驗/論文來源另驗。

h.5results：glass105C Q21.8474J→δ.562848mm；fullymolten210C Q60.8974J→.939703mm；decomposition270C Q88.4995J→1.132822mm。h1/h2globalenergycoeff接近，但pointnormalmax隨mesh細化大幅升（各target在h.5约358/425/460MPa），不能把bondedcornermax當實驗均勻stress。只作保留資料的handoff，不代表本轮驗證熱模型。

<a id="handoff-section-18"></a>

## 18. 舊檔、資料庫、文獻與實驗對照在哪裡

- 大archive：`/Volumes/Gauss-T7/tatva-Archive.zip`（注意大小寫）。裡面`tatva-archive/Velocity-weakening/...`、oldgitbackup和oldrunplots。
- oldgitbackup本輪前曾小範圍取到 `/tmp/pmma-lsw0114-recovery/tatva-archive/tatva-git-backup-20260824-f4ffb9d`。tmp可能被清，不能唯一依賴它；必要時從zip按單檔讀，不整包解TB資料。
- 舊simulationentry：`Velocity-weakening/src/velocity_weakening_tatva.py`、`velocity_weakening_notebook_helpers.py`、`tatva/legacy_velocity_weakening.py`。新主線不是靠這些，理解舊run時才讀archive。
- Notebook舊需求檔：`velocity_weakening_workbench.ipynb`、`velocity_weakening_3d_hpc_preset.ipynb`、`velocity_weakening_workbench-temp.ipynb`、`velocity_weakening_workbench-Disp.ipynb`。
- oldcalibrations曾位於`/Volumes/Gauss-T7/tatva/NTU-Dynamic-Strain/CohesiveZoneModel/Lc_estimate.py`，現在active`CohesiveZoneModel/`；不要從路徑相似就當同一revision。
- 實驗root `/Volumes/Gauss-T7/Experiment/src`，Plot/For Slide含前述B1/B3/B5/B7圖；simulationnear-fault比較要同stresssign/baseline/timealignment。
- userlocal`runs/TS0117–TS0287`本轮171資料夾，不保證每個大HDF仍在。後續TS0304以後多在F1，localdocs不能代表完整dump保有。
- 未追蹤docs包括TS0336結果、TS0352plan/result、TS0368plan、extension示意SVG/PDF/PNG；使用者手動資料不刪。
- `.tex`有built-inLaTeXeditor支援；本次只寫Markdown不需compiler。以後改獨立tex應compile和視覺檢查，曾多次發生labeloverlap/boxoverflow。

文獻來源索引（不是本輪重新審核的正式bibliography）：

- Kammer & McLaskey2019，fractureenergy/near-faultstress、DOI `10.1016/j.epsl.2019.01.031`。
- Palmer & Rice1973，DOI `10.1098/rspa.1973.0040`；CZMzone定義與因子需核對。
- Andrews1976，DOI `10.1029/JB081i032p05679`；criticalcracklength convention。
- Rubin & Ampuero2005，DOI `10.1029/2005JB003686`；ageingnucleation尺度。
- Ampuero & Rubin2008，DOI `10.1029/2007JB005082`。
- Lapusta等2000：`https://www.its.caltech.edu/~lapusta/Lapusta_et_al_JGR2000.pdf`；slipperstep/Dc精度概念，但不得直接移植spectralmethod stabilityconstants。
- McLaskey & Yamashita2017，DOI `10.1002/2016JB013681`；loading/nucleation/finiteenergy與slowfastslip背景。
- Rezakhani相關paper是最初RSFimplementation參考，但PMMAproductionlaw須對照已驗證SCECregularized而非僅用作者同源說可信。

<a id="handoff-section-19"></a>

## 19. 本次LSW壓力控制：實作、驗證與估時細節

### 19.1 設定與物理scope

input：`cases/lsw_0114_normal_stress_16mpa.toml`。故意保存第5節的0114有效LSW設定，只改normalmode stress/16MPa。**沒有RSF校準、沒有新statehandoff、没有prestress、沒有quasi-stage、沒有新damping、沒有extension/chamfer。**

Tri3 h1：181147nodes、359500elements、362294DOFs；normal3,201,812steps、shear2,401,359steps。仍dt12.4929286335ns，不跟現代RSF10ns或1.25ns混。

rawbulk1.4373547296TB、99800frames、LZF。這是還原oldresolution的估算，**超過歷史某次1.4TBraw**；compressedfinalsize未實測，不可保證小於1.4TB。當前F1freework空間很大但仍須確認實際配額/輸出需求；本輪沒為省disk犧牲frame。

oldnormaldisplacement留在metadata但stressmode不啟用；不為了讓rupture看起來像0114而暗調sheardisp。16MPaexternaltraction不一定等於old19.54MPameanfault，所以破裂行為可能不同，正是控制試驗。

LSWcreep舊碼具體為：trialtau=kt*(rel_tangent−plastic_slip)，normaltraction=kn*penetration，excessyield correction=`sign(trialtau)*max(abs(trialtau)-mu*sigma,0)/kt`；creepweight w處乘 `1-w*(1-dt/(dt+Trelax))`。這是overstressrelaxation/有限步plasticreturn的尾端修改，不是standardRSF，也不能只口述「自由creep」而略過方程。

### 19.2 MPI範圍及不同後端不得混同

此branch把elasticoperator按elements分給ranks，對energy、extensionaux、nodalgradient打包allreduce；位移/速度/接觸/constraints replicated。rank0only保存persistentHDF/checkpoints、fieldobservation；其他ranks不重複寫TBdump。

hostcontrolcollectives與JAXmpi4jax用分離communicator；signal/deadlineflags同步。不支持任意把RSF/relaxation/integrationprobes一起用此MPI entry，本次guard限制undampedexplicitLSW。

和SCEC的沿strikeExchangePlan/ghost decomposition不同，和Zinfandel的旧root/tempwriter细节也不同。這不是「Tatva官方整個PMMAMPI功能都已native完整支援」，而是重用Tatvaoperator等核心、局部parallelassembly的受測實作。

沒有MPI套件時serial仍可用；multi-ranklaunch缺依賴必須報錯，不能多process各自serial跑相同run寫壞HDF。

### 19.3 環境與版本

- F1 `module load gcc/11.2.0 openmpi/5.0.2`。
- F1Python `/home/gauss112/.venvs/tatva-lsw-mpi/bin/python`，based on既有tatvapython3.12但isolatedJAX0.9.2、mpi4py4.1.1、mpi4jax0.9.0。
- F1原tatva環境JAX0.11.0未改。勿污染後處理環境。
- mpi4jaxwarn officiallytestedmaxJAX.9.1；實際.9.2smallmesh/resume過，不能因此當fullyupstreamcertified。
- 本機 `/opt/homebrew/Caskroom/miniconda/base/envs/tatva/bin/python`，JAX.9.2。
- 可選localMPIvenv `/tmp/pmma-lsw-mpi-tests`；編譯mpi4jax用`OMPI_CC=/usr/bin/clang++`避brewmpicc尋missinggcc15。安裝成功，但未據此宣稱本機MPIbenchmark完成。

### 19.4 已完成測試與benchmark資料

F1結果root：`/work1/gauss112/PMMA-LSW-MPI/runs/benchmarks/lsw-0114-319`。

allocation319各step：serial-small19s、mpi-small19s、checkpointsmall16s、resumesmall19s、serial-full1m19s；最後mpi7bindingfail使整allocationFAILED，不抹掉先前成功validation。

- 20mm smallmesh、每phase400steps，4MPI vsserial：movingstressmaxdiff7.6293945e-6MPa、movingdisp3.72529e-9mm、stationarystress4.76837e-7、μ5.96e-8。
- slipratediff.0791015625mm/s在特意加速的短benchmark內、在相對尺度tolerance內；不要拿它當productionnormalphasevelocity。
- `validation.json`通過。
- `resume-validation.json`10checkedarrays精確相同。
- fullh1serial每phase4000steps、8threads，totalwall77.3944087s含mesh/JIT/setup。
- 穩態normal2400steps/11.1941886079s→production4.14834h。
- 穩態shear3948steps/30.3746871334s→5.13203h。
- sum9.28037h，包含相近compression/writecadence，排除每種chunk首次JIT於外推；filesystemload與longrunbehavior可能不同。
- benchmark故意壓短normal/shearramp到小stepcount，**不是可供物理解釋的ruptureexperiment**。
- Pythoncompile/shellsyntax、52localtests已過；完整h1MPIvalidation未過門檻因尚未跑，不可說驗證全部完成。

### 19.5 CPU topology與下一個gate

testedF1node112CPUs、56coreallocation拆每package28。7ranks×8threads無法在兩package各28core內整除，每rank跨界被OpenMPI拒絕。已改 `--map-by package:PE=threads --bind-to core`，待測8×7、14×4、28×2。

`PMMA-LSW-F1-BENCHMARK.slurm`預設56cores/2h，重用RESULTS可skip成功smalltests與serialfull。最近嘗試只要求30min仍被billing拒，不是48h正式run太貴才能觸發。

正式script目前14×4/56cores、**48h placeholder ceiling**；不能報成預測48h，也不應未比較MPI效率就付56cores×48h成本。完成計時後選最省合理coreseconds的layout及足夠margin。

LSWrun結構與RSF有差異，下一位注意：

- snapshot名為`input/resolved.json`，不是RSF `resolved_case.json`。
- checkpoint在`data/checkpoint.npz`，不是runroot。
- 成功status字串`completed`，不是RSF `complete`。
- LSWpreflight會build模型/網格以estimate，不能像RSF只metadataestimate一樣預設loginnode零負擔。
- newentry還未接全套LSW後處理的production驗證；RSF現有套件expected `rsf_mechanism`/metrics可能不適用LSW。等跑完前先做小dump測，不把future後處理fail當simulationfail。

### 19.6 Git紀錄

| SHA | 內容 |
| --- | --- |
| 8d0e15d | 恢复0114pressurecase、root-onlyMPIoutput、validation入口 |
| 8b7a880 | package-awarebinding與重用benchmark |
| 81abba7 | LSW驗證/估時/當時creditblocker文件 |
| 36fb3a7 | 修正文件：positivewallet與submissionnegative互相矛盾，不再斷言需儲值 |

都已push `codex/lsw0114-stress-mpi`，F1獨立checkout同步36fb3a7；**還沒merge main**。

<a id="handoff-section-20"></a>

## 20. 當前唯一提交阻礙：F1 Wallet / Slurm不一致

使用者10/7提供：

```text
wallet
PROJECT_ID: MST113389
SU_BALANCE: 941.7681
```

我們在同一F1登入session重查 `wallet MST113389`，仍941.7681。重送benchmark使用**同一授權計畫** uppercase MST113389及Slurmcanonical lowercase mst113389，皆得到：

```text
sbatch: error: WARN: You do not have enough credits in your iService wallet -50052.955500000004
sbatch: error: Batch job submission failed: Unspecified error
```

沒有jobID產生、`squeue -u gauss112`空。已確認：

- `/usr/bin/sbatch`是真正命令，沒有shellalias。
- 沒有SLURM*/SBATCH*environmentoverride。
- `sacctmgr`確認gauss112屬f1/mst113389/normal。
- controllerf1=isn01/isn09，AccountingStorageHost=isn01、JobSubmitPlugins=lua。
- wallet是shellfunction，內部使用site walletcmd；不是standaloneexecutable。用Python subprocess直接找wallet會FileNotFoundError，這是調用方式錯，不是wallet本身壞。
- directwallet正、submitcheck負，rootcause不明，可能cache/accountmapping/backend但**未證實**。
- 系統列出其他account不等於使用者授權花那些專案錢，不換不相關account繞過。
- SU實際收費換算未確認；不能直接把941.7681SU當941.7681corehours或保證足夠。
- 過去有initialscript/environmentI/O提交錯及一個interactiveallocation319；當後續明確billingrestriction已知後，不改用salloc逃過限制。

下一位需要請F1/NCHC管理端核對user gauss112、projectMST113389在10/7查詢與submitplugin的不同balance。**不要再無限重試、不要要求使用者盲目topup、不要說已排隊。**

等管理端解決後：先補fullmeshMPItiming+validation、選layout/time、確認budget、保留新ID、submit一次、查jobstate/checkpoint/log。以下僅為恢復作業參考命令，並非本次已執行：

```bash
sbatch --export=ALL,RESULTS=/work1/gauss112/PMMA-LSW-MPI/runs/benchmarks/lsw-0114-319 \
  /work1/gauss112/PMMA-LSW-MPI/slurm/PMMA-LSW-F1-BENCHMARK.slurm
```

production需 `RUN_DIR`，例子不能把尚未保留的TS0384當固定已存在。script有data/checkpoint時resume，同sourceSHA/config，endtime前600scleancheckpoint。

<a id="handoff-section-21"></a>

## 21. 已知失敗與診斷索引：不要再重踩

| 表面現象 | 已知原因或正確分流 | 不該做 |
| --- | --- | --- |
| μs profile低於μk報ValueError | .8×.7=.56<.6，非法LSW参数 | 說是parallelnotebook競爭或刪validation |
| 位移加大沒反應 | 歷史曾BC/參數傳递/stop問題；需查實際DOFs與latch | 只加更大位移、在fault面施disp |
| normalphase已弱化/黑區 | 可能normalcreep、旧μdiagnostic或thresholdcolormap | 直接宣布dynamicrupture |
| shear一開始就不動 | hybridpreload已跨stopthreshold，如260651 | 改plot掩蓋、resetstate但不交代 |
| far-edge提前stop | 单点y440独立成核，不是loadingfront到達 | 用它當fullyrupture |
| SCECoff-axis過早 | invalidMPI normal-gap倍增，如1015602 | 一律縮mesh或怪batchreduction |
| CPU只~350% | JAX/contact/I/O/collective瓶頸，thread數非保證 | 只request更多core不計coreseconds |
| 2GPU没加速 | globaloperator無跨GPUdecomposition | 宣稱雙卡線性加速 |
| GB200exec/importfail | ARM/x86binary、CUDA/JAXenv與library混用等需逐案log | 在x86login測ARMpython、盲upgrade |
| sweep一run結束其他被殺 | srunwait/kill semantics | 把16independentrun包成MPI物理模型 |
| CUDAOOM jit_squeeze/CUBIN | GPU空間/預配置/commandbuffer；error提示非結論 | 斷言一定是differentGPUbinary |
| highRAM後處理 | fullstress全載/worker複製/I/O競爭 | 無授權大量抽樣時間資料 |
| Slurmcompleted但沒所有圖 | 子taskinapplicable/failed、missing-onlystale | 說每張都成功或重跑全simulation |
| permanentdrop被skip | 沒postfullrupturelatewindow | 硬把partialfault叫full |
| Vr負值或~2600m/s | 不連貫crossing/人工handoff/需threshold與stress核驗 | 強制fit或clip成subRayleigh |
| float64仍近restμ錯 | 線性64bisect解析range不夠 | 單純增加dtype當根治 |
| finiteμ但signedtau0 | correctedVunderflow0、錯用sign | 用absμ把歷史signedtraction造回去 |
| timestep越小未改善ageing | thetafloat32加dt被吞 | CFL穩定就當精度足 |
| 7×8 MPI無法launch | 56core分2×28package，8threadsrank跨package | 關binding亂跑後報快 |
| pilotFAILED但數值已過 | 最後scontrolupdate權限，454906 | 說RSFbackend失敗或重跑所有驗證 |
| wallet正、sbatch負 | submit-side帳務不一致未解 | 宣稱使用者必須儲值或換別人account |

<a id="handoff-section-22"></a>

## 22. 下一個AI的具體接手順序

1. **確認scope**：若使用者只問交接先讀，不自動啟動任何simulation。若繼續最新任務，是LSW0114stress16MPI，不是恢復prestressRSF或再發16GPU。
2. **確認checkout**：讀`git status -sb`、`rev-parse HEAD`、remotes/worktree，不在舊 `/Volumes/...`或f3bf直接改最新code。保護untrackedstatics/docs。
3. **確認HPCsession與帳務**：F1wallet/submit差異未解，不重送；NANO4connection/jobstate需新查。
4. **LSW準備已做的不要重複**：重用benchmark319成功小tests及serial，補3組fullmeshMPI及fullmeshparity。校正ranks/threads/time，檢查費率與truecapacity。
5. **LSW正式**：只有gate通過/資源可提交，才新ID、snapshot、job；讀log confirmstarting/finite與checkpoint。
6. **RSF未完問題**：先取TS0368–TS0383結果和validsaved_steps，不再盲掃E、ramp或Lext。先回答尖峰是否dt/precision收斂，再討論spatialh.25與nucleusstop。
7. **科學目標檢查**：不是只看fullyreachedDcpercentage，還要coherentarrivals、多Vthreshold、stressdrop/θ、poststopshearwork、normalwork、activefaulttail及energybalance。
8. **改stop規則需說清楚**：firstanynode500是使用者明確要求；改connectedpatch+persistence是建議但未作為最新literalrule正式授權，不可偷偷換。
9. **更新圖**：用期刊style、RGB距離一致、phase_splitautoμnorm、fit200→preVS、標定義和R²；不適用fit明示，別畫誤導線。
10. **交付清楚**：報實際jobID/status、inputpath、codeSHA、資源與估時uncertainty、输出与checkpoint位置；如果没submit不要用完成語氣。

<a id="handoff-section-23"></a>

## 23. 仍待釐清/不得過度宣稱的研究問題

- 是否能在保持firstlocal500立即stop條件下產生自然、完整、高速forwardRSFrupture，尚未證明。
- 更成熟的connectednucleus/persistence是否才是合理stop判準，需與實驗和使用者討論。
- loadingcorner的26–124m/s localV、150MPacompression是離散edge尖峰、stopwave、真接觸反應，或混合原因，待time/spaceconvergence。
- constantnormaltractionpoststop仍做功，extension不是完全isolatedenergyreservoir；completeenergybudget需同time、含contact/frictiondissipation與externalwork。
- RSFsteadycalibrationμdyn.45與LSWμk.45不是整場dynamic等價；CZMforecasts需要realizedGamma、taup/taur、Xc，不只prescribedanchor。
- 对LSW的physicalcreep文獻背書與paper定位仍有負擔；最新LSWpressurecontrol是控制比較，不是解決lawacceptance。
- TPVlargedomain後端stress改善具體數字須找最後comparisonJSON；SCEC本構成功不代表所有finite-domain誤差或PMMAnumericaledgecase都消失。
- 現有runmetadata裡某些namedscenario或filenamehold/ramp已過時，要以effectiveinput/summarystepcounts為準。
- RSFfittool可能仍對lowR²輸出speed；修mapvisual不等於frontdetector已物理valid。
- 末端固定/被幾何移除的node與真activefault未rupture要分開，不能為好看把整塊未滑tail排除。
- 資料存量與來源分散；local只有部分runs、archive不一定完整dump，任何「重新核驗」需說明到底讀了原HDF還是只讀summary。

<a id="handoff-section-24"></a>

## 24. 本次文件工作範圍與品質檢查

本次只建立/補全本文件；沒有改physicalcase、notebook、摩擦law、postprocessing、沒有submit/canceljob、沒有讀取TBstressvolume或刪歷史資料。Sources以activebranch36fb3a7為固定snapshot；附錄hash可用於後续漂移比對。文件本身放在使用者指定舊checkout並不表示那個checkout已更新到activebranch。

333份TOML全數包含：1LSW、23earlyRSF（含多個0116版本）、53pilot、TS0128–TS0383共16批×16=256份。正式有編號case檔不代表每一組真的跑過，尤其TS0288–TS0303與TS0368–0383最終狀態要分辨。

171份localrun實跑input，與唯一可對應的activecase比較沒有解析欄位差異；三個failedrun是前述TS0228/0229/0232。這只是metadata核對，不是重新驗證171run結果。

本文內提及歷史看圖結論皆標來源/限度；沒有為了讓故事完整而編不存在的minimumdisplacement、supershear證據、通用最安全worker數、最終convergence或productionjobID。

完成後的機械式完整性檢查：333份附錄case均可由group baseline與逐檔差異還原成原TOML的全部解析欄位，SHA-256全部吻合；21份來源全文與原檔（忽略結尾空白）一致且雜湊吻合；171份run標號連續涵蓋TS0117–TS0287；29個主章節/附錄導覽anchor均存在且不重複；Markdown程式碼fence成對，沒有未替換的編輯placeholder。這些是文件完整性檢查，不是追加執行數值模擬測試。

<a id="handoff-appendix-a"></a>

## Appendix A. Complete Committed Case Input Inventory

來源為 active checkout `36fb3a7` 的所有 TOML；這是設定清單，不是執行成功證明。
每組第一個檔案列出完整 dotted-key 基準，其餘列出相對於該基準的所有增刪改。未列欄位完全繼承該基準；ABSENT 表示刪除該 key、不是數值零。這包含 case 名稱、輸出頻率與 checkpoint 等非物理差異。原 TOML 的註解不參與差異比較，SHA-256 則涵蓋完整原檔。

### A. LSW-0114-pressure

Group base: `cases/lsw_0114_normal_stress_16mpa.toml`

```json
{
  "case.name": "lsw-0114-normal-stress-16mpa",
  "case.reference": "Archived 0116 stats/summary.json; archived Disp notebook confirms 0114 equivalence",
  "friction.d_c": 0.00629795,
  "friction.mu_k": 0.45,
  "friction.mu_s": 0.8,
  "geometry.moving.dimensions": [
    200.0,
    500.0
  ],
  "geometry.moving.origin": [
    0.0,
    0.0
  ],
  "geometry.stationary.dimensions": [
    145.0,
    550.0
  ],
  "geometry.stationary.origin": [
    200.0,
    0.0
  ],
  "material.density": 1.148e-09,
  "material.poisson_ratio": 0.2,
  "material.young_modulus": 7662.0,
  "output.checkpoint_interval_seconds": 600.0,
  "output.compression": "lzf",
  "output.frames_per_phase": 4800,
  "output.include_initial_frame": false,
  "output.shear_frames_per_phase": 95000,
  "output.store_bulk_strain": true,
  "output.store_bulk_velocity": true,
  "solver.cfl": 0.35,
  "solver.contact_safety_factor": 0.25,
  "solver.dtype": "float32",
  "solver.element_type": "tri3",
  "solver.friction_law": "slip-weakening",
  "solver.leading_edge_creep_length": 10.0,
  "solver.leading_edge_creep_mu": 0.8,
  "solver.leading_edge_creep_mu_k": 0.45,
  "solver.leading_edge_creep_relaxation_time": 5e-05,
  "solver.leading_edge_creep_transition_length": 10.0,
  "solver.loading_edge_critical_slip": 0.315,
  "solver.loading_edge_nucleation_length": 120.0,
  "solver.lock_shear_edge_during_normal": true,
  "solver.mesh_size": 1.0,
  "solver.normal_displacement_override": 0.691620986687549,
  "solver.normal_loading_mode": "stress",
  "solver.normal_penalty": 76620.0,
  "solver.normal_phase_time": 0.04,
  "solver.normal_ramp_time": 0.02,
  "solver.normal_stress_override": 16.0,
  "solver.relax_tangential_contact_during_normal": false,
  "solver.shear_displacement_k_override": 0.0,
  "solver.shear_displacement_s_override": 1.76,
  "solver.shear_loading_mode": "displacement",
  "solver.shear_loading_stop_max_y": 440.0,
  "solver.shear_loading_stop_min_y": 0.0,
  "solver.shear_phase_time": 0.03,
  "solver.shear_ramp_shape": "half-cosine",
  "solver.shear_ramp_time": 0.01,
  "solver.shear_tau_k_override": 19.0,
  "solver.shear_tau_s_override": 19.0,
  "solver.simulation_time": 0.03,
  "solver.stop_shear_loading_on_rupture": true,
  "solver.tangential_penalty": 7662.0,
  "solver.tau_k_full_fraction_override": 1.0,
  "solver.tau_k_start_fraction_override": 1.0,
  "solver.time_step_override": 1.2492928633545953e-08
}
```

#### cases/lsw_0114_normal_stress_16mpa.toml

SHA-256: `c95283731b8782bed7fbde3746fcd9b15891d5a8514b227da2d7919244a9b7b8`

Full group baseline above; no omitted values.

### A. TS0128-TS0143

Group base: `cases/rsf_0128_loading_interp_01.toml`

```json
{
  "case.name": "pmma-rsf-0128-loading-ab-01of16",
  "case.run_root": "runs",
  "geometry.moving.dimensions": [
    200.0,
    500.0
  ],
  "geometry.moving.leading_chamfer_along_fault": 20.0,
  "geometry.moving.leading_chamfer_perpendicular": 5.0,
  "geometry.moving.origin": [
    0.0,
    0.0
  ],
  "geometry.stationary.dimensions": [
    145.0,
    550.0
  ],
  "geometry.stationary.origin": [
    200.0,
    0.0
  ],
  "loading.lock_shear_edge_during_normal": true,
  "loading.normal_displacement": 0.691620986687549,
  "loading.normal_phase_time": 0.04,
  "loading.normal_ramp_time": 0.02,
  "loading.normal_stress_reference": 16.0,
  "loading.quasistatic_shear_fraction": 0.0,
  "loading.quasistatic_shear_ramp_time": 0.0,
  "loading.quasistatic_shear_start_time": 0.0,
  "loading.relax_tangential_contact_during_normal": false,
  "loading.shear_displacement_final": 2.45,
  "loading.shear_displacement_initial": 0.0,
  "loading.shear_phase_time": 0.075,
  "loading.shear_ramp_shape": "half-cosine",
  "loading.shear_ramp_time": 0.075,
  "loading.stop_coverage_fraction": 1.0,
  "loading.stop_max_y": 479.0,
  "loading.stop_min_y": 0.5,
  "loading.stop_on_rupture": true,
  "loading.stop_slip": 0.0003765049284695767,
  "loading.stop_velocity": 500.0,
  "material.density": 1.148e-09,
  "material.poisson_ratio": 0.2,
  "material.young_modulus": 7662.0,
  "numerics.cfl": 0.35,
  "numerics.contact_safety_factor": 0.5,
  "numerics.dtype": "float32",
  "numerics.mesh_size": 0.5,
  "numerics.operator_batch_size": 65536,
  "numerics.time_step": 1e-08,
  "output.bulk_normal_frames": 2,
  "output.bulk_shear_frames": 5200,
  "output.checkpoint_interval_minutes": 10.0,
  "output.compression": "lzf",
  "output.estimated_compression_ratio": 0.955,
  "output.include_initial_frame": false,
  "output.interface_normal_frames": 100,
  "output.interface_shear_frames": 50000,
  "output.maximum_dump_tb": 0.1,
  "output.store_bulk_strain": false,
  "output.store_bulk_velocity": false,
  "rsf.dynamic_calibration_velocity": 2000.0,
  "rsf.initial_friction": 0.8,
  "rsf.initial_steady_velocity": 0.0001,
  "rsf.leading.a": 0.008,
  "rsf.leading.b": 0.005,
  "rsf.leading.dc": 0.0003765049284695767,
  "rsf.leading.f0": 0.8,
  "rsf.leading_length": 30.0,
  "rsf.leading_transition_length": 100.0,
  "rsf.loading.a": 0.0040625,
  "rsf.loading.b": 0.005363712540871044,
  "rsf.loading.dc": 0.0003765049284695767,
  "rsf.loading_length": 30.0,
  "rsf.loading_transition_length": 50.0,
  "rsf.middle.a": 0.005,
  "rsf.middle.b": 0.025819400653936703,
  "rsf.middle.dc": 0.0003765049284695767,
  "rsf.reference_state": 0.00033,
  "rsf.reference_velocity": 0.0001,
  "rsf.target_middle_dynamic_friction": 0.45,
  "rsf.transition_length": 50.0
}
```

#### cases/rsf_0128_loading_interp_01.toml

SHA-256: `893bd6178f94dd9dac7dd321e63f3c9efbd68e9f847934643c83f69cffd00b01`

Full group baseline above; no omitted values.

#### cases/rsf_0129_loading_interp_02.toml

SHA-256: `1225a15ee203c287ccb5030e6f466d0d36d3d3e8107748f18f51fda6568f2781`

```json
{
  "case.name": "pmma-rsf-0129-loading-ab-02of16",
  "rsf.loading.a": 0.004125,
  "rsf.loading.b": 0.0067274250817420875
}
```

#### cases/rsf_0130_loading_interp_03.toml

SHA-256: `6db8842d3615edaf655e15c1182789fc558dfc451b30bc748329f3be0e02636d`

```json
{
  "case.name": "pmma-rsf-0130-loading-ab-03of16",
  "rsf.loading.a": 0.0041875,
  "rsf.loading.b": 0.008091137622613133
}
```

#### cases/rsf_0131_loading_interp_04.toml

SHA-256: `d451686306ce1ff7ae97155a5c9b9e7b899679595b2363a0c16c361b4850f52a`

```json
{
  "case.name": "pmma-rsf-0131-loading-ab-04of16",
  "rsf.loading.a": 0.00425,
  "rsf.loading.b": 0.009454850163484175
}
```

#### cases/rsf_0132_loading_interp_05.toml

SHA-256: `cdac66e3dd91981b3677716505c9a35bd4e0303f4ce8dd34bcb83e26f63d09e5`

```json
{
  "case.name": "pmma-rsf-0132-loading-ab-05of16",
  "rsf.loading.a": 0.0043125,
  "rsf.loading.b": 0.01081856270435522
}
```

#### cases/rsf_0133_loading_interp_06.toml

SHA-256: `76b0d6f42fac358ea3b2b981c11d85b222f92a7106ed0098b898ffd5cba437a2`

```json
{
  "case.name": "pmma-rsf-0133-loading-ab-06of16",
  "rsf.loading.a": 0.004375,
  "rsf.loading.b": 0.012182275245226264
}
```

#### cases/rsf_0134_loading_interp_07.toml

SHA-256: `d2457c3e57134096606ca323cf62a5dad23fd92cc4868706919d50945e4379a8`

```json
{
  "case.name": "pmma-rsf-0134-loading-ab-07of16",
  "rsf.loading.a": 0.0044375000000000005,
  "rsf.loading.b": 0.013545987786097308
}
```

#### cases/rsf_0135_loading_interp_08.toml

SHA-256: `aaa14a033c348311ccec4695b492832a5731f53a5b7c78a6927e0310f696b5c7`

```json
{
  "case.name": "pmma-rsf-0135-loading-ab-08of16",
  "rsf.loading.a": 0.0045000000000000005,
  "rsf.loading.b": 0.014909700326968351
}
```

#### cases/rsf_0136_loading_interp_09.toml

SHA-256: `5ab4f39f4fd882a94b6fec0ba21cd5d59f62ef1c2a2447463b9c9098d3186b5f`

```json
{
  "case.name": "pmma-rsf-0136-loading-ab-09of16",
  "rsf.loading.a": 0.004562500000000001,
  "rsf.loading.b": 0.016273412867839395
}
```

#### cases/rsf_0137_loading_interp_10.toml

SHA-256: `5f4f7c17644c11c7c9575b9215759edb3ff620f6b641e53f0f3f6666c7bf5d73`

```json
{
  "case.name": "pmma-rsf-0137-loading-ab-10of16",
  "rsf.loading.a": 0.004625,
  "rsf.loading.b": 0.017637125408710437
}
```

#### cases/rsf_0138_loading_interp_11.toml

SHA-256: `41aecdef3ec5daed4650e94c9b256c457280103b8ad90e0ef70d2405dec4738d`

```json
{
  "case.name": "pmma-rsf-0138-loading-ab-11of16",
  "rsf.loading.a": 0.0046875,
  "rsf.loading.b": 0.019000837949581482
}
```

#### cases/rsf_0139_loading_interp_12.toml

SHA-256: `d4209faee290b2ea4c58defe0d4373cc2bf029a04608492edd0dd9abd81f4471`

```json
{
  "case.name": "pmma-rsf-0139-loading-ab-12of16",
  "rsf.loading.a": 0.00475,
  "rsf.loading.b": 0.020364550490452528
}
```

#### cases/rsf_0140_loading_interp_13.toml

SHA-256: `9e64635570aff01465a272ee773ec06eec6305d826be48b8d2cb7bd284b727dc`

```json
{
  "case.name": "pmma-rsf-0140-loading-ab-13of16",
  "rsf.loading.a": 0.0048125,
  "rsf.loading.b": 0.02172826303132357
}
```

#### cases/rsf_0141_loading_interp_14.toml

SHA-256: `b0a5c0fbf23787b098233ed18d88e72ebeb8f47aafdb8268d8dcb668e696f1a6`

```json
{
  "case.name": "pmma-rsf-0141-loading-ab-14of16",
  "rsf.loading.a": 0.004875,
  "rsf.loading.b": 0.023091975572194615
}
```

#### cases/rsf_0142_loading_interp_15.toml

SHA-256: `f55467ec6c3f4dee5f251909f8293c6750762582c0ef80f995c59ae2df488183`

```json
{
  "case.name": "pmma-rsf-0142-loading-ab-15of16",
  "rsf.loading.a": 0.0049375,
  "rsf.loading.b": 0.024455688113065657
}
```

#### cases/rsf_0143_loading_interp_16.toml

SHA-256: `70ef875b7d3498dee26b22eb4c6535e9c1d7de40640b57e80ba0dc92608eea4f`

```json
{
  "case.name": "pmma-rsf-0143-loading-ab-16of16",
  "rsf.loading.a": 0.005,
  "rsf.loading.b": 0.025819400653936703
}
```

### A. TS0144-TS0159

Group base: `cases/rsf_0144_shear_rate_01.toml`

```json
{
  "case.name": "pmma-rsf-0144-shear-rate-01of16",
  "case.run_root": "runs",
  "geometry.moving.dimensions": [
    200.0,
    500.0
  ],
  "geometry.moving.leading_chamfer_along_fault": 20.0,
  "geometry.moving.leading_chamfer_perpendicular": 5.0,
  "geometry.moving.origin": [
    0.0,
    0.0
  ],
  "geometry.stationary.dimensions": [
    145.0,
    550.0
  ],
  "geometry.stationary.origin": [
    200.0,
    0.0
  ],
  "loading.lock_shear_edge_during_normal": true,
  "loading.normal_displacement": 0.691620986687549,
  "loading.normal_phase_time": 0.04,
  "loading.normal_ramp_time": 0.02,
  "loading.normal_stress_reference": 16.0,
  "loading.quasistatic_shear_fraction": 0.0,
  "loading.quasistatic_shear_ramp_time": 0.0,
  "loading.quasistatic_shear_start_time": 0.0,
  "loading.relax_tangential_contact_during_normal": false,
  "loading.shear_displacement_final": 2.45,
  "loading.shear_displacement_initial": 0.0,
  "loading.shear_phase_time": 0.075,
  "loading.shear_ramp_shape": "half-cosine",
  "loading.shear_ramp_time": 0.075,
  "loading.stop_coverage_fraction": 1.0,
  "loading.stop_max_y": 479.0,
  "loading.stop_min_y": 0.5,
  "loading.stop_on_rupture": true,
  "loading.stop_slip": 0.0003765049284695767,
  "loading.stop_velocity": 500.0,
  "material.density": 1.148e-09,
  "material.poisson_ratio": 0.2,
  "material.young_modulus": 7662.0,
  "numerics.cfl": 0.35,
  "numerics.contact_safety_factor": 0.5,
  "numerics.dtype": "float32",
  "numerics.mesh_size": 0.5,
  "numerics.operator_batch_size": 65536,
  "numerics.time_step": 1e-08,
  "output.bulk_normal_frames": 2,
  "output.bulk_shear_frames": 5200,
  "output.checkpoint_interval_minutes": 10.0,
  "output.compression": "lzf",
  "output.estimated_compression_ratio": 0.955,
  "output.include_initial_frame": false,
  "output.interface_normal_frames": 100,
  "output.interface_shear_frames": 50000,
  "output.maximum_dump_tb": 0.1,
  "output.store_bulk_strain": false,
  "output.store_bulk_velocity": false,
  "rsf.dynamic_calibration_velocity": 2000.0,
  "rsf.initial_friction": 0.8,
  "rsf.initial_steady_velocity": 0.0001,
  "rsf.leading.a": 0.008,
  "rsf.leading.b": 0.005,
  "rsf.leading.dc": 0.0003765049284695767,
  "rsf.leading.f0": 0.8,
  "rsf.leading_length": 30.0,
  "rsf.leading_transition_length": 100.0,
  "rsf.loading.a": 0.004,
  "rsf.loading.b": 0.004,
  "rsf.loading.dc": 0.0003765049284695767,
  "rsf.loading_length": 30.0,
  "rsf.loading_transition_length": 50.0,
  "rsf.middle.a": 0.005,
  "rsf.middle.b": 0.025819400653936703,
  "rsf.middle.dc": 0.0003765049284695767,
  "rsf.reference_state": 0.00033,
  "rsf.reference_velocity": 0.0001,
  "rsf.target_middle_dynamic_friction": 0.45,
  "rsf.transition_length": 50.0
}
```

#### cases/rsf_0144_shear_rate_01.toml

SHA-256: `093888064250f305fc4a43774bad0c9290ec04d4f7793fa170bc399e72392803`

Full group baseline above; no omitted values.

#### cases/rsf_0145_shear_rate_02.toml

SHA-256: `d7912f16e0ebb8eaf56626515c3d6f06fe0f42ba160a0eae13cf1b1b229c3ae2`

```json
{
  "case.name": "pmma-rsf-0145-shear-rate-02of16",
  "loading.shear_ramp_time": 0.0661764705882353
}
```

#### cases/rsf_0146_shear_rate_03.toml

SHA-256: `a08f9ac1680f13d3d263c685314666f2e0e4468ba813c5de2fbfb98c19497311`

```json
{
  "case.name": "pmma-rsf-0146-shear-rate-03of16",
  "loading.shear_ramp_time": 0.0592105263157895
}
```

#### cases/rsf_0147_shear_rate_04.toml

SHA-256: `7c966316ce079aec6c2367cf20670bdf133fd9ed8ecb5f2d456a91144089627e`

```json
{
  "case.name": "pmma-rsf-0147-shear-rate-04of16",
  "loading.shear_ramp_time": 0.0535714285714286
}
```

#### cases/rsf_0148_shear_rate_05.toml

SHA-256: `7309470f4651329e1ff31a461ddf5eb97390b739d700cbcf6dd025de1cab9330`

```json
{
  "case.name": "pmma-rsf-0148-shear-rate-05of16",
  "loading.shear_ramp_time": 0.0489130434782609
}
```

#### cases/rsf_0149_shear_rate_06.toml

SHA-256: `f7a3d399b848334001644514dae6ac82a048e457cc09a05784d1587db14ac72a`

```json
{
  "case.name": "pmma-rsf-0149-shear-rate-06of16",
  "loading.shear_ramp_time": 0.045
}
```

#### cases/rsf_0150_shear_rate_07.toml

SHA-256: `ad851e6be9f46f37fe6abc41d3cc87255cc01e0a9c2c27b3089169a7234c3263`

```json
{
  "case.name": "pmma-rsf-0150-shear-rate-07of16",
  "loading.shear_ramp_time": 0.0416666666666667
}
```

#### cases/rsf_0151_shear_rate_08.toml

SHA-256: `0f8b9f0989b0eb86f0ce7b0475982e63cb01afd9fe9a2972737eada8684db25b`

```json
{
  "case.name": "pmma-rsf-0151-shear-rate-08of16",
  "loading.shear_ramp_time": 0.0387931034482759
}
```

#### cases/rsf_0152_shear_rate_09.toml

SHA-256: `0b95c572fb0a90a552f04266b0367b97b68c1862b8ab5bfd615ca69391b1a636`

```json
{
  "case.name": "pmma-rsf-0152-shear-rate-09of16",
  "loading.shear_ramp_time": 0.0362903225806452
}
```

#### cases/rsf_0153_shear_rate_10.toml

SHA-256: `bbaae37b71b449b21fa4164bf8139d8f1c5dcb7f5b7fa5c8c1beb8ff703dbcd3`

```json
{
  "case.name": "pmma-rsf-0153-shear-rate-10of16",
  "loading.shear_ramp_time": 0.0340909090909091
}
```

#### cases/rsf_0154_shear_rate_11.toml

SHA-256: `165686b173ab9e26955fb028bfe898545aa921bdd3f374965f58c38e1fab9b69`

```json
{
  "case.name": "pmma-rsf-0154-shear-rate-11of16",
  "loading.shear_ramp_time": 0.0321428571428571
}
```

#### cases/rsf_0155_shear_rate_12.toml

SHA-256: `73f93ac543e0015b1899863dcd9b116c4d367527019c196deeb3f84158651369`

```json
{
  "case.name": "pmma-rsf-0155-shear-rate-12of16",
  "loading.shear_ramp_time": 0.0304054054054054
}
```

#### cases/rsf_0156_shear_rate_13.toml

SHA-256: `1f4198da6e43930176641d8a79b4f787cc10e02edd9560c4ba7e2787dde81c76`

```json
{
  "case.name": "pmma-rsf-0156-shear-rate-13of16",
  "loading.shear_ramp_time": 0.0288461538461538
}
```

#### cases/rsf_0157_shear_rate_14.toml

SHA-256: `9ef2432cde032af96eff2c97017c949e9565685ae70012ff6d63a32e564f6fae`

```json
{
  "case.name": "pmma-rsf-0157-shear-rate-14of16",
  "loading.shear_ramp_time": 0.0274390243902439
}
```

#### cases/rsf_0158_shear_rate_15.toml

SHA-256: `1447b2597e9e3dd9dacdffb2fff196d6ec0e2ed20dfb344c32d4e2a39308707f`

```json
{
  "case.name": "pmma-rsf-0158-shear-rate-15of16",
  "loading.shear_ramp_time": 0.0261627906976744
}
```

#### cases/rsf_0159_shear_rate_16.toml

SHA-256: `f60567a80755806f12acaa5e24ebd64b6361be7391dcef2504c9ed4004c5bdb5`

```json
{
  "case.name": "pmma-rsf-0159-shear-rate-16of16",
  "loading.shear_ramp_time": 0.025
}
```

### A. TS0160-TS0175

Group base: `cases/rsf_0160_leading_interp_01.toml`

```json
{
  "case.name": "pmma-rsf-0160-leading-ab-01of16",
  "case.run_root": "runs",
  "geometry.moving.dimensions": [
    200.0,
    500.0
  ],
  "geometry.moving.leading_chamfer_along_fault": 20.0,
  "geometry.moving.leading_chamfer_perpendicular": 5.0,
  "geometry.moving.origin": [
    0.0,
    0.0
  ],
  "geometry.stationary.dimensions": [
    145.0,
    550.0
  ],
  "geometry.stationary.origin": [
    200.0,
    0.0
  ],
  "loading.lock_shear_edge_during_normal": true,
  "loading.normal_displacement": 0.691620986687549,
  "loading.normal_phase_time": 0.04,
  "loading.normal_ramp_time": 0.02,
  "loading.normal_stress_reference": 16.0,
  "loading.quasistatic_shear_fraction": 0.0,
  "loading.quasistatic_shear_ramp_time": 0.0,
  "loading.quasistatic_shear_start_time": 0.0,
  "loading.relax_tangential_contact_during_normal": false,
  "loading.shear_displacement_final": 2.45,
  "loading.shear_displacement_initial": 0.0,
  "loading.shear_phase_time": 0.075,
  "loading.shear_ramp_shape": "half-cosine",
  "loading.shear_ramp_time": 0.025,
  "loading.stop_coverage_fraction": 1.0,
  "loading.stop_max_y": 479.0,
  "loading.stop_min_y": 0.5,
  "loading.stop_on_rupture": true,
  "loading.stop_slip": 0.0003765049284695767,
  "loading.stop_velocity": 500.0,
  "material.density": 1.148e-09,
  "material.poisson_ratio": 0.2,
  "material.young_modulus": 7662.0,
  "numerics.cfl": 0.35,
  "numerics.contact_safety_factor": 0.5,
  "numerics.dtype": "float32",
  "numerics.mesh_size": 0.5,
  "numerics.operator_batch_size": 65536,
  "numerics.time_step": 1e-08,
  "output.bulk_normal_frames": 2,
  "output.bulk_shear_frames": 5200,
  "output.checkpoint_interval_minutes": 10.0,
  "output.compression": "lzf",
  "output.estimated_compression_ratio": 0.955,
  "output.include_initial_frame": false,
  "output.interface_normal_frames": 100,
  "output.interface_shear_frames": 50000,
  "output.maximum_dump_tb": 0.1,
  "output.store_bulk_strain": false,
  "output.store_bulk_velocity": false,
  "rsf.dynamic_calibration_velocity": 2000.0,
  "rsf.initial_friction": 0.8,
  "rsf.initial_steady_velocity": 0.0001,
  "rsf.leading.a": 0.008,
  "rsf.leading.b": 0.005,
  "rsf.leading.dc": 0.0003765049284695767,
  "rsf.leading.f0": 0.8,
  "rsf.leading_length": 30.0,
  "rsf.leading_transition_length": 100.0,
  "rsf.loading.a": 0.005,
  "rsf.loading.b": 0.025819400653936703,
  "rsf.loading.dc": 0.0003765049284695767,
  "rsf.loading_length": 30.0,
  "rsf.loading_transition_length": 50.0,
  "rsf.middle.a": 0.005,
  "rsf.middle.b": 0.025819400653936703,
  "rsf.middle.dc": 0.0003765049284695767,
  "rsf.reference_state": 0.00033,
  "rsf.reference_velocity": 0.0001,
  "rsf.target_middle_dynamic_friction": 0.45,
  "rsf.transition_length": 50.0
}
```

#### cases/rsf_0160_leading_interp_01.toml

SHA-256: `4c29462e9d657b215ca03403a2822ecac36c66df3fa7367e57d8b3a7a849c923`

Full group baseline above; no omitted values.

#### cases/rsf_0161_leading_interp_02.toml

SHA-256: `4e9ef1511a26ee55df24d4b5859d5d69c4f0f91acc522d19046a1d86eeeb5a5e`

```json
{
  "case.name": "pmma-rsf-0161-leading-ab-02of16",
  "rsf.leading.a": 0.007571428571428572
}
```

#### cases/rsf_0162_leading_interp_03.toml

SHA-256: `f1a9569651cdafabf3c157eda254c478bbe9b11226ee770207727115b2a5f4fd`

```json
{
  "case.name": "pmma-rsf-0162-leading-ab-03of16",
  "rsf.leading.a": 0.0071428571428571435
}
```

#### cases/rsf_0163_leading_interp_04.toml

SHA-256: `9baee5863297a4b988e758c6ccb72bef926fb72d898e997da5da9a80c30c96d6`

```json
{
  "case.name": "pmma-rsf-0163-leading-ab-04of16",
  "rsf.leading.a": 0.006714285714285714
}
```

#### cases/rsf_0164_leading_interp_05.toml

SHA-256: `e7800e379e32e5ca4d8ed8f8fff929f051bb30f2f9d4fd1425aa3901e5af19f2`

```json
{
  "case.name": "pmma-rsf-0164-leading-ab-05of16",
  "rsf.leading.a": 0.006285714285714286
}
```

#### cases/rsf_0165_leading_interp_06.toml

SHA-256: `b869740c40df9269928d88bec063bcf224ca21498e7d07695ab3b083bbbc3d5f`

```json
{
  "case.name": "pmma-rsf-0165-leading-ab-06of16",
  "rsf.leading.a": 0.005857142857142858
}
```

#### cases/rsf_0166_leading_interp_07.toml

SHA-256: `81b616ce72ca4f9a50070c34d6fb07ae3dbd7d661954fd24c5a85d8f63214c26`

```json
{
  "case.name": "pmma-rsf-0166-leading-ab-07of16",
  "rsf.leading.a": 0.0054285714285714284
}
```

#### cases/rsf_0167_leading_interp_08.toml

SHA-256: `65f3d831f9ae81f02e5f0845b47251c29fbe1577314a8c856cbe197344d77311`

```json
{
  "case.name": "pmma-rsf-0167-leading-ab-08of16",
  "rsf.leading.a": 0.005
}
```

#### cases/rsf_0168_leading_interp_09.toml

SHA-256: `6aeee7496b7b73212d1eb1dcdcba398df09264e1941c8d7febe012be8821f465`

```json
{
  "case.name": "pmma-rsf-0168-leading-ab-09of16",
  "rsf.leading.a": 0.005,
  "rsf.leading.b": 0.007602425081742088
}
```

#### cases/rsf_0169_leading_interp_10.toml

SHA-256: `dfd559ccd0da4de157c925f6fe17ec727f091765018c4383ee171eb3fad2e9b6`

```json
{
  "case.name": "pmma-rsf-0169-leading-ab-10of16",
  "rsf.leading.a": 0.005,
  "rsf.leading.b": 0.010204850163484176
}
```

#### cases/rsf_0170_leading_interp_11.toml

SHA-256: `49833bec652faf8fc0dd56f00810c15d266656547fd7c26a33f86e917c82d53f`

```json
{
  "case.name": "pmma-rsf-0170-leading-ab-11of16",
  "rsf.leading.a": 0.005,
  "rsf.leading.b": 0.012807275245226263
}
```

#### cases/rsf_0171_leading_interp_12.toml

SHA-256: `cbf1ea3da09600bbb3d57c06d29bcc12032be65aeb21efcea9c1ddb51608d64d`

```json
{
  "case.name": "pmma-rsf-0171-leading-ab-12of16",
  "rsf.leading.a": 0.005,
  "rsf.leading.b": 0.01540970032696835
}
```

#### cases/rsf_0172_leading_interp_13.toml

SHA-256: `94c7442ae30a4a86e0421bbe94321fe5e4bc51c4986c4defafba31316431565d`

```json
{
  "case.name": "pmma-rsf-0172-leading-ab-13of16",
  "rsf.leading.a": 0.005,
  "rsf.leading.b": 0.018012125408710437
}
```

#### cases/rsf_0173_leading_interp_14.toml

SHA-256: `d118d9ec4e2967bd372eeb8581021ab92e8663e8201df687c755a8cc61a1a2a7`

```json
{
  "case.name": "pmma-rsf-0173-leading-ab-14of16",
  "rsf.leading.a": 0.005,
  "rsf.leading.b": 0.020614550490452528
}
```

#### cases/rsf_0174_leading_interp_15.toml

SHA-256: `52a8d4f1ea4084b2edbafd9727d710723659369eb922a1a7a8fcad494f513a7e`

```json
{
  "case.name": "pmma-rsf-0174-leading-ab-15of16",
  "rsf.leading.a": 0.005,
  "rsf.leading.b": 0.023216975572194615
}
```

#### cases/rsf_0175_leading_interp_16.toml

SHA-256: `942754c79a42da06b1bc48350deebe491309a28be9185ded32addea70ef8f2ef`

```json
{
  "case.name": "pmma-rsf-0175-leading-ab-16of16",
  "rsf.leading.a": 0.005,
  "rsf.leading.b": 0.025819400653936703
}
```

### A. TS0176-TS0191

Group base: `cases/rsf_0176_ramp_time_01.toml`

```json
{
  "case.name": "pmma-rsf-0176-ramp-time-01of16",
  "case.run_root": "runs",
  "geometry.moving.dimensions": [
    200.0,
    500.0
  ],
  "geometry.moving.leading_chamfer_along_fault": 20.0,
  "geometry.moving.leading_chamfer_perpendicular": 5.0,
  "geometry.moving.origin": [
    0.0,
    0.0
  ],
  "geometry.stationary.dimensions": [
    145.0,
    550.0
  ],
  "geometry.stationary.origin": [
    200.0,
    0.0
  ],
  "loading.lock_shear_edge_during_normal": true,
  "loading.normal_displacement": 0.691620986687549,
  "loading.normal_phase_time": 0.04,
  "loading.normal_ramp_time": 0.02,
  "loading.normal_stress_reference": 16.0,
  "loading.quasistatic_shear_fraction": 0.0,
  "loading.quasistatic_shear_ramp_time": 0.0,
  "loading.quasistatic_shear_start_time": 0.0,
  "loading.relax_tangential_contact_during_normal": false,
  "loading.shear_displacement_final": 2.45,
  "loading.shear_displacement_initial": 0.0,
  "loading.shear_phase_time": 0.075,
  "loading.shear_ramp_shape": "half-cosine",
  "loading.shear_ramp_time": 0.025,
  "loading.stop_coverage_fraction": 1.0,
  "loading.stop_max_y": 479.0,
  "loading.stop_min_y": 0.5,
  "loading.stop_on_rupture": true,
  "loading.stop_slip": 0.0003765049284695767,
  "loading.stop_velocity": 500.0,
  "material.density": 1.148e-09,
  "material.poisson_ratio": 0.2,
  "material.young_modulus": 7662.0,
  "numerics.cfl": 0.35,
  "numerics.contact_safety_factor": 0.5,
  "numerics.dtype": "float32",
  "numerics.mesh_size": 0.5,
  "numerics.operator_batch_size": 65536,
  "numerics.time_step": 1e-08,
  "output.bulk_normal_frames": 2,
  "output.bulk_shear_frames": 5200,
  "output.checkpoint_interval_minutes": 10.0,
  "output.compression": "lzf",
  "output.estimated_compression_ratio": 0.955,
  "output.include_initial_frame": false,
  "output.interface_normal_frames": 100,
  "output.interface_shear_frames": 50000,
  "output.maximum_dump_tb": 0.1,
  "output.store_bulk_strain": false,
  "output.store_bulk_velocity": false,
  "rsf.dynamic_calibration_velocity": 2000.0,
  "rsf.initial_friction": 0.8,
  "rsf.initial_steady_velocity": 0.0001,
  "rsf.leading.a": 0.006714285714285714,
  "rsf.leading.b": 0.005,
  "rsf.leading.dc": 0.0003765049284695767,
  "rsf.leading.f0": 0.8,
  "rsf.leading_length": 30.0,
  "rsf.leading_transition_length": 100.0,
  "rsf.loading.a": 0.005,
  "rsf.loading.b": 0.025819400653936703,
  "rsf.loading.dc": 0.0003765049284695767,
  "rsf.loading_length": 30.0,
  "rsf.loading_transition_length": 50.0,
  "rsf.middle.a": 0.005,
  "rsf.middle.b": 0.025819400653936703,
  "rsf.middle.dc": 0.0003765049284695767,
  "rsf.reference_state": 0.00033,
  "rsf.reference_velocity": 0.0001,
  "rsf.target_middle_dynamic_friction": 0.45,
  "rsf.transition_length": 50.0
}
```

#### cases/rsf_0176_ramp_time_01.toml

SHA-256: `ed7ee6908e3d3aa56472e7f310414880618ae3b51d4e3c541e437d79b701bc30`

Full group baseline above; no omitted values.

#### cases/rsf_0177_ramp_time_02.toml

SHA-256: `a693145b3e3b4357c96c44d2f5d6d26d2c24509950c01958ebe6e67a9cf4d3ee`

```json
{
  "case.name": "pmma-rsf-0177-ramp-time-02of16",
  "loading.shear_ramp_time": 0.0283333333333333
}
```

#### cases/rsf_0178_ramp_time_03.toml

SHA-256: `5a90a9f542692e1b2dcefb87bd77abde31aa94a9b384e4cd26ec6c69eb47610d`

```json
{
  "case.name": "pmma-rsf-0178-ramp-time-03of16",
  "loading.shear_ramp_time": 0.0316666666666667
}
```

#### cases/rsf_0179_ramp_time_04.toml

SHA-256: `1332294769832da3f9fd560bd7496ef172cef2eeb58105c8c85fa1546eb5a888`

```json
{
  "case.name": "pmma-rsf-0179-ramp-time-04of16",
  "loading.shear_ramp_time": 0.035
}
```

#### cases/rsf_0180_ramp_time_05.toml

SHA-256: `6318e55e2aaa749663e404a076d10fde7cf5ba96c4bb93ebf0f8c6320b817c5d`

```json
{
  "case.name": "pmma-rsf-0180-ramp-time-05of16",
  "loading.shear_ramp_time": 0.0383333333333333
}
```

#### cases/rsf_0181_ramp_time_06.toml

SHA-256: `4807ac7d1c92b1e7bea5fdc868f258fa644d9f9905aadf0e1fc54ed5b40e9141`

```json
{
  "case.name": "pmma-rsf-0181-ramp-time-06of16",
  "loading.shear_ramp_time": 0.0416666666666667
}
```

#### cases/rsf_0182_ramp_time_07.toml

SHA-256: `12acb7a4a99ce0e90ddfa028bd55326c810f2fe2bb549f8154c76da58ecd2d6d`

```json
{
  "case.name": "pmma-rsf-0182-ramp-time-07of16",
  "loading.shear_ramp_time": 0.045
}
```

#### cases/rsf_0183_ramp_time_08.toml

SHA-256: `ce3dfdc209764ae556b183f67af0662fcbdc897ca98e538462453cb466a0b014`

```json
{
  "case.name": "pmma-rsf-0183-ramp-time-08of16",
  "loading.shear_ramp_time": 0.0483333333333333
}
```

#### cases/rsf_0184_ramp_time_09.toml

SHA-256: `068fc7bc5825037b92d2a18df580399c433bb119ceaab3935b9b9f445d11c997`

```json
{
  "case.name": "pmma-rsf-0184-ramp-time-09of16",
  "loading.shear_ramp_time": 0.0516666666666667
}
```

#### cases/rsf_0185_ramp_time_10.toml

SHA-256: `fe0df5827a269ca47d013ef451d7111114c9e9db91eb0e7e85f609fb985b1bd4`

```json
{
  "case.name": "pmma-rsf-0185-ramp-time-10of16",
  "loading.shear_ramp_time": 0.055
}
```

#### cases/rsf_0186_ramp_time_11.toml

SHA-256: `83ed1a8361c0f7d261b5c49d52eccb38ce6bc9285d8bb8a5ee5d6d4673c55b3a`

```json
{
  "case.name": "pmma-rsf-0186-ramp-time-11of16",
  "loading.shear_ramp_time": 0.0583333333333333
}
```

#### cases/rsf_0187_ramp_time_12.toml

SHA-256: `f11bab01d0bc2482e83e2cf3697985fd1a0680386c466710ba52e75276ed6655`

```json
{
  "case.name": "pmma-rsf-0187-ramp-time-12of16",
  "loading.shear_ramp_time": 0.0616666666666667
}
```

#### cases/rsf_0188_ramp_time_13.toml

SHA-256: `d7b5bbad59e554b855104ecfb285a7df530c81410bb37a7d074ae3353996e946`

```json
{
  "case.name": "pmma-rsf-0188-ramp-time-13of16",
  "loading.shear_ramp_time": 0.065
}
```

#### cases/rsf_0189_ramp_time_14.toml

SHA-256: `9099dea47f5ff748e127d2419cd6474a6de5977f7365cd164331a6f03ac3c09a`

```json
{
  "case.name": "pmma-rsf-0189-ramp-time-14of16",
  "loading.shear_ramp_time": 0.0683333333333333
}
```

#### cases/rsf_0190_ramp_time_15.toml

SHA-256: `d285bd9cf54b3b855da9db24ffb1f9d3fdaad9b7683b16b65d060526bf2fb039`

```json
{
  "case.name": "pmma-rsf-0190-ramp-time-15of16",
  "loading.shear_ramp_time": 0.0716666666666667
}
```

#### cases/rsf_0191_ramp_time_16.toml

SHA-256: `1d3546a318c8cbe52321aaee040801b7609a484600c6861315a2b48480945b25`

```json
{
  "case.name": "pmma-rsf-0191-ramp-time-16of16",
  "loading.shear_ramp_time": 0.075
}
```

### A. TS0192-TS0207

Group base: `cases/rsf_0192_chamfer_depth_01.toml`

```json
{
  "case.name": "pmma-rsf-0192-chamfer-depth-01of16",
  "case.run_root": "runs",
  "geometry.moving.dimensions": [
    200.0,
    500.0
  ],
  "geometry.moving.leading_chamfer_along_fault": 0,
  "geometry.moving.leading_chamfer_perpendicular": 0,
  "geometry.moving.origin": [
    0.0,
    0.0
  ],
  "geometry.stationary.dimensions": [
    145.0,
    550.0
  ],
  "geometry.stationary.origin": [
    200.0,
    0.0
  ],
  "loading.lock_shear_edge_during_normal": true,
  "loading.normal_displacement": 0.691620986687549,
  "loading.normal_phase_time": 0.04,
  "loading.normal_ramp_time": 0.02,
  "loading.normal_stress_reference": 16.0,
  "loading.quasistatic_shear_fraction": 0.0,
  "loading.quasistatic_shear_ramp_time": 0.0,
  "loading.quasistatic_shear_start_time": 0.0,
  "loading.relax_tangential_contact_during_normal": false,
  "loading.shear_displacement_final": 2.45,
  "loading.shear_displacement_initial": 0.0,
  "loading.shear_phase_time": 0.075,
  "loading.shear_ramp_shape": "half-cosine",
  "loading.shear_ramp_time": 0.025,
  "loading.stop_coverage_fraction": 1.0,
  "loading.stop_max_y": 499,
  "loading.stop_min_y": 0.5,
  "loading.stop_on_rupture": true,
  "loading.stop_slip": 0.0003765049284695767,
  "loading.stop_velocity": 500.0,
  "material.density": 1.148e-09,
  "material.poisson_ratio": 0.2,
  "material.young_modulus": 7662.0,
  "numerics.cfl": 0.35,
  "numerics.contact_safety_factor": 0.5,
  "numerics.dtype": "float32",
  "numerics.mesh_size": 0.5,
  "numerics.operator_batch_size": 65536,
  "numerics.time_step": 1e-08,
  "output.bulk_normal_frames": 2,
  "output.bulk_shear_frames": 5200,
  "output.checkpoint_interval_minutes": 10.0,
  "output.compression": "lzf",
  "output.estimated_compression_ratio": 0.955,
  "output.include_initial_frame": false,
  "output.interface_normal_frames": 100,
  "output.interface_shear_frames": 50000,
  "output.maximum_dump_tb": 0.1,
  "output.store_bulk_strain": false,
  "output.store_bulk_velocity": false,
  "rsf.dynamic_calibration_velocity": 2000.0,
  "rsf.initial_friction": 0.8,
  "rsf.initial_steady_velocity": 0.0001,
  "rsf.leading.a": 0.006714285714285714,
  "rsf.leading.b": 0.005,
  "rsf.leading.dc": 0.0003765049284695767,
  "rsf.leading.f0": 0.8,
  "rsf.leading_length": 30.0,
  "rsf.leading_transition_length": 100.0,
  "rsf.loading.a": 0.005,
  "rsf.loading.b": 0.025819400653936703,
  "rsf.loading.dc": 0.0003765049284695767,
  "rsf.loading_length": 30.0,
  "rsf.loading_transition_length": 50.0,
  "rsf.middle.a": 0.005,
  "rsf.middle.b": 0.025819400653936703,
  "rsf.middle.dc": 0.0003765049284695767,
  "rsf.reference_state": 0.00033,
  "rsf.reference_velocity": 0.0001,
  "rsf.target_middle_dynamic_friction": 0.45,
  "rsf.transition_length": 50.0
}
```

#### cases/rsf_0192_chamfer_depth_01.toml

SHA-256: `6824b751088d008c249a4f9708e0105b56e74470809b6a1ae26f74ca06262b84`

Full group baseline above; no omitted values.

#### cases/rsf_0193_chamfer_depth_02.toml

SHA-256: `39042b48ebfeaed5443a5aabeb9058b53b1016ea13cc50030f8dd63afef4ce3c`

```json
{
  "case.name": "pmma-rsf-0193-chamfer-depth-02of16",
  "geometry.moving.leading_chamfer_along_fault": 20,
  "geometry.moving.leading_chamfer_perpendicular": 0.533333333333333,
  "loading.stop_max_y": 479
}
```

#### cases/rsf_0194_chamfer_depth_03.toml

SHA-256: `c81d640d318935bbb698d62f721551e7f2d2b9abdf4f1a9dd181c78a1ac677d1`

```json
{
  "case.name": "pmma-rsf-0194-chamfer-depth-03of16",
  "geometry.moving.leading_chamfer_along_fault": 20,
  "geometry.moving.leading_chamfer_perpendicular": 1.06666666666667,
  "loading.stop_max_y": 479
}
```

#### cases/rsf_0195_chamfer_depth_04.toml

SHA-256: `99e914810c9805734960ceb083f4d1205b86c7b09902be40251889b66982b225`

```json
{
  "case.name": "pmma-rsf-0195-chamfer-depth-04of16",
  "geometry.moving.leading_chamfer_along_fault": 20,
  "geometry.moving.leading_chamfer_perpendicular": 1.6,
  "loading.stop_max_y": 479
}
```

#### cases/rsf_0196_chamfer_depth_05.toml

SHA-256: `7036052b8b1fcb4003275b3ee5ca0c7372a4edcf486fef36223444d8bec473cc`

```json
{
  "case.name": "pmma-rsf-0196-chamfer-depth-05of16",
  "geometry.moving.leading_chamfer_along_fault": 20,
  "geometry.moving.leading_chamfer_perpendicular": 2.13333333333333,
  "loading.stop_max_y": 479
}
```

#### cases/rsf_0197_chamfer_depth_06.toml

SHA-256: `5951b76638122f74b514bba491a7731b9cb1456d48128aa1bc0e9a6e097957f0`

```json
{
  "case.name": "pmma-rsf-0197-chamfer-depth-06of16",
  "geometry.moving.leading_chamfer_along_fault": 20,
  "geometry.moving.leading_chamfer_perpendicular": 2.66666666666667,
  "loading.stop_max_y": 479
}
```

#### cases/rsf_0198_chamfer_depth_07.toml

SHA-256: `1708fc057dd0bf632819839a32209e0ec87bd79390c970884940a198100e0345`

```json
{
  "case.name": "pmma-rsf-0198-chamfer-depth-07of16",
  "geometry.moving.leading_chamfer_along_fault": 20,
  "geometry.moving.leading_chamfer_perpendicular": 3.2,
  "loading.stop_max_y": 479
}
```

#### cases/rsf_0199_chamfer_depth_08.toml

SHA-256: `bf1a19d1a2e9692228248aa05d850f0274571dbe60348e41f0cdcf6c55636326`

```json
{
  "case.name": "pmma-rsf-0199-chamfer-depth-08of16",
  "geometry.moving.leading_chamfer_along_fault": 20,
  "geometry.moving.leading_chamfer_perpendicular": 3.73333333333333,
  "loading.stop_max_y": 479
}
```

#### cases/rsf_0200_chamfer_depth_09.toml

SHA-256: `a36f257c3da279b94aa6e4ed74d02947098f9fea8bed4133e9c6bb56b2b7cc89`

```json
{
  "case.name": "pmma-rsf-0200-chamfer-depth-09of16",
  "geometry.moving.leading_chamfer_along_fault": 20,
  "geometry.moving.leading_chamfer_perpendicular": 4.26666666666667,
  "loading.stop_max_y": 479
}
```

#### cases/rsf_0201_chamfer_depth_10.toml

SHA-256: `86974e3928ce6cacd858d75d368bcc2406ac64e72b4cf047ad50b027ca02c335`

```json
{
  "case.name": "pmma-rsf-0201-chamfer-depth-10of16",
  "geometry.moving.leading_chamfer_along_fault": 20,
  "geometry.moving.leading_chamfer_perpendicular": 4.8,
  "loading.stop_max_y": 479
}
```

#### cases/rsf_0202_chamfer_depth_11.toml

SHA-256: `c9247dccb9cea5ea970c1e9a5395262968f8dcbd746ea2b4ffddf69263fbcd3d`

```json
{
  "case.name": "pmma-rsf-0202-chamfer-depth-11of16",
  "geometry.moving.leading_chamfer_along_fault": 20,
  "geometry.moving.leading_chamfer_perpendicular": 5.33333333333333,
  "loading.stop_max_y": 479
}
```

#### cases/rsf_0203_chamfer_depth_12.toml

SHA-256: `b110c71ecef70bddea4330e0835c356e1ad8f49bd8524b24217cc69dc4e9289a`

```json
{
  "case.name": "pmma-rsf-0203-chamfer-depth-12of16",
  "geometry.moving.leading_chamfer_along_fault": 20,
  "geometry.moving.leading_chamfer_perpendicular": 5.86666666666667,
  "loading.stop_max_y": 479
}
```

#### cases/rsf_0204_chamfer_depth_13.toml

SHA-256: `4250690aed525d78858779217f552ffae614834c5ac1e138b6e0c803471202d7`

```json
{
  "case.name": "pmma-rsf-0204-chamfer-depth-13of16",
  "geometry.moving.leading_chamfer_along_fault": 20,
  "geometry.moving.leading_chamfer_perpendicular": 6.4,
  "loading.stop_max_y": 479
}
```

#### cases/rsf_0205_chamfer_depth_14.toml

SHA-256: `bd8506d6a5d066dbcca97ba6233b73b608ab6ee668a148cb3d4acde66d6b929f`

```json
{
  "case.name": "pmma-rsf-0205-chamfer-depth-14of16",
  "geometry.moving.leading_chamfer_along_fault": 20,
  "geometry.moving.leading_chamfer_perpendicular": 6.93333333333333,
  "loading.stop_max_y": 479
}
```

#### cases/rsf_0206_chamfer_depth_15.toml

SHA-256: `a2215281f693b42fd03c577f6d2c8295bf97c315f66824d7e5e773e3e39e790c`

```json
{
  "case.name": "pmma-rsf-0206-chamfer-depth-15of16",
  "geometry.moving.leading_chamfer_along_fault": 20,
  "geometry.moving.leading_chamfer_perpendicular": 7.46666666666667,
  "loading.stop_max_y": 479
}
```

#### cases/rsf_0207_chamfer_depth_16.toml

SHA-256: `24744ad945c77b288c441f54553451c6edfbf075bf0dc0df1094f2ea57260d62`

```json
{
  "case.name": "pmma-rsf-0207-chamfer-depth-16of16",
  "geometry.moving.leading_chamfer_along_fault": 20,
  "geometry.moving.leading_chamfer_perpendicular": 8,
  "loading.stop_max_y": 479
}
```

### A. TS0208-TS0223

Group base: `cases/rsf_0208_normal_dip_01.toml`

```json
{
  "case.name": "pmma-rsf-0208-normal-dip-01of16",
  "case.run_root": "runs",
  "geometry.moving.dimensions": [
    200.0,
    500.0
  ],
  "geometry.moving.leading_chamfer_along_fault": 0.0,
  "geometry.moving.leading_chamfer_perpendicular": 0.0,
  "geometry.moving.origin": [
    0.0,
    0.0
  ],
  "geometry.stationary.dimensions": [
    145.0,
    550.0
  ],
  "geometry.stationary.origin": [
    200.0,
    0.0
  ],
  "loading.lock_shear_edge_during_normal": true,
  "loading.normal_displacement": 0.691620986687549,
  "loading.normal_displacement_leading_fraction": 1.1,
  "loading.normal_displacement_loading_fraction": 0.9,
  "loading.normal_phase_time": 0.04,
  "loading.normal_ramp_time": 0.02,
  "loading.normal_stress_reference": 16.0,
  "loading.quasistatic_shear_fraction": 0.0,
  "loading.quasistatic_shear_ramp_time": 0.0,
  "loading.quasistatic_shear_start_time": 0.0,
  "loading.relax_tangential_contact_during_normal": false,
  "loading.shear_displacement_final": 2.45,
  "loading.shear_displacement_initial": 0.0,
  "loading.shear_phase_time": 0.075,
  "loading.shear_ramp_shape": "half-cosine",
  "loading.shear_ramp_time": 0.075,
  "loading.stop_coverage_fraction": 1.0,
  "loading.stop_max_y": 499.0,
  "loading.stop_min_y": 0.5,
  "loading.stop_on_rupture": true,
  "loading.stop_slip": 0.0003765049284695767,
  "loading.stop_velocity": 500.0,
  "material.density": 1.148e-09,
  "material.poisson_ratio": 0.2,
  "material.young_modulus": 7662.0,
  "numerics.cfl": 0.35,
  "numerics.contact_safety_factor": 0.5,
  "numerics.dtype": "float32",
  "numerics.mesh_size": 0.5,
  "numerics.operator_batch_size": 65536,
  "numerics.time_step": 1e-08,
  "output.bulk_normal_frames": 2,
  "output.bulk_shear_frames": 5200,
  "output.checkpoint_interval_minutes": 10.0,
  "output.compression": "lzf",
  "output.estimated_compression_ratio": 0.955,
  "output.include_initial_frame": false,
  "output.interface_normal_frames": 100,
  "output.interface_shear_frames": 50000,
  "output.maximum_dump_tb": 0.1,
  "output.store_bulk_strain": false,
  "output.store_bulk_velocity": false,
  "rsf.dynamic_calibration_velocity": 2000.0,
  "rsf.initial_friction": 0.8,
  "rsf.initial_steady_velocity": 0.0001,
  "rsf.leading.a": 0.006714285714285714,
  "rsf.leading.b": 0.005,
  "rsf.leading.dc": 0.0003765049284695767,
  "rsf.leading.f0": 0.8,
  "rsf.leading_length": 30.0,
  "rsf.leading_transition_length": 100.0,
  "rsf.loading.a": 0.005,
  "rsf.loading.b": 0.025819400653936703,
  "rsf.loading.dc": 0.0003765049284695767,
  "rsf.loading_length": 30.0,
  "rsf.loading_transition_length": 50.0,
  "rsf.middle.a": 0.005,
  "rsf.middle.b": 0.025819400653936703,
  "rsf.middle.dc": 0.0003765049284695767,
  "rsf.reference_state": 0.00033,
  "rsf.reference_velocity": 0.0001,
  "rsf.target_middle_dynamic_friction": 0.45,
  "rsf.transition_length": 50.0
}
```

#### cases/rsf_0208_normal_dip_01.toml

SHA-256: `b2ff78f8ee912729ccda4e6cc59e782c133e7b5ca917419df9787710132b4ba3`

Full group baseline above; no omitted values.

#### cases/rsf_0209_normal_dip_02.toml

SHA-256: `94dc0030a7f6916a2775b9b46fe7a8b0fdef99fa01dad9c86f714332b25dcf8f`

```json
{
  "case.name": "pmma-rsf-0209-normal-dip-02of16",
  "loading.normal_displacement_leading_fraction": 1.08666666666667,
  "loading.normal_displacement_loading_fraction": 0.913333333333333
}
```

#### cases/rsf_0210_normal_dip_03.toml

SHA-256: `bf1c80e9d80044298ac552728cdf3fd84a8ae711c9f73b48b7dd9d40cffb9360`

```json
{
  "case.name": "pmma-rsf-0210-normal-dip-03of16",
  "loading.normal_displacement_leading_fraction": 1.07333333333333,
  "loading.normal_displacement_loading_fraction": 0.926666666666667
}
```

#### cases/rsf_0211_normal_dip_04.toml

SHA-256: `0859329ee6f8397d96ae6439aadef3e46d06688478c946e329c97279dc1a8789`

```json
{
  "case.name": "pmma-rsf-0211-normal-dip-04of16",
  "loading.normal_displacement_leading_fraction": 1.06,
  "loading.normal_displacement_loading_fraction": 0.94
}
```

#### cases/rsf_0212_normal_dip_05.toml

SHA-256: `64e767e96b0693c52f063e99b2cd0f8e8c2b175086eb58cc1cc25df9466af2ca`

```json
{
  "case.name": "pmma-rsf-0212-normal-dip-05of16",
  "loading.normal_displacement_leading_fraction": 1.04666666666667,
  "loading.normal_displacement_loading_fraction": 0.953333333333333
}
```

#### cases/rsf_0213_normal_dip_06.toml

SHA-256: `f686ba486cb161c15f540ceccc436ec027ab3cef13cd3d43fb222c838b7323a2`

```json
{
  "case.name": "pmma-rsf-0213-normal-dip-06of16",
  "loading.normal_displacement_leading_fraction": 1.03333333333333,
  "loading.normal_displacement_loading_fraction": 0.966666666666667
}
```

#### cases/rsf_0214_normal_dip_07.toml

SHA-256: `c988c13a7b3bca724400c26587ded7583c63b8dfd60c96be528f1f5ad27c84e7`

```json
{
  "case.name": "pmma-rsf-0214-normal-dip-07of16",
  "loading.normal_displacement_leading_fraction": 1.02,
  "loading.normal_displacement_loading_fraction": 0.98
}
```

#### cases/rsf_0215_normal_dip_08.toml

SHA-256: `d5ae4d133809078742d116349e45e6605a1ce97910a60a7a3269bdef6dcc3a92`

```json
{
  "case.name": "pmma-rsf-0215-normal-dip-08of16",
  "loading.normal_displacement_leading_fraction": 1.00666666666667,
  "loading.normal_displacement_loading_fraction": 0.993333333333333
}
```

#### cases/rsf_0216_normal_dip_09.toml

SHA-256: `a8357860de88e802a23eb1244591a43dca50b3e11e08eba8d1c3eade9a0753ad`

```json
{
  "case.name": "pmma-rsf-0216-normal-dip-09of16",
  "loading.normal_displacement_leading_fraction": 0.993333333333333,
  "loading.normal_displacement_loading_fraction": 1.00666666666667
}
```

#### cases/rsf_0217_normal_dip_10.toml

SHA-256: `098852003f3fad958597b28a26183e5752aeef6ca68e0389df47b47fa4c905a5`

```json
{
  "case.name": "pmma-rsf-0217-normal-dip-10of16",
  "loading.normal_displacement_leading_fraction": 0.98,
  "loading.normal_displacement_loading_fraction": 1.02
}
```

#### cases/rsf_0218_normal_dip_11.toml

SHA-256: `58fb53721ba064f650b924804adb5d7fb9ff60c4dc9ab6ac45d336ebd4ef9b5c`

```json
{
  "case.name": "pmma-rsf-0218-normal-dip-11of16",
  "loading.normal_displacement_leading_fraction": 0.966666666666667,
  "loading.normal_displacement_loading_fraction": 1.03333333333333
}
```

#### cases/rsf_0219_normal_dip_12.toml

SHA-256: `200dea0c65d7dcde7c0ac3c0cb8169926e3021e3dd533cf2fa9e55342a9ae9af`

```json
{
  "case.name": "pmma-rsf-0219-normal-dip-12of16",
  "loading.normal_displacement_leading_fraction": 0.953333333333333,
  "loading.normal_displacement_loading_fraction": 1.04666666666667
}
```

#### cases/rsf_0220_normal_dip_13.toml

SHA-256: `6349a90834d9cbab84fc9855ec713f59d680fc4391e25ca84c177ff4c0871511`

```json
{
  "case.name": "pmma-rsf-0220-normal-dip-13of16",
  "loading.normal_displacement_leading_fraction": 0.94,
  "loading.normal_displacement_loading_fraction": 1.06
}
```

#### cases/rsf_0221_normal_dip_14.toml

SHA-256: `70cda151fb7e2a98cbf9c9c9cbaf2a9f0db81f307ac731f98c45af9e48eab617`

```json
{
  "case.name": "pmma-rsf-0221-normal-dip-14of16",
  "loading.normal_displacement_leading_fraction": 0.926666666666667,
  "loading.normal_displacement_loading_fraction": 1.07333333333333
}
```

#### cases/rsf_0222_normal_dip_15.toml

SHA-256: `e03fcba6c4050b6a9868f1b5f12f664e6acceac998cd790aacff8a7a4eba6f64`

```json
{
  "case.name": "pmma-rsf-0222-normal-dip-15of16",
  "loading.normal_displacement_leading_fraction": 0.913333333333333,
  "loading.normal_displacement_loading_fraction": 1.08666666666667
}
```

#### cases/rsf_0223_normal_dip_16.toml

SHA-256: `e088c87b93b28daf4a3fe658ef3dd17ee0d1f867cc36c65596710d8f87748b69`

```json
{
  "case.name": "pmma-rsf-0223-normal-dip-16of16",
  "loading.normal_displacement_leading_fraction": 0.9,
  "loading.normal_displacement_loading_fraction": 1.1
}
```

### A. TS0224-TS0239

Group base: `cases/rsf_0224_normal_dip20_outer_01.toml`

```json
{
  "case.name": "pmma-rsf-0224-normal-dip20-outer-01of16",
  "case.run_root": "runs",
  "geometry.moving.dimensions": [
    200.0,
    500.0
  ],
  "geometry.moving.leading_chamfer_along_fault": 0.0,
  "geometry.moving.leading_chamfer_perpendicular": 0.0,
  "geometry.moving.origin": [
    0.0,
    0.0
  ],
  "geometry.stationary.dimensions": [
    145.0,
    550.0
  ],
  "geometry.stationary.origin": [
    200.0,
    0.0
  ],
  "loading.lock_shear_edge_during_normal": true,
  "loading.normal_displacement": 0.691620986687549,
  "loading.normal_displacement_leading_fraction": 1.2,
  "loading.normal_displacement_loading_fraction": 0.8,
  "loading.normal_phase_time": 0.04,
  "loading.normal_ramp_time": 0.02,
  "loading.normal_stress_reference": 16.0,
  "loading.quasistatic_shear_fraction": 0.0,
  "loading.quasistatic_shear_ramp_time": 0.0,
  "loading.quasistatic_shear_start_time": 0.0,
  "loading.relax_tangential_contact_during_normal": false,
  "loading.shear_displacement_final": 2.45,
  "loading.shear_displacement_initial": 0.0,
  "loading.shear_phase_time": 0.075,
  "loading.shear_ramp_shape": "half-cosine",
  "loading.shear_ramp_time": 0.075,
  "loading.stop_coverage_fraction": 1.0,
  "loading.stop_max_y": 499.0,
  "loading.stop_min_y": 0.5,
  "loading.stop_on_rupture": true,
  "loading.stop_slip": 0.0003765049284695767,
  "loading.stop_velocity": 500.0,
  "material.density": 1.148e-09,
  "material.poisson_ratio": 0.2,
  "material.young_modulus": 7662.0,
  "numerics.cfl": 0.35,
  "numerics.contact_safety_factor": 0.5,
  "numerics.dtype": "float32",
  "numerics.mesh_size": 0.5,
  "numerics.operator_batch_size": 65536,
  "numerics.time_step": 1e-08,
  "output.bulk_normal_frames": 2,
  "output.bulk_shear_frames": 5200,
  "output.checkpoint_interval_minutes": 10.0,
  "output.compression": "lzf",
  "output.estimated_compression_ratio": 0.955,
  "output.include_initial_frame": false,
  "output.interface_normal_frames": 100,
  "output.interface_shear_frames": 50000,
  "output.maximum_dump_tb": 0.1,
  "output.store_bulk_strain": false,
  "output.store_bulk_velocity": false,
  "rsf.dynamic_calibration_velocity": 2000.0,
  "rsf.initial_friction": 0.8,
  "rsf.initial_steady_velocity": 0.0001,
  "rsf.leading.a": 0.006714285714285714,
  "rsf.leading.b": 0.005,
  "rsf.leading.dc": 0.0003765049284695767,
  "rsf.leading.f0": 0.8,
  "rsf.leading_length": 30.0,
  "rsf.leading_transition_length": 100.0,
  "rsf.loading.a": 0.005,
  "rsf.loading.b": 0.025819400653936703,
  "rsf.loading.dc": 0.0003765049284695767,
  "rsf.loading_length": 30.0,
  "rsf.loading_transition_length": 50.0,
  "rsf.middle.a": 0.005,
  "rsf.middle.b": 0.025819400653936703,
  "rsf.middle.dc": 0.0003765049284695767,
  "rsf.reference_state": 0.00033,
  "rsf.reference_velocity": 0.0001,
  "rsf.target_middle_dynamic_friction": 0.45,
  "rsf.transition_length": 50.0
}
```

#### cases/rsf_0224_normal_dip20_outer_01.toml

SHA-256: `8e29456f0c49eb6e9a317dbf33c516bed04d8f68c4152d4460598b0a1da976e0`

Full group baseline above; no omitted values.

#### cases/rsf_0225_normal_dip20_outer_02.toml

SHA-256: `4046b7f35a037f84f2af6dbdd47878bfc99a21ca16b353dd50388b3188a44862`

```json
{
  "case.name": "pmma-rsf-0225-normal-dip20-outer-02of16",
  "loading.normal_displacement_leading_fraction": 1.1875,
  "loading.normal_displacement_loading_fraction": 0.8125
}
```

#### cases/rsf_0226_normal_dip20_outer_03.toml

SHA-256: `2277d8bad035a2ebc598fe2186fd57c9b17abc2571fcf6a2c89ec6e3759eb6ef`

```json
{
  "case.name": "pmma-rsf-0226-normal-dip20-outer-03of16",
  "loading.normal_displacement_leading_fraction": 1.175,
  "loading.normal_displacement_loading_fraction": 0.825
}
```

#### cases/rsf_0227_normal_dip20_outer_04.toml

SHA-256: `717c95f33897b4c48e2b30d4a3a304ff158068afc27a6445b853865c5808c706`

```json
{
  "case.name": "pmma-rsf-0227-normal-dip20-outer-04of16",
  "loading.normal_displacement_leading_fraction": 1.1625,
  "loading.normal_displacement_loading_fraction": 0.8375
}
```

#### cases/rsf_0228_normal_dip20_outer_05.toml

SHA-256: `f464bd637b85dc140c7fbe60115121458784960da206d880c2882a0008e42620`

```json
{
  "case.name": "pmma-rsf-0228-normal-dip20-outer-05of16",
  "loading.normal_displacement_leading_fraction": 1.15,
  "loading.normal_displacement_loading_fraction": 0.85
}
```

#### cases/rsf_0229_normal_dip20_outer_06.toml

SHA-256: `047c5ab096badbcd99e2061f726efca948fca5276ab9f8a98e676c0f51ff9163`

```json
{
  "case.name": "pmma-rsf-0229-normal-dip20-outer-06of16",
  "loading.normal_displacement_leading_fraction": 1.1375,
  "loading.normal_displacement_loading_fraction": 0.8625
}
```

#### cases/rsf_0230_normal_dip20_outer_07.toml

SHA-256: `9b707bf5979fe1e62612a45407bfa557bd21f1f8694b3178376f0fd40b7d273d`

```json
{
  "case.name": "pmma-rsf-0230-normal-dip20-outer-07of16",
  "loading.normal_displacement_leading_fraction": 1.125,
  "loading.normal_displacement_loading_fraction": 0.875
}
```

#### cases/rsf_0231_normal_dip20_outer_08.toml

SHA-256: `d9c7e4ac43047f92eb53c3ce0d4538b2a23961efe513c8380d62baa9a9259807`

```json
{
  "case.name": "pmma-rsf-0231-normal-dip20-outer-08of16",
  "loading.normal_displacement_leading_fraction": 1.1125,
  "loading.normal_displacement_loading_fraction": 0.8875
}
```

#### cases/rsf_0232_normal_dip20_outer_09.toml

SHA-256: `460000a7875c955f4f5d33a12cfce10900b04b04605a4e760eab9efb966a2c5b`

```json
{
  "case.name": "pmma-rsf-0232-normal-dip20-outer-09of16",
  "loading.normal_displacement_leading_fraction": 0.8875,
  "loading.normal_displacement_loading_fraction": 1.1125
}
```

#### cases/rsf_0233_normal_dip20_outer_10.toml

SHA-256: `23560b7bda32ca6bc04e08c10462c2cffe448d89b9df519cf43aaabf528f5156`

```json
{
  "case.name": "pmma-rsf-0233-normal-dip20-outer-10of16",
  "loading.normal_displacement_leading_fraction": 0.875,
  "loading.normal_displacement_loading_fraction": 1.125
}
```

#### cases/rsf_0234_normal_dip20_outer_11.toml

SHA-256: `412841f9e6becd624940f423a6b12ce117c88ad5b1d127d8404999513a19a0ab`

```json
{
  "case.name": "pmma-rsf-0234-normal-dip20-outer-11of16",
  "loading.normal_displacement_leading_fraction": 0.8625,
  "loading.normal_displacement_loading_fraction": 1.1375
}
```

#### cases/rsf_0235_normal_dip20_outer_12.toml

SHA-256: `6b007d57a35f83403db4ee8c70fd43af7438375ab3a599972584118d6da38063`

```json
{
  "case.name": "pmma-rsf-0235-normal-dip20-outer-12of16",
  "loading.normal_displacement_leading_fraction": 0.85,
  "loading.normal_displacement_loading_fraction": 1.15
}
```

#### cases/rsf_0236_normal_dip20_outer_13.toml

SHA-256: `f223cd05f6b86844decfe81b0171ade394746c8a651dc584635e4d0957ce731c`

```json
{
  "case.name": "pmma-rsf-0236-normal-dip20-outer-13of16",
  "loading.normal_displacement_leading_fraction": 0.8375,
  "loading.normal_displacement_loading_fraction": 1.1625
}
```

#### cases/rsf_0237_normal_dip20_outer_14.toml

SHA-256: `ff5842db410c436224f38d4ce61777ff97a997806b6d7bc5fefa5da940fde3cb`

```json
{
  "case.name": "pmma-rsf-0237-normal-dip20-outer-14of16",
  "loading.normal_displacement_leading_fraction": 0.825,
  "loading.normal_displacement_loading_fraction": 1.175
}
```

#### cases/rsf_0238_normal_dip20_outer_15.toml

SHA-256: `0bb59a57cb6c7755fe7d9a297de602eaa5c0fb46cd050858945407ffde88df2c`

```json
{
  "case.name": "pmma-rsf-0238-normal-dip20-outer-15of16",
  "loading.normal_displacement_leading_fraction": 0.8125,
  "loading.normal_displacement_loading_fraction": 1.1875
}
```

#### cases/rsf_0239_normal_dip20_outer_16.toml

SHA-256: `d7ba5583951dd8657ace4f9fc474f8756d4b06b59b2f525549f7620f29e03efa`

```json
{
  "case.name": "pmma-rsf-0239-normal-dip20-outer-16of16",
  "loading.normal_displacement_leading_fraction": 0.8,
  "loading.normal_displacement_loading_fraction": 1.2
}
```

### A. TS0240-TS0255

Group base: `cases/rsf_0240_normal_stress_01.toml`

```json
{
  "case.name": "pmma-rsf-0240-normal-stress-01of16",
  "case.run_root": "runs",
  "geometry.moving.dimensions": [
    200.0,
    500.0
  ],
  "geometry.moving.leading_chamfer_along_fault": 0.0,
  "geometry.moving.leading_chamfer_perpendicular": 0.0,
  "geometry.moving.origin": [
    0.0,
    0.0
  ],
  "geometry.stationary.dimensions": [
    145.0,
    550.0
  ],
  "geometry.stationary.origin": [
    200.0,
    0.0
  ],
  "loading.lock_shear_edge_during_normal": true,
  "loading.normal_displacement": 0.691620986687549,
  "loading.normal_loading_mode": "stress",
  "loading.normal_phase_time": 0.04,
  "loading.normal_ramp_time": 0.02,
  "loading.normal_stress_reference": 17,
  "loading.quasistatic_shear_fraction": 0.0,
  "loading.quasistatic_shear_ramp_time": 0.0,
  "loading.quasistatic_shear_start_time": 0.0,
  "loading.relax_tangential_contact_during_normal": false,
  "loading.shear_displacement_final": 2.45,
  "loading.shear_displacement_initial": 0.0,
  "loading.shear_phase_time": 0.075,
  "loading.shear_ramp_shape": "half-cosine",
  "loading.shear_ramp_time": 0.075,
  "loading.stop_coverage_fraction": 1.0,
  "loading.stop_max_y": 499.0,
  "loading.stop_min_y": 0.5,
  "loading.stop_on_rupture": true,
  "loading.stop_slip": 0.0003765049284695767,
  "loading.stop_velocity": 500.0,
  "material.density": 1.148e-09,
  "material.poisson_ratio": 0.2,
  "material.young_modulus": 7662.0,
  "numerics.cfl": 0.35,
  "numerics.contact_safety_factor": 0.5,
  "numerics.dtype": "float32",
  "numerics.mesh_size": 0.5,
  "numerics.operator_batch_size": 65536,
  "numerics.time_step": 1e-08,
  "output.bulk_normal_frames": 2,
  "output.bulk_shear_frames": 5200,
  "output.checkpoint_interval_minutes": 10.0,
  "output.compression": "lzf",
  "output.estimated_compression_ratio": 0.955,
  "output.include_initial_frame": false,
  "output.interface_normal_frames": 100,
  "output.interface_shear_frames": 50000,
  "output.maximum_dump_tb": 0.1,
  "output.store_bulk_strain": false,
  "output.store_bulk_velocity": false,
  "rsf.dynamic_calibration_velocity": 2000.0,
  "rsf.initial_friction": 0.8,
  "rsf.initial_steady_velocity": 0.0001,
  "rsf.leading.a": 0.006714285714285714,
  "rsf.leading.b": 0.005,
  "rsf.leading.dc": 0.0003765049284695767,
  "rsf.leading.f0": 0.8,
  "rsf.leading_length": 30.0,
  "rsf.leading_transition_length": 100.0,
  "rsf.loading.a": 0.005,
  "rsf.loading.b": 0.025819400653936703,
  "rsf.loading.dc": 0.0003765049284695767,
  "rsf.loading_length": 30.0,
  "rsf.loading_transition_length": 50.0,
  "rsf.middle.a": 0.005,
  "rsf.middle.b": 0.025819400653936703,
  "rsf.middle.dc": 0.0003765049284695767,
  "rsf.reference_state": 0.00033,
  "rsf.reference_velocity": 0.0001,
  "rsf.target_middle_dynamic_friction": 0.45,
  "rsf.transition_length": 50.0
}
```

#### cases/rsf_0240_normal_stress_01.toml

SHA-256: `c5618ee9a6c6e0155ef489bdba9e4e29aea705b85f10b922e2b58093e7332e06`

Full group baseline above; no omitted values.

#### cases/rsf_0241_normal_stress_02.toml

SHA-256: `80a787a55e439c96513dee079af7c9bb8cd38ec4245728bbb39d26d537660f97`

```json
{
  "case.name": "pmma-rsf-0241-normal-stress-02of16",
  "loading.normal_stress_reference": 18
}
```

#### cases/rsf_0242_normal_stress_03.toml

SHA-256: `c10a479c9e07af1d77bbf642ee62f124b885aeb0caa0bdebefb5464827564488`

```json
{
  "case.name": "pmma-rsf-0242-normal-stress-03of16",
  "loading.normal_stress_reference": 19
}
```

#### cases/rsf_0243_normal_stress_04.toml

SHA-256: `811cfd0542d6d28aff0887aa489cfd905e657d7fe85431859624d0333e342ed6`

```json
{
  "case.name": "pmma-rsf-0243-normal-stress-04of16",
  "loading.normal_stress_reference": 20
}
```

#### cases/rsf_0244_normal_stress_05.toml

SHA-256: `57fba100521e6d539dadb9b6d149c54a6ccf45d8cbd40636e90eaffb5a403fb3`

```json
{
  "case.name": "pmma-rsf-0244-normal-stress-05of16",
  "loading.normal_stress_reference": 21
}
```

#### cases/rsf_0245_normal_stress_06.toml

SHA-256: `2afb4b6ca113d3bed70a2135b793826658b91def49a95618707c1e3570b9b7f9`

```json
{
  "case.name": "pmma-rsf-0245-normal-stress-06of16",
  "loading.normal_stress_reference": 22
}
```

#### cases/rsf_0246_normal_stress_07.toml

SHA-256: `d2851518cb4dcad8d756eb51f624f98671504202b40f982967492c0d763e9f1d`

```json
{
  "case.name": "pmma-rsf-0246-normal-stress-07of16",
  "loading.normal_stress_reference": 23
}
```

#### cases/rsf_0247_normal_stress_08.toml

SHA-256: `8ff8e625fb6e217b3c40fddcd316e941e15268df3469162429c92da6edde9ee8`

```json
{
  "case.name": "pmma-rsf-0247-normal-stress-08of16",
  "loading.normal_stress_reference": 24
}
```

#### cases/rsf_0248_normal_stress_09.toml

SHA-256: `72042c20e545f0e231470abf062c204b1930bb9cc83c7f60806f75959ba5e48f`

```json
{
  "case.name": "pmma-rsf-0248-normal-stress-09of16",
  "loading.normal_stress_reference": 25
}
```

#### cases/rsf_0249_normal_stress_10.toml

SHA-256: `a5ff60bedd4c96719537e1dbe3a5e1b3804ac55001f4b03597c4f41033544d69`

```json
{
  "case.name": "pmma-rsf-0249-normal-stress-10of16",
  "loading.normal_stress_reference": 26
}
```

#### cases/rsf_0250_normal_stress_11.toml

SHA-256: `de28429224858d78e42c159b63073c4e02ebff9bf3e293c1e85a412f2b4ea40d`

```json
{
  "case.name": "pmma-rsf-0250-normal-stress-11of16",
  "loading.normal_stress_reference": 27
}
```

#### cases/rsf_0251_normal_stress_12.toml

SHA-256: `1bc124e2336b7f911d9f6c61adb2f391686dcffc835926fa1400ab873c780f63`

```json
{
  "case.name": "pmma-rsf-0251-normal-stress-12of16",
  "loading.normal_stress_reference": 28
}
```

#### cases/rsf_0252_normal_stress_13.toml

SHA-256: `e547c5160161490516a483d407133e5ceeb38217a92cc46167e8a175f7fb9786`

```json
{
  "case.name": "pmma-rsf-0252-normal-stress-13of16",
  "loading.normal_stress_reference": 29
}
```

#### cases/rsf_0253_normal_stress_14.toml

SHA-256: `8145e9f6f763b64f3d83097c804346e419ee72194cba74b74fa66aa1b47b9278`

```json
{
  "case.name": "pmma-rsf-0253-normal-stress-14of16",
  "loading.normal_stress_reference": 30
}
```

#### cases/rsf_0254_normal_stress_15.toml

SHA-256: `bd36b499d8bb864a5af5f1b210285b3c5fa92d9610738dbbec354c680fb86824`

```json
{
  "case.name": "pmma-rsf-0254-normal-stress-15of16",
  "loading.normal_stress_reference": 31
}
```

#### cases/rsf_0255_normal_stress_16.toml

SHA-256: `427139d28109084bcd901f8e3978ac11a1c3735f1ffd668d61859bb0204e3428`

```json
{
  "case.name": "pmma-rsf-0255-normal-stress-16of16",
  "loading.normal_stress_reference": 32
}
```

### A. TS0256-TS0271

Group base: `cases/rsf_0256_leading_transition_01.toml`

```json
{
  "case.name": "pmma-rsf-0256-leading-transition-01of16",
  "case.run_root": "runs",
  "geometry.moving.dimensions": [
    200.0,
    500.0
  ],
  "geometry.moving.leading_chamfer_along_fault": 0.0,
  "geometry.moving.leading_chamfer_perpendicular": 0.0,
  "geometry.moving.origin": [
    0.0,
    0.0
  ],
  "geometry.stationary.dimensions": [
    145.0,
    550.0
  ],
  "geometry.stationary.origin": [
    200.0,
    0.0
  ],
  "loading.lock_shear_edge_during_normal": true,
  "loading.normal_displacement": 0.691620986687549,
  "loading.normal_loading_mode": "stress",
  "loading.normal_phase_time": 0.04,
  "loading.normal_ramp_time": 0.02,
  "loading.normal_stress_reference": 16.0,
  "loading.quasistatic_shear_fraction": 0.0,
  "loading.quasistatic_shear_ramp_time": 0.0,
  "loading.quasistatic_shear_start_time": 0.0,
  "loading.relax_tangential_contact_during_normal": false,
  "loading.shear_displacement_final": 2.45,
  "loading.shear_displacement_initial": 0.0,
  "loading.shear_phase_time": 0.075,
  "loading.shear_ramp_shape": "half-cosine",
  "loading.shear_ramp_time": 0.075,
  "loading.stop_coverage_fraction": 1.0,
  "loading.stop_max_y": 499.0,
  "loading.stop_min_y": 0.5,
  "loading.stop_on_rupture": true,
  "loading.stop_slip": 0.0003765049284695767,
  "loading.stop_velocity": 500.0,
  "material.density": 1.148e-09,
  "material.poisson_ratio": 0.2,
  "material.young_modulus": 7662.0,
  "numerics.cfl": 0.35,
  "numerics.contact_safety_factor": 0.5,
  "numerics.dtype": "float32",
  "numerics.mesh_size": 0.5,
  "numerics.operator_batch_size": 65536,
  "numerics.time_step": 1e-08,
  "output.bulk_normal_frames": 2,
  "output.bulk_shear_frames": 5200,
  "output.checkpoint_interval_minutes": 10.0,
  "output.compression": "lzf",
  "output.estimated_compression_ratio": 0.955,
  "output.include_initial_frame": false,
  "output.interface_normal_frames": 100,
  "output.interface_shear_frames": 50000,
  "output.maximum_dump_tb": 0.1,
  "output.store_bulk_strain": false,
  "output.store_bulk_velocity": false,
  "rsf.dynamic_calibration_velocity": 2000.0,
  "rsf.initial_friction": 0.8,
  "rsf.initial_steady_velocity": 0.0001,
  "rsf.leading.a": 0.006714285714285714,
  "rsf.leading.b": 0.005,
  "rsf.leading.dc": 0.0003765049284695767,
  "rsf.leading.f0": 0.8,
  "rsf.leading_length": 30.0,
  "rsf.leading_transition_length": 100,
  "rsf.loading.a": 0.005,
  "rsf.loading.b": 0.025819400653936703,
  "rsf.loading.dc": 0.0003765049284695767,
  "rsf.loading_length": 30.0,
  "rsf.loading_transition_length": 50.0,
  "rsf.middle.a": 0.005,
  "rsf.middle.b": 0.025819400653936703,
  "rsf.middle.dc": 0.0003765049284695767,
  "rsf.reference_state": 0.00033,
  "rsf.reference_velocity": 0.0001,
  "rsf.target_middle_dynamic_friction": 0.45,
  "rsf.transition_length": 50.0
}
```

#### cases/rsf_0256_leading_transition_01.toml

SHA-256: `f403f89f11e135a4c3f1f3a26683142f02fc1771c2054ef205599ed7c90b4b34`

Full group baseline above; no omitted values.

#### cases/rsf_0257_leading_transition_02.toml

SHA-256: `d47c44957d494ea806fabdcb2dce936d779c79a11b8a45dd135bcffc61408d17`

```json
{
  "case.name": "pmma-rsf-0257-leading-transition-02of16",
  "rsf.leading_transition_length": 93.3333333333333
}
```

#### cases/rsf_0258_leading_transition_03.toml

SHA-256: `5774fa56f2bbb0c699d93b84633f73acdf21ce467304b481ca7a74dddd73520c`

```json
{
  "case.name": "pmma-rsf-0258-leading-transition-03of16",
  "rsf.leading_transition_length": 86.6666666666667
}
```

#### cases/rsf_0259_leading_transition_04.toml

SHA-256: `27fe25e1dfe60d73b82c265268beda3d4e7c0c60eb8cc6ef780d7bc9a6b857dc`

```json
{
  "case.name": "pmma-rsf-0259-leading-transition-04of16",
  "rsf.leading_transition_length": 80
}
```

#### cases/rsf_0260_leading_transition_05.toml

SHA-256: `478070433bd2317e374709e1e9deceee92c301cf7ed688df40f9318fb49f8caf`

```json
{
  "case.name": "pmma-rsf-0260-leading-transition-05of16",
  "rsf.leading_transition_length": 73.3333333333333
}
```

#### cases/rsf_0261_leading_transition_06.toml

SHA-256: `0175de9dc31a26a20617f5c86a164b9b08ecc156bd2537343ab05f788ee6006c`

```json
{
  "case.name": "pmma-rsf-0261-leading-transition-06of16",
  "rsf.leading_transition_length": 66.6666666666667
}
```

#### cases/rsf_0262_leading_transition_07.toml

SHA-256: `395f7ec86951fb8d6684482aa6e8cfca592c59aa436217b76cc57e22bca71ff5`

```json
{
  "case.name": "pmma-rsf-0262-leading-transition-07of16",
  "rsf.leading_transition_length": 60
}
```

#### cases/rsf_0263_leading_transition_08.toml

SHA-256: `b5824dc96372b706d5400294b2a2ecace24aad96088b5bf2101afefd42a5e020`

```json
{
  "case.name": "pmma-rsf-0263-leading-transition-08of16",
  "rsf.leading_transition_length": 53.3333333333333
}
```

#### cases/rsf_0264_leading_transition_09.toml

SHA-256: `d9a8963f0c5d9e75c786af84d4ad1833f43f01854cfcf5afafc40a4d01ff71c8`

```json
{
  "case.name": "pmma-rsf-0264-leading-transition-09of16",
  "rsf.leading_transition_length": 46.6666666666667
}
```

#### cases/rsf_0265_leading_transition_10.toml

SHA-256: `0492724fe860984f69423b5a7fe040f6c292e478a6b96e1059275c91c4b166c3`

```json
{
  "case.name": "pmma-rsf-0265-leading-transition-10of16",
  "rsf.leading_transition_length": 40
}
```

#### cases/rsf_0266_leading_transition_11.toml

SHA-256: `35f41bfcc2b8f3ff7199e9cfc43a7720bef97daff726f1ebc8754155a670a0b7`

```json
{
  "case.name": "pmma-rsf-0266-leading-transition-11of16",
  "rsf.leading_transition_length": 33.3333333333333
}
```

#### cases/rsf_0267_leading_transition_12.toml

SHA-256: `91204a37f9ee33693f73e4f1617ae077959d1a8f9e8d06595f2f010cd33d3e85`

```json
{
  "case.name": "pmma-rsf-0267-leading-transition-12of16",
  "rsf.leading_transition_length": 26.6666666666667
}
```

#### cases/rsf_0268_leading_transition_13.toml

SHA-256: `d1b1d2faf17449ad461a2dd0b38290fa9db110b6a6f67d6ea7df449689875d0e`

```json
{
  "case.name": "pmma-rsf-0268-leading-transition-13of16",
  "rsf.leading_transition_length": 20
}
```

#### cases/rsf_0269_leading_transition_14.toml

SHA-256: `f7510ce2c400bb79a4728c64f79d247f08ceb8803a1894d31d1d322d722b9011`

```json
{
  "case.name": "pmma-rsf-0269-leading-transition-14of16",
  "rsf.leading_transition_length": 13.3333333333333
}
```

#### cases/rsf_0270_leading_transition_15.toml

SHA-256: `3b7cb0e3770300beeb8a809e1664836688b96a9db94634f1600d314db4179de2`

```json
{
  "case.name": "pmma-rsf-0270-leading-transition-15of16",
  "rsf.leading_transition_length": 6.66666666666667
}
```

#### cases/rsf_0271_leading_transition_16.toml

SHA-256: `3a02a38f6411eaf9b79b4cf7f662d45685f76927e31829c3e8a7cf17792cfd75`

```json
{
  "case.name": "pmma-rsf-0271-leading-transition-16of16",
  "rsf.leading_transition_length": 0
}
```

### A. TS0272-TS0287

Group base: `cases/rsf_0272_czm_xc_01.toml`

```json
{
  "case.name": "pmma-rsf-0272-czm-xc-01of16",
  "case.run_root": "runs",
  "geometry.moving.dimensions": [
    200.0,
    500.0
  ],
  "geometry.moving.leading_chamfer_along_fault": 0.0,
  "geometry.moving.leading_chamfer_perpendicular": 0.0,
  "geometry.moving.origin": [
    0.0,
    0.0
  ],
  "geometry.stationary.dimensions": [
    145.0,
    550.0
  ],
  "geometry.stationary.origin": [
    200.0,
    0.0
  ],
  "loading.lock_shear_edge_during_normal": true,
  "loading.normal_displacement": 0.691620986687549,
  "loading.normal_loading_mode": "stress",
  "loading.normal_phase_time": 0.04,
  "loading.normal_ramp_time": 0.02,
  "loading.normal_stress_reference": 16.0,
  "loading.quasistatic_shear_fraction": 0.0,
  "loading.quasistatic_shear_ramp_time": 0.0,
  "loading.quasistatic_shear_start_time": 0.0,
  "loading.relax_tangential_contact_during_normal": false,
  "loading.shear_displacement_final": 2.45,
  "loading.shear_displacement_initial": 0.0,
  "loading.shear_phase_time": 0.075,
  "loading.shear_ramp_shape": "half-cosine",
  "loading.shear_ramp_time": 0.075,
  "loading.stop_coverage_fraction": 1.0,
  "loading.stop_max_y": 499.0,
  "loading.stop_min_y": 0.5,
  "loading.stop_on_rupture": true,
  "loading.stop_slip": 0.0002710835484980952,
  "loading.stop_velocity": 500.0,
  "material.density": 1.148e-09,
  "material.poisson_ratio": 0.2,
  "material.young_modulus": 7662.0,
  "numerics.cfl": 0.35,
  "numerics.contact_safety_factor": 0.5,
  "numerics.dtype": "float32",
  "numerics.mesh_size": 0.5,
  "numerics.operator_batch_size": 65536,
  "numerics.time_step": 1e-08,
  "output.bulk_normal_frames": 2,
  "output.bulk_shear_frames": 5200,
  "output.checkpoint_interval_minutes": 10.0,
  "output.compression": "lzf",
  "output.estimated_compression_ratio": 0.955,
  "output.include_initial_frame": false,
  "output.interface_normal_frames": 100,
  "output.interface_shear_frames": 50000,
  "output.maximum_dump_tb": 0.1,
  "output.store_bulk_strain": false,
  "output.store_bulk_velocity": false,
  "rsf.dynamic_calibration_velocity": 2000.0,
  "rsf.initial_friction": 0.8,
  "rsf.initial_steady_velocity": 0.0001,
  "rsf.leading.a": 0.006714285714285714,
  "rsf.leading.b": 0.005,
  "rsf.leading.dc": 0.0002710835484980952,
  "rsf.leading.f0": 0.8,
  "rsf.leading_length": 30.0,
  "rsf.leading_transition_length": 0,
  "rsf.loading.a": 0.005,
  "rsf.loading.b": 0.025819400653936703,
  "rsf.loading.dc": 0.0002710835484980952,
  "rsf.loading_length": 30.0,
  "rsf.loading_transition_length": 50.0,
  "rsf.middle.a": 0.005,
  "rsf.middle.b": 0.025819400653936703,
  "rsf.middle.dc": 0.0002710835484980952,
  "rsf.reference_state": 0.00033,
  "rsf.reference_velocity": 0.0001,
  "rsf.target_middle_dynamic_friction": 0.45,
  "rsf.transition_length": 50.0
}
```

#### cases/rsf_0272_czm_xc_01.toml

SHA-256: `7aeaace3335f64a647cbb054e3cd327e743b8d99918a13d20f691e08423f4bd3`

Full group baseline above; no omitted values.

#### cases/rsf_0273_czm_xc_02.toml

SHA-256: `e9df298c25b8a125a03cd20cd8aaba3e990c4da349de7f3b7c46be7b49d370ec`

```json
{
  "case.name": "pmma-rsf-0273-czm-xc-02of16",
  "loading.stop_slip": 0.0002861437456368783,
  "rsf.leading.dc": 0.0002861437456368783,
  "rsf.loading.dc": 0.0002861437456368783,
  "rsf.middle.dc": 0.0002861437456368783
}
```

#### cases/rsf_0274_czm_xc_03.toml

SHA-256: `4fe4f69700aad246d3befc1b79d588fa94dd3913bac117d4adca8da297dc1fb0`

```json
{
  "case.name": "pmma-rsf-0274-czm-xc-03of16",
  "loading.stop_slip": 0.0003012039427756614,
  "rsf.leading.dc": 0.0003012039427756614,
  "rsf.loading.dc": 0.0003012039427756614,
  "rsf.middle.dc": 0.0003012039427756614
}
```

#### cases/rsf_0275_czm_xc_04.toml

SHA-256: `9fabe360fa12dc5aae0b80b9056312092ad37a27e30348558d40cae432143b72`

```json
{
  "case.name": "pmma-rsf-0275-czm-xc-04of16",
  "loading.stop_slip": 0.0003162641399144444,
  "rsf.leading.dc": 0.0003162641399144444,
  "rsf.loading.dc": 0.0003162641399144444,
  "rsf.middle.dc": 0.0003162641399144444
}
```

#### cases/rsf_0276_czm_xc_05.toml

SHA-256: `ccb1f403bc69b84698a760b16c30fcc82b28debdd2daf4b076d9215f2c394c7f`

```json
{
  "case.name": "pmma-rsf-0276-czm-xc-05of16",
  "loading.stop_slip": 0.0003313243370532275,
  "rsf.leading.dc": 0.0003313243370532275,
  "rsf.loading.dc": 0.0003313243370532275,
  "rsf.middle.dc": 0.0003313243370532275
}
```

#### cases/rsf_0277_czm_xc_06.toml

SHA-256: `612519b48c29ccf3b97267396605007fe3c93aacdb66237cc580762c086ed3ab`

```json
{
  "case.name": "pmma-rsf-0277-czm-xc-06of16",
  "loading.stop_slip": 0.0003463845341920105,
  "rsf.leading.dc": 0.0003463845341920105,
  "rsf.loading.dc": 0.0003463845341920105,
  "rsf.middle.dc": 0.0003463845341920105
}
```

#### cases/rsf_0278_czm_xc_07.toml

SHA-256: `add00749ff2aa534ac170e567d520fdc12e5bbae28054f9bb78b598fd6860f0e`

```json
{
  "case.name": "pmma-rsf-0278-czm-xc-07of16",
  "loading.stop_slip": 0.0003614447313307937,
  "rsf.leading.dc": 0.0003614447313307937,
  "rsf.loading.dc": 0.0003614447313307937,
  "rsf.middle.dc": 0.0003614447313307937
}
```

#### cases/rsf_0279_czm_xc_08.toml

SHA-256: `31c6246cd3b770ca0035ce02156f7cf9bfd147c42851793247f7d99c654d9391`

```json
{
  "case.name": "pmma-rsf-0279-czm-xc-08of16",
  "loading.stop_slip": 0.0003765049284695767,
  "rsf.leading.dc": 0.0003765049284695767,
  "rsf.loading.dc": 0.0003765049284695767,
  "rsf.middle.dc": 0.0003765049284695767
}
```

#### cases/rsf_0280_czm_xc_09.toml

SHA-256: `9ded9a0317bf0e6b5148b9a0cb3e948aae8d4479f5727f55e376110372417681`

```json
{
  "case.name": "pmma-rsf-0280-czm-xc-09of16",
  "loading.stop_slip": 0.0003915651256083598,
  "rsf.leading.dc": 0.0003915651256083598,
  "rsf.loading.dc": 0.0003915651256083598,
  "rsf.middle.dc": 0.0003915651256083598
}
```

#### cases/rsf_0281_czm_xc_10.toml

SHA-256: `41ab9963d2d4491a740a83415d4b1213830450878810f019a73638e0ca87ea1c`

```json
{
  "case.name": "pmma-rsf-0281-czm-xc-10of16",
  "loading.stop_slip": 0.0004066253227471428,
  "rsf.leading.dc": 0.0004066253227471428,
  "rsf.loading.dc": 0.0004066253227471428,
  "rsf.middle.dc": 0.0004066253227471428
}
```

#### cases/rsf_0282_czm_xc_11.toml

SHA-256: `2f299a869ffe54272657a60ba027dd61a38a70ec6481d027e82955bcbe768aa3`

```json
{
  "case.name": "pmma-rsf-0282-czm-xc-11of16",
  "loading.stop_slip": 0.0004216855198859259,
  "rsf.leading.dc": 0.0004216855198859259,
  "rsf.loading.dc": 0.0004216855198859259,
  "rsf.middle.dc": 0.0004216855198859259
}
```

#### cases/rsf_0283_czm_xc_12.toml

SHA-256: `77653261c3b959c660ca5d1e10553ad6c5f412787c75c8aaae53ffc493412698`

```json
{
  "case.name": "pmma-rsf-0283-czm-xc-12of16",
  "loading.stop_slip": 0.0004367457170247091,
  "rsf.leading.dc": 0.0004367457170247091,
  "rsf.loading.dc": 0.0004367457170247091,
  "rsf.middle.dc": 0.0004367457170247091
}
```

#### cases/rsf_0284_czm_xc_13.toml

SHA-256: `ca5749ad2119d82132c042441e6a1d07e7cd0702fa57a09c51f789cdc2acb94c`

```json
{
  "case.name": "pmma-rsf-0284-czm-xc-13of16",
  "loading.stop_slip": 0.000451805914163492,
  "rsf.leading.dc": 0.000451805914163492,
  "rsf.loading.dc": 0.000451805914163492,
  "rsf.middle.dc": 0.000451805914163492
}
```

#### cases/rsf_0285_czm_xc_14.toml

SHA-256: `ff325aa2c0871fcd19ab54a5442064d74b5058cbf5f9a0c4891492980621d202`

```json
{
  "case.name": "pmma-rsf-0285-czm-xc-14of16",
  "loading.stop_slip": 0.0004668661113022751,
  "rsf.leading.dc": 0.0004668661113022751,
  "rsf.loading.dc": 0.0004668661113022751,
  "rsf.middle.dc": 0.0004668661113022751
}
```

#### cases/rsf_0286_czm_xc_15.toml

SHA-256: `3acfa49e241b539fc594655b5291597c7f2cd4359126cb88e0d0bb6b3f6484bd`

```json
{
  "case.name": "pmma-rsf-0286-czm-xc-15of16",
  "loading.stop_slip": 0.0004819263084410583,
  "rsf.leading.dc": 0.0004819263084410583,
  "rsf.loading.dc": 0.0004819263084410583,
  "rsf.middle.dc": 0.0004819263084410583
}
```

#### cases/rsf_0287_czm_xc_16.toml

SHA-256: `abc9580ab1f1a04dd6e91c49dc9e36964957cead106ebebde0d307da82d51b4b`

```json
{
  "case.name": "pmma-rsf-0287-czm-xc-16of16",
  "loading.stop_slip": 0.0004969865055798413,
  "rsf.leading.dc": 0.0004969865055798413,
  "rsf.loading.dc": 0.0004969865055798413,
  "rsf.middle.dc": 0.0004969865055798413
}
```

### A. TS0288-TS0303

Group base: `cases/rsf_0288_loading_vn_01.toml`

```json
{
  "case.name": "pmma-rsf-0288-loading-vn-01of16",
  "case.run_root": "runs",
  "geometry.moving.dimensions": [
    200.0,
    500.0
  ],
  "geometry.moving.leading_chamfer_along_fault": 0.0,
  "geometry.moving.leading_chamfer_perpendicular": 0.0,
  "geometry.moving.origin": [
    0.0,
    0.0
  ],
  "geometry.stationary.dimensions": [
    145.0,
    550.0
  ],
  "geometry.stationary.origin": [
    200.0,
    0.0
  ],
  "loading.lock_shear_edge_during_normal": true,
  "loading.normal_displacement": 0.691620986687549,
  "loading.normal_loading_mode": "stress",
  "loading.normal_phase_time": 0.04,
  "loading.normal_ramp_time": 0.02,
  "loading.normal_stress_reference": 16.0,
  "loading.quasistatic_shear_fraction": 0.0,
  "loading.quasistatic_shear_ramp_time": 0.0,
  "loading.quasistatic_shear_start_time": 0.0,
  "loading.relax_tangential_contact_during_normal": false,
  "loading.shear_displacement_final": 2.45,
  "loading.shear_displacement_initial": 0.0,
  "loading.shear_phase_time": 0.075,
  "loading.shear_ramp_shape": "half-cosine",
  "loading.shear_ramp_time": 0.075,
  "loading.stop_coverage_fraction": 1.0,
  "loading.stop_max_y": 499.0,
  "loading.stop_min_y": 0.5,
  "loading.stop_on_rupture": true,
  "loading.stop_slip": 0.0003765049284695767,
  "loading.stop_velocity": 500.0,
  "material.density": 1.148e-09,
  "material.poisson_ratio": 0.2,
  "material.young_modulus": 7662.0,
  "numerics.cfl": 0.35,
  "numerics.contact_safety_factor": 0.5,
  "numerics.dtype": "float32",
  "numerics.mesh_size": 0.5,
  "numerics.operator_batch_size": 65536,
  "numerics.time_step": 1e-08,
  "output.bulk_normal_frames": 2,
  "output.bulk_shear_frames": 5200,
  "output.checkpoint_interval_minutes": 10.0,
  "output.compression": "lzf",
  "output.estimated_compression_ratio": 0.955,
  "output.include_initial_frame": false,
  "output.interface_normal_frames": 100,
  "output.interface_shear_frames": 50000,
  "output.maximum_dump_tb": 0.1,
  "output.store_bulk_strain": false,
  "output.store_bulk_velocity": false,
  "rsf.dynamic_calibration_velocity": 2000.0,
  "rsf.initial_friction": 0.8,
  "rsf.initial_steady_velocity": 0.0001,
  "rsf.leading.a": 0.006714285714285714,
  "rsf.leading.b": 0.005,
  "rsf.leading.dc": 0.0003765049284695767,
  "rsf.leading.f0": 0.8,
  "rsf.leading_length": 30.0,
  "rsf.leading_transition_length": 0,
  "rsf.loading.a": 0.0049375,
  "rsf.loading.b": 0.024455688113065657,
  "rsf.loading.dc": 0.0003765049284695767,
  "rsf.loading_length": 30.0,
  "rsf.loading_transition_length": 50.0,
  "rsf.middle.a": 0.005,
  "rsf.middle.b": 0.025819400653936703,
  "rsf.middle.dc": 0.0003765049284695767,
  "rsf.reference_state": 0.00033,
  "rsf.reference_velocity": 0.0001,
  "rsf.target_middle_dynamic_friction": 0.45,
  "rsf.transition_length": 50.0
}
```

#### cases/rsf_0288_loading_vn_01.toml

SHA-256: `76448e687071192f85a2766ef1e0134bdd5866140b15985459ec6f6bf3bfa601`

Full group baseline above; no omitted values.

#### cases/rsf_0289_loading_vn_02.toml

SHA-256: `f0baf96071e6bf76da4553f275a18ee954176fb85714ad66731b38ef329e5068`

```json
{
  "case.name": "pmma-rsf-0289-loading-vn-02of16",
  "rsf.loading.a": 0.004875,
  "rsf.loading.b": 0.023091975572194615
}
```

#### cases/rsf_0290_loading_vn_03.toml

SHA-256: `48e40677fff3824efc1b0611a09cdb97ac244b510be6ca624bb2ae78e988c917`

```json
{
  "case.name": "pmma-rsf-0290-loading-vn-03of16",
  "rsf.loading.a": 0.0048125,
  "rsf.loading.b": 0.02172826303132357
}
```

#### cases/rsf_0291_loading_vn_04.toml

SHA-256: `f8435497cb6a58403fffac00aa9339a25efa55eba79cefee85d8419bddaa0b66`

```json
{
  "case.name": "pmma-rsf-0291-loading-vn-04of16",
  "rsf.loading.a": 0.00475,
  "rsf.loading.b": 0.020364550490452528
}
```

#### cases/rsf_0292_loading_vn_05.toml

SHA-256: `eae49a6f4cb5a69fa1c24ecc6a4d6f3b91c5e522cacb36b7334d53a97ed6f931`

```json
{
  "case.name": "pmma-rsf-0292-loading-vn-05of16",
  "rsf.loading.a": 0.0046875,
  "rsf.loading.b": 0.019000837949581482
}
```

#### cases/rsf_0293_loading_vn_06.toml

SHA-256: `2e00ef6ac7fe42e9dcab1d5ef2e4fcbb3e7aa945694647cacae7d88986178079`

```json
{
  "case.name": "pmma-rsf-0293-loading-vn-06of16",
  "rsf.loading.a": 0.004625,
  "rsf.loading.b": 0.017637125408710437
}
```

#### cases/rsf_0294_loading_vn_07.toml

SHA-256: `ab1f8fc472209f4d68240a8788dbcb4891897a960a771df8f5b2978f7681bce0`

```json
{
  "case.name": "pmma-rsf-0294-loading-vn-07of16",
  "rsf.loading.a": 0.0045625,
  "rsf.loading.b": 0.016273412867839395
}
```

#### cases/rsf_0295_loading_vn_08.toml

SHA-256: `8b38f0d397eca372bab7ef683bebea82645256820bc2e9105d2cc33159cbafa4`

```json
{
  "case.name": "pmma-rsf-0295-loading-vn-08of16",
  "rsf.loading.a": 0.0045000000000000005,
  "rsf.loading.b": 0.014909700326968351
}
```

#### cases/rsf_0296_loading_vn_09.toml

SHA-256: `8f30387c2ff374478afe675948b112cbc3fe8914fe43312bda11bfa7f9ed3aa4`

```json
{
  "case.name": "pmma-rsf-0296-loading-vn-09of16",
  "rsf.loading.a": 0.0044375000000000005,
  "rsf.loading.b": 0.013545987786097308
}
```

#### cases/rsf_0297_loading_vn_10.toml

SHA-256: `c3829ee0bb8d8f8627fe7f34e6bc8112843a9718c63c8a6442f51d647ed2e045`

```json
{
  "case.name": "pmma-rsf-0297-loading-vn-10of16",
  "rsf.loading.a": 0.004375,
  "rsf.loading.b": 0.012182275245226264
}
```

#### cases/rsf_0298_loading_vn_11.toml

SHA-256: `aec3fc9677ea0f61d5ca2a02bd09ca9cb8a8a5f7f71dda84811e8be592a5083a`

```json
{
  "case.name": "pmma-rsf-0298-loading-vn-11of16",
  "rsf.loading.a": 0.0043125,
  "rsf.loading.b": 0.01081856270435522
}
```

#### cases/rsf_0299_loading_vn_12.toml

SHA-256: `78a450e7dd6870647e41e458c6315645508a6c863334038da9e02847ab4cc718`

```json
{
  "case.name": "pmma-rsf-0299-loading-vn-12of16",
  "rsf.loading.a": 0.00425,
  "rsf.loading.b": 0.009454850163484175
}
```

#### cases/rsf_0300_loading_vn_13.toml

SHA-256: `1cd317f7d5af6403db3161f2147e39cee438ddbc304b5aa7b812f79c4999d82f`

```json
{
  "case.name": "pmma-rsf-0300-loading-vn-13of16",
  "rsf.loading.a": 0.0041875,
  "rsf.loading.b": 0.008091137622613133
}
```

#### cases/rsf_0301_loading_vn_14.toml

SHA-256: `467c9ce693925aab0bbf8895bc082cbe8a3abde001a6be4294ab1e020ba5d7aa`

```json
{
  "case.name": "pmma-rsf-0301-loading-vn-14of16",
  "rsf.loading.a": 0.004125,
  "rsf.loading.b": 0.0067274250817420875
}
```

#### cases/rsf_0302_loading_vn_15.toml

SHA-256: `fd7686441aa5d26d68a35627d3f7173f2bd5a046f23f90648de3ca4b3b70e34a`

```json
{
  "case.name": "pmma-rsf-0302-loading-vn-15of16",
  "rsf.loading.a": 0.0040625,
  "rsf.loading.b": 0.0053637125408710455
}
```

#### cases/rsf_0303_loading_vn_16.toml

SHA-256: `8dbb727e519d20937b85fb5ca5f50555705ae4db0e3b809c58cda7e582f81902`

```json
{
  "case.name": "pmma-rsf-0303-loading-vn-16of16",
  "rsf.loading.a": 0.004,
  "rsf.loading.b": 0.004
}
```

### A. TS0304-TS0319

Group base: `cases/rsf_0304_rsf_rate_01.toml`

```json
{
  "case.name": "pmma-rsf-0304-rsf-rate-01of16",
  "case.run_root": "runs",
  "geometry.moving.dimensions": [
    200.0,
    500.0
  ],
  "geometry.moving.leading_chamfer_along_fault": 0.0,
  "geometry.moving.leading_chamfer_perpendicular": 0.0,
  "geometry.moving.origin": [
    0.0,
    0.0
  ],
  "geometry.stationary.dimensions": [
    145.0,
    550.0
  ],
  "geometry.stationary.origin": [
    200.0,
    0.0
  ],
  "loading.lock_shear_edge_during_normal": true,
  "loading.normal_displacement": 0.691620986687549,
  "loading.normal_loading_mode": "stress",
  "loading.normal_phase_time": 0.04,
  "loading.normal_ramp_time": 0.02,
  "loading.normal_stress_reference": 16.0,
  "loading.quasistatic_shear_fraction": 0.0,
  "loading.quasistatic_shear_ramp_time": 0.0,
  "loading.quasistatic_shear_start_time": 0.0,
  "loading.relax_tangential_contact_during_normal": false,
  "loading.shear_displacement_final": 2.45,
  "loading.shear_displacement_initial": 0.0,
  "loading.shear_phase_time": 0.18,
  "loading.shear_ramp_shape": "half-cosine",
  "loading.shear_ramp_time": 0.15,
  "loading.stop_coverage_fraction": 1.0,
  "loading.stop_max_y": 499.0,
  "loading.stop_min_y": 0.5,
  "loading.stop_on_rupture": true,
  "loading.stop_slip": 0.00042852936846183833,
  "loading.stop_velocity": 500.0,
  "material.density": 1.148e-09,
  "material.poisson_ratio": 0.2,
  "material.young_modulus": 7662.0,
  "numerics.cfl": 0.35,
  "numerics.contact_safety_factor": 0.5,
  "numerics.dtype": "float32",
  "numerics.mesh_size": 0.5,
  "numerics.operator_batch_size": 65536,
  "numerics.time_step": 1e-08,
  "output.bulk_normal_frames": 2,
  "output.bulk_shear_frames": 4400,
  "output.checkpoint_interval_minutes": 10.0,
  "output.compression": "lzf",
  "output.estimated_compression_ratio": 0.955,
  "output.include_initial_frame": false,
  "output.interface_normal_frames": 100,
  "output.interface_shear_frames": 50000,
  "output.maximum_dump_tb": 0.1,
  "output.store_bulk_strain": false,
  "output.store_bulk_velocity": false,
  "rsf.dynamic_calibration_velocity": 200.0,
  "rsf.initial_friction": 0.8,
  "rsf.initial_steady_velocity": 0.0001,
  "rsf.leading.a": 0.006714285714285714,
  "rsf.leading.b": 0.005,
  "rsf.leading.dc": 0.00042852936846183833,
  "rsf.leading.f0": 0.8,
  "rsf.leading_length": 30.0,
  "rsf.leading_transition_length": 0,
  "rsf.loading.a": 0.005,
  "rsf.loading.b": 0.029123527228205267,
  "rsf.loading.dc": 0.00042852936846183833,
  "rsf.loading_length": 30.0,
  "rsf.loading_transition_length": 50.0,
  "rsf.middle.a": 0.005,
  "rsf.middle.b": 0.029123527228205267,
  "rsf.middle.dc": 0.00042852936846183833,
  "rsf.reference_state": 0.00033,
  "rsf.reference_velocity": 0.0001,
  "rsf.target_middle_dynamic_friction": 0.45,
  "rsf.transition_length": 50.0
}
```

#### cases/rsf_0304_rsf_rate_01.toml

SHA-256: `6c7b854f319af9efd836396f8f45ceb0c57c9c1423731bab8ada51464f60ad87`

Full group baseline above; no omitted values.

#### cases/rsf_0305_rsf_rate_02.toml

SHA-256: `5e103b73be13e5b91d43f1e7bddfa3028f77918e24d98b0439e5022ee4da0c64`

```json
{
  "case.name": "pmma-rsf-0305-rsf-rate-02of16",
  "loading.shear_phase_time": 0.16058258449441862,
  "loading.shear_ramp_time": 0.13058258449441862
}
```

#### cases/rsf_0306_rsf_rate_03.toml

SHA-256: `8254cbb16de14643f9e28bcb16ae82772b3afbd13b1057fe9b94cfa5b2362612`

```json
{
  "case.name": "pmma-rsf-0306-rsf-rate-03of16",
  "loading.shear_phase_time": 0.14367874248827983,
  "loading.shear_ramp_time": 0.11367874248827985
}
```

#### cases/rsf_0307_rsf_rate_04.toml

SHA-256: `7fc2a1ce958e1eda8886560d7942eee8185d4b6cbab29c70d3e1b63c61eebe50`

```json
{
  "case.name": "pmma-rsf-0307-rsf-rate-04of16",
  "loading.shear_phase_time": 0.12896309330796707,
  "loading.shear_ramp_time": 0.09896309330796706
}
```

#### cases/rsf_0308_rsf_rate_05.toml

SHA-256: `e992c272b56a3341d6c3409a83ec28b988ff41a061c820355644884b2c643234`

```json
{
  "case.name": "pmma-rsf-0308-rsf-rate-05of16",
  "loading.shear_phase_time": 0.1161523766247776,
  "loading.shear_ramp_time": 0.08615237662477761
}
```

#### cases/rsf_0309_rsf_rate_06.toml

SHA-256: `fde32ab378e12ac843a4e6e8dc3290dd5f96dc2f0fa455db6c370cb1757157c7`

```json
{
  "case.name": "pmma-rsf-0309-rsf-rate-06of16",
  "loading.shear_phase_time": 0.105,
  "loading.shear_ramp_time": 0.075
}
```

#### cases/rsf_0310_rsf_rate_07.toml

SHA-256: `fb00ef82a38a7582f3194c64497df84152f058c0efb5b9f5fc98330c929e919c`

```json
{
  "case.name": "pmma-rsf-0310-rsf-rate-07of16",
  "loading.shear_phase_time": 0.09546071334361025,
  "loading.shear_ramp_time": 0.06546071334361026
}
```

#### cases/rsf_0311_rsf_rate_08.toml

SHA-256: `cf68f154e64db4b77d2d51bd9213f2f465ec782ca5449f895405cc4139708ddc`

```json
{
  "case.name": "pmma-rsf-0311-rsf-rate-08of16",
  "loading.shear_phase_time": 0.08713473321939084,
  "loading.shear_ramp_time": 0.057134733219390846
}
```

#### cases/rsf_0312_rsf_rate_09.toml

SHA-256: `5559e8a5668c54a75fe85886d26bae72a3400c54c9b2a03688cea1fb8e402c86`

```json
{
  "case.name": "pmma-rsf-0312-rsf-rate-09of16",
  "loading.shear_phase_time": 0.07986773857650921,
  "loading.shear_ramp_time": 0.04986773857650921
}
```

#### cases/rsf_0313_rsf_rate_10.toml

SHA-256: `2f3fe1451c4ba3215bab7f61b8f46869c4ba2efff4ce9f2c3b7345ed41de0760`

```json
{
  "case.name": "pmma-rsf-0313-rsf-rate-10of16",
  "loading.shear_phase_time": 0.075,
  "loading.shear_ramp_time": 0.04352503653401286
}
```

#### cases/rsf_0314_rsf_rate_11.toml

SHA-256: `4179c8d0c5b31bd7f90dc782fe8027e52944bb4c07f8800541f4ffee01e5fd51`

```json
{
  "case.name": "pmma-rsf-0314-rsf-rate-11of16",
  "loading.shear_phase_time": 0.075,
  "loading.shear_ramp_time": 0.03798906586430905
}
```

#### cases/rsf_0315_rsf_rate_12.toml

SHA-256: `6b2c41330fcbfe12338e47085584ae549ad52a103d491564847bb4952f0a124f`

```json
{
  "case.name": "pmma-rsf-0315-rsf-rate-12of16",
  "loading.shear_phase_time": 0.075,
  "loading.shear_ramp_time": 0.033157218009800864
}
```

#### cases/rsf_0316_rsf_rate_13.toml

SHA-256: `ed79293296c87a72db439910c27efc274abadba57d62cc8653e917476164e440`

```json
{
  "case.name": "pmma-rsf-0316-rsf-rate-13of16",
  "loading.shear_phase_time": 0.075,
  "loading.shear_ramp_time": 0.02893993524548221
}
```

#### cases/rsf_0317_rsf_rate_14.toml

SHA-256: `9d986d7901ef00297be9afde38bdda1391a1b6649893ab7ef62f4d06e8ee9489`

```json
{
  "case.name": "pmma-rsf-0317-rsf-rate-14of16",
  "loading.shear_phase_time": 0.075,
  "loading.shear_ramp_time": 0.025259050737162052
}
```

#### cases/rsf_0318_rsf_rate_15.toml

SHA-256: `7c0e4672f73c50f560951ae512d7ce6d53a352ed3b0eb1134ed18641ee7432c4`

```json
{
  "case.name": "pmma-rsf-0318-rsf-rate-15of16",
  "loading.shear_phase_time": 0.075,
  "loading.shear_ramp_time": 0.0220463397284943
}
```

#### cases/rsf_0319_rsf_rate_16.toml

SHA-256: `c4833f80847c1d511a9cfa4787d48d76a90e2d3b22905d49e1dccb0c02fb1881`

```json
{
  "case.name": "pmma-rsf-0319-rsf-rate-16of16",
  "loading.shear_phase_time": 0.075,
  "loading.shear_ramp_time": 0.01924225500323749
}
```

### A. TS0320-TS0335

Group base: `cases/rsf_0320_rsf_prestress_01.toml`

```json
{
  "case.name": "pmma-rsf-0320-prestress-01of16",
  "case.run_root": "runs",
  "geometry.moving.dimensions": [
    200.0,
    500.0
  ],
  "geometry.moving.leading_chamfer_along_fault": 0.0,
  "geometry.moving.leading_chamfer_perpendicular": 0.0,
  "geometry.moving.origin": [
    0.0,
    0.0
  ],
  "geometry.stationary.dimensions": [
    145.0,
    550.0
  ],
  "geometry.stationary.origin": [
    200.0,
    0.0
  ],
  "loading.lock_shear_edge_during_normal": true,
  "loading.normal_displacement": 0.691620986687549,
  "loading.normal_loading_mode": "stress",
  "loading.normal_phase_time": 0.04,
  "loading.normal_ramp_time": 0.02,
  "loading.normal_relaxation_start_time": 0.02,
  "loading.normal_relaxation_time": 0.0002,
  "loading.normal_stress_reference": 16.0,
  "loading.prestress_shear_displacement": 1.5795816795304214,
  "loading.quasistatic_shear_fraction": 0.0,
  "loading.quasistatic_shear_ramp_time": 0.01,
  "loading.quasistatic_shear_start_time": 0.02,
  "loading.relax_tangential_contact_during_normal": false,
  "loading.shear_displacement_final": 4.029581679530422,
  "loading.shear_displacement_initial": 0.0,
  "loading.shear_phase_time": 0.075,
  "loading.shear_ramp_shape": "half-cosine",
  "loading.shear_ramp_time": 0.01924225500323749,
  "loading.stop_max_y": 25.0,
  "loading.stop_min_y": 5.0,
  "loading.stop_on_rupture": true,
  "loading.stop_slip": 1e-12,
  "loading.stop_velocity": 500.0,
  "material.density": 1.148e-09,
  "material.poisson_ratio": 0.2,
  "material.young_modulus": 7662.0,
  "numerics.cfl": 0.35,
  "numerics.contact_safety_factor": 0.5,
  "numerics.dtype": "float32",
  "numerics.mesh_size": 0.5,
  "numerics.operator_batch_size": 65536,
  "numerics.time_step": 1e-08,
  "output.bulk_normal_frames": 2,
  "output.bulk_shear_frames": 4400,
  "output.checkpoint_interval_minutes": 10.0,
  "output.compression": "lzf",
  "output.estimated_compression_ratio": 0.955,
  "output.include_initial_frame": false,
  "output.interface_normal_frames": 100,
  "output.interface_shear_frames": 50000,
  "output.maximum_dump_tb": 0.1,
  "output.store_bulk_strain": false,
  "output.store_bulk_velocity": false,
  "rsf.dynamic_calibration_velocity": 200.0,
  "rsf.initial_friction": 0.8,
  "rsf.initial_state_mode": "traction-consistent-handoff",
  "rsf.initial_steady_velocity": 0.0001,
  "rsf.leading.a": 0.006714285714285714,
  "rsf.leading.b": 0.005,
  "rsf.leading.dc": 0.00042852936846183833,
  "rsf.leading.f0": 0.8,
  "rsf.leading_length": 30.0,
  "rsf.leading_transition_length": 0,
  "rsf.loading.a": 0.005,
  "rsf.loading.b": 0.029123527228205267,
  "rsf.loading.dc": 0.00042852936846183833,
  "rsf.loading_length": 30.0,
  "rsf.loading_transition_length": 50.0,
  "rsf.middle.a": 0.005,
  "rsf.middle.b": 0.029123527228205267,
  "rsf.middle.dc": 0.00042852936846183833,
  "rsf.reference_state": 0.00033,
  "rsf.reference_velocity": 0.0001,
  "rsf.target_middle_dynamic_friction": 0.45,
  "rsf.target_normalized_prestress": 0.45,
  "rsf.transition_length": 50.0
}
```

#### cases/rsf_0320_rsf_prestress_01.toml

SHA-256: `56aa648a560dc74a2c0939ff740ce5df0b99c6f14d30ced30691c3f631ca193d`

Full group baseline above; no omitted values.

#### cases/rsf_0321_rsf_prestress_02.toml

SHA-256: `791a1f839ceb70a122ca0a3bc28c28edb1833aeee7558b6d2c67db22bb050c53`

```json
{
  "case.name": "pmma-rsf-0321-prestress-02of16",
  "loading.prestress_shear_displacement": 1.6103514417226437,
  "loading.shear_displacement_final": 4.060351441722644,
  "rsf.target_normalized_prestress": 0.47500000000000003
}
```

#### cases/rsf_0322_rsf_prestress_03.toml

SHA-256: `b2e24234fee7f874cf315e0631c7464f414a502f152c62c08bfcd7e012dcf192`

```json
{
  "case.name": "pmma-rsf-0322-prestress-03of16",
  "loading.prestress_shear_displacement": 1.6411212039148662,
  "loading.shear_displacement_final": 4.0911212039148666,
  "rsf.target_normalized_prestress": 0.5
}
```

#### cases/rsf_0323_rsf_prestress_04.toml

SHA-256: `ae8a06c9a41bfe979b424cd6fcaf306b44f3febd9a61b02b503b52c2a656a44e`

```json
{
  "case.name": "pmma-rsf-0323-prestress-04of16",
  "loading.prestress_shear_displacement": 1.6718909661070886,
  "loading.shear_displacement_final": 4.121890966107089,
  "rsf.target_normalized_prestress": 0.525
}
```

#### cases/rsf_0324_rsf_prestress_05.toml

SHA-256: `1a303ebc2bd4b1f4e2d2dc7f37ba1b7463abb997222c49bc32c28d4925a4d4d2`

```json
{
  "case.name": "pmma-rsf-0324-prestress-05of16",
  "loading.prestress_shear_displacement": 1.7026607282993111,
  "loading.shear_displacement_final": 4.1526607282993115,
  "rsf.target_normalized_prestress": 0.55
}
```

#### cases/rsf_0325_rsf_prestress_06.toml

SHA-256: `4073ce8132af21e68274186b71e393c9841a888d1f9bb0abfd87230cb0bdb05c`

```json
{
  "case.name": "pmma-rsf-0325-prestress-06of16",
  "loading.prestress_shear_displacement": 1.7334304904915339,
  "loading.shear_displacement_final": 4.183430490491534,
  "rsf.target_normalized_prestress": 0.575
}
```

#### cases/rsf_0326_rsf_prestress_07.toml

SHA-256: `fd600ae2914a7ff57c163e17e606d40633a2737d58cd940a77325d2c97929534`

```json
{
  "case.name": "pmma-rsf-0326-prestress-07of16",
  "loading.prestress_shear_displacement": 1.7642002526837564,
  "loading.shear_displacement_final": 4.2142002526837565,
  "rsf.target_normalized_prestress": 0.6000000000000001
}
```

#### cases/rsf_0327_rsf_prestress_08.toml

SHA-256: `25f28e577e9673951150f65c870a539ffbdb85f10d796d24561731deefe92b47`

```json
{
  "case.name": "pmma-rsf-0327-prestress-08of16",
  "loading.prestress_shear_displacement": 1.7949700148759788,
  "loading.shear_displacement_final": 4.244970014875979,
  "rsf.target_normalized_prestress": 0.625
}
```

#### cases/rsf_0328_rsf_prestress_09.toml

SHA-256: `4dfeada922b3401ba5332f46648edd34d4d99f241e0f58d4e869a5bb09049bd9`

```json
{
  "case.name": "pmma-rsf-0328-prestress-09of16",
  "loading.prestress_shear_displacement": 1.8257397770682011,
  "loading.shear_displacement_final": 4.2757397770682015,
  "rsf.target_normalized_prestress": 0.65
}
```

#### cases/rsf_0329_rsf_prestress_10.toml

SHA-256: `f1853812c4c14538306e7891f2a3607e966f45b5298f7a5a7e38ea9b5058d889`

```json
{
  "case.name": "pmma-rsf-0329-prestress-10of16",
  "loading.prestress_shear_displacement": 1.8565095392604236,
  "loading.shear_displacement_final": 4.306509539260424,
  "rsf.target_normalized_prestress": 0.675
}
```

#### cases/rsf_0330_rsf_prestress_11.toml

SHA-256: `e6e39de72dd845245153255c98f4d440c8a3954db6c89431c1463872d230ac33`

```json
{
  "case.name": "pmma-rsf-0330-prestress-11of16",
  "loading.prestress_shear_displacement": 1.8872793014526463,
  "loading.shear_displacement_final": 4.3372793014526465,
  "rsf.target_normalized_prestress": 0.7
}
```

#### cases/rsf_0331_rsf_prestress_12.toml

SHA-256: `ae4534d461b091acb21bb0562f10d2275b3627c803b8c72d278004c924f3146e`

```json
{
  "case.name": "pmma-rsf-0331-prestress-12of16",
  "loading.prestress_shear_displacement": 1.918049063644869,
  "loading.shear_displacement_final": 4.368049063644869,
  "rsf.target_normalized_prestress": 0.7250000000000001
}
```

#### cases/rsf_0332_rsf_prestress_13.toml

SHA-256: `6e817f3a14bdec72c05eddf18a7041d57f1be5175bf8bde7a2c8d60add266f09`

```json
{
  "case.name": "pmma-rsf-0332-prestress-13of16",
  "loading.prestress_shear_displacement": 1.9488188258370913,
  "loading.shear_displacement_final": 4.3988188258370915,
  "rsf.target_normalized_prestress": 0.75
}
```

#### cases/rsf_0333_rsf_prestress_14.toml

SHA-256: `ed9dd664be2bb5658b5cec7c360077817ceec2f345bdc76522d494c474bfc2b8`

```json
{
  "case.name": "pmma-rsf-0333-prestress-14of16",
  "loading.prestress_shear_displacement": 1.9795885880293136,
  "loading.shear_displacement_final": 4.429588588029314,
  "rsf.target_normalized_prestress": 0.775
}
```

#### cases/rsf_0334_rsf_prestress_15.toml

SHA-256: `e997466c6d0ce2f77df5bee10d3a4554986c69c6fbff5349bdd70705b888a3f8`

```json
{
  "case.name": "pmma-rsf-0334-prestress-15of16",
  "loading.prestress_shear_displacement": 2.0103583502215363,
  "loading.shear_displacement_final": 4.4603583502215365,
  "rsf.target_normalized_prestress": 0.8
}
```

#### cases/rsf_0335_rsf_prestress_16.toml

SHA-256: `d6ab285b6a626ad194cc0cdcd9117c54cd4d3c27caaafa288cda502d0d40a15e`

```json
{
  "case.name": "pmma-rsf-0335-prestress-16of16",
  "loading.prestress_shear_displacement": 2.041128112413759,
  "loading.shear_displacement_final": 4.491128112413759,
  "rsf.target_normalized_prestress": 0.825
}
```

### A. TS0336-TS0351

Group base: `cases/rsf_0336_nucleation_01.toml`

```json
{
  "case.name": "pmma-rsf-0336-nucleation-01of16",
  "case.run_root": "runs",
  "geometry.moving.dimensions": [
    200.0,
    500.0
  ],
  "geometry.moving.leading_chamfer_along_fault": 0.0,
  "geometry.moving.leading_chamfer_perpendicular": 0.0,
  "geometry.moving.origin": [
    0.0,
    0.0
  ],
  "geometry.stationary.dimensions": [
    145.0,
    550.0
  ],
  "geometry.stationary.origin": [
    200.0,
    0.0
  ],
  "loading.lock_shear_edge_during_normal": true,
  "loading.normal_displacement": 0.691620986687549,
  "loading.normal_loading_mode": "stress",
  "loading.normal_phase_time": 0.04,
  "loading.normal_ramp_time": 0.02,
  "loading.normal_stress_reference": 16.0,
  "loading.quasistatic_shear_fraction": 0.0,
  "loading.quasistatic_shear_ramp_time": 0.0,
  "loading.quasistatic_shear_start_time": 0.0,
  "loading.relax_tangential_contact_during_normal": false,
  "loading.shear_displacement_final": 2.45,
  "loading.shear_displacement_initial": 0.0,
  "loading.shear_phase_time": 0.095,
  "loading.shear_ramp_shape": "half-cosine",
  "loading.shear_ramp_time": 0.075,
  "loading.stop_max_y": 25.0,
  "loading.stop_min_y": 5.0,
  "loading.stop_on_rupture": true,
  "loading.stop_slip": 1e-12,
  "loading.stop_velocity": 500.0,
  "material.density": 1.148e-09,
  "material.poisson_ratio": 0.2,
  "material.young_modulus": 7662.0,
  "numerics.cfl": 0.35,
  "numerics.contact_safety_factor": 0.5,
  "numerics.dtype": "float32",
  "numerics.mesh_size": 0.5,
  "numerics.operator_batch_size": 65536,
  "numerics.time_step": 1e-08,
  "output.bulk_normal_frames": 2,
  "output.bulk_shear_frames": 4400,
  "output.checkpoint_interval_minutes": 10.0,
  "output.compression": "lzf",
  "output.estimated_compression_ratio": 0.955,
  "output.include_initial_frame": false,
  "output.interface_normal_frames": 1000,
  "output.interface_shear_frames": 100000,
  "output.maximum_dump_tb": 0.1,
  "output.store_bulk_strain": false,
  "output.store_bulk_velocity": false,
  "rsf.dynamic_calibration_velocity": 200.0,
  "rsf.initial_friction": 0.8,
  "rsf.initial_state_mode": "steady-state",
  "rsf.initial_steady_velocity": 0.0001,
  "rsf.leading.a": 0.006714285714285714,
  "rsf.leading.b": 0.005,
  "rsf.leading.dc": 0.00042852936846183833,
  "rsf.leading.f0": 0.8,
  "rsf.leading_length": 30.0,
  "rsf.leading_transition_length": 0,
  "rsf.loading.a": 0.0025,
  "rsf.loading.b": 0.026623527228205265,
  "rsf.loading.dc": 0.00046876909372332154,
  "rsf.loading_length": 30.0,
  "rsf.loading_transition_length": 50.0,
  "rsf.middle.a": 0.0025,
  "rsf.middle.b": 0.026623527228205265,
  "rsf.middle.dc": 0.00046876909372332154,
  "rsf.reference_state": 0.00033,
  "rsf.reference_velocity": 0.0001,
  "rsf.target_middle_dynamic_friction": 0.45,
  "rsf.transition_length": 50.0
}
```

#### cases/rsf_0336_nucleation_01.toml

SHA-256: `eac0103fc94816fbb1555d2d296fbaeeb064b595adcf2e85020443d0af17feb1`

Full group baseline above; no omitted values.

#### cases/rsf_0337_nucleation_02.toml

SHA-256: `e5c1ec7ad2fbbafaadce3ba6e15c06c93a6bf663336fd79af0b0ad95eaf572dd`

```json
{
  "case.name": "pmma-rsf-0337-nucleation-02of16",
  "loading.shear_ramp_time": 0.05
}
```

#### cases/rsf_0338_nucleation_03.toml

SHA-256: `d6eddcca1a3e40b532a713b0e7afbde9b1140b5510b7f4601c435a274bfb0f2e`

```json
{
  "case.name": "pmma-rsf-0338-nucleation-03of16",
  "loading.shear_ramp_time": 0.03
}
```

#### cases/rsf_0339_nucleation_04.toml

SHA-256: `9833e811380ef7ff0f22ef58ad97e4cfd29c6074d3249a5b447ac0bf5d47ddd8`

```json
{
  "case.name": "pmma-rsf-0339-nucleation-04of16",
  "loading.shear_ramp_time": 0.01924225500323749
}
```

#### cases/rsf_0340_nucleation_05.toml

SHA-256: `27a5d33a6bd51cb9963d8db97e8706c339da3c585800a91c2cc3c3ca27076623`

```json
{
  "case.name": "pmma-rsf-0340-nucleation-05of16",
  "rsf.loading.a": 0.005,
  "rsf.loading.b": 0.029123527228205267,
  "rsf.loading.dc": 0.00042852936846183833,
  "rsf.middle.a": 0.005,
  "rsf.middle.b": 0.029123527228205267,
  "rsf.middle.dc": 0.00042852936846183833
}
```

#### cases/rsf_0341_nucleation_06.toml

SHA-256: `b62121df66d7d27d5c7959cbcc4704a61da5a8e25b4c333045522af0ddb29f6b`

```json
{
  "case.name": "pmma-rsf-0341-nucleation-06of16",
  "loading.shear_ramp_time": 0.05,
  "rsf.loading.a": 0.005,
  "rsf.loading.b": 0.029123527228205267,
  "rsf.loading.dc": 0.00042852936846183833,
  "rsf.middle.a": 0.005,
  "rsf.middle.b": 0.029123527228205267,
  "rsf.middle.dc": 0.00042852936846183833
}
```

#### cases/rsf_0342_nucleation_07.toml

SHA-256: `4aab79fff72c8efa71bf9f6c2055b3e4f91efd341b536e3bbb31ac8ea1efb17c`

```json
{
  "case.name": "pmma-rsf-0342-nucleation-07of16",
  "loading.shear_ramp_time": 0.03,
  "rsf.loading.a": 0.005,
  "rsf.loading.b": 0.029123527228205267,
  "rsf.loading.dc": 0.00042852936846183833,
  "rsf.middle.a": 0.005,
  "rsf.middle.b": 0.029123527228205267,
  "rsf.middle.dc": 0.00042852936846183833
}
```

#### cases/rsf_0343_nucleation_08.toml

SHA-256: `53c0672dc3d925e12b73aeff675b4e428e9b01dc16274e6d419d4ea1d16c9c8d`

```json
{
  "case.name": "pmma-rsf-0343-nucleation-08of16",
  "loading.shear_ramp_time": 0.01924225500323749,
  "rsf.loading.a": 0.005,
  "rsf.loading.b": 0.029123527228205267,
  "rsf.loading.dc": 0.00042852936846183833,
  "rsf.middle.a": 0.005,
  "rsf.middle.b": 0.029123527228205267,
  "rsf.middle.dc": 0.00042852936846183833
}
```

#### cases/rsf_0344_nucleation_09.toml

SHA-256: `69efe8f3a587618cdd5cee0ce9627c84d9af54532948b31622494cc8ee6c89df`

```json
{
  "case.name": "pmma-rsf-0344-nucleation-09of16",
  "rsf.loading.a": 0.01,
  "rsf.loading.b": 0.03412352722820527,
  "rsf.loading.dc": 0.0003657384726678608,
  "rsf.middle.a": 0.01,
  "rsf.middle.b": 0.03412352722820527,
  "rsf.middle.dc": 0.0003657384726678608
}
```

#### cases/rsf_0345_nucleation_10.toml

SHA-256: `d84b95f1890feb555dccbb927c31581f1a74be31e0ddc8e55448564507983ffc`

```json
{
  "case.name": "pmma-rsf-0345-nucleation-10of16",
  "loading.shear_ramp_time": 0.05,
  "rsf.loading.a": 0.01,
  "rsf.loading.b": 0.03412352722820527,
  "rsf.loading.dc": 0.0003657384726678608,
  "rsf.middle.a": 0.01,
  "rsf.middle.b": 0.03412352722820527,
  "rsf.middle.dc": 0.0003657384726678608
}
```

#### cases/rsf_0346_nucleation_11.toml

SHA-256: `9b059344d28d0e827f0c6169b6877e7a14758a1d7a36fd1d1012518720eecfd5`

```json
{
  "case.name": "pmma-rsf-0346-nucleation-11of16",
  "loading.shear_ramp_time": 0.03,
  "rsf.loading.a": 0.01,
  "rsf.loading.b": 0.03412352722820527,
  "rsf.loading.dc": 0.0003657384726678608,
  "rsf.middle.a": 0.01,
  "rsf.middle.b": 0.03412352722820527,
  "rsf.middle.dc": 0.0003657384726678608
}
```

#### cases/rsf_0347_nucleation_12.toml

SHA-256: `0816b88964eb7f5218de8097c532531543d77d55f3cd032a2c6570acfe653277`

```json
{
  "case.name": "pmma-rsf-0347-nucleation-12of16",
  "loading.shear_ramp_time": 0.01924225500323749,
  "rsf.loading.a": 0.01,
  "rsf.loading.b": 0.03412352722820527,
  "rsf.loading.dc": 0.0003657384726678608,
  "rsf.middle.a": 0.01,
  "rsf.middle.b": 0.03412352722820527,
  "rsf.middle.dc": 0.0003657384726678608
}
```

#### cases/rsf_0348_nucleation_13.toml

SHA-256: `e1bff93128d1caf6c52afe864be6085002d93b85bb3f3ea973adae6602cdcfd4`

```json
{
  "case.name": "pmma-rsf-0348-nucleation-13of16",
  "rsf.loading.a": 0.02,
  "rsf.loading.b": 0.04412352722820527,
  "rsf.loading.dc": 0.0002828488000502854,
  "rsf.middle.a": 0.02,
  "rsf.middle.b": 0.04412352722820527,
  "rsf.middle.dc": 0.0002828488000502854
}
```

#### cases/rsf_0349_nucleation_14.toml

SHA-256: `2e93586795258f17b40b90fc31b7adefc0a81ddf896c12185b84a43ef2a8c4a8`

```json
{
  "case.name": "pmma-rsf-0349-nucleation-14of16",
  "loading.shear_ramp_time": 0.05,
  "rsf.loading.a": 0.02,
  "rsf.loading.b": 0.04412352722820527,
  "rsf.loading.dc": 0.0002828488000502854,
  "rsf.middle.a": 0.02,
  "rsf.middle.b": 0.04412352722820527,
  "rsf.middle.dc": 0.0002828488000502854
}
```

#### cases/rsf_0350_nucleation_15.toml

SHA-256: `c9c092b24ea75b89c8ca7be486fc45e40dbcba6fe2ed894e9c1729a8d7c87614`

```json
{
  "case.name": "pmma-rsf-0350-nucleation-15of16",
  "loading.shear_ramp_time": 0.03,
  "rsf.loading.a": 0.02,
  "rsf.loading.b": 0.04412352722820527,
  "rsf.loading.dc": 0.0002828488000502854,
  "rsf.middle.a": 0.02,
  "rsf.middle.b": 0.04412352722820527,
  "rsf.middle.dc": 0.0002828488000502854
}
```

#### cases/rsf_0351_nucleation_16.toml

SHA-256: `7b48638894162ae788136bf5e69da332d2fa7ff61047524492065b10c4583cec`

```json
{
  "case.name": "pmma-rsf-0351-nucleation-16of16",
  "loading.shear_ramp_time": 0.01924225500323749,
  "rsf.loading.a": 0.02,
  "rsf.loading.b": 0.04412352722820527,
  "rsf.loading.dc": 0.0002828488000502854,
  "rsf.middle.a": 0.02,
  "rsf.middle.b": 0.04412352722820527,
  "rsf.middle.dc": 0.0002828488000502854
}
```

### A. TS0352-TS0367

Group base: `cases/rsf_0352_extension_01.toml`

```json
{
  "case.name": "pmma-rsf-0352-extension-01of16",
  "case.run_root": "runs",
  "geometry.moving.dimensions": [
    200.0,
    500.0
  ],
  "geometry.moving.leading_chamfer_along_fault": 0.0,
  "geometry.moving.leading_chamfer_perpendicular": 0.0,
  "geometry.moving.loading_extension_length": 0.0,
  "geometry.moving.origin": [
    0.0,
    0.0
  ],
  "geometry.stationary.dimensions": [
    145.0,
    550.0
  ],
  "geometry.stationary.origin": [
    200.0,
    0.0
  ],
  "loading.lock_shear_edge_during_normal": true,
  "loading.normal_displacement": 0.691620986687549,
  "loading.normal_loading_mode": "stress",
  "loading.normal_phase_time": 0.04,
  "loading.normal_ramp_time": 0.02,
  "loading.normal_stress_reference": 16.0,
  "loading.quasistatic_shear_fraction": 0.0,
  "loading.quasistatic_shear_ramp_time": 0.0,
  "loading.quasistatic_shear_start_time": 0.0,
  "loading.relax_tangential_contact_during_normal": false,
  "loading.shear_displacement_final": 2.45,
  "loading.shear_displacement_initial": 0.0,
  "loading.shear_phase_time": 0.095,
  "loading.shear_ramp_shape": "half-cosine",
  "loading.shear_ramp_time": 0.01924225500323749,
  "loading.stop_max_y": 25.0,
  "loading.stop_min_y": 5.0,
  "loading.stop_on_rupture": true,
  "loading.stop_slip": 1e-12,
  "loading.stop_velocity": 500.0,
  "material.density": 1.148e-09,
  "material.poisson_ratio": 0.2,
  "material.young_modulus": 7662.0,
  "numerics.cfl": 0.35,
  "numerics.contact_safety_factor": 0.5,
  "numerics.dtype": "float32",
  "numerics.mesh_size": 0.5,
  "numerics.operator_batch_size": 65536,
  "numerics.time_step": 1e-08,
  "output.bulk_normal_frames": 2,
  "output.bulk_shear_frames": 4400,
  "output.checkpoint_interval_minutes": 10.0,
  "output.compression": "lzf",
  "output.estimated_compression_ratio": 0.955,
  "output.include_initial_frame": false,
  "output.interface_normal_frames": 1000,
  "output.interface_shear_frames": 100000,
  "output.maximum_dump_tb": 0.1,
  "output.store_bulk_strain": false,
  "output.store_bulk_velocity": false,
  "rsf.dynamic_calibration_velocity": 200.0,
  "rsf.initial_friction": 0.8,
  "rsf.initial_state_mode": "steady-state",
  "rsf.initial_steady_velocity": 0.0001,
  "rsf.leading.a": 0.006714285714285714,
  "rsf.leading.b": 0.005,
  "rsf.leading.dc": 0.00042852936846183833,
  "rsf.leading.f0": 0.8,
  "rsf.leading_length": 30.0,
  "rsf.leading_transition_length": 0,
  "rsf.loading.a": 0.005,
  "rsf.loading.b": 0.029123527228205267,
  "rsf.loading.dc": 0.00042852936846183833,
  "rsf.loading_length": 30.0,
  "rsf.loading_transition_length": 50.0,
  "rsf.middle.a": 0.005,
  "rsf.middle.b": 0.029123527228205267,
  "rsf.middle.dc": 0.00042852936846183833,
  "rsf.reference_state": 0.00033,
  "rsf.reference_velocity": 0.0001,
  "rsf.target_middle_dynamic_friction": 0.45,
  "rsf.transition_length": 50.0
}
```

#### cases/rsf_0352_extension_01.toml

SHA-256: `38594340f6a722e3f0cebe13e650d12e49ada877b10510494d31369b25d647a6`

Full group baseline above; no omitted values.

#### cases/rsf_0353_extension_02.toml

SHA-256: `8080d46bbe7008bd13d2284eb2e159dcbe9ef857d544305023cecd257707c450`

```json
{
  "case.name": "pmma-rsf-0353-extension-02of16",
  "geometry.moving.loading_extension_length": 2.0
}
```

#### cases/rsf_0354_extension_03.toml

SHA-256: `5ab9ea75322a59612ce207defd26d1a9f3e48a09013b2d4d87abd9b0b99bfb29`

```json
{
  "case.name": "pmma-rsf-0354-extension-03of16",
  "geometry.moving.loading_extension_length": 4.0
}
```

#### cases/rsf_0355_extension_04.toml

SHA-256: `c2f0ff0b8dc5a79ded1c575947bb8fc446be41ae7409b9c61eada00ae8cb6f5e`

```json
{
  "case.name": "pmma-rsf-0355-extension-04of16",
  "geometry.moving.loading_extension_length": 6.0
}
```

#### cases/rsf_0356_extension_05.toml

SHA-256: `336693a5842c802eb456adcb4c94a99b2091c6d5eed137c592f5b2fe93e9deb3`

```json
{
  "case.name": "pmma-rsf-0356-extension-05of16",
  "geometry.moving.loading_extension_length": 8.0
}
```

#### cases/rsf_0357_extension_06.toml

SHA-256: `d7ac01065ae4b238539ae9fc7aa99cca0c58de71b857aec656db9da1de28d23c`

```json
{
  "case.name": "pmma-rsf-0357-extension-06of16",
  "geometry.moving.loading_extension_length": 10.0
}
```

#### cases/rsf_0358_extension_07.toml

SHA-256: `adb81fbccdde0bbeee1b40d04e5d77e5ad6758e456db29c213920aeabb53480a`

```json
{
  "case.name": "pmma-rsf-0358-extension-07of16",
  "geometry.moving.loading_extension_length": 12.0
}
```

#### cases/rsf_0359_extension_08.toml

SHA-256: `7962566d41c19d0f787c79479f8f01acced35b5fdb8642de4ed544ec0be4aaa2`

```json
{
  "case.name": "pmma-rsf-0359-extension-08of16",
  "geometry.moving.loading_extension_length": 14.0
}
```

#### cases/rsf_0360_extension_09.toml

SHA-256: `09ed7983d9949651fcc3ac0b63b2e79e131997ca2d71911888568a3c2c5f88a6`

```json
{
  "case.name": "pmma-rsf-0360-extension-09of16",
  "geometry.moving.loading_extension_length": 16.0
}
```

#### cases/rsf_0361_extension_10.toml

SHA-256: `94603355e1c2f82e1ae6685414676abd3a38a0dc0e35cfe43fd418cb05295e2b`

```json
{
  "case.name": "pmma-rsf-0361-extension-10of16",
  "geometry.moving.loading_extension_length": 18.0
}
```

#### cases/rsf_0362_extension_11.toml

SHA-256: `7452d00b20b08aedf5832d3a8abe15c5a6746b83f24aab9b49dd9fe2362ab59c`

```json
{
  "case.name": "pmma-rsf-0362-extension-11of16",
  "geometry.moving.loading_extension_length": 20.0
}
```

#### cases/rsf_0363_extension_12.toml

SHA-256: `e10faa1dd6b360311421500a5f4e943bdff5dc48d63c0ecf572181502fec8769`

```json
{
  "case.name": "pmma-rsf-0363-extension-12of16",
  "geometry.moving.loading_extension_length": 22.0
}
```

#### cases/rsf_0364_extension_13.toml

SHA-256: `23eb2d32a071f9ff3d9787121cf24fa51863f491197f9d121ea7bb1abef2912f`

```json
{
  "case.name": "pmma-rsf-0364-extension-13of16",
  "geometry.moving.loading_extension_length": 24.0
}
```

#### cases/rsf_0365_extension_14.toml

SHA-256: `fc1645775a3ca3cc65772653d619c7a6675346d94403c518378e6afc5bb3d383`

```json
{
  "case.name": "pmma-rsf-0365-extension-14of16",
  "geometry.moving.loading_extension_length": 26.0
}
```

#### cases/rsf_0366_extension_15.toml

SHA-256: `ed80e49cc2b0ead231b3ecba123cf321d2502f3874ca661e2d2a3f0e10d01f21`

```json
{
  "case.name": "pmma-rsf-0366-extension-15of16",
  "geometry.moving.loading_extension_length": 28.0
}
```

#### cases/rsf_0367_extension_16.toml

SHA-256: `1a9da30d31a312ad9f175dce9292c920783682bffcd36d56db9c6468211fe706`

```json
{
  "case.name": "pmma-rsf-0367-extension-16of16",
  "geometry.moving.loading_extension_length": 30.0
}
```

### A. TS0368-TS0383

Group base: `cases/rsf_0368_convergence_01.toml`

```json
{
  "case.name": "pmma-rsf-0368-convergence-01of16",
  "case.run_root": "runs",
  "geometry.moving.dimensions": [
    200.0,
    500.0
  ],
  "geometry.moving.leading_chamfer_along_fault": 0.0,
  "geometry.moving.leading_chamfer_perpendicular": 0.0,
  "geometry.moving.loading_extension_length": 0.0,
  "geometry.moving.origin": [
    0.0,
    0.0
  ],
  "geometry.stationary.dimensions": [
    145.0,
    550.0
  ],
  "geometry.stationary.origin": [
    200.0,
    0.0
  ],
  "loading.lock_shear_edge_during_normal": true,
  "loading.normal_displacement": 0.691620986687549,
  "loading.normal_loading_mode": "stress",
  "loading.normal_phase_time": 0.04,
  "loading.normal_ramp_time": 0.02,
  "loading.normal_stress_reference": 16.0,
  "loading.quasistatic_shear_fraction": 0.0,
  "loading.quasistatic_shear_ramp_time": 0.0,
  "loading.quasistatic_shear_start_time": 0.0,
  "loading.relax_tangential_contact_during_normal": false,
  "loading.shear_displacement_final": 2.45,
  "loading.shear_displacement_initial": 0.0,
  "loading.shear_phase_time": 0.012,
  "loading.shear_ramp_shape": "half-cosine",
  "loading.shear_ramp_time": 0.01924225500323749,
  "loading.stop_max_y": 25.0,
  "loading.stop_min_y": 5.0,
  "loading.stop_on_rupture": true,
  "loading.stop_slip": 1e-12,
  "loading.stop_velocity": 500.0,
  "material.density": 1.148e-09,
  "material.poisson_ratio": 0.2,
  "material.young_modulus": 7662.0,
  "numerics.cfl": 0.35,
  "numerics.contact_safety_factor": 0.5,
  "numerics.dtype": "float32",
  "numerics.mesh_size": 0.5,
  "numerics.operator_batch_size": 65536,
  "numerics.rsf_state_dtype": "float64",
  "numerics.time_step": 1e-08,
  "output.bulk_normal_frames": 8,
  "output.bulk_shear_frames": 100,
  "output.checkpoint_interval_minutes": 10.0,
  "output.compression": "lzf",
  "output.estimated_compression_ratio": 0.955,
  "output.include_initial_frame": false,
  "output.integration_probe_max_y": 30.0,
  "output.interface_normal_frames": 1000,
  "output.interface_shear_frames": 120001,
  "output.maximum_dump_tb": 0.1,
  "output.store_bulk_strain": false,
  "output.store_bulk_velocity": false,
  "rsf.dynamic_calibration_velocity": 200.0,
  "rsf.initial_friction": 0.8,
  "rsf.initial_state_mode": "steady-state",
  "rsf.initial_steady_velocity": 0.0001,
  "rsf.leading.a": 0.006714285714285714,
  "rsf.leading.b": 0.005,
  "rsf.leading.dc": 0.00042852936846183833,
  "rsf.leading.f0": 0.8,
  "rsf.leading_length": 30.0,
  "rsf.leading_transition_length": 0,
  "rsf.loading.a": 0.005,
  "rsf.loading.b": 0.029123527228205267,
  "rsf.loading.dc": 0.00042852936846183833,
  "rsf.loading_length": 30.0,
  "rsf.loading_transition_length": 50.0,
  "rsf.middle.a": 0.005,
  "rsf.middle.b": 0.029123527228205267,
  "rsf.middle.dc": 0.00042852936846183833,
  "rsf.reference_state": 0.00033,
  "rsf.reference_velocity": 0.0001,
  "rsf.target_middle_dynamic_friction": 0.45,
  "rsf.transition_length": 50.0
}
```

#### cases/rsf_0368_convergence_01.toml

SHA-256: `bff1e05a45f3c0dad231edda203de37bbacf9f30df1f6d4ab0f2d79c5af33658`

Full group baseline above; no omitted values.

#### cases/rsf_0369_convergence_02.toml

SHA-256: `eeae9ebe767a227406011ff68b38b13140cffaf2589fc61d006e5a009757d4f2`

```json
{
  "case.name": "pmma-rsf-0369-convergence-02of16",
  "numerics.time_step": 5e-09
}
```

#### cases/rsf_0370_convergence_03.toml

SHA-256: `c7ac4abe34b9b747c50e0c68dfe919b53dd718aa1c3f6f9c3df42f7dbcfc8fe4`

```json
{
  "case.name": "pmma-rsf-0370-convergence-03of16",
  "numerics.time_step": 2.5e-09
}
```

#### cases/rsf_0371_convergence_04.toml

SHA-256: `f23875aa5da7f5229260f36292829ef49f7d9a98d88053bcce6b941992475d1e`

```json
{
  "case.name": "pmma-rsf-0371-convergence-04of16",
  "numerics.time_step": 1.25e-09
}
```

#### cases/rsf_0372_convergence_05.toml

SHA-256: `979e12fa1c21ee58970746269b90536eddacf1831fd822367e179ff5903b930c`

```json
{
  "case.name": "pmma-rsf-0372-convergence-05of16",
  "geometry.moving.loading_extension_length": 6.0
}
```

#### cases/rsf_0373_convergence_06.toml

SHA-256: `c7435188161950ad145fd6db716879744e28566b89930d4af349a585ea2b82d5`

```json
{
  "case.name": "pmma-rsf-0373-convergence-06of16",
  "geometry.moving.loading_extension_length": 6.0,
  "numerics.time_step": 5e-09
}
```

#### cases/rsf_0374_convergence_07.toml

SHA-256: `f5a9eae9b932b600b6c8ccc9609cfd7071d6dfa0112768769b6ffe0e85352098`

```json
{
  "case.name": "pmma-rsf-0374-convergence-07of16",
  "geometry.moving.loading_extension_length": 6.0,
  "numerics.time_step": 2.5e-09
}
```

#### cases/rsf_0375_convergence_08.toml

SHA-256: `8986f831ce440c4d8cb2efa67bc857767aafa49caf87a51dffe826c55acc3f46`

```json
{
  "case.name": "pmma-rsf-0375-convergence-08of16",
  "geometry.moving.loading_extension_length": 6.0,
  "numerics.time_step": 1.25e-09
}
```

#### cases/rsf_0376_convergence_09.toml

SHA-256: `77bacb3fe1b33f717d4bcd6de36d4caff63d80d152ec69ddab65452a9f0142c5`

```json
{
  "case.name": "pmma-rsf-0376-convergence-09of16",
  "geometry.moving.loading_extension_length": 28.0
}
```

#### cases/rsf_0377_convergence_10.toml

SHA-256: `f89023cf7db4f55b11461bf1bfa0dc0f6d95a533f2671492f628134c34e00c3b`

```json
{
  "case.name": "pmma-rsf-0377-convergence-10of16",
  "geometry.moving.loading_extension_length": 28.0,
  "numerics.time_step": 5e-09
}
```

#### cases/rsf_0378_convergence_11.toml

SHA-256: `e76d5356baf957344d013838a4aa7a7dbbdd665c1102605fb3cf78741c466bf4`

```json
{
  "case.name": "pmma-rsf-0378-convergence-11of16",
  "geometry.moving.loading_extension_length": 28.0,
  "numerics.time_step": 2.5e-09
}
```

#### cases/rsf_0379_convergence_12.toml

SHA-256: `6b2462922d1645003f138c9bc53f3e6958f49b1c3f63944ad9259fe5183f19ba`

```json
{
  "case.name": "pmma-rsf-0379-convergence-12of16",
  "geometry.moving.loading_extension_length": 28.0,
  "numerics.time_step": 1.25e-09
}
```

#### cases/rsf_0380_convergence_13.toml

SHA-256: `196dc9c1062ad140faeb0f2e9cc91ea6939f26b0c48616ff621636b4b98dea76`

```json
{
  "case.name": "pmma-rsf-0380-convergence-13of16",
  "geometry.moving.loading_extension_length": 30.0
}
```

#### cases/rsf_0381_convergence_14.toml

SHA-256: `9482781b33bcd4cf6399f571ecb618e9d9f9e1f4aa8bb3fb002c3b7f196b73e8`

```json
{
  "case.name": "pmma-rsf-0381-convergence-14of16",
  "geometry.moving.loading_extension_length": 30.0,
  "numerics.time_step": 5e-09
}
```

#### cases/rsf_0382_convergence_15.toml

SHA-256: `16dfb47774c3fe521d8ed72e906724a049a7c88008612a309325c1299981d18e`

```json
{
  "case.name": "pmma-rsf-0382-convergence-15of16",
  "geometry.moving.loading_extension_length": 30.0,
  "numerics.time_step": 2.5e-09
}
```

#### cases/rsf_0383_convergence_16.toml

SHA-256: `b1fe1f68dbc97147f81415bdf74290270b22d0c238c4f986b6c074cf4b12d24b`

```json
{
  "case.name": "pmma-rsf-0383-convergence-16of16",
  "geometry.moving.loading_extension_length": 30.0,
  "numerics.time_step": 1.25e-09
}
```

### A. early-RSF-0116-0127

Group base: `cases/rsf_0116_6h.toml`

```json
{
  "case.name": "pmma-rsf-0116-6h-h050-dt075",
  "case.run_root": "runs",
  "geometry.moving.dimensions": [
    200.0,
    500.0
  ],
  "geometry.moving.origin": [
    0.0,
    0.0
  ],
  "geometry.stationary.dimensions": [
    145.0,
    550.0
  ],
  "geometry.stationary.origin": [
    200.0,
    0.0
  ],
  "loading.lock_shear_edge_during_normal": true,
  "loading.normal_displacement": 0.691620986687549,
  "loading.normal_phase_time": 0.01,
  "loading.normal_ramp_time": 0.005,
  "loading.normal_stress_reference": 16.0,
  "loading.shear_displacement_final": 1.76,
  "loading.shear_displacement_initial": 0.0,
  "loading.shear_phase_time": 0.03,
  "loading.shear_ramp_shape": "half-cosine",
  "loading.shear_ramp_time": 0.01,
  "loading.stop_max_y": 440.0,
  "loading.stop_min_y": 0.0,
  "loading.stop_on_rupture": true,
  "loading.stop_slip": 0.00629795,
  "material.density": 1.148e-09,
  "material.poisson_ratio": 0.2,
  "material.young_modulus": 7662.0,
  "numerics.cfl": 0.35,
  "numerics.contact_safety_factor": 0.75,
  "numerics.dtype": "float32",
  "numerics.mesh_size": 0.5,
  "numerics.operator_batch_size": 65536,
  "output.bulk_normal_frames": 30,
  "output.bulk_shear_frames": 480,
  "output.checkpoint_interval_minutes": 10.0,
  "output.compression": "lzf",
  "output.include_initial_frame": false,
  "output.interface_normal_frames": 1200,
  "output.interface_shear_frames": 95000,
  "output.maximum_dump_tb": 0.1,
  "rsf.dynamic_calibration_velocity": 2000.0,
  "rsf.initial_friction": 0.8,
  "rsf.initial_steady_velocity": 0.0001,
  "rsf.leading.a": 0.008,
  "rsf.leading.b": 0.005,
  "rsf.leading.dc": 0.00629795,
  "rsf.leading_length": 30.0,
  "rsf.loading.a": 0.004,
  "rsf.loading.b": 0.035,
  "rsf.loading.dc": 0.00629795,
  "rsf.loading_length": 30.0,
  "rsf.middle.a": 0.005,
  "rsf.middle.b": 0.025819400653936703,
  "rsf.middle.dc": 0.00629795,
  "rsf.reference_state": 0.00033,
  "rsf.reference_velocity": 0.0001,
  "rsf.target_middle_dynamic_friction": 0.45,
  "rsf.transition_length": 10.0
}
```

#### cases/rsf_0116_6h.toml

SHA-256: `7f7fd63650b3f35914b2c6bcece70f23a9a6b1d91372e24dbfa42ad0427b49ff`

Full group baseline above; no omitted values.

#### cases/rsf_0116_dt_pilot_050.toml

SHA-256: `b289fa1dd40049a53ddc01db5293d4f88df1777e3ffbf87e7eaba0e5c00d3a1f`

```json
{
  "case.name": "pmma-rsf-dt-pilot-h050-contact050",
  "loading.normal_phase_time": 0.0002,
  "loading.normal_ramp_time": 0.0001,
  "loading.shear_phase_time": 0.0006,
  "loading.shear_ramp_time": 0.0003,
  "loading.stop_on_rupture": false,
  "numerics.contact_safety_factor": 0.5,
  "output.bulk_normal_frames": 8,
  "output.bulk_shear_frames": 24,
  "output.interface_normal_frames": 100,
  "output.interface_shear_frames": 1000,
  "output.maximum_dump_tb": 0.02
}
```

#### cases/rsf_0116_dt_pilot_075.toml

SHA-256: `1c95fcb2f7b600b42f917a0763509b456115c2bb9cfdce1e395795ee3ca3991a`

```json
{
  "case.name": "pmma-rsf-dt-pilot-h050-contact075",
  "loading.normal_phase_time": 0.0002,
  "loading.normal_ramp_time": 0.0001,
  "loading.shear_phase_time": 0.0006,
  "loading.shear_ramp_time": 0.0003,
  "loading.stop_on_rupture": false,
  "output.bulk_normal_frames": 8,
  "output.bulk_shear_frames": 24,
  "output.interface_normal_frames": 100,
  "output.interface_shear_frames": 1000,
  "output.maximum_dump_tb": 0.02
}
```

#### cases/rsf_0116_dt_pilot_100.toml

SHA-256: `2147cdad4eb10edc955923332634528549fd20f09c7ff0b4878aed8467370943`

```json
{
  "case.name": "pmma-rsf-dt-pilot-h050-contact100",
  "loading.normal_phase_time": 0.0002,
  "loading.normal_ramp_time": 0.0001,
  "loading.shear_phase_time": 0.0006,
  "loading.shear_ramp_time": 0.0003,
  "loading.stop_on_rupture": false,
  "numerics.contact_safety_factor": 1.0,
  "output.bulk_normal_frames": 8,
  "output.bulk_shear_frames": 24,
  "output.interface_normal_frames": 100,
  "output.interface_shear_frames": 1000,
  "output.maximum_dump_tb": 0.02
}
```

#### cases/rsf_0116_dt_pilot_125.toml

SHA-256: `68ce07a3a7001002c2db05de4c2996d44b255db35f4a5a3ece58d61c62a77d8b`

```json
{
  "case.name": "pmma-rsf-dt-pilot-h050-contact125",
  "loading.normal_phase_time": 0.0002,
  "loading.normal_ramp_time": 0.0001,
  "loading.shear_phase_time": 0.0006,
  "loading.shear_ramp_time": 0.0003,
  "loading.stop_on_rupture": false,
  "numerics.contact_safety_factor": 1.25,
  "output.bulk_normal_frames": 8,
  "output.bulk_shear_frames": 24,
  "output.interface_normal_frames": 100,
  "output.interface_shear_frames": 1000,
  "output.maximum_dump_tb": 0.02
}
```

#### cases/rsf_0116_gpu_pilot.toml

SHA-256: `c4d6095a4761c82166dbb3079aec7d6f094cbe06a3faf0efe21a4138a7ea5be9`

```json
{
  "case.name": "pmma-rsf-0116-pilot-h050",
  "loading.normal_phase_time": 0.04,
  "loading.normal_ramp_time": 0.02,
  "numerics.contact_safety_factor": {
    "ABSENT": true
  },
  "output.bulk_normal_frames": 60,
  "output.bulk_shear_frames": 240,
  "output.checkpoint_interval_minutes": 5.0,
  "output.interface_normal_frames": 2400,
  "output.interface_shear_frames": 47500
}
```

#### cases/rsf_0116_hpc.toml

SHA-256: `1a9ceec4a14043602eacebe226e5d6cb79eeca27a07e87e771d6abe185b0d20a`

```json
{
  "case.name": "pmma-rsf-0116-h010",
  "loading.normal_phase_time": 0.04,
  "loading.normal_ramp_time": 0.02,
  "numerics.contact_safety_factor": {
    "ABSENT": true
  },
  "numerics.mesh_size": 0.1,
  "output.bulk_normal_frames": 120,
  "output.checkpoint_interval_minutes": 20.0,
  "output.interface_normal_frames": 4800,
  "output.maximum_dump_tb": 1.0
}
```

#### cases/rsf_0116_hybrid10_6h.toml

SHA-256: `fd5b7d5c9f97791b29320e00d7b4598cd1d6032b85162d65fec50c29626ddd7a`

```json
{
  "case.name": "pmma-rsf-0116-hybrid10-h050-dt075-front-trigger",
  "loading.normal_phase_time": 0.003,
  "loading.normal_ramp_time": 0.0005,
  "loading.quasistatic_damping_time": 0.0002,
  "loading.quasistatic_shear_fraction": 0.1,
  "loading.quasistatic_shear_ramp_time": 0.001,
  "loading.quasistatic_shear_start_time": 0.001,
  "loading.shear_phase_time": 0.029,
  "loading.shear_ramp_time": 0.009,
  "loading.stop_min_y": 10.0,
  "loading.stop_velocity": 10.0,
  "output.bulk_normal_frames": 2,
  "output.bulk_shear_frames": 432,
  "output.interface_normal_frames": 20,
  "output.interface_shear_frames": 85500
}
```

#### cases/rsf_0116_hybrid30_6h.toml

SHA-256: `1af344d06b9103a12a89cd5c2977ce45e3214d12416fda8dc7a4cd7ed9bf3dc0`

```json
{
  "case.name": "pmma-rsf-0116-hybrid30-h050-dt075",
  "loading.normal_phase_time": 0.005,
  "loading.normal_ramp_time": 0.0005,
  "loading.quasistatic_damping_time": 0.0002,
  "loading.quasistatic_shear_fraction": 0.3,
  "loading.quasistatic_shear_ramp_time": 0.003,
  "loading.quasistatic_shear_start_time": 0.001,
  "loading.shear_phase_time": 0.027,
  "loading.shear_ramp_time": 0.007,
  "output.bulk_normal_frames": 2,
  "output.bulk_shear_frames": 432,
  "output.interface_normal_frames": 20,
  "output.interface_shear_frames": 85500
}
```

#### cases/rsf_0116_hybrid30_gpu_pilot.toml

SHA-256: `8f5e332b52bcd42da255a353303cfecc33d24d7b62d434f84304b311a1bb7863`

```json
{
  "case.name": "pmma-rsf-0116-hybrid30-pilot-h050",
  "loading.normal_phase_time": 0.005,
  "loading.normal_ramp_time": 0.0005,
  "loading.quasistatic_damping_time": 0.0002,
  "loading.quasistatic_shear_fraction": 0.3,
  "loading.quasistatic_shear_ramp_time": 0.003,
  "loading.quasistatic_shear_start_time": 0.001,
  "loading.shear_phase_time": 0.0002,
  "loading.shear_ramp_time": 0.0002,
  "loading.stop_on_rupture": false,
  "output.bulk_normal_frames": 2,
  "output.bulk_shear_frames": 2,
  "output.checkpoint_interval_minutes": 5.0,
  "output.interface_normal_frames": 20,
  "output.interface_shear_frames": 100,
  "output.maximum_dump_tb": 0.01
}
```

#### cases/rsf_0116_q4_displacement_pilot_h250.toml

SHA-256: `1984376fec4e65da9232cdc5f1de8143330df18e6b89cbeac99db92cff68d9e9`

```json
{
  "case.name": "pmma-rsf-0116-q4-displacement-pilot-h250-d180",
  "loading.normal_phase_time": 0.003,
  "loading.normal_ramp_time": 0.0005,
  "loading.normal_relaxation_time": 0.0002,
  "loading.quasistatic_shear_fraction": 0.0,
  "loading.quasistatic_shear_ramp_time": 0.0,
  "loading.quasistatic_shear_start_time": 0.0,
  "loading.relax_tangential_contact_during_normal": true,
  "loading.shear_displacement_final": 1.8,
  "loading.shear_phase_time": 0.029,
  "loading.stop_min_y": 120.0,
  "loading.stop_velocity": 10.0,
  "numerics.contact_safety_factor": 0.5,
  "numerics.mesh_size": 2.5,
  "output.bulk_normal_frames": 2,
  "output.bulk_shear_frames": 300,
  "output.estimated_compression_ratio": 1.0,
  "output.interface_normal_frames": 20,
  "output.interface_shear_frames": 6000,
  "output.maximum_dump_tb": 0.02
}
```

#### cases/rsf_0116_q4_explicit_10h.toml

SHA-256: `211bd55063d9666e37a9037a8bf272fcf4edbfcfa1d4aa841acfb4f2ecdef942`

```json
{
  "case.name": "pmma-rsf-q4-explicit-h050-dt15ns-d245-stop440",
  "loading.normal_phase_time": 0.003,
  "loading.normal_ramp_time": 0.0005,
  "loading.normal_relaxation_time": 0.0002,
  "loading.quasistatic_shear_fraction": 0.0,
  "loading.quasistatic_shear_ramp_time": 0.0,
  "loading.quasistatic_shear_start_time": 0.0,
  "loading.relax_tangential_contact_during_normal": true,
  "loading.shear_displacement_final": 2.45,
  "loading.shear_phase_time": 0.029,
  "loading.stop_min_y": 440.0,
  "loading.stop_velocity": 10.0,
  "numerics.contact_safety_factor": 0.5,
  "numerics.time_step": 1.5e-08,
  "output.bulk_normal_frames": 2,
  "output.bulk_shear_frames": 36000,
  "output.estimated_compression_ratio": 0.955,
  "output.interface_normal_frames": 100,
  "output.interface_shear_frames": 300000,
  "output.maximum_dump_tb": 1.2
}
```

#### cases/rsf_0117_q4_explicit_10h.toml

SHA-256: `edb3525d1c76d42295b168353731aa49c275059a90521b84ff06b7aa838de6c9`

```json
{
  "case.name": "pmma-rsf-0117-czm-xc5mm",
  "loading.normal_phase_time": 0.003,
  "loading.normal_ramp_time": 0.0005,
  "loading.normal_relaxation_time": 0.0002,
  "loading.quasistatic_shear_fraction": 0.0,
  "loading.quasistatic_shear_ramp_time": 0.0,
  "loading.quasistatic_shear_start_time": 0.0,
  "loading.relax_tangential_contact_during_normal": true,
  "loading.shear_displacement_final": 2.45,
  "loading.shear_phase_time": 0.029,
  "loading.stop_min_y": 440.0,
  "loading.stop_slip": 0.0003765049284695767,
  "loading.stop_velocity": 10.0,
  "numerics.contact_safety_factor": 0.5,
  "numerics.time_step": 1.5e-08,
  "output.bulk_normal_frames": 2,
  "output.bulk_shear_frames": 36000,
  "output.estimated_compression_ratio": 0.955,
  "output.interface_normal_frames": 100,
  "output.interface_shear_frames": 300000,
  "output.maximum_dump_tb": 1.2,
  "rsf.leading.dc": 0.0003765049284695767,
  "rsf.loading.b": 0.004,
  "rsf.loading.dc": 0.0003765049284695767,
  "rsf.middle.dc": 0.0003765049284695767
}
```

#### cases/rsf_0118_q4_explicit_10h.toml

SHA-256: `747a83d39a760c378a79350b475246fa318d53e4f3cc6461117f4dd375cf0ec5`

```json
{
  "case.name": "pmma-rsf-0118-czm-xc5mm-terminal-ramp",
  "loading.normal_phase_time": 0.003,
  "loading.normal_ramp_time": 0.0005,
  "loading.normal_relaxation_time": 0.0002,
  "loading.quasistatic_shear_fraction": 0.0,
  "loading.quasistatic_shear_ramp_time": 0.0,
  "loading.quasistatic_shear_start_time": 0.0,
  "loading.relax_tangential_contact_during_normal": true,
  "loading.shear_displacement_final": 2.22,
  "loading.shear_phase_time": 0.029,
  "loading.shear_ramp_time": 0.029,
  "loading.stop_min_y": 440.0,
  "loading.stop_slip": 0.0003765049284695767,
  "loading.stop_velocity": 10.0,
  "numerics.contact_safety_factor": 0.5,
  "numerics.time_step": 1e-08,
  "output.bulk_normal_frames": 2,
  "output.bulk_shear_frames": 36000,
  "output.estimated_compression_ratio": 0.955,
  "output.interface_normal_frames": 100,
  "output.interface_shear_frames": 300000,
  "output.maximum_dump_tb": 1.2,
  "rsf.leading.dc": 0.0003765049284695767,
  "rsf.loading.b": 0.004,
  "rsf.loading.dc": 0.0003765049284695767,
  "rsf.middle.dc": 0.0003765049284695767
}
```

#### cases/rsf_0119_q4_explicit_10h.toml

SHA-256: `8968161249fca6c52bbee98167edc1593c594961fb4f10c0fd570bd5fe9c7152`

```json
{
  "case.name": "pmma-rsf-0119-contiguous-full-rupture",
  "loading.normal_phase_time": 0.003,
  "loading.normal_ramp_time": 0.0005,
  "loading.normal_relaxation_time": 0.0002,
  "loading.quasistatic_shear_fraction": 0.0,
  "loading.quasistatic_shear_ramp_time": 0.0,
  "loading.quasistatic_shear_start_time": 0.0,
  "loading.relax_tangential_contact_during_normal": true,
  "loading.shear_displacement_final": 2.45,
  "loading.shear_phase_time": 0.029,
  "loading.shear_ramp_time": 0.029,
  "loading.stop_coverage_fraction": 1.0,
  "loading.stop_max_y": 499.0,
  "loading.stop_min_y": 0.5,
  "loading.stop_slip": 0.0003765049284695767,
  "loading.stop_velocity": 500.0,
  "numerics.contact_safety_factor": 0.5,
  "numerics.time_step": 1e-08,
  "output.bulk_normal_frames": 2,
  "output.bulk_shear_frames": 36000,
  "output.estimated_compression_ratio": 0.955,
  "output.interface_normal_frames": 100,
  "output.interface_shear_frames": 300000,
  "output.maximum_dump_tb": 1.2,
  "rsf.leading.dc": 0.0003765049284695767,
  "rsf.loading.b": 0.004,
  "rsf.loading.dc": 0.0003765049284695767,
  "rsf.middle.dc": 0.0003765049284695767
}
```

#### cases/rsf_0120_q4_fully_explicit_12h.toml

SHA-256: `e536012190ec4fa2f9f3ada0c0647f89fdb94c369258001da5676c53254142a1`

```json
{
  "case.name": "pmma-rsf-0120-fully-explicit-normal",
  "loading.normal_phase_time": 0.04,
  "loading.normal_ramp_time": 0.02,
  "loading.quasistatic_shear_fraction": 0.0,
  "loading.quasistatic_shear_ramp_time": 0.0,
  "loading.quasistatic_shear_start_time": 0.0,
  "loading.relax_tangential_contact_during_normal": false,
  "loading.shear_displacement_final": 2.45,
  "loading.shear_phase_time": 0.029,
  "loading.shear_ramp_time": 0.029,
  "loading.stop_coverage_fraction": 1.0,
  "loading.stop_max_y": 499.0,
  "loading.stop_min_y": 0.5,
  "loading.stop_slip": 0.0003765049284695767,
  "loading.stop_velocity": 500.0,
  "numerics.contact_safety_factor": 0.5,
  "numerics.time_step": 1e-08,
  "output.bulk_normal_frames": 2,
  "output.bulk_shear_frames": 36000,
  "output.estimated_compression_ratio": 0.955,
  "output.interface_normal_frames": 100,
  "output.interface_shear_frames": 300000,
  "output.maximum_dump_tb": 1.2,
  "rsf.leading.dc": 0.0003765049284695767,
  "rsf.loading.b": 0.004,
  "rsf.loading.dc": 0.0003765049284695767,
  "rsf.middle.dc": 0.0003765049284695767
}
```

#### cases/rsf_0121_q4_slow_strong_vs_12h.toml

SHA-256: `67c3adbd971b0e9eaaf7fc7c908e94bc8f90c193df8c8cf06c8bb841ed1a6bdd`

```json
{
  "case.name": "pmma-rsf-0121-slow-strong-leading-vs",
  "loading.normal_phase_time": 0.04,
  "loading.normal_ramp_time": 0.02,
  "loading.quasistatic_shear_fraction": 0.0,
  "loading.quasistatic_shear_ramp_time": 0.0,
  "loading.quasistatic_shear_start_time": 0.0,
  "loading.relax_tangential_contact_during_normal": false,
  "loading.shear_displacement_final": 2.45,
  "loading.shear_phase_time": 0.043,
  "loading.shear_ramp_time": 0.043,
  "loading.stop_coverage_fraction": 1.0,
  "loading.stop_max_y": 499.0,
  "loading.stop_min_y": 0.5,
  "loading.stop_slip": 0.0003765049284695767,
  "loading.stop_velocity": 500.0,
  "numerics.contact_safety_factor": 0.5,
  "numerics.time_step": 1e-08,
  "output.bulk_normal_frames": 2,
  "output.bulk_shear_frames": 53379,
  "output.estimated_compression_ratio": 0.955,
  "output.interface_normal_frames": 100,
  "output.interface_shear_frames": 444828,
  "output.maximum_dump_tb": 1.2,
  "output.store_bulk_strain": false,
  "rsf.leading.a": 0.01,
  "rsf.leading.b": 0.004,
  "rsf.leading.dc": 0.0003765049284695767,
  "rsf.leading_length": 40.0,
  "rsf.loading.b": 0.004,
  "rsf.loading.dc": 0.0003765049284695767,
  "rsf.middle.dc": 0.0003765049284695767
}
```

#### cases/rsf_0122_q4_slow_rsf_buffer_12h.toml

SHA-256: `3e1ecc85e08a6e20bae97fc00dae11b6522f2c844326bbd32c6bee859c6a9eab`

```json
{
  "case.name": "pmma-rsf-0122-slow-leading-rsf-buffer",
  "loading.normal_phase_time": 0.04,
  "loading.normal_ramp_time": 0.02,
  "loading.quasistatic_shear_fraction": 0.0,
  "loading.quasistatic_shear_ramp_time": 0.0,
  "loading.quasistatic_shear_start_time": 0.0,
  "loading.relax_tangential_contact_during_normal": false,
  "loading.shear_displacement_final": 2.45,
  "loading.shear_phase_time": 0.057,
  "loading.shear_ramp_time": 0.057,
  "loading.stop_coverage_fraction": 1.0,
  "loading.stop_max_y": 499.0,
  "loading.stop_min_y": 0.5,
  "loading.stop_slip": 0.0003765049284695767,
  "loading.stop_velocity": 500.0,
  "numerics.contact_safety_factor": 0.5,
  "numerics.time_step": 1e-08,
  "output.bulk_normal_frames": 2,
  "output.bulk_shear_frames": 70759,
  "output.estimated_compression_ratio": 0.955,
  "output.interface_normal_frames": 100,
  "output.interface_shear_frames": 589655,
  "output.maximum_dump_tb": 1.2,
  "output.store_bulk_strain": false,
  "output.store_bulk_velocity": false,
  "rsf.leading.a": 0.012,
  "rsf.leading.b": 0.004,
  "rsf.leading.dc": 0.0003765049284695767,
  "rsf.leading.f0": 0.7,
  "rsf.leading_length": 50.0,
  "rsf.loading.b": 0.004,
  "rsf.loading.dc": 0.0003765049284695767,
  "rsf.middle.dc": 0.0003765049284695767,
  "rsf.transition_length": 50.0
}
```

#### cases/rsf_0123_q4_uniform_leading_slow_12h.toml

SHA-256: `a554425f5fc8b2258f20271e4bf7c9a0de6b3fc9e4488022f763531bcffc815c`

```json
{
  "case.name": "pmma-rsf-0123-uniform-leading-slow",
  "loading.normal_phase_time": 0.04,
  "loading.normal_ramp_time": 0.02,
  "loading.quasistatic_shear_fraction": 0.0,
  "loading.quasistatic_shear_ramp_time": 0.0,
  "loading.quasistatic_shear_start_time": 0.0,
  "loading.relax_tangential_contact_during_normal": false,
  "loading.shear_displacement_final": 2.45,
  "loading.shear_phase_time": 0.075,
  "loading.shear_ramp_time": 0.075,
  "loading.stop_coverage_fraction": 1.0,
  "loading.stop_max_y": 499.0,
  "loading.stop_min_y": 0.5,
  "loading.stop_slip": 0.0003765049284695767,
  "loading.stop_velocity": 500.0,
  "numerics.contact_safety_factor": 0.5,
  "numerics.time_step": 1e-08,
  "output.bulk_normal_frames": 2,
  "output.bulk_shear_frames": 83200,
  "output.estimated_compression_ratio": 0.955,
  "output.interface_normal_frames": 100,
  "output.interface_shear_frames": 800000,
  "output.maximum_dump_tb": 1.4,
  "output.store_bulk_strain": false,
  "output.store_bulk_velocity": false,
  "rsf.leading.a": 0.005,
  "rsf.leading.b": 0.025819400653936703,
  "rsf.leading.dc": 0.0003765049284695767,
  "rsf.leading_length": 0.0,
  "rsf.loading.b": 0.004,
  "rsf.loading.dc": 0.0003765049284695767,
  "rsf.middle.dc": 0.0003765049284695767,
  "rsf.transition_length": 50.0
}
```

#### cases/rsf_0124_q4_vs30_long_transition_12h.toml

SHA-256: `bf40c0c3d93be12204042df20f5de0e3e99a5f75d8ac913b2a6015b305650d14`

```json
{
  "case.name": "pmma-rsf-0124-vs30-long-transition",
  "loading.normal_phase_time": 0.04,
  "loading.normal_ramp_time": 0.02,
  "loading.quasistatic_shear_fraction": 0.0,
  "loading.quasistatic_shear_ramp_time": 0.0,
  "loading.quasistatic_shear_start_time": 0.0,
  "loading.relax_tangential_contact_during_normal": false,
  "loading.shear_displacement_final": 2.45,
  "loading.shear_phase_time": 0.075,
  "loading.shear_ramp_time": 0.075,
  "loading.stop_coverage_fraction": 1.0,
  "loading.stop_max_y": 499.0,
  "loading.stop_min_y": 0.5,
  "loading.stop_slip": 0.0003765049284695767,
  "loading.stop_velocity": 500.0,
  "numerics.contact_safety_factor": 0.5,
  "numerics.time_step": 1e-08,
  "output.bulk_normal_frames": 2,
  "output.bulk_shear_frames": 83200,
  "output.estimated_compression_ratio": 0.955,
  "output.interface_normal_frames": 100,
  "output.interface_shear_frames": 800000,
  "output.maximum_dump_tb": 1.4,
  "output.store_bulk_strain": false,
  "output.store_bulk_velocity": false,
  "rsf.leading.dc": 0.0003765049284695767,
  "rsf.leading.f0": 0.8,
  "rsf.leading_transition_length": 100.0,
  "rsf.loading.b": 0.004,
  "rsf.loading.dc": 0.0003765049284695767,
  "rsf.loading_transition_length": 50.0,
  "rsf.middle.dc": 0.0003765049284695767,
  "rsf.transition_length": 50.0
}
```

#### cases/rsf_0125_q4_near_vn_leading_12h.toml

SHA-256: `b06355fe2192283eccb6aeef8cfdd5bb4b2a39745187a2ab714c8ffec184ef0e`

```json
{
  "case.name": "pmma-rsf-0125-near-vn-leading",
  "loading.normal_phase_time": 0.04,
  "loading.normal_ramp_time": 0.02,
  "loading.quasistatic_shear_fraction": 0.0,
  "loading.quasistatic_shear_ramp_time": 0.0,
  "loading.quasistatic_shear_start_time": 0.0,
  "loading.relax_tangential_contact_during_normal": false,
  "loading.shear_displacement_final": 2.45,
  "loading.shear_phase_time": 0.075,
  "loading.shear_ramp_time": 0.075,
  "loading.stop_coverage_fraction": 1.0,
  "loading.stop_max_y": 499.0,
  "loading.stop_min_y": 0.5,
  "loading.stop_slip": 0.0003765049284695767,
  "loading.stop_velocity": 500.0,
  "numerics.contact_safety_factor": 0.5,
  "numerics.time_step": 1e-08,
  "output.bulk_normal_frames": 2,
  "output.bulk_shear_frames": 83200,
  "output.estimated_compression_ratio": 0.955,
  "output.interface_normal_frames": 100,
  "output.interface_shear_frames": 800000,
  "output.maximum_dump_tb": 1.4,
  "output.store_bulk_strain": false,
  "output.store_bulk_velocity": false,
  "rsf.leading.a": 0.006,
  "rsf.leading.dc": 0.0003765049284695767,
  "rsf.leading.f0": 0.8,
  "rsf.leading_transition_length": 100.0,
  "rsf.loading.b": 0.004,
  "rsf.loading.dc": 0.0003765049284695767,
  "rsf.loading_transition_length": 50.0,
  "rsf.middle.dc": 0.0003765049284695767,
  "rsf.transition_length": 50.0
}
```

#### cases/rsf_0126_q4_chamfer20x5_12h.toml

SHA-256: `6c3e3c482f82e3e5397df08e15b895f69101caaf00eb9921f558d4ec8daf5cc4`

```json
{
  "case.name": "pmma-rsf-0126-chamfer20x5",
  "geometry.moving.leading_chamfer_along_fault": 20.0,
  "geometry.moving.leading_chamfer_perpendicular": 5.0,
  "loading.normal_phase_time": 0.04,
  "loading.normal_ramp_time": 0.02,
  "loading.quasistatic_shear_fraction": 0.0,
  "loading.quasistatic_shear_ramp_time": 0.0,
  "loading.quasistatic_shear_start_time": 0.0,
  "loading.relax_tangential_contact_during_normal": false,
  "loading.shear_displacement_final": 2.45,
  "loading.shear_phase_time": 0.075,
  "loading.shear_ramp_time": 0.075,
  "loading.stop_coverage_fraction": 1.0,
  "loading.stop_max_y": 479.0,
  "loading.stop_min_y": 0.5,
  "loading.stop_slip": 0.0003765049284695767,
  "loading.stop_velocity": 500.0,
  "numerics.contact_safety_factor": 0.5,
  "numerics.time_step": 1e-08,
  "output.bulk_normal_frames": 2,
  "output.bulk_shear_frames": 83200,
  "output.estimated_compression_ratio": 0.955,
  "output.interface_normal_frames": 100,
  "output.interface_shear_frames": 800000,
  "output.maximum_dump_tb": 1.4,
  "output.store_bulk_strain": false,
  "output.store_bulk_velocity": false,
  "rsf.leading.dc": 0.0003765049284695767,
  "rsf.leading.f0": 0.8,
  "rsf.leading_transition_length": 100.0,
  "rsf.loading.b": 0.004,
  "rsf.loading.dc": 0.0003765049284695767,
  "rsf.loading_transition_length": 50.0,
  "rsf.middle.dc": 0.0003765049284695767,
  "rsf.transition_length": 50.0
}
```

#### cases/rsf_0127_q4_chamfer20x5_gb200_8h.toml

SHA-256: `283d9a8eba849f76df79673e7e4c78298664ff271787011e079db8dbafcbf4a4`

```json
{
  "case.name": "pmma-rsf-0127-gb200-chamfer20x5",
  "geometry.moving.leading_chamfer_along_fault": 20.0,
  "geometry.moving.leading_chamfer_perpendicular": 5.0,
  "loading.normal_phase_time": 0.04,
  "loading.normal_ramp_time": 0.02,
  "loading.quasistatic_shear_fraction": 0.0,
  "loading.quasistatic_shear_ramp_time": 0.0,
  "loading.quasistatic_shear_start_time": 0.0,
  "loading.relax_tangential_contact_during_normal": false,
  "loading.shear_displacement_final": 2.45,
  "loading.shear_phase_time": 0.075,
  "loading.shear_ramp_time": 0.075,
  "loading.stop_coverage_fraction": 1.0,
  "loading.stop_max_y": 479.0,
  "loading.stop_min_y": 0.5,
  "loading.stop_slip": 0.0003765049284695767,
  "loading.stop_velocity": 500.0,
  "numerics.contact_safety_factor": 0.5,
  "numerics.time_step": 1e-08,
  "output.bulk_normal_frames": 2,
  "output.bulk_shear_frames": 83200,
  "output.estimated_compression_ratio": 0.955,
  "output.interface_normal_frames": 100,
  "output.interface_shear_frames": 800000,
  "output.maximum_dump_tb": 1.4,
  "output.store_bulk_strain": false,
  "output.store_bulk_velocity": false,
  "rsf.leading.dc": 0.0003765049284695767,
  "rsf.leading.f0": 0.8,
  "rsf.leading_transition_length": 100.0,
  "rsf.loading.b": 0.004,
  "rsf.loading.dc": 0.0003765049284695767,
  "rsf.loading_transition_length": 50.0,
  "rsf.middle.dc": 0.0003765049284695767,
  "rsf.transition_length": 50.0
}
```

### A. pilot-inputs

Group base: `cases/pilots/displacement_high/rsf_disp_h250_d260.toml`

```json
{
  "case.name": "pmma-rsf-0116-q4-displacement-pilot-h250-d260",
  "case.run_root": "runs",
  "geometry.moving.dimensions": [
    200.0,
    500.0
  ],
  "geometry.moving.origin": [
    0.0,
    0.0
  ],
  "geometry.stationary.dimensions": [
    145.0,
    550.0
  ],
  "geometry.stationary.origin": [
    200.0,
    0.0
  ],
  "loading.lock_shear_edge_during_normal": true,
  "loading.normal_displacement": 0.691620986687549,
  "loading.normal_phase_time": 0.003,
  "loading.normal_ramp_time": 0.0005,
  "loading.normal_relaxation_time": 0.0002,
  "loading.normal_stress_reference": 16.0,
  "loading.quasistatic_shear_fraction": 0.0,
  "loading.quasistatic_shear_ramp_time": 0.0,
  "loading.quasistatic_shear_start_time": 0.0,
  "loading.relax_tangential_contact_during_normal": true,
  "loading.shear_displacement_final": 2.6,
  "loading.shear_displacement_initial": 0.0,
  "loading.shear_phase_time": 0.029,
  "loading.shear_ramp_shape": "half-cosine",
  "loading.shear_ramp_time": 0.01,
  "loading.stop_max_y": 440.0,
  "loading.stop_min_y": 120.0,
  "loading.stop_on_rupture": true,
  "loading.stop_slip": 0.00629795,
  "loading.stop_velocity": 10.0,
  "material.density": 1.148e-09,
  "material.poisson_ratio": 0.2,
  "material.young_modulus": 7662.0,
  "numerics.cfl": 0.35,
  "numerics.contact_safety_factor": 0.5,
  "numerics.dtype": "float32",
  "numerics.mesh_size": 2.5,
  "numerics.operator_batch_size": 65536,
  "output.bulk_normal_frames": 2,
  "output.bulk_shear_frames": 300,
  "output.checkpoint_interval_minutes": 10.0,
  "output.compression": "lzf",
  "output.estimated_compression_ratio": 1.0,
  "output.include_initial_frame": false,
  "output.interface_normal_frames": 20,
  "output.interface_shear_frames": 6000,
  "output.maximum_dump_tb": 0.02,
  "rsf.dynamic_calibration_velocity": 2000.0,
  "rsf.initial_friction": 0.8,
  "rsf.initial_steady_velocity": 0.0001,
  "rsf.leading.a": 0.008,
  "rsf.leading.b": 0.005,
  "rsf.leading.dc": 0.00629795,
  "rsf.leading_length": 30.0,
  "rsf.loading.a": 0.004,
  "rsf.loading.b": 0.035,
  "rsf.loading.dc": 0.00629795,
  "rsf.loading_length": 30.0,
  "rsf.middle.a": 0.005,
  "rsf.middle.b": 0.025819400653936703,
  "rsf.middle.dc": 0.00629795,
  "rsf.reference_state": 0.00033,
  "rsf.reference_velocity": 0.0001,
  "rsf.target_middle_dynamic_friction": 0.45,
  "rsf.transition_length": 10.0
}
```

#### cases/pilots/displacement_high/rsf_disp_h250_d260.toml

SHA-256: `3cf751ecfa3775e5a8c235c89429c8153d09a48feb5b34590d928a9eca3a3b10`

Full group baseline above; no omitted values.

#### cases/pilots/displacement_high/rsf_disp_h250_d280.toml

SHA-256: `1322e57674e657b92381d52ea6ad56eb4a8fb9c765413d7af8b97b83917fd303`

```json
{
  "case.name": "pmma-rsf-0116-q4-displacement-pilot-h250-d280",
  "loading.shear_displacement_final": 2.8
}
```

#### cases/pilots/displacement_high/rsf_disp_h250_d300.toml

SHA-256: `afcca4fa34893f6420c1ed03e1362ee712d635bd1e24aedc8182d9482564cb54`

```json
{
  "case.name": "pmma-rsf-0116-q4-displacement-pilot-h250-d300",
  "loading.shear_displacement_final": 3.0
}
```

#### cases/pilots/late_stop/rsf_disp_h250_d240_stop440.toml

SHA-256: `53a9eaf5fd9570e6f31e55958262c922378bcf9a785e458e3cbc4b35c9cbf963`

```json
{
  "case.name": "pmma-rsf-0116-q4-displacement-pilot-h250-d240-stop440",
  "loading.shear_displacement_final": 2.4,
  "loading.stop_min_y": 440.0
}
```

#### cases/pilots/late_stop/rsf_disp_h250_d245_stop440.toml

SHA-256: `877f21573139584711d48f5a8c14a1d743873c86b8f1fbd73c4ed269c66c4726`

```json
{
  "case.name": "pmma-rsf-0116-q4-displacement-pilot-h250-d245-stop440",
  "loading.shear_displacement_final": 2.45,
  "loading.stop_min_y": 440.0
}
```

#### cases/pilots/loading_b/rsf_disp_h250_d240_lb026.toml

SHA-256: `d2a43f22e56ffea0e205540e320649ca1752b1e4cd6a964eb9b1c7fa66c3202a`

```json
{
  "case.name": "pmma-rsf-0116-q4-displacement-pilot-h250-d240-lb026",
  "loading.shear_displacement_final": 2.4,
  "rsf.loading.b": 0.026
}
```

#### cases/pilots/loading_b/rsf_disp_h250_d240_lb028.toml

SHA-256: `a670ccd9cba880dd6f71ab23adeda8cf1b1e4d717ebb6c43e71b141ace55f577`

```json
{
  "case.name": "pmma-rsf-0116-q4-displacement-pilot-h250-d240-lb028",
  "loading.shear_displacement_final": 2.4,
  "rsf.loading.b": 0.028
}
```

#### cases/pilots/loading_b/rsf_disp_h250_d240_lb030.toml

SHA-256: `daf27e658373e771958c3e6d2c4cf01bd2d43910388aae31e491bffb7b05ab5a`

```json
{
  "case.name": "pmma-rsf-0116-q4-displacement-pilot-h250-d240-lb030",
  "loading.shear_displacement_final": 2.4,
  "rsf.loading.b": 0.03
}
```

#### cases/pilots/loading_dc/rsf_disp_h250_d240_ldc2.toml

SHA-256: `75ecf12d9e3b7665ba3e3ea1281fcff3df4f738c9cffdf4a8b8583ecd5aa83a9`

```json
{
  "case.name": "pmma-rsf-0116-q4-displacement-pilot-h250-d240-ldc2",
  "loading.shear_displacement_final": 2.4,
  "rsf.loading.dc": 0.0125959
}
```

#### cases/pilots/loading_dc/rsf_disp_h250_d240_ldc4.toml

SHA-256: `715d670befabb451461d92c051f624d6515b8601f19a5ad2046c211de77fa0b1`

```json
{
  "case.name": "pmma-rsf-0116-q4-displacement-pilot-h250-d240-ldc4",
  "loading.shear_displacement_final": 2.4,
  "rsf.loading.dc": 0.0251918
}
```

#### cases/pilots/loading_dc/rsf_disp_h250_d240_ldc8.toml

SHA-256: `f61f3fea0a018017dc823b28941be2b90d71fd5bbf0ded2081276b3c3e66ebca`

```json
{
  "case.name": "pmma-rsf-0116-q4-displacement-pilot-h250-d240-ldc8",
  "loading.shear_displacement_final": 2.4,
  "rsf.loading.dc": 0.0503836
}
```

#### cases/pilots/lower_threshold/rsf_disp_h250_d236_stop440.toml

SHA-256: `5c302703e41217e4157b830aafcd897792b3fdf1a6969aa7d13b231d262d45e7`

```json
{
  "case.name": "pmma-rsf-0116-q4-displacement-pilot-h250-d236-stop440",
  "loading.shear_displacement_final": 2.36,
  "loading.stop_min_y": 440.0
}
```

#### cases/pilots/lower_threshold/rsf_disp_h250_d237_stop440.toml

SHA-256: `8c4afe2f93e8553d0ccfa7a36ce88c804c0cdbcc1d127e44862be01120504d6d`

```json
{
  "case.name": "pmma-rsf-0116-q4-displacement-pilot-h250-d237-stop440",
  "loading.shear_displacement_final": 2.37,
  "loading.stop_min_y": 440.0
}
```

#### cases/pilots/lower_threshold/rsf_disp_h250_d238_stop440.toml

SHA-256: `c8082762ae5cfb0dc8b14b602de266daf80265caf3a1c952c79c40b1b0960473`

```json
{
  "case.name": "pmma-rsf-0116-q4-displacement-pilot-h250-d238-stop440",
  "loading.shear_displacement_final": 2.38,
  "loading.stop_min_y": 440.0
}
```

#### cases/pilots/lower_threshold/rsf_disp_h250_d239_stop440.toml

SHA-256: `364a917c78123fb10ca57659b93ec98c9fd239d8cd1237f1f871148273b64f39`

```json
{
  "case.name": "pmma-rsf-0116-q4-displacement-pilot-h250-d239-stop440",
  "loading.shear_displacement_final": 2.39,
  "loading.stop_min_y": 440.0
}
```

#### cases/pilots/no_early_stop/rsf_disp_h250_d220_nostop.toml

SHA-256: `ef1e7cbbaf47b8157c996567ba7bfa4151f8ecb4510c5e61851e6939d875885d`

```json
{
  "case.name": "pmma-rsf-0116-q4-displacement-pilot-h250-d220-nostop",
  "loading.shear_displacement_final": 2.2,
  "loading.stop_on_rupture": false
}
```

#### cases/pilots/no_early_stop/rsf_disp_h250_d230_nostop.toml

SHA-256: `a479539ba314140a0819bc36f43ab0b0a29d98fbd241276f1d7ef3d73c086488`

```json
{
  "case.name": "pmma-rsf-0116-q4-displacement-pilot-h250-d230-nostop",
  "loading.shear_displacement_final": 2.3,
  "loading.stop_on_rupture": false
}
```

#### cases/pilots/no_early_stop/rsf_disp_h250_d235_nostop.toml

SHA-256: `15a7ee1d86e5a8e0ed21e7c8511e09bf227e3e96abc8f2b555dd5d11c24556ff`

```json
{
  "case.name": "pmma-rsf-0116-q4-displacement-pilot-h250-d235-nostop",
  "loading.shear_displacement_final": 2.35,
  "loading.stop_on_rupture": false
}
```

#### cases/pilots/no_early_stop/rsf_disp_h250_d240_nostop.toml

SHA-256: `fbd1e6b39255a81be7be87efb34289668d544a8f395a9781315203c2b4fc8953`

```json
{
  "case.name": "pmma-rsf-0116-q4-displacement-pilot-h250-d240-nostop",
  "loading.shear_displacement_final": 2.4,
  "loading.stop_on_rupture": false
}
```

#### cases/pilots/no_early_stop/rsf_disp_h250_d245_nostop.toml

SHA-256: `c9048390348b62d34455b296b0f27cfb062a9959e82b3f48a0f17d6cb55e9cc9`

```json
{
  "case.name": "pmma-rsf-0116-q4-displacement-pilot-h250-d245-nostop",
  "loading.shear_displacement_final": 2.45,
  "loading.stop_on_rupture": false
}
```

#### cases/pilots/ramp_time/rsf_disp_h250_d240_ramp05.toml

SHA-256: `10b3ef71cda633ab23f0ca218a04868fe256ab53757546fa28f6661c200e3dd6`

```json
{
  "case.name": "pmma-rsf-0116-q4-displacement-pilot-h250-d240-ramp05",
  "loading.shear_displacement_final": 2.4,
  "loading.shear_ramp_time": 0.005
}
```

#### cases/pilots/ramp_time/rsf_disp_h250_d240_ramp06.toml

SHA-256: `dc2178aed72694de9d426358849dc826857430a8b57226a76d6508035bb8f0de`

```json
{
  "case.name": "pmma-rsf-0116-q4-displacement-pilot-h250-d240-ramp06",
  "loading.shear_displacement_final": 2.4,
  "loading.shear_ramp_time": 0.006
}
```

#### cases/pilots/ramp_time/rsf_disp_h250_d240_ramp07.toml

SHA-256: `9c8667bba8fd6cad4b90e716a2615f1b53eadb1fd0d6bfcc6ffa0348a61bd38f`

```json
{
  "case.name": "pmma-rsf-0116-q4-displacement-pilot-h250-d240-ramp07",
  "loading.shear_displacement_final": 2.4,
  "loading.shear_ramp_time": 0.007
}
```

#### cases/pilots/rsf_disp_h250_d180.toml

SHA-256: `1984376fec4e65da9232cdc5f1de8143330df18e6b89cbeac99db92cff68d9e9`

```json
{
  "case.name": "pmma-rsf-0116-q4-displacement-pilot-h250-d180",
  "loading.shear_displacement_final": 1.8
}
```

#### cases/pilots/rsf_disp_h250_d200.toml

SHA-256: `83aa805fc33212e7f9239dd1c8736855c002f372ac2ae8ec52622f72f9f442f1`

```json
{
  "case.name": "pmma-rsf-0116-q4-displacement-pilot-h250-d200",
  "loading.shear_displacement_final": 2.0
}
```

#### cases/pilots/rsf_disp_h250_d220.toml

SHA-256: `a395de90fbb7d256bca317b49848e79a56727eb6f57039e6cb19f4ea667be46d`

```json
{
  "case.name": "pmma-rsf-0116-q4-displacement-pilot-h250-d220",
  "loading.shear_displacement_final": 2.2
}
```

#### cases/pilots/rsf_disp_h250_d240.toml

SHA-256: `43971ce2b89ba9996d0a0e682d36b775a2ec922165725c90b170385296e40ccc`

```json
{
  "case.name": "pmma-rsf-0116-q4-displacement-pilot-h250-d240",
  "loading.shear_displacement_final": 2.4
}
```

#### cases/pilots/stop_scan/rsf_disp_h250_d245_stop400.toml

SHA-256: `bf07bcf8104c35fbacae65ee5c6f32e32d37d87437e8610c9032eee595aca0bb`

```json
{
  "case.name": "pmma-rsf-0116-q4-displacement-pilot-h250-d245-stop400",
  "loading.shear_displacement_final": 2.45,
  "loading.stop_max_y": 400.0,
  "loading.stop_min_y": 400.0
}
```

#### cases/pilots/stop_scan/rsf_disp_h250_d245_stop420.toml

SHA-256: `e4307c026b9265b61e2c2625aa2e641555461675e15df6f1811c35834bd0998e`

```json
{
  "case.name": "pmma-rsf-0116-q4-displacement-pilot-h250-d245-stop420",
  "loading.shear_displacement_final": 2.45,
  "loading.stop_max_y": 420.0,
  "loading.stop_min_y": 420.0
}
```

#### cases/pilots/threshold_scan/rsf_disp_h250_d241_stop440.toml

SHA-256: `729c7385d545e79c037f8cd92e4edad619a0c9c81ca034feb213987d6f8c2fe2`

```json
{
  "case.name": "pmma-rsf-0116-q4-displacement-pilot-h250-d241-stop440",
  "loading.shear_displacement_final": 2.41,
  "loading.stop_min_y": 440.0
}
```

#### cases/pilots/threshold_scan/rsf_disp_h250_d242_stop440.toml

SHA-256: `f089d67301078a4058dbf17e1f2b907edc42b9af4e328ef706e736e50679e53e`

```json
{
  "case.name": "pmma-rsf-0116-q4-displacement-pilot-h250-d242-stop440",
  "loading.shear_displacement_final": 2.42,
  "loading.stop_min_y": 440.0
}
```

#### cases/pilots/threshold_scan/rsf_disp_h250_d243_stop440.toml

SHA-256: `ef50a310dc87673a133aaafdec5ebdd05e6fb6d3bac514d190315f739ba820df`

```json
{
  "case.name": "pmma-rsf-0116-q4-displacement-pilot-h250-d243-stop440",
  "loading.shear_displacement_final": 2.43,
  "loading.stop_min_y": 440.0
}
```

#### cases/pilots/threshold_scan/rsf_disp_h250_d244_stop440.toml

SHA-256: `2e9a3dc994cffb0f07f21081c243b7c1aa06e8b896eb10d12c7d11602e1a87ce`

```json
{
  "case.name": "pmma-rsf-0116-q4-displacement-pilot-h250-d244-stop440",
  "loading.shear_displacement_final": 2.44,
  "loading.stop_min_y": 440.0
}
```

#### cases/pilots/ts0118_gpu_scaling_h050.toml

SHA-256: `f9a06afc630c04f59a497f7e9c0d24f7184a44acf46b0874eeca9d0c81f15006`

```json
{
  "case.name": "ts0118-gpu-scaling-h050",
  "loading.normal_phase_time": 0.0003,
  "loading.normal_ramp_time": 0.0001,
  "loading.normal_relaxation_time": 2e-05,
  "loading.shear_displacement_final": 0.2,
  "loading.shear_phase_time": 0.002,
  "loading.shear_ramp_time": 0.0015,
  "loading.stop_min_y": 440.0,
  "loading.stop_on_rupture": false,
  "loading.stop_slip": 0.0003765049284695767,
  "numerics.mesh_size": 0.5,
  "numerics.time_step": 1e-08,
  "output.bulk_normal_frames": 1,
  "output.bulk_shear_frames": 8,
  "output.checkpoint_interval_minutes": 5.0,
  "output.interface_normal_frames": 2,
  "output.interface_shear_frames": 32,
  "output.maximum_dump_tb": 0.01,
  "rsf.leading.dc": 0.0003765049284695767,
  "rsf.loading.a": 0.005,
  "rsf.loading.b": 0.005,
  "rsf.loading.dc": 0.0003765049284695767,
  "rsf.loading_length": 5.0,
  "rsf.middle.dc": 0.0003765049284695767
}
```

#### cases/pilots/ts0118_ramp220_hold070_d1835_xc40_h100.toml

SHA-256: `249827433c87d0f0f859550b1807ebd93409c8f8d1afbe7e0e4febd260fc2ee7`

```json
{
  "case.name": "ts0118-pilot-ramp220-hold070-d1835-xc40-h100",
  "loading.shear_displacement_final": 1.835,
  "loading.shear_ramp_time": 0.022,
  "loading.stop_max_y": 40.0,
  "loading.stop_min_y": 40.0,
  "loading.stop_on_rupture": false,
  "loading.stop_slip": 0.0003012039427756615,
  "numerics.mesh_size": 1.0,
  "numerics.time_step": 2e-08,
  "output.bulk_shear_frames": 800,
  "output.checkpoint_interval_minutes": 5.0,
  "output.interface_shear_frames": 30000,
  "rsf.leading.dc": 0.0003012039427756615,
  "rsf.loading.b": 0.004,
  "rsf.loading.dc": 0.0003012039427756615,
  "rsf.middle.dc": 0.0003012039427756615
}
```

#### cases/pilots/ts0118_ramp220_hold070_d1835_xc50_h100.toml

SHA-256: `b12d59160e90778c824c7d1a0dbdb9cbcae92f75710edff35a7dac82b3be4b3a`

```json
{
  "case.name": "ts0118-pilot-ramp220-hold070-d1835-xc50-h100",
  "loading.shear_displacement_final": 1.835,
  "loading.shear_ramp_time": 0.022,
  "loading.stop_max_y": 40.0,
  "loading.stop_min_y": 40.0,
  "loading.stop_on_rupture": false,
  "loading.stop_slip": 0.0003765049284695767,
  "numerics.mesh_size": 1.0,
  "numerics.time_step": 2e-08,
  "output.bulk_shear_frames": 800,
  "output.checkpoint_interval_minutes": 5.0,
  "output.interface_shear_frames": 30000,
  "rsf.leading.dc": 0.0003765049284695767,
  "rsf.loading.b": 0.004,
  "rsf.loading.dc": 0.0003765049284695767,
  "rsf.middle.dc": 0.0003765049284695767
}
```

#### cases/pilots/ts0118_ramp255_neutral05_a002_h100.toml

SHA-256: `ef621f0d7cb40771de40136fd0011dc9ab93daec125dff8bc75d674a6de04e04`

```json
{
  "case.name": "ts0118-pilot-ramp255-neutral05-a002-h100",
  "loading.shear_displacement_final": 2.45,
  "loading.shear_ramp_time": 0.0255,
  "loading.stop_min_y": 440.0,
  "loading.stop_slip": 0.0003765049284695767,
  "numerics.mesh_size": 1.0,
  "numerics.time_step": 2e-08,
  "output.bulk_shear_frames": 800,
  "output.checkpoint_interval_minutes": 5.0,
  "output.interface_shear_frames": 30000,
  "rsf.leading.dc": 0.0003765049284695767,
  "rsf.loading.a": 0.002,
  "rsf.loading.b": 0.002,
  "rsf.loading.dc": 0.0003765049284695767,
  "rsf.loading_length": 5.0,
  "rsf.middle.a": 0.002,
  "rsf.middle.b": 0.022819400653936703,
  "rsf.middle.dc": 0.0003765049284695767
}
```

#### cases/pilots/ts0118_ramp255_neutral05_a003_h100.toml

SHA-256: `b794443c80a494832af59a7951dc347421bf957dc5306e8d744cf328f8804b4e`

```json
{
  "case.name": "ts0118-pilot-ramp255-neutral05-a003-h100",
  "loading.shear_displacement_final": 2.45,
  "loading.shear_ramp_time": 0.0255,
  "loading.stop_min_y": 440.0,
  "loading.stop_slip": 0.0003765049284695767,
  "numerics.mesh_size": 1.0,
  "numerics.time_step": 2e-08,
  "output.bulk_shear_frames": 800,
  "output.checkpoint_interval_minutes": 5.0,
  "output.interface_shear_frames": 30000,
  "rsf.leading.dc": 0.0003765049284695767,
  "rsf.loading.a": 0.003,
  "rsf.loading.b": 0.003,
  "rsf.loading.dc": 0.0003765049284695767,
  "rsf.loading_length": 5.0,
  "rsf.middle.a": 0.003,
  "rsf.middle.b": 0.023819400653936704,
  "rsf.middle.dc": 0.0003765049284695767
}
```

#### cases/pilots/ts0118_ramp255_neutral05_a004_h100.toml

SHA-256: `45ee9364d525d6f5656f4f4675c8287a92b1005703a9caf6b7218223be6cac02`

```json
{
  "case.name": "ts0118-pilot-ramp255-neutral05-a004-h100",
  "loading.shear_displacement_final": 2.45,
  "loading.shear_ramp_time": 0.0255,
  "loading.stop_min_y": 440.0,
  "loading.stop_slip": 0.0003765049284695767,
  "numerics.mesh_size": 1.0,
  "numerics.time_step": 2e-08,
  "output.bulk_shear_frames": 800,
  "output.checkpoint_interval_minutes": 5.0,
  "output.interface_shear_frames": 30000,
  "rsf.leading.dc": 0.0003765049284695767,
  "rsf.loading.b": 0.004,
  "rsf.loading.dc": 0.0003765049284695767,
  "rsf.loading_length": 5.0,
  "rsf.middle.a": 0.004,
  "rsf.middle.b": 0.024819400653936705,
  "rsf.middle.dc": 0.0003765049284695767
}
```

#### cases/pilots/ts0118_ramp255_neutral05_ab005_h100.toml

SHA-256: `7c788d9a9bd812eb718d9b6ab0d927a461058a46ffa9ee468703f7f5dbaf0b36`

```json
{
  "case.name": "ts0118-pilot-ramp255-neutral05-ab005-h100",
  "loading.shear_displacement_final": 2.45,
  "loading.shear_ramp_time": 0.0255,
  "loading.stop_min_y": 440.0,
  "loading.stop_slip": 0.0003765049284695767,
  "numerics.mesh_size": 1.0,
  "numerics.time_step": 2e-08,
  "output.bulk_shear_frames": 800,
  "output.checkpoint_interval_minutes": 5.0,
  "output.interface_shear_frames": 30000,
  "rsf.leading.dc": 0.0003765049284695767,
  "rsf.loading.a": 0.005,
  "rsf.loading.b": 0.005,
  "rsf.loading.dc": 0.0003765049284695767,
  "rsf.loading_length": 5.0,
  "rsf.middle.dc": 0.0003765049284695767
}
```

#### cases/pilots/ts0118_ramp255_neutral05_ab025819_h100.toml

SHA-256: `c399bc27cf3f0b9b8403db56017fc9dd1a5d58581f5ab0cf4a1822f75e19d33c`

```json
{
  "case.name": "ts0118-pilot-ramp255-neutral05-ab025819-h100",
  "loading.shear_displacement_final": 2.45,
  "loading.shear_ramp_time": 0.0255,
  "loading.stop_min_y": 440.0,
  "loading.stop_slip": 0.0003765049284695767,
  "numerics.mesh_size": 1.0,
  "numerics.time_step": 2e-08,
  "output.bulk_shear_frames": 800,
  "output.checkpoint_interval_minutes": 5.0,
  "output.interface_shear_frames": 30000,
  "rsf.leading.dc": 0.0003765049284695767,
  "rsf.loading.a": 0.025819400653936703,
  "rsf.loading.b": 0.025819400653936703,
  "rsf.loading.dc": 0.0003765049284695767,
  "rsf.loading_length": 5.0,
  "rsf.middle.dc": 0.0003765049284695767
}
```

#### cases/pilots/ts0118_ramp255_neutral30_ab004_h100.toml

SHA-256: `e6c3df1fb3b3814dc77266dcf5f2a3b030a240ca7052cbc3e30c8be3bf6ca1a5`

```json
{
  "case.name": "ts0118-pilot-ramp255-neutral30-ab004-h100",
  "loading.shear_displacement_final": 2.45,
  "loading.shear_ramp_time": 0.0255,
  "loading.stop_min_y": 440.0,
  "loading.stop_slip": 0.0003765049284695767,
  "numerics.mesh_size": 1.0,
  "numerics.time_step": 2e-08,
  "output.bulk_shear_frames": 800,
  "output.checkpoint_interval_minutes": 5.0,
  "output.interface_shear_frames": 30000,
  "rsf.leading.dc": 0.0003765049284695767,
  "rsf.loading.b": 0.004,
  "rsf.loading.dc": 0.0003765049284695767,
  "rsf.middle.dc": 0.0003765049284695767
}
```

#### cases/pilots/ts0118_ramp290_d1835_neutral30_natural_h100.toml

SHA-256: `b61128bf0a16c76f0615e43f670d79e6bbef34c88ea5e1ef64bec8fc84d5645b`

```json
{
  "case.name": "ts0118-pilot-ramp290-d1835-neutral30-natural-h100",
  "loading.shear_displacement_final": 1.835,
  "loading.shear_ramp_time": 0.029,
  "loading.stop_max_y": 40.0,
  "loading.stop_min_y": 40.0,
  "loading.stop_on_rupture": false,
  "loading.stop_slip": 0.0003765049284695767,
  "numerics.mesh_size": 1.0,
  "numerics.time_step": 2e-08,
  "output.bulk_shear_frames": 800,
  "output.checkpoint_interval_minutes": 5.0,
  "output.interface_shear_frames": 30000,
  "rsf.leading.dc": 0.0003765049284695767,
  "rsf.loading.b": 0.004,
  "rsf.loading.dc": 0.0003765049284695767,
  "rsf.middle.dc": 0.0003765049284695767
}
```

#### cases/pilots/ts0118_ramp290_d1835_xc35_natural_h100.toml

SHA-256: `55347722447d8cf51f89452694f29aa2ebfeca64368e107f85d760512d2d6e3b`

```json
{
  "case.name": "ts0118-pilot-ramp290-d1835-xc35-natural-h100",
  "loading.shear_displacement_final": 1.835,
  "loading.shear_ramp_time": 0.029,
  "loading.stop_max_y": 40.0,
  "loading.stop_min_y": 40.0,
  "loading.stop_on_rupture": false,
  "loading.stop_slip": 0.00026355344992870375,
  "numerics.mesh_size": 1.0,
  "numerics.time_step": 2e-08,
  "output.bulk_shear_frames": 800,
  "output.checkpoint_interval_minutes": 5.0,
  "output.interface_shear_frames": 30000,
  "rsf.leading.dc": 0.00026355344992870375,
  "rsf.loading.b": 0.004,
  "rsf.loading.dc": 0.00026355344992870375,
  "rsf.middle.dc": 0.00026355344992870375
}
```

#### cases/pilots/ts0118_ramp290_d1835_xc40_natural_h100.toml

SHA-256: `c9672e28894b14e33e28cb9eaacc8fce2f4e0c43b976f6d337f9ad152d5eb9dd`

```json
{
  "case.name": "ts0118-pilot-ramp290-d1835-xc40-natural-h100",
  "loading.shear_displacement_final": 1.835,
  "loading.shear_ramp_time": 0.029,
  "loading.stop_max_y": 40.0,
  "loading.stop_min_y": 40.0,
  "loading.stop_on_rupture": false,
  "loading.stop_slip": 0.0003012039427756615,
  "numerics.mesh_size": 1.0,
  "numerics.time_step": 2e-08,
  "output.bulk_shear_frames": 800,
  "output.checkpoint_interval_minutes": 5.0,
  "output.interface_shear_frames": 30000,
  "rsf.leading.dc": 0.0003012039427756615,
  "rsf.loading.b": 0.004,
  "rsf.loading.dc": 0.0003012039427756615,
  "rsf.middle.dc": 0.0003012039427756615
}
```

#### cases/pilots/ts0118_ramp290_d1850_neutral30_natural_h100.toml

SHA-256: `7c30c82904f3ed656f314dc6cb94905def5a30d0044dd5be4ad03219afa2c185`

```json
{
  "case.name": "ts0118-pilot-ramp290-d1850-neutral30-natural-h100",
  "loading.shear_displacement_final": 1.85,
  "loading.shear_ramp_time": 0.029,
  "loading.stop_max_y": 40.0,
  "loading.stop_min_y": 40.0,
  "loading.stop_on_rupture": false,
  "loading.stop_slip": 0.0003765049284695767,
  "numerics.mesh_size": 1.0,
  "numerics.time_step": 2e-08,
  "output.bulk_shear_frames": 800,
  "output.checkpoint_interval_minutes": 5.0,
  "output.interface_shear_frames": 30000,
  "rsf.leading.dc": 0.0003765049284695767,
  "rsf.loading.b": 0.004,
  "rsf.loading.dc": 0.0003765049284695767,
  "rsf.middle.dc": 0.0003765049284695767
}
```

#### cases/pilots/ts0118_ramp290_d1880_neutral30_self_h100.toml

SHA-256: `717c6f8e3e34beef525743d2b22c540f1c91edbe0d5ec83d4295ab613a2464de`

```json
{
  "case.name": "ts0118-pilot-ramp290-d1880-neutral30-self-h100",
  "loading.shear_displacement_final": 1.88,
  "loading.shear_ramp_time": 0.029,
  "loading.stop_max_y": 40.0,
  "loading.stop_min_y": 40.0,
  "loading.stop_slip": 0.0003765049284695767,
  "numerics.mesh_size": 1.0,
  "numerics.time_step": 2e-08,
  "output.bulk_shear_frames": 800,
  "output.checkpoint_interval_minutes": 5.0,
  "output.interface_shear_frames": 30000,
  "rsf.leading.dc": 0.0003765049284695767,
  "rsf.loading.b": 0.004,
  "rsf.loading.dc": 0.0003765049284695767,
  "rsf.middle.dc": 0.0003765049284695767
}
```

#### cases/pilots/ts0118_ramp290_d1900_neutral30_self_h100.toml

SHA-256: `252219950764c8fd2ef91957a08ed34f355662c4600d007bb688fcb245ee7db8`

```json
{
  "case.name": "ts0118-pilot-ramp290-d1900-neutral30-self-h100",
  "loading.shear_displacement_final": 1.9,
  "loading.shear_ramp_time": 0.029,
  "loading.stop_max_y": 40.0,
  "loading.stop_min_y": 40.0,
  "loading.stop_slip": 0.0003765049284695767,
  "numerics.mesh_size": 1.0,
  "numerics.time_step": 2e-08,
  "output.bulk_shear_frames": 800,
  "output.checkpoint_interval_minutes": 5.0,
  "output.interface_shear_frames": 30000,
  "rsf.leading.dc": 0.0003765049284695767,
  "rsf.loading.b": 0.004,
  "rsf.loading.dc": 0.0003765049284695767,
  "rsf.middle.dc": 0.0003765049284695767
}
```

#### cases/pilots/ts0118_ramp290_d2220_xc50_stop440_h100.toml

SHA-256: `f6a69cfde999a0f0738c241802ac239950b6bec70a7712cdfd310814f98f6f3f`

```json
{
  "case.name": "ts0118-pilot-ramp290-d2220-xc50-stop440-h100",
  "loading.shear_displacement_final": 2.22,
  "loading.shear_ramp_time": 0.029,
  "loading.stop_min_y": 440.0,
  "loading.stop_slip": 0.0003765049284695767,
  "numerics.mesh_size": 1.0,
  "numerics.time_step": 2e-08,
  "output.bulk_shear_frames": 800,
  "output.checkpoint_interval_minutes": 5.0,
  "output.interface_shear_frames": 30000,
  "rsf.leading.dc": 0.0003765049284695767,
  "rsf.loading.b": 0.004,
  "rsf.loading.dc": 0.0003765049284695767,
  "rsf.middle.dc": 0.0003765049284695767
}
```

#### cases/pilots/ts0118_ramp290_loading004_middle002_gamma_h100.toml

SHA-256: `ed71ce2834e3bbbb680420ab4714630c71dd17050443dba36f764b07bc302caa`

```json
{
  "case.name": "ts0118-pilot-ramp290-loading004-middle002-gamma-h100",
  "loading.shear_displacement_final": 2.45,
  "loading.shear_ramp_time": 0.029,
  "loading.stop_min_y": 440.0,
  "loading.stop_slip": 0.0004260029324942299,
  "numerics.mesh_size": 1.0,
  "numerics.time_step": 2e-08,
  "output.bulk_shear_frames": 800,
  "output.checkpoint_interval_minutes": 5.0,
  "output.interface_shear_frames": 30000,
  "rsf.leading.dc": 0.0004260029324942299,
  "rsf.loading.b": 0.004,
  "rsf.loading.dc": 0.0004260029324942299,
  "rsf.loading_length": 5.0,
  "rsf.middle.a": 0.002,
  "rsf.middle.b": 0.0228194006539367,
  "rsf.middle.dc": 0.0004260029324942299
}
```

#### cases/pilots/ts0118_ramp290_loading008_middle002_gamma_h100.toml

SHA-256: `4c42c31bbe0fdbecef4ce4c90edda383bbdbcbcd7d40a283455d11d80ab86244`

```json
{
  "case.name": "ts0118-pilot-ramp290-loading008-middle002-gamma-h100",
  "loading.shear_displacement_final": 2.45,
  "loading.shear_ramp_time": 0.029,
  "loading.stop_min_y": 440.0,
  "loading.stop_slip": 0.0004260029324942299,
  "numerics.mesh_size": 1.0,
  "numerics.time_step": 2e-08,
  "output.bulk_shear_frames": 800,
  "output.checkpoint_interval_minutes": 5.0,
  "output.interface_shear_frames": 30000,
  "rsf.leading.dc": 0.0004260029324942299,
  "rsf.loading.a": 0.008,
  "rsf.loading.b": 0.008,
  "rsf.loading.dc": 0.0004260029324942299,
  "rsf.loading_length": 5.0,
  "rsf.middle.a": 0.002,
  "rsf.middle.b": 0.0228194006539367,
  "rsf.middle.dc": 0.0004260029324942299
}
```

#### cases/pilots/ts0118_ramp290_neutral05_a002_gamma_h100.toml

SHA-256: `88c02f4e2fad21b1b92c7a7b0969953453a0962e9a4e20e59f248a83896906d0`

```json
{
  "case.name": "ts0118-pilot-ramp290-neutral05-a002-gamma-h100",
  "loading.shear_displacement_final": 2.45,
  "loading.shear_ramp_time": 0.029,
  "loading.stop_min_y": 440.0,
  "loading.stop_slip": 0.0004260029324942299,
  "numerics.mesh_size": 1.0,
  "numerics.time_step": 2e-08,
  "output.bulk_shear_frames": 800,
  "output.checkpoint_interval_minutes": 5.0,
  "output.interface_shear_frames": 30000,
  "rsf.leading.dc": 0.0004260029324942299,
  "rsf.loading.a": 0.002,
  "rsf.loading.b": 0.002,
  "rsf.loading.dc": 0.0004260029324942299,
  "rsf.loading_length": 5.0,
  "rsf.middle.a": 0.002,
  "rsf.middle.b": 0.0228194006539367,
  "rsf.middle.dc": 0.0004260029324942299
}
```

#### cases/pilots/ts0118_ramp290_neutral05_a002_gamma_stop030_h100.toml

SHA-256: `5cef8ac590c35598e82ecfa7b59fddcc7518443e5feee60769020d93788135ca`

```json
{
  "case.name": "ts0118-pilot-ramp290-neutral05-a002-gamma-stop030-h100",
  "loading.shear_displacement_final": 2.45,
  "loading.shear_ramp_time": 0.029,
  "loading.stop_max_y": 30.0,
  "loading.stop_min_y": 30.0,
  "loading.stop_slip": 0.0004260029324942299,
  "numerics.mesh_size": 1.0,
  "numerics.time_step": 2e-08,
  "output.bulk_shear_frames": 800,
  "output.checkpoint_interval_minutes": 5.0,
  "output.interface_shear_frames": 30000,
  "rsf.leading.dc": 0.0004260029324942299,
  "rsf.loading.a": 0.002,
  "rsf.loading.b": 0.002,
  "rsf.loading.dc": 0.0004260029324942299,
  "rsf.loading_length": 5.0,
  "rsf.middle.a": 0.002,
  "rsf.middle.b": 0.0228194006539367,
  "rsf.middle.dc": 0.0004260029324942299
}
```


<a id="handoff-appendix-b"></a>

## Appendix B. Original Research Records (Dated Evidence)

以下保留來源文件全文，供追溯當時的規劃、計算、觀察與執行狀態。文件中的 current / pending / next steps 僅指該文件日期，不代表 2026-10-07 的即時狀態。歷史建議不是新授權，舊 job/deadline 也不可直接重送。遇到矛盾，優先使用實際 run/input、HDF5 metadata 與本交接主文的勘誤。不同文件重複敘述是有意保留版本脈絡。

### B. HPC_CASES.md

Source: `/Users/b09501028/.codex/worktrees/rsf-loading-rate-sweep-0919/tatva/docs/HPC_CASES.md`
SHA-256: `bcae9a3721a376c0d1ada4d7df0661c4f0cb2a5236370804bcb85f23bbe71dbc`

~~~~~markdown
# PMMA Tatva case workflow

Each PMMA simulation starts from one TOML input and writes a numbered,
self-contained directory below `runs`.

```text
runs/TS0117/                          # first run in the new sequence
  ...
runs/TS0118/                          # local and Slurm use one sequence
  input/case.toml
  input/resolved_case.json
  input/command.txt
  data/simulation.h5
  checkpoint.npz                       # present only while resumable/incomplete
  stats/preflight.json
  stats/summary.json
  logs/job.log
  logs/nvidia_smi.csv
  status.json
```

Preflight a case without constructing a mesh or creating a run directory:

```bash
python scripts/run_case.py \
  cases/rsf_0124_q4_vs30_long_transition_12h.toml --preflight
```

Run it locally:

```bash
python scripts/run_case.py \
  cases/rsf_0124_q4_vs30_long_transition_12h.toml
```

Submit the default 0.50 mm Q4 explicit production case on one H200:

```bash
sbatch slurm/PMMA-RSF-GPU.slurm
```

The production driver currently executes one global JAX operator on one GPU.
An H200 scaling pilot took 268.995 s with one visible GPU and 270.888 s with
two visible GPUs (ratio 1.007); the second GPU remained idle. Therefore a
single production case must request one GPU until spatial domain decomposition
is implemented. Independent cases can still be assigned to separate GPUs.

The Slurm allocation is capped at twelve hours and requests one H200. Memory is
left unspecified so each cluster applies its automatic per-core allocation.
The runner checkpoints every ten minutes and exits cleanly
about 20 minutes before the allocation ends. Before creating the HDF5 dump it
requires enough actual filesystem space for the conservative uncompressed
estimate plus a 50 GB reserve. A checkpoint contains the complete explicit
integrator state and the exact HDF5 frame indices. Resume a cleanly
checkpointed run with:

```bash
sbatch --export=ALL,CASE_FILE=/work/gauss112/tatva/cases/rsf_0122_q4_slow_rsf_buffer_12h.toml,RESUME_DIR=/work/gauss112/tatva/runs/TS0122 \
  slurm/PMMA-RSF-GPU.slurm
```

The input is compared with `input/resolved_case.json` before resume. A mismatch
is rejected rather than silently mixing two cases. Completed runs remove the
checkpoint; interrupted runs keep both the flushed HDF5 and `checkpoint.npz`.

The PMMA entry point never imports plotting or animation scripts. Full bulk
fields and high-rate interface histories use independent frame counts so the
production case preserves fault timing without exceeding the dump budget.

An optional hybrid loading stage can construct the early shear preload with
damped dynamic relaxation before undamped explicit rupture dynamics:

```toml
[loading]
quasistatic_shear_fraction = 0.30
quasistatic_shear_start_time = 0.001
quasistatic_shear_ramp_time = 0.003
quasistatic_damping_time = 0.0002
```

The prescribed displacement uses the same half-cosine shape and RSF contact
projection as the explicit phase. Artificial damping is active only in the
normal/preload phase. At handoff, `stats/summary.json` records the kinetic to
stored-energy ratio, maximum slip, maximum slip rate, and actual displacement
under `summary.quasistatic_handoff`. A fraction must be piloted at the target
mesh: if dynamic slip begins before handoff, a static constraint would suppress
the intended RSF instability and the fraction is not physically admissible.
The 1 mm screening pilots first bracketed dynamic instability between 40% and
50%, but cumulative slip is the stricter handoff constraint. Target-mesh pilots
gave `max slip=0.0103 mm` at 20% and `0.0171 mm` at 30%, both above
`D_c=0.00630 mm`. Run 260651 showed why this matters: a 30% preload crossed the
old single-node stop trigger at the loading corner and froze the boundary at
the first explicit step. The corrected case uses a 10% preload, followed by a
9 ms explicit ramp so the active loading duration and velocity remain
unchanged. Loading now stops only when the same station has `slip >= D_c` and
`|slip rate| >= 10 mm/s` within `10 <= y <= 440 mm`. This excludes the measured
0-6 mm corner-slip zone while stopping external work shortly after a dynamic
front leaves the nucleation end.

The current TS0120 Q4 production case uses a 0.50 mm mesh, 1,443,584
displacement DOFs, an exact 10 ns step, 36,000 bulk shear frames, and 300,000
high-rate interface frames. It restores the 0116 normal-loading history as
undamped explicit dynamics: a 20 ms ramp followed by 20 ms at the prescribed
normal displacement, with friction active and no velocity reset at the shear
handoff. Only two normal bulk frames and 100 normal interface frames are saved.
Tangential loading starts from zero and follows a 2.45 mm half-cosine over the
full 29 ms shear phase.
TS0118 showed that a single y=440 mm station can be activated by an independent
far-edge disturbance before the loading-end rupture reaches it. TS0120 therefore
stops only after every interior station from y=0.5 to 499 mm has accumulated at
least D_c while a dynamic slip rate above 500 mm/s remains in that interval. If
that swept-front condition is never met, the half-cosine reaches zero velocity
naturally instead of freezing the loading face on a false local event.

The RSF parameters remain derived from the 5 mm cohesive-zone anchor in
`CohesiveZoneModel/Lc_estimate.py`, including shared
`D_c=0.000376505 mm`. The loading zone has `a=b=0.004` and is velocity
neutral. The conservative uncompressed estimate is 1.253 TB; the calibrated
LZF estimate is 1.196 TB and must remain below the configured 1.20 TB limit.

TS0121 keeps the TS0120 fully explicit 40 ms normal history and 2.45 mm shear
target, but lengthens the half-cosine shear ramp from 29 to 43 ms. The bulk and
interface shear targets increase to 53,379 and 444,828 frames, respectively,
so their physical sampling intervals remain approximately 0.806 and 0.0967
microseconds. The leading VS plateau is 40 mm long with `a-b=+0.006`; its 10 mm
half-cosine transition begins at y=450 mm and covers the TS0120 reverse nucleus
near y=458 mm. TS0121 omits bulk strain from HDF5 because no production
post-processor consumes it; displacement, velocity, stress, and all interface
fields remain complete. This lowers the calibrated dump estimate to 1.187 TB
without changing the solver or stress calculation.

TS0122 replaces the hard TS0121 terminal barrier with a standard RSF buffer.
The last 50 mm has `f0=0.70` and `a-b=+0.008`, joined to the middle fault by a
50 mm half-cosine transition. Its lower low-speed strength permits stable
prestress release, while velocity strengthening raises its steady friction to
approximately 0.834 at 2000 mm/s. The 2.45 mm half-cosine ramp is lengthened
to 57 ms; 70,759 bulk shear frames and 589,655 interface frames preserve the
TS0120 physical sampling intervals. Bulk velocity is omitted together with
bulk strain because production analysis uses the stored displacement, stress,
scalar energy history, and high-rate interface slip rate. The calibrated dump
estimate remains 1.183 TB.

TS0123 is a controlled ablation of the TS0122 terminal buffer. The leading
zone is identical to the middle velocity-weakening zone, so there is no
terminal `f0`, `a`, `b`, or `D_c` gradient. The neutral 30 mm loading zone and
its 50 mm transition are retained. The 2.45 mm half-cosine shear ramp is
lengthened to 75 ms, reducing peak boundary velocity while leaving the fully
explicit 40 ms normal phase and 10 ns step unchanged. The dump budget is 1.40
TB; bulk velocity and strain remain omitted while stress, displacement,
energies, and high-rate interface histories are retained. The configured
83,200 bulk and 800,000 interface shear frames give a calibrated estimate of
approximately 1.394 TB.

TS0124 restores a moderate terminal velocity-strengthening zone after the
uniform TS0123 ablation increased reverse rupture. The final 30 mm plateau uses
`f0=0.8`, `a=0.008`, and `b=0.005`. Its leading-edge half-cosine transition is
lengthened to 100 mm, from y=370 to 470 mm, while the loading-end transition
remains fixed at 50 mm. Separate loading and leading transition lengths avoid
changing nucleation while testing the smoother terminal profile. Loading,
time step, frame counts, and the 1.40 TB dump budget are unchanged from
TS0123.

TS0125 is a controlled near-velocity-neutral test of the TS0124 terminal zone.
The geometry, loading history, 30 mm plateau, 100 mm leading transition,
time step, frame counts, and dump budget are unchanged. Only the leading
direct effect decreases from `a=0.008` to `a=0.006`, while `b=0.005` and
`f0=0.8` remain fixed. The resulting `a-b=+0.001` tests whether reducing the
terminal velocity-strengthening impedance promotes stable prestress release
without introducing a low-strength patch.

TS0126 moves the planned geometry test ahead of the exact velocity-neutral
test after TS0125 produced no meaningful improvement. It restores the complete
TS0124 RSF profile and removes a 20 mm by 5 mm triangular wedge from the moving
block's leading corner. A continuous coordinate mapping preserves the all-Q4
topology and avoids a staircase boundary. The active contact ends at y=480 mm,
so rupture coverage is evaluated through y=479 mm. The RSF profile remains
anchored to the original 500 mm coordinates; all surviving fault stations
therefore retain exactly the TS0124 `f0`, `a`, `b`, and `D_c` values. Loading,
time step, output rates, and the 1.40 TB dump budget remain unchanged.

TS0144 through TS0159 form a controlled shear-loading-rate sweep based on
TS0126. Geometry, the VN/VW/VS profile, normal loading, 2.45 mm target shear
displacement, 75 ms shear window, 10 ns step, and rupture-stop rule are held
fixed. The half-cosine peak-speed multiplier is linearly spaced from 1 to 3 in
16 values, so the ramp duration is `0.075 / multiplier` seconds and ranges
from 75 to 25 ms. Each case retains 1/16 of the TS0126 bulk and interface
shear-frame targets, giving an estimated 0.0871 TB per run and 1.394 TB for
the complete sweep. The committed cases are generated and verified by
`scripts/generate_shear_rate_sweep_cases.py`; the GB200-r1 launcher assigns
one independent case to each of 16 GPUs without MPI.

TS0176 through TS0191 form a second controlled ramp-duration sweep based
exactly on TS0163. Geometry, material, the TS0163 loading/middle/leading RSF
profile, 2.45 mm target displacement, 75 ms shear phase, 10 ns time step,
rupture-stop rule, and output sampling are unchanged. Only the half-cosine
`shear_ramp_time` is linearly spaced from 25 to 75 ms in 16 values. Thus the
available post-ramp hold decreases from 50 to 0 ms while total simulated shear
time remains fixed. The GB200-r1 launcher runs 16 independent, non-MPI tasks,
with exactly one GPU assigned to each case.

TS0192 through TS0207 isolate the moving-block leading chamfer depth while
retaining the complete TS0163 material, loading, RSF, numerics, and output
configuration. The perpendicular depth is linearly spaced from 0 to 8 mm in
16 values. Positive-depth cases keep the 20 mm along-fault chamfer length and
the 479 mm rupture-coverage endpoint. TS0192 is the exact zero-depth control:
both chamfer dimensions are zero, the full 500 mm fault is active, and its
equivalent full-contact rupture endpoint is 499 mm. This avoids representing
the no-chamfer control with an artificial nonzero depth.

TS0208 through TS0223 isolate a linear normal-displacement dip on the original
TS0163 loading face. All cases use the full rectangular moving block and a
75 ms half-cosine shear-displacement ramp. At TS0208, the prescribed normal
displacement increases linearly from 90% at the loading end (y=0) to 110% at
the leading edge (y=500 mm). The two endpoint multipliers then interpolate in
opposite directions until TS0223 reaches 110% at the loading end and 90% at
the leading edge. Their mean remains exactly 100%, separating the effect of
the normal-load gradient from a change in mean compression. Material, RSF,
normal-loading time history, shear target, numerics, and output sampling are
otherwise inherited from TS0163. The complete unchamfered fault is monitored
through y=499 mm.

TS0224 through TS0239 extend the same experiment to normal-displacement dips
between 10% and 20% without repeating any TS0208--TS0223 endpoint pair. The
first eight cases move from 80% at the loading end and 120% at the leading edge
toward 88.75% and 111.25%. The second eight use the opposite orientation, from
111.25% and 88.75% through 120% and 80%. Endpoint deviations change in 1.25%
increments, and every case preserves a 100% mean normal displacement. Geometry
remains unchamfered, the half-cosine shear ramp remains 75 ms, and all material,
RSF, time-step, output, and rupture-coverage settings remain those of TS0163.

TS0240 through TS0255 replace the normal-displacement boundary condition with
a uniform normal traction on `moving-block-back`. The applied compressive
stress increases from 17 to 32 MPa in exact 1 MPa increments. The 40 ms normal
phase retains its 20 ms linear ramp, after which the target traction remains
constant. Geometry is the same unchamfered rectangle used by the normal-dip
sweeps, and the 75 ms half-cosine shear-displacement ramp, RSF profile, 10 ns
step, output rates, and full-fault rupture criterion are unchanged. These cases
explicitly set `normal_loading_mode = "stress"`; older TOMLs default to
displacement control so their behavior is preserved.

TS0256 through TS0271 use the TS0240 force-controlled configuration at a fixed
16 MPa normal traction and isolate the length of the leading-edge RSF
transition. The final 30 mm leading plateau and its RSF parameters remain
fixed, while `leading_transition_length` decreases linearly from 100 to 0 mm
in 16 values. Positive lengths use the standard half-cosine interpolation from
the middle VW law to the leading law. TS0271 sets the length to exactly zero,
which produces a direct parameter step at y=470 mm without evaluating a
half-cosine transition. Geometry, loading-end and middle RSF laws, 75 ms shear
ramp, 10 ns step, output rates, and full-fault rupture criterion are otherwise
identical to TS0240. The completed TS0240 input is retained at its historical
17 MPa setting; TS0256 is the reproducible 16 MPa baseline for this sweep.

TS0272 through TS0287 form a prescribed cohesive-zone-size sweep around the
successful TS0271 configuration. The CZM anchor `X_c` increases from 3.6 to
6.6 mm in exact 0.2 mm increments; TS0279 is the exact 5.0 mm TS0271 control.
Tatva does not receive `X_c` directly. At fixed 16 MPa normal stress and fixed
RSF `a` and `b`, the generator converts it to a shared characteristic slip
`D_c = 0.0003765049284695767 * X_c / 5` mm for the loading, middle, and leading
zones. The rupture-stop slip is changed to the same local `D_c`; all other
geometry, loading, RSF, numerical, and output parameters remain unchanged.
The 3.6 mm lower endpoint retains 5.24 cells across the middle-zone process
length `L_b` on the 0.5 mm mesh. Each independent case is assigned one GB200
GPU without MPI; the estimated complete sweep dump is approximately 1.395 TB.
~~~~~

### B. LSW_0114_normal_stress_F1.md

Source: `/Users/b09501028/.codex/worktrees/rsf-loading-rate-sweep-0919/tatva/docs/LSW_0114_normal_stress_F1.md`
SHA-256: `0e26e36a930f42aa9850a7d67253f5f55d8ac3cf5f6b209461c090948f0b84d5`

~~~~~markdown
# LSW 0114 with a 16 MPa normal stress boundary

Status as of 2026-10-07 (Asia/Taipei): **production not submitted**. F1 rejects
submission with an insufficient-credit error, but `wallet MST113389` reports a
positive balance of **941.7681 SU**. The conflicting balances require investigation
by F1 support; actual insufficient funds have not been established. Do not attempt
an alternative submission method or unrelated account to bypass the rejection.

## Configuration provenance

Input: `cases/lsw_0114_normal_stress_16mpa.toml`.

The archived 0114 run no longer contains its summary or dump. Reconstruction uses
the archived 0116 `stats/summary.json` and the old displacement notebook's explicit
0114 restoration notes. These agree on the effective LSW settings. In particular,
the old 0114 directory label `hold1ms` is stale: its actual shear window was 30 ms
(10 ms ramp plus 20 ms observation), with 4,800 normal and 95,000 shear frames.
The archived 0116 summary also confirms that its normal loading was displacement
controlled despite its `normal16mpa` directory label.

Preserved parameters:

- Moving block: 200 x 500 mm; stationary block: 145 x 550 mm.
- 1 mm Tri3 mesh: 181,147 nodes, 359,500 elements, 362,294 displacement DOFs.
- E = 7662 MPa, nu = 0.2, density = 1.148e-9 in the original mm/MPa/s units.
- LSW: mu_s = 0.8, mu_k = 0.45, middle D_c = 0.00629795 mm.
- Loading-end nucleation length 120 mm, D_c at the loading end 0.315 mm.
- Original terminal creep: length 10 mm, transition 10 mm, mu_s/mu_k = 0.8/0.45,
  relaxation time 0.05 ms. No RSF or Prakash-Clifton law is introduced.
- Fully explicit, undamped normal phase 40 ms with a 20 ms linear ramp.
- Moving-block-right shear displacement 0 to 1.76 mm, 10 ms half-cosine ramp.
- Original loading stop: first local D_c crossing within y = 0 to 440 mm;
  no new velocity threshold, prestress, or quasi-static handoff.
- dt = 1.2492928633545953e-8 s, normal/tangential penalties 76620/7662.
- Original full bulk fields and 99,800 saved frames; uncompressed bulk estimate
  1.437 TB before LZF compression. Only MPI rank zero writes data/checkpoints.

The intended physical change is solely the normal BC: uniform 16 MPa traction on
moving-block-back replaces prescribed normal displacement. The archived normal
displacement 0.691620986687549 mm is retained only as inactive metadata. A 16 MPa
boundary traction does not imply equality with the old displacement-controlled
interface normal stress (the archived 0116 final mean was about 19.54 MPa).

## Implementation and checks

The existing PMMA solver is reused. The tested CPU MPI approach partitions elastic
element integration and sums energy and nodal gradients, with replicated contact,
constraints, and time integration. It does not reduce mesh or temporal resolution.
The current MPI entry point is deliberately limited to undamped explicit LSW.
Existing single-process RSF execution remains supported and unchanged by default.

- Local regression: all 50 tests in `test_pmma_cases.py` and both new LSW tests pass.
- F1 allocation 319: 4-rank versus serial small-mesh comparison passed.
- Maximum small-mesh moving stress difference: 7.63e-6 MPa.
- Maximum small-mesh moving displacement difference: 3.73e-9 mm.
- F1 MPI checkpoint/resume comparison: all ten checked datasets match exactly.
- Full-mesh serial benchmark completed, 4,000 steps per phase.
- The following 7-rank x 8-thread timing launch was rejected by MPI because its
  binding crossed a CPU package boundary. It never entered the solver.
- Fixed benchmark layouts: 8 x 7, 14 x 4, and 28 x 2, with package-aware binding.
  These full-mesh MPI timings and full-mesh serial/MPI comparison remain pending.

F1 benchmark results:
`/work1/gauss112/PMMA-LSW-MPI/runs/benchmarks/lsw-0114-319/`.

## Runtime estimate

The serial benchmark used one rank with eight CPU threads, including full-field
compression/write time, excluding first-time JIT compilation in each chunk shape:

| Phase | Timed steps | Wall seconds | Extrapolated production hours |
| --- | ---: | ---: | ---: |
| Normal | 2400 | 11.1942 | 4.15 |
| Shear | 3948 | 30.3747 | 5.13 |
| Total | | | **9.28** |

Production requires 3,201,812 normal and 2,401,359 shear steps. This is a short-test
estimate, not a measured complete run; actual compression and shared filesystem
load can change the cost. The benchmark accelerates its loading schedules solely
for software/performance testing and is not a physical rupture experiment.
Do not claim an MPI speedup until the remaining measurements are available.

## F1 environment and next steps

Source checkout: `/work1/gauss112/PMMA-LSW-MPI`, branch
`codex/lsw0114-stress-mpi`. The existing `/work1/gauss112/tatva` checkout and its
postprocessing environment were not changed.

Environment: `/home/gauss112/.venvs/tatva-lsw-mpi`, based on the existing Tatva
Python 3.12 environment with isolated JAX 0.9.2, mpi4py 4.1.1, and mpi4jax 0.9.0;
modules `gcc/11.2.0` and `openmpi/5.0.2`. mpi4jax warns that its officially tested
JAX maximum is 0.9.1; the actual JAX 0.9.2 small-mesh and resume checks passed.

Submission initially encountered a scheduler script/environment I/O error. A
Slurm interactive allocation was used for the successful partial benchmark.
The subsequent submission explicitly reports insufficient iService credits.
Rechecking on 2026-10-07 after the user supplied a positive wallet balance confirms
a discrepancy, not a demonstrated need to top up:

- Direct `wallet MST113389`: **941.7681 SU**, confirmed on the active F1 login node.
- `sbatch --account=MST113389 --time=00:30:00 ...`: rejected with
  `You do not have enough credits in your iService wallet -50052.955500000004`.
- Retrying with the canonical Slurm account spelling `mst113389` returns the same
  error. `sacctmgr` confirms this account is associated with `gauss112` on `f1`.
- No `SLURM*` or `SBATCH*` environment overrides were present. `sbatch` resolves to
  `/usr/bin/sbatch`; the controller reports `JobSubmitPlugins=lua`.
- No job ID was created; `squeue -u gauss112` was empty during these checks.

The reason for the disagreement is not yet known. In particular, stale data or an
account mapping problem are possibilities, not verified diagnoses. F1 support
needs to reconcile the wallet query with the submission-side credit check. Do not
assume that another top-up, a different launch route, or an unrelated account is
the appropriate remedy. SU-to-cost conversion has not been established here, so
the positive balance alone does not prove that the complete run is affordable.

After F1 resolves the submission-side credit discrepancy:

1. Finish the package-aware benchmark, reusing the completed results:

   ```bash
   sbatch --export=ALL,RESULTS=/work1/gauss112/PMMA-LSW-MPI/runs/benchmarks/lsw-0114-319 /work1/gauss112/PMMA-LSW-MPI/slurm/PMMA-LSW-F1-BENCHMARK.slurm
   ```

2. Require `full-mesh-validation.json` to pass; compare measured MPI runtimes and
   choose ranks/threads and a time limit with headroom. The production script's
   current 48-hour limit is a placeholder ceiling, not a runtime estimate.
3. Reserve a new run ID without overwriting any existing run. TS0384 was available
   at the last check, but it has not been reserved or started.
4. Submit `slurm/PMMA-LSW-F1.slurm` with `RUN_DIR` set to that directory. Verify the
   job ID and queue state rather than relying on `sbatch --test-only`.

Checkpoints are written every ten minutes and before the time limit (ten-minute
headroom). Resubmission to the same directory resumes automatically and validates
the original input. No animations or other costly postprocessing run automatically.
~~~~~

### B. RSF_extension_short_convergence_plan.md

Source: `/Users/b09501028/.codex/worktrees/rsf-loading-rate-sweep-0919/tatva/docs/RSF_extension_short_convergence_plan.md`
SHA-256: `cd02f9b4d08391086659abdfcc466b66a6f9de2e5e274c20348abb62100e7454`

~~~~~markdown
# Proposed short convergence checks after TS0352-TS0367

Original proposal, 2026-09-29. Subsequently approved for implementation.
The exact TS0368-TS0383 cases, implemented diagnostics, precision corrections
and submission record are in `TS0368_TS0383_timestep_convergence.md`.
The sections below retain the original planning assumptions for traceability.

## Scope

Determine whether the loading-end slip-rate spikes and the nonmonotonic
28 versus 30 mm response survive numerical refinement. This is not yet a
test of full rupture over the original 95 ms shear observation interval.
Keep the original friction law, a/b/Dc, boundary conditions, contact model,
normal loading, nominal shear ramp and first-500-mm/s stop rule unchanged.
Do not change modulus or increase the imposed displacement in this test.

## Preliminary checks

Before using a large allocation, repair and test the already identified
near-sticking signed-traction diagnostic. Compare reported traction against
the actual momentum correction; an underflowed zero slip velocity must not
erase a finite resisting traction. Do not rewrite historical dumps.

Check floating-point accuracy separately from timestep accuracy. At this
case's initial theta=4.2852936 s, float32 spacing is about 4.77e-7 s: adding
10 ns to theta rounds back to theta. The existing ageing update can thus
lose the at-rest age increment. Its ideal 40 ms contribution changes the
state-dependent coefficient by only about 0.000271, not evidence that it
explains the large rupture difference. Nevertheless, reducing dt alone
does not remove a precision floor. Use manufactured constant-rate tests
and a small float64 reference before interpreting a dt trend. These
diagnostic/precision changes have not been implemented by this proposal.

## First production diagnostic: time refinement

Exactly 16 cases if using the established 16-GPU allocation:

| Extension length mm | Reference case | h mm | dt ns |
| ---: | --- | ---: | --- |
| 0 | TS0352 | 0.5 | 10, 5, 2.5, 1.25 |
| 6 | TS0355 | 0.5 | 10, 5, 2.5, 1.25 |
| 28 | TS0366 | 0.5 | 10, 5, 2.5, 1.25 |
| 30 | TS0367 | 0.5 | 10, 5, 2.5, 1.25 |

One independent run per GPU, no MPI. Rerun the 10 ns controls with the same
diagnostic output as the refined cases rather than comparing narrow spikes
sampled at different cadences.

Retain 40 ms of undamped explicit normal loading (20 ms ramp). Tentatively
stop the shear observation at 12 ms, instead of 95 ms, while leaving the
nominal 19.242255 ms displacement ramp unchanged. The existing cases latch
the actual actuator stop at about 5.1-7.7 ms. Before finalizing the 12 ms
cutoff, check the peak times in the F1 supplementary diagnostics: extend the
window if needed to retain the relevant spike and at least 2 ms thereafter.
Flag any refined run that does not latch its stop before this cutoff; do
not silently treat a still-loaded case as a comparable post-stop result.

F1 job 1102618 subsequently completed. The four selected cases' saved
global-peak times are 7.57158, 7.28753, 7.70838 and 7.33978 ms after shear
starts, respectively. Thus 12 ms includes these existing peaks. The 6, 28
and 30 mm peaks occur 10.45, 19.00 and 21.85 us after actuator arrest;
the zero-extension peak is 2.44532 ms after arrest. Include a separate
window around that later zero-extension peak, not just the stop window.
Measure wave travel and contact response around stopping: these short delays
motivate checking stop-generated transients but do not prove their cause.
At the 6 and 28 mm peaks, saved strength/coefficient imply local compression
of approximately 150 and 147 MPa, much larger than the 16 MPa applied load.
Direct gap/penetration/normal-traction diagnostics and spatial refinement of
this contact edge are therefore important, not only a smaller dt.

Start each variant from t=0. Current resume validates dt, step counts and
frame counts; it cannot change dt or mesh, and completed checkpoints are
removed. A future branch-restart facility would also need to correctly
rephase the staggered velocity and demonstrate equivalence to a from-zero
run. Copying a displacement frame is not a valid restart of RSF dynamics.

Using the observed 3.63-4.34 h per original 135 ms run, the crude step-count
estimate for 52 ms is:

| dt ns | Estimated wall time per GPU |
| ---: | ---: |
| 10 | 1.4-1.7 h |
| 5 | 2.8-3.3 h |
| 2.5 | 5.6-6.7 h |
| 1.25 | 11.2-13.4 h |

These are estimates, not benchmarks or completion guarantees. Compilation,
event-local output, precision changes and different solver behavior can
change cost. A timing pilot is required before setting the production limit.

## Diagnostics and data volume

Do not dump bulk stress or render animation at every integration step.
Suggested outputs, requiring an event-window diagnostic writer:

- Entire fault: interval no larger than 0.1 us during the short shear phase.
- Original loading-end y=0..30 mm: every integration step in a narrow event
  window, with a pre-trigger buffer to capture the triggering spike. An
  initial window is 0.1 ms before to 0.5 ms after the event; adjust it from
  actual peak times, and keep a cheap running maximum throughout the run.
- Capture slip rate, cumulative slip, theta, mu, signed impulse-derived
  traction, contact compression/gap and actuator reaction/stop information.
- Record energy/work histories at high rate; retain only roughly 100 bulk
  frames per short run plus sparse normal-phase frames. No animation.

For 1001 interface stations, seven float32 interface fields, and 12 ms at
0.1 us cadence, raw interface arrays occupy about 3.36 GB/run. The 61-node
0.6 ms every-step window occupies about 0.82 GB at dt=1.25 ns. Sixteen runs
with sparse bulk output are therefore approximately a hundred-GB-scale
campaign, not a TB-scale one, before added channels, chunk overhead and
compression. This is a proposed output layout, not a current input option.

## What counts as convergence

Compare fixed physical positions/patches, not only whichever node has the
largest peak. Use both absolute shear-phase time and time relative to actuator
stop; event alignment alone could conceal a large nucleation-time error.

1. Absolute first-500 event time, stop displacement and pre-stop work.
2. Local waveforms, pulse width, integrated slip, state change and traction
   impulse in y=0..1, 5..25, and 30..150 mm. Retain the sharp peak without
   smoothing; also compare finite-width patch averages across meshes.
3. Connected moving-front arrivals at multiple thresholds, central slip and
   propagation/arrest extent. Do not infer speed from isolated peaks.
4. Matched-time extension/bulk/interface/kinetic energies and both normal and
   shear boundary work. Do not combine independently timed extrema.

Suggested acceptance targets, not universal constants: finest two dt levels
within about 5% for integrated slip, work and energy measures, and about 1%
for stop time/displacement, without changes in propagation/arrest behavior.
Require a decreasing refinement trend, not merely one pair that agrees.
If peak amplitude does not converge while patch-integrated quantities do,
investigate the sharp contact-edge stress concentration rather than labeling
the divergent point peak a physical rupture velocity.

Dc=0.428529 um. The largest saved peak in TS0366 gives V*dt/Dc~2.90 at 10 ns.
Holding V fixed would give 1.45, 0.725, 0.363 at the finer steps. Actual V can
change and saved output may miss still larger peaks, so 1.25 ns is not
guaranteed sufficient. An exact constant-V state update preserves positivity
but does not establish accuracy of the coupled contact/dynamic solution.

Lapusta et al. (2000), section 4, explicitly motivate a time-increment
criterion using slip per step relative to Dc. Their spectral solver's
specific stability constants cannot be transferred directly to this FEM
implementation. The relevant lesson is to test constitutive time resolution
as well as elastic-wave CFL stability:
https://www.its.caltech.edu/~lapusta/Lapusta_et_al_JGR2000.pdf

## Second stage: spatial refinement

Only after the temporal/precision check, select one or two informative
extensions (likely 6 and 28 mm). Compare h=0.5 and 0.25 mm at the SAME dt
shown adequate on both meshes; add an intermediate or finer mesh if the
two-level comparison is not stable. Hold physical loading/contact parameters
fixed and audit any automatic mesh-dependent penalty settings.

Halving h in 2-D increases element count by approximately four; if dt must
also be halved, cost is approximately eight times the coarse counterpart.
Fine-mesh runtimes must therefore be piloted separately rather than assuming
the temporal-sweep budget covers them. A two-mesh agreement is an initial
check, not a formal asymptotic convergence-order estimate.

Do not interpret the first short campaign as approval to change physical
loading or as proof that late full-fault rupture has become possible.
~~~~~

### B. TS0304_TS0319_RSF_rate_sweep.md

Source: `/Users/b09501028/.codex/worktrees/rsf-loading-rate-sweep-0919/tatva/docs/TS0304_TS0319_RSF_rate_sweep.md`
SHA-256: `30ae84feeec8a122d1c70e48607d1cfc0e6789e3698663f036542f72c279b220`

~~~~~markdown
# TS0304-TS0319: RSF velocity calibration and loading-rate sweep

TS0278 is the sole template. Geometry, material, 16 MPa normal loading, 2.45 mm
final shear displacement, middle/loading VW law, leading VS law, mesh and 10 ns
time step retain their TS0278 values unless noted below.

## Velocity-law calibration

The middle/loading-zone direct effect stays at `a = 0.005`. The dynamic
calibration velocity changes from 2000 to 200 mm/s, so

```
b = a + (0.8 - 0.45) / ln(200 / 1e-4) = 0.029123527228205267.
```

The RSF characteristic slip changes from 0.0003614447313307937 to
0.00042852936846183833 mm. This preserves the *calibrated ageing-law velocity
step* breakdown work `sigma_n * b * D_c * I(V_dyn/V_init)` used to anchor
TS0278 to its CZM fracture energy. It does not assert that the realized dynamic
fracture energy will be identical; that must be measured from each run.

## Loading-rate design

TS0304-TS0319 vary only half-cosine ramp time (and the minimum simulation
duration needed to observe it). Their peak imposed speeds span 25.66-200 mm/s
with piecewise logarithmic spacing. TS0309 is the exact 75 ms ramp anchor.
Each shear phase lasts at least 75 ms and at least 30 ms beyond the nominal
ramp endpoint. The full-fault loading stop remains TS0278's one-`D_c`
coverage trigger.

The former standalone TS0320 early-stop control was retired after this sweep.
TS0320 and later IDs are reserved for the traction-consistent prestress sweep,
which applies the same loading-end stop criterion with corrected RSF initial
conditions.

Each run stores 4400 bulk shear frames and 50000 interface shear frames. The
16-run combined estimated dump is about 1.18 TB and is gated below 1.4 TB
before Slurm launches the tasks. There is no animation on GB200.

## Diagnostics

`stats/rsf_rate_sweep_metrics.json` records the 200-469.5 mm front fits for
post-shear 0.05 and 1 `D_c`, the first 500 mm/s loading-end event, loading-stop
time/displacement, realized VW slip rates, and imposed-face work after that
event. The work is the trapezoidal integral of boundary reaction against the
prescribed displacement, in the model's energy units per unit out-of-plane
thickness. It is not inferred from the elastic-energy curve.

After the job, `runs/TS0304_TS0319_rsf_rate_sweep_summary.csv` gathers the
available per-run metrics and marks any missing analysis without discarding
completed simulation dumps.

Submit from `/work/gauss112/tatva` with
`sbatch slurm/PMMA-RSF-GB200-R1-RSF-RATE-SWEEP.slurm`.
~~~~~

### B. TS0320_TS0335_RSF_prestress_sweep.md

Source: `/Users/b09501028/.codex/worktrees/rsf-loading-rate-sweep-0919/tatva/docs/TS0320_TS0335_RSF_prestress_sweep.md`
SHA-256: `d3ccfffe2d5f2195cc6cbc319f37c03b8f3463f9e703b3129410f8f8828f6cfd`

~~~~~markdown
# TS0320-TS0335: traction-consistent RSF prestress sweep

This campaign retains the TS0319 geometry, material, 16 MPa normal traction,
RSF profile, 0.5 mm mesh, 10 ns time step, output cadence, and dynamic loading
rate. It changes only the initial shear prestress.

## Initial-condition construction

The original cases initialized the ageing state as `theta = Dc / V_init` while
the interface acquired a different shear traction during loading. That pair is
not generally an equilibrium point of the regularized RSF law and can create a
spurious strength jump when the shear phase begins.

For TS0320-TS0335, the 0-20 ms normal ramp remains explicit. From 20-30 ms the
loading face is moved with a half-cosine ramp while the interface is held
tangentially elastic and dynamic transients are damped; 30-40 ms is a hold.
At 40 ms the solver measures local shear and normal tractions and analytically
inverts the SCEC regularized RSF equation for `theta(y)` at
`V_init = 1e-4 mm/s`. Velocities are reset once, damping is disabled, and the
ordinary explicit RSF update begins. This preparation constructs an initial
condition; it is not counted as simulated frictional slip.

The prescribed prestress parameter is

```text
Pi = (tau0 / sigma_n - mu_residual) / (mu_peak - mu_residual),
mu_peak = f0 + a ln(V_dynamic / V_init).
```

The 16 values are 0.450, 0.475, ..., 0.825. Loading-face prestress
displacements, 1.57958-2.04113 mm, come from a linear `h -> 0` extrapolation
of h = 100, 50, 20, and 10 mm equilibrium pilots. Every dump records the
realized traction and state so the measured Pi, rather than this calibration,
can be used in interpretation. The diagnostics also record the fraction of
state values that hit the `float32` limits and the traction reconstruction
error, so a numerically invalid handoff cannot pass unnoticed.

## Dynamic event and stop

Every case then adds the same 2.45 mm half-cosine displacement increment over
19.242255 ms, with a 200 mm/s peak prescribed speed. The loading face freezes
on the same integration step where any station in y = 5-25 mm first has both
new dynamic slip and `|V| >= 500 mm/s`. There is no spatial coverage condition.
Propagation after this stop is therefore powered by stored elastic energy.

Each case retains 4400 bulk and 50000 interface shear frames. The Slurm job
runs exactly 16 independent one-GPU tasks and rejects a combined estimate over
1.4 TB before launch. Submit with:

```bash
sbatch slurm/PMMA-RSF-GB200-R1-PRESTRESS-SWEEP.slurm
```
~~~~~

### B. TS0336_TS0351_continuous_RSF_nucleation.md

Source: `/Users/b09501028/.codex/worktrees/rsf-loading-rate-sweep-0919/tatva/docs/TS0336_TS0351_continuous_RSF_nucleation.md`
SHA-256: `35ee91fa011186eeda20745614926abac458511b81e1bf5328d5973486416aa8`

~~~~~markdown
# TS0336-TS0351: continuous RSF nucleation and propagation

This 16-run campaign removes the locked-interface traction construction and
state inversion used in TS0320-TS0335. It starts from the TS0319 displacement-
controlled loading geometry and evolves the validated regularized ageing law
through the entire normal and shear history. No new friction law is introduced.

The campaign addresses two separate uncertainties: the effect of imposed
loading rate and the effect of the direct velocity response on nucleation and
propagation. The former slow front and the recent near-P-wave front do not by
themselves prove that either method produces the desired autonomous rupture.

## Matrix (exactly 16 independent GPUs)

| Loading/middle a | 75 ms ramp | 50 ms ramp | 30 ms ramp | 19.242255 ms ramp |
| --- | --- | --- | --- | --- |
| 0.0025 | TS0336 | TS0337 | TS0338 | TS0339 |
| 0.0050 | TS0340 | TS0341 | TS0342 | TS0343 |
| 0.0100 | TS0344 | TS0345 | TS0346 | TS0347 |
| 0.0200 | TS0348 | TS0349 | TS0350 | TS0351 |

All nominal ramps go from 0 to 2.45 mm with a half cosine, giving peak imposed
speeds of 51.31, 76.97, 128.28 and 200 mm/s. TS0343 retains the TS0319 material
and friction parameters and nominal ramp, but stops on the loading-end event
instead of waiting for full-fault slip. It is the direct control for that change.

For the loading and middle zones:

```
b - a = 0.024123527228205267
b * Dc = b_TS0319 * Dc_TS0319
V0 = V_init = 1e-4 mm/s
V_dynamic_calibration = 200 mm/s
f0 = 0.8
```

The steady friction curve over the calibrated range is preserved (0.8 at
V_init, 0.45 at 200 mm/s). Holding b*Dc fixes the original velocity-step
breakdown-work calibration because its velocity ratio is unchanged. This
does not fix the actual event's peak strength, nucleation size, breakdown work,
or speed. In particular, a changes the direct friction jump, while b and Dc
are co-calibrated; this is not a single-parameter experiment at fixed Dc.
The leading 30 mm VS law, including its Dc, is unchanged, and there is no chamfer.

## Loading and stop

- Normal: 16 MPa traction; 20 ms ramp plus 20 ms hold, explicit and undamped.
- Shear: displacement on moving-block-right in the same direction as TS0319.
- RSF is active throughout; theta starts at Dc/V_init and is never reset.
- No prestress_shear_displacement, quasistatic preload, or tangential stick phase.
- Freeze the loading face on the first V >= 500 mm/s at any station in y=5-25 mm.
  The slip guard is 1e-12 mm and there is no spatial coverage delay.
- Shear phase lasts 95 ms, giving at least 20 ms after the longest nominal ramp.
  Normal-phase creep is allowed and measured. An early normal-phase instability
  is diagnostic evidence, not silently removed from the history.

An instantaneous prescribed-velocity stop can launch an unloading wave even
though subsequent prescribed-face work is zero. The analysis must therefore
examine whether the front persists after stopping, rather than equating zero
boundary work with proof of a naturally sustained rupture. The 500 mm/s monitor
measures local interface relative slip rate, not loading-face velocity or Vr.

## Numerics, storage and diagnostics

Q4 mesh h=0.5 mm, dt=10 ns, float32, existing single-GPU projection. There are
13.5 million steps per run. Save 2 normal and 4400 shear bulk frames; save 1000
normal and 100000 shear interface frames (about 0.95 us shear sampling).
No animation or animation frames are generated on GB200.

The launch gate requires all 16 uncompressed dump estimates together to fit
under 1.4 TB and checks available disk space with a 50 GB reserve. The job
requests gb200-r1, four nodes with four GPUs each, one independent run per GPU,
no MPI, and 16 hours. Each run checkpoints every ten minutes and exits with a
checkpoint at the 15-hour runner limit, leaving scheduler margin.

`scripts/analyze_rsf_nucleation_sweep.py` writes per-run JSON/CSV to `stats/`.
It records normal-phase slip, state continuity, first 100/500/1000 mm/s arrivals,
1Dc and 0.05Dc arrivals, post-stop boundary work, post-stop kinetic energy,
and the maximum sampled V*dt/Dc. First-arrival fits exclude stations already
dynamic during normal loading and restrict y to 200 mm up to the VS region.
The latter resolution statistic is a lower bound on the true stepwise maximum.
Velocity thresholds, stress changes and accumulated slip must agree before
calling a fitted front a physical rupture. No sub-Rayleigh outcome is imposed.

Large inverted state ages alone were not proof of an implementation error:
traction inversion is valid for benchmark initial conditions, and f0 is a
reference coefficient, not a maximum friction. The unsupported PMMA preparation
history and abrupt constitutive switch were the issue this campaign removes.

Generate/check and submit:

```bash
python scripts/generate_ts0336_nucleation_sweep_cases.py --check
PREFLIGHT_ONLY=1 bash slurm/PMMA-RSF-GB200-R1-NUCLEATION-SWEEP.slurm
sbatch slurm/PMMA-RSF-GB200-R1-NUCLEATION-SWEEP.slurm
```

On an x86 login node, run the optional preflight with the x86 environment:
`PREFLIGHT_ONLY=1 ENV_PREFIX=/home/gauss112/.conda/envs/tatva bash slurm/PMMA-RSF-GB200-R1-NUCLEATION-SWEEP.slurm`.
Submit normally without that override; the scheduled GB200 tasks use the ARM environment.
~~~~~

### B. TS0336_TS0351_sweep_results.md

Source: `/Users/b09501028/.codex/worktrees/rsf-loading-rate-sweep-0919/tatva/docs/TS0336_TS0351_sweep_results.md`
SHA-256: `0ed25b3600104194360ff2340e032758c133313f8e0d840d34d3045fc9f23c5e`

~~~~~markdown
# TS0336-TS0351: results and diagnostic audit

Reviewed 2026-09-26 from `/work1/gauss112/tatva/runs/` on F1.
No simulation settings were changed and no new jobs were submitted during this review.

## Conclusion

The continuous preparation and immediate shear-displacement stop worked, but
none of the 16 cases demonstrates the requested clean, self-sustaining,
loading-end-to-leading-end dynamic rupture. This is not evidence that the
remaining problem is simply an incorrectly chosen direct-effect parameter.

Two issues must be separated:

1. Stopping at the first single-node 500 mm/s crossing leaves substantially
   less shear loading than TS0319. The resulting local events do not develop
   into a coherent dynamic front across the central fault.
2. A reproducible low-speed RSF projection error contaminates reported
   friction strength and coefficient. The different background colors in
   the mu maps are partly a numerical diagnostic artifact, not a rupture map.

## Evidence and scope

- Read every run's `rsf_nucleation_sweep_metrics.json`, station-arrival CSV,
  `rsf_rupture_analysis_metrics.json`, summary and postprocessing status.
- Inspected the actual phase-split PNGs for TS0336, TS0343 and TS0347.
- Read selected high-rate HDF5 histories and stop-event windows for TS0336,
  TS0343, TS0347 and TS0350. No bulk stress volumes were loaded.
- Compared with retained TS0319 metrics. Its original HDF5 was no longer at
  the F1 path, so the old result was not independently re-extracted.
- Time estimates below use integer step IDs and dt, not accumulated float32 time.

All 16 cases have `state_reinitialized_at_handoff=false`. The maximum absolute
log state change between the saved frames bracketing the phase boundary is
1.85e-6. All 16 have zero measured post-stop SHEAR boundary work. Constant
normal traction remains applied; zero shear work does not imply zero work
from every external boundary.

In y = 200 to <470 mm, no saved station in any case reaches 500 mm/s. The
maximum saved central slip rates are 315-450 mm/s. These are slip velocities,
not rupture-propagation velocities. No sustained 500/1000 mm/s arrival front
can be fitted there. Lowering the diagnostic threshold to 100 mm/s still gives
nonmonotonic arrivals and poor linear fits (R-squared at most about 0.143).
This threshold check alone is not a universal definition of dynamic rupture;
the spatially incoherent arrivals and small slips are additional evidence.

### All cases

Middle-slip medians are incremental accumulated slip since the end of normal
loading, over y = 200 to <470 mm. The >=Dc fraction is the existing metric
over all saved contact stations, including constrained end stations. It is
NOT a full-rupture fraction or a connected-front criterion.

| Run | a | Nominal ramp ms | Stop ms after shear starts | Stop displacement mm | Middle median slip um | Stations >=Dc % | Peak central V mm/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TS0336 | 0.0025 | 75.000 | 28.079 | 0.7540 | 11.981 | 95.9 | 420.7 |
| TS0337 | 0.0025 | 50.000 | 12.107 | 0.3376 | 0.797 | 89.3 | 415.8 |
| TS0338 | 0.0025 | 30.000 | 8.197 | 0.4242 | 0.247 | 43.5 | 315.1 |
| TS0339 | 0.0025 | 19.242 | 4.977 | 0.3827 | 0.801 | 88.0 | 407.7 |
| TS0340 | 0.0050 | 75.000 | 21.487 | 0.4636 | 0.182 | 40.2 | 341.4 |
| TS0341 | 0.0050 | 50.000 | 14.011 | 0.4448 | 0.195 | 45.8 | 342.8 |
| TS0342 | 0.0050 | 30.000 | 7.880 | 0.3939 | 0.684 | 82.3 | 413.0 |
| TS0343 | 0.0050 | 19.242 | 4.912 | 0.3731 | 0.978 | 95.1 | 409.1 |
| TS0344 | 0.0100 | 75.000 | 21.091 | 0.4478 | 0.511 | 79.6 | 420.6 |
| TS0345 | 0.0100 | 50.000 | 14.161 | 0.4537 | 0.146 | 40.1 | 345.0 |
| TS0346 | 0.0100 | 30.000 | 7.733 | 0.3802 | 0.417 | 71.8 | 363.9 |
| TS0347 | 0.0100 | 19.242 | 4.811 | 0.3588 | 0.757 | 92.1 | 396.4 |
| TS0348 | 0.0200 | 75.000 | 20.177 | 0.4121 | 0.121 | 47.7 | 361.2 |
| TS0349 | 0.0200 | 50.000 | 12.614 | 0.3650 | 0.456 | 83.7 | 415.3 |
| TS0350 | 0.0200 | 30.000 | 8.123 | 0.4170 | 0.146 | 51.2 | 442.6 |
| TS0351 | 0.0200 | 19.242 | 4.717 | 0.3456 | 0.597 | 86.6 | 449.9 |

TS0336 has the largest central slip, but the broad slow evolution is not the
desired fast, clean front. Its 1Dc-contour fit is 14.0 m/s with R-squared 0.584;
this is not a defensible steady dynamic rupture speed. Across the entire
sweep, 1Dc fits have R-squared 0.004-0.584, and several slopes are negative.
A negative regression through disconnected first crossings does not by
itself establish a reverse-propagating rupture.

## Why the early stop matters

TS0343 retains the TS0319 a, b, Dc, nominal ramp and displacement amplitude.
TS0319 already had steady-state initial age, rather than the later
traction-consistent handoff. The principal loading change is the stop rule;
saved cadence and the total hold duration also differ.

| Quantity | TS0319 | TS0343 |
| --- | ---: | ---: |
| Nominal ramp ms | 19.242 | 19.242 |
| Actual stop ms | 11.012 | 4.912 |
| Actual stop displacement mm | 1.5007 | 0.3731 |
| Integrated shear-boundary work, model units | 3947.13 | 484.13 |
| Peak central slip velocity mm/s | 18544.97 | 409.12 |

TS0343 receives 12.27% of the old total shear work and stops at 24.86% of the
old displacement. TS0319 received 82.67% of its total shear work after its
first saved loading-end 500 mm/s event. It therefore does not demonstrate
that its rupture could have propagated without continued loading.

The new stop checks every 10 ns; high-rate output is every 0.95 us. Five cases
have no saved 500 mm/s crossing within the monitored y = 5-25 mm interval,
despite a latched stop. A shorter unsaved spike is possible: this is not proof
that the stop code malfunctioned or that every trigger was numerical noise.

Where a trigger was resolved, it was local. In TS0347, only one station was
above 500 mm/s in the first stopped frame, with at most four monitored stations
above it in the next few saved frames. In TS0350 a local burst reached about
4.98 m/s, but never established a central dynamic front. A single velocity
crossing is consequently not a validated test for mature, autonomous nucleation.

Post-stop peak kinetic energy is 0.142-0.173% of total stored elastic plus
interface energy at stopping. This denominator includes the large normal-load
energy. For TS0343, dividing instead by the stored-energy increase since the
end of normal loading gives about 2.82%. Neither ratio, alone, establishes a
successful rupture or isolates a purely shear energy budget.

Normal loading has small localized accumulated slip (global maxima about
1.6-2.4 um), but no saved 500 mm/s event; the central median normal slip is
effectively zero. Do not infer normal-phase rupture from a black mu-map region.

## Reproduced low-speed projection defect

`tatva/friction.py:174`, `project_regularized_rate_state_velocity`, bisects
the LINEAR velocity interval [0, V_free] 64 times and then returns the midpoint
and friction strength, without checking the residual. Its intended equation is

    V + A * tau(V, theta) = V_free.

For a nearly locked node the true RSF root can be exponentially smaller than
V_free / 2^65. The returned midpoint then has the wrong strength even though
its velocity is practically zero.

Reproduction using current code: sigma=16 MPa, f0=0.8, V0=1e-4 mm/s,
theta=Dc/V0, b-a=0.024123527228205266, preserved b*Dc, and
A=69.68641115 (the nominal two-sided 0.5 mm Q4 interface impulse factor).
Set V_free=A*16*0.1, so a nearly sticking solution requires tau/sigma=0.1.

| a | Returned mu, 64 iterations | Mu from the applied momentum correction |
| --- | ---: | ---: |
| 0.0025 | 0.722174 | 0.100000 |
| 0.0050 | 0.644349 | 0.100000 |
| 0.0100 | 0.488698 | 0.100000 |
| 0.0200 | 0.177396 | 0.100000 |

Returned V is about 3.022e-18 mm/s. Float32 and float64 give essentially the
same erroneous reported strengths when both use 64 linear bisections.
Changing dtype alone is not a solution to the bracketing-resolution problem.

This pattern matches the normal-end map backgrounds in the actual dumps:
approximately 0.72, 0.64, 0.49 and 0.17 as a increases. Since the plot masks
mu <0.6 in black, the larger-a runs can appear already weakened at rest.
This is not evidence that those stations have dynamically ruptured.

In the PMMA stepping code, velocity is updated from the velocity correction,
whereas this returned strength is used in reported interface traction and mu.
The reproduction therefore proves a diagnostic/implicit-residual inconsistency;
it does NOT prove that this defect alone caused all the arrested events.
Bulk stress, impulse traction and state evolution need an explicit consistency
audit before interpreting mu maps or fitted CZM parameters from this regime.
Successful TPV101/102 comparisons do not exercise every near-zero-velocity,
small-a PMMA condition and do not rule out this defect.

## Interpretation and next step

Keep continuous preparation and avoid the artificial traction-consistent
handoff. Do not choose a winner from map color or the present 1Dc regressions.
There is no systematic success trend with either ramp duration or a.

First repair and regression-test the low-speed implicit solve and the
consistency between impulse traction, returned traction, mu and state. Include
near-sticking PMMA cases in addition to the existing TPV tests. Mask invalid
speed fits, and make plots without full rupture explicitly say that a
post-full-rupture baseline is unavailable.

Then use a short diagnostic pilot with integration-step output around the stop
event. If the stop rule is revised, use a connected accelerating patch and a
temporal persistence test, not only a larger single-point threshold. This would
change the user's literal first-500 rule and needs agreement before a new
campaign. If first-500 must remain exact, a different physically prepared
stress distribution or nucleation setup must make that event autonomous; merely
sweeping a and nominal loading rate did not accomplish that here.

For context, RSF nucleation depends on patch stiffness/size and state as well
as velocity. With nominal sigma=16 MPa, the dimensional scale
G' Dc/[sigma(b-a)] is about 2.9-4.8 mm in this sweep. This is only a scale,
not an exact boundary-nucleation length for the finite blocks. The homogeneous
half-space ageing-law results also depend on a/b and V*theta/Dc.
See [Rubin and Ampuero (2005)](https://doi.org/10.1029/2005JB003686) and
[Ampuero and Rubin (2008)](https://doi.org/10.1029/2007JB005082).

## Postprocessing limitations

All 16 postprocessing runs wrote final status reports. Three bundles are
complete; thirteen are `complete_with_failures`, as intended by the
continue-on-plot-error policy. The logged errors are 91 late-plateau requests
preceding full-fault rupture and five frame-time bounds outside the saved
phase. These are analysis-window assumptions, not logged OOM failures.
The phase-split, history and RSF profile outputs are available. Missing
late-plateau figures should not be mistaken for proof of full rupture.

The normal-phase panel is based on only two bulk samples. Center-to-edge
pcolormesh extrapolation can display a -20 to 60 ms extent for a real 0-40 ms
phase; this visual artifact does not mean the normal loading actually lasted
60 ms. The high-rate normal history contains 1000 samples and was used for
the quantitative checks above.
~~~~~

### B. TS0352_TS0367_extension_sweep.md

Source: `/Users/b09501028/.codex/worktrees/rsf-loading-rate-sweep-0919/tatva/docs/TS0352_TS0367_extension_sweep.md`
SHA-256: `732f56b6419e9b7ebb3c0e73a610a1e9b2005df0fb9763a3830ed47a3101c6bc`

~~~~~markdown
# Unloaded moving-block extension: TS0352--TS0367

## Hypothesis and limits

Test whether additional system compliance can sustain a forward rupture after
the displacement actuator has stopped. This is **not** an assumption that
continued loading is the only cause of slow rupture. RSF nucleation, finite
fault length, prestress distribution and velocity-strengthening regions can
also arrest or slow a front. See McLaskey and Yamashita (2017),
<https://doi.org/10.1002/2016JB013681>, for laboratory examples of loading-dependent
slow/fast slip and finite nucleation/available-energy limitations.

The first sweep changes **only extension length**, not elastic modulus,
friction, the nominal displacement program or the stop criterion:

- TS0352--TS0367 correspond to `L_ext = 0, 2, ..., 30 mm` (exactly 16 cases).
- Baseline input: `cases/rsf_0343_nucleation_08.toml`.
- Moving block: `x=0..200`, `y=-L_ext..500 mm`, continuous PMMA throughout.
- Stationary block: unchanged, `x=200..345`, `y=0..550 mm`.
- Fault: unchanged, `x=200`, `y=0..500 mm`; original RSF profiles unchanged.
- No external normal traction and no contact pairs on `y<0`.
- Normal load: 16 MPa on `x=0, y=0..500`, not on the extension.
- Prescribed +y displacement: the entire new bottom face `y=-L_ext`.
- At positive extension, `y=0` is internal, without a displacement constraint.
- Both the normal traction and contact quadrature weights at `y=0` retain the
  original half-segment contribution. Masking full-face nodal weights would
  incorrectly include half of a negative-y segment.

`geometry.moving.origin` and `dimensions` describe the original body. The new
`loading_extension_length` field grows its mesh without shifting fault material
profiles, physical stop coordinates, or the normal-load interval. Extension
length must align with mesh cells.

## Order-of-magnitude compliance estimate

For an axial bar analogy, with unit out-of-plane thickness, E=7662 MPa and
A=200 mm^2:

    k_ext = E A / L_ext
    delta_ext = F L_ext / (E A)
    U_ext = F^2 L_ext / (2 E A)

At 30 mm, k_ext is approximately 51,080 N/mm. The first saved stopped frame in
TS0343 has a reaction of 1723.738 N per mm thickness (previous frame 1843.581).
Using 1723.738 gives delta_ext about 0.03375 mm and U_ext about 29.08 N mm per mm
thickness. This is about 18% of TS0343's roughly 160.27 incremental elastic-plus-
interface energy between normal end and actuator arrest, **not** 18% of its
total stored normal-load energy.

These are illustrative estimates at a fixed force. The actual model is a
2-D constrained body, not a slender uniform-stress bar; the force and arrest
time change with L_ext. Added length does not guarantee increased usable energy
under a fixed-displacement protocol. Measure extension energy in the dump.
The 0--30 mm range is a moderate first test, not a claim that it reproduces a
particular hydraulic machine stiffness. If the effect is too small, a later
sweep should be guided by measured loading-system compliance.

## Unchanged loading and numerics

- Full undamped explicit integration, no quasi-static stage, no state reset,
  no traction-consistent handoff, no artificial normal-phase shear prestress.
- Normal phase 40 ms; normal ramp 20 ms.
- Nominal shear ramp: half-cosine, 0 to 2.45 mm in 19.242255 ms (peak 200 mm/s).
- Freeze displacement immediately when a monitored fault station in original
  `y=5..25 mm` first reaches 500 mm/s and accumulated slip exceeds 1e-12 mm.
- Shear phase 95 ms, including time after actuator arrest.
- Q4, h=0.5 mm, dt=10 ns, float32, operator batch size 65536.
- Loading/middle a=0.005, b=0.029123527228205267, Dc=0.00042852936846183833 mm.
- Leading 30 mm remains weakly VS; no change to transition or chamfer settings.
- No animations or animation frames on the GPU allocation.

## Common numerical correction and control

All new cases use **log-speed bisection** for the regularized RSF projection
`V + A*tau(V,theta) = |V_free|`. The old 64 linear bisections could not reach
the exponentially small near-sticking root. In a manufactured PMMA case with
true tau/sigma=0.1 and a=0.005, the old returned strength was about 0.644 sigma.
The velocity was negligible, but the reported traction/coefficient was wrong.

The friction law itself is unchanged. The new solver brackets and solves in
log speed and evaluates traction there, even if the physical speed underflows
float32. Regression tests check momentum residuals, known roots over many
decades, open contact and SCEC-scale material parameters. These tests are not
a new full TPV101/102 benchmark.

Use **TS0352**, not old TS0343 alone, as the zero-extension control: it shares
the numerical correction, energy diagnostics, and all other settings with the
15 nonzero extensions. Historical dumps are not rewritten.

## Diagnostics and evaluation

The 17-column high-rate history adds:

- `extension_elastic_energy`: integration of strain energy over original `y<0`
  elements, computed from the same quadrature as total strain energy.
- `normal_loading_coordinate`: force-weighted normal displacement of the
  loaded face, conjugate to the total normal traction force.
- `normal_external_force`: applied traction force, allowing normal work to be
  separated from remote shear work. This column is zero/not a reaction
  diagnostic for normal-displacement mode; this sweep uses stress mode only.

After each completed run, `scripts/analyze_rsf_extension_sweep.py` saves JSON
metrics and station-arrival CSVs under `stats`. It reports post-arrest shear
work, normal work, extension-energy release, total energy change, peak kinetic
energy and interface first crossings at 100, 500 and 1000 mm/s.

Success requires a spatially coherent forward front **after** arrest, near-zero
post-arrest remote shear work, release of stored energy, and slip over the
whole fault. A crossing of one Dc alone or a poorly correlated arrival-time
fit does not establish complete dynamic rupture. Inspect fit coverage and R^2,
compare thresholds and exclude the VS region from a middle-front speed fit.
Instantaneous actuator arrest remains identical to the baseline; any resulting
wave must not be mislabeled as a naturally propagating front.

## Capacity and submission

Bulk frames: 2 normal + 4400 shear per run. Interface: 1000 normal + 100000
shear, retaining 0.95 microsecond nominal shear sampling. Estimated raw dump
size is about 1.283 TB for the sweep (78.91--81.45 GB per case), below 1.4 TB.
Degrees of freedom grow from 1,443,584 to 1,491,704 (about 3.3%). The mesh cost
increase is small; timing changes from the corrected solver still need to be
measured on GB200.

Launcher: `slurm/PMMA-RSF-GB200-R1-EXTENSION-SWEEP.slurm`.
GB200-r1, 4 nodes, 16 independent tasks, one GPU/run, no MPI, 16-hour wall limit.
Checkpoint every 10 minutes; request a clean stop at 15 hours with a buffer
before Slurm termination. Storage gate reserves 50 GB beyond estimated dumps.
Each GPU rank first runs `scripts/validate_rsf_extension_backend.py`: a small
temporary-mesh test of near-rest traction, loaded/contact extents, energy output,
and actuator arrest. Temporary data are removed automatically. A failed check
prevents that rank from starting the production dump. Local regression tests
passed (100 tests); the same standalone smoke test passed on the local CPU.

    python scripts/generate_ts0352_extension_sweep_cases.py --check
    PREFLIGHT_ONLY=1 ENV_PREFIX=/home/gauss112/.conda/envs/tatva \
      bash slurm/PMMA-RSF-GB200-R1-EXTENSION-SWEEP.slurm
    sbatch slurm/PMMA-RSF-GB200-R1-EXTENSION-SWEEP.slurm

Run output: `/work/gauss112/tatva/runs/TS0352` through `TS0367`.
~~~~~

### B. TS0352_TS0367_sweep_results.md

Source: `/Users/b09501028/.codex/worktrees/rsf-loading-rate-sweep-0919/tatva/docs/TS0352_TS0367_sweep_results.md`
SHA-256: `b0fc15acd33f5b359109787c6992faea55639a4943c57df9f21f7b842939e916`

~~~~~markdown
# TS0352-TS0367: unloaded loading-extension results

Reviewed 2026-09-29 from completed dumps transferred to F1. No simulation
parameters or historical dumps were changed during this review.

## Conclusion

The extension helps local slip and increases the stored energy available
after actuator arrest, but **none of the 16 cases demonstrates the requested
clean, full, fast forward rupture**. The benefit is strongly nonmonotonic.
TS0366 (28 mm) has the largest central median slip and longest connected
high-peak-rate region, but it is not a validated successful rupture case.

All 16 have zero measured post-stop SHEAR actuator work. Slow evolution still
occurs after stopping. Continued shear pushing therefore is not necessary for
the slow slip seen in this sweep. This does not prove energy is sufficient for
fast rupture: spatial stress availability, nucleation maturity and dissipation
still matter. Normal traction remains applied and can do nonzero work.

## Jobs and outputs

- F1 all-standard-plots job: `1102579`, 32 allocated CPUs, four concurrent runs,
  using `slurm/PMMA-ANALYSIS-SWEEP-CPU.slurm`. No animations or animation frames.
- F1 bounded-memory comparison/diagnostic job: `1102618`, four CPUs,
  using `slurm/PMMA-EXTENSION-REVIEW-CPU.slurm`.
- Individual figures: `/work1/gauss112/tatva/runs/TS0352/Plot` through
  `/work1/gauss112/tatva/runs/TS0367/Plot`.
- Comparison PDF/PNG: `/work1/gauss112/tatva/reviews/TS0352_TS0367/Plot`.
- Comparison CSV/JSON: `/work1/gauss112/tatva/reviews/TS0352_TS0367/stats`.
- Per-run logs: `runs/TS*/logs/analysis-1102579.log`; consult postprocessing
  status for unavailable/failed individual analyses rather than interpreting
  a successful Slurm exit as proof every scientific fit was applicable.

The all-plots job was running at review time, not yet complete. The comparison
figures were rendered and visually checked locally from the transferred
metrics and station tables. The supplementary diagnostic job reads scalar
histories and one high-rate station trace per run, not full bulk stress arrays.

The first runs skipped permanent-drop plots because the last 2 ms window
starts before the last detected slip arrival. The workflow continues past
those inapplicable analyses. A misplaced copy of that guard also blocked
ordinary residual-referenced local traces; it has been fixed and regression
tested. `scripts/complete_local_stress_traces.py` fills only missing ordinary
traces after the running suite, without rerunning the whole suite or forcing
an invalid permanent-drop estimate.

## Common experiment and control

L_ext = 0, 2, ..., 30 mm. The extension is continuous PMMA below original y=0,
has no contact and no external normal traction. The 500 mm fault and its RSF
profile remain fixed. The displacement boundary moves to y=-L_ext.

Normal stress is 16 MPa; normal phase is 40 ms with 20 ms ramp. Nominal shear
half-cosine ramp is 2.45 mm / 19.242255 ms; it stops immediately at the first
500 mm/s monitored slip-rate event in original y=5..25 mm. The actual ramp is
therefore much shorter than nominal. Total shear duration is 95 ms.

Q4 h=0.5 mm, dt=10 ns, float32. Dc=0.00042852936846 mm (0.428529 um).
Leading y=470..500 mm is weakly VS. No artificial state handoff or added
normal-phase shear prestress. Use **TS0352 as the zero-extension control**:
old TS0343 used a different near-sticking projection solver. All current cases
share the corrected log-speed projection.

## All 16 cases

Energy units are N mm per mm out-of-plane thickness. The release column is
U_ext(stop) minus its minimum after stopping; different energy minima need
not occur at the same time. Middle slip is the median accumulated slip since
normal end over 200 <= y < 470 mm.

The last column is the end of the longest connected spatial region that
intersects y=5..25 mm and whose stations each reached V>=500 mm/s at some
saved time. It is **not** a time-coherent front, rupture speed or instantaneous
arrest position. Isolated remote peaks are excluded, without filling gaps.

| Run | L_ext mm | Stop displacement mm | U_ext at stop | Max release | Middle slip um | Peak-rate region end mm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TS0352 | 0 | 0.4045 | 0.00 | 0.00 | 0.365 | 5.0 |
| TS0353 | 2 | 0.6514 | 11.96 | 4.02 | 0.477 | 67.0 |
| TS0354 | 4 | 0.6450 | 20.81 | 6.36 | 0.883 | 64.0 |
| TS0355 | 6 | 0.7675 | 33.33 | 12.97 | 15.299 | 118.5 |
| TS0356 | 8 | 0.7307 | 38.97 | 13.71 | 1.881 | 106.0 |
| TS0357 | 10 | 0.7364 | 46.00 | 15.49 | 2.749 | 109.0 |
| TS0358 | 12 | 0.7486 | 53.63 | 18.36 | 2.161 | 108.0 |
| TS0359 | 14 | 0.7566 | 60.02 | 21.28 | 7.915 | 111.5 |
| TS0360 | 16 | 0.7825 | 67.99 | 24.47 | 3.731 | 129.5 |
| TS0361 | 18 | 0.8083 | 76.10 | 28.09 | 13.703 | 136.5 |
| TS0362 | 20 | 0.7639 | 76.73 | 26.49 | 4.894 | 109.5 |
| TS0363 | 22 | 0.7597 | 81.01 | 30.70 | 12.522 | 107.0 |
| TS0364 | 24 | 0.7626 | 86.00 | 27.52 | 6.897 | 111.0 |
| TS0365 | 26 | 0.7571 | 89.54 | 27.55 | 1.601 | 107.5 |
| TS0366 | 28 | 0.8448 | 106.75 | 40.02 | 23.694 | 152.0 |
| TS0367 | 30 | 0.7751 | 101.08 | 33.04 | 3.538 | 114.5 |

## Why this is improvement but not full rupture

1. Central slip increases substantially in several extensions (e.g. 0.365 to
   23.694 um for 0 to 28 mm), and extension energy is demonstrably released.
   This supports the compliance/energy-reservoir idea locally.
2. The high-slip-rate activity remains concentrated near the loading end.
   In 200 <= y < 470 mm, only TS0360 and TS0366 contain a single saved station
   reaching 500 mm/s; the other cases contain none. No case has adequate
   central coverage for a 500/1000 mm/s arrival fit. This threshold is an
   operational diagnostic, not a universal physical definition of rupture.
3. Even TS0366 has only 49.2% of leading-region stations accumulate one Dc;
   the y=500 endpoint remains effectively unslipped in every case. This is
   not merely a single endpoint problem: a finite part of the tail stays
   below Dc. Whole-interface >=Dc coverage of 96.9% is not full rupture.
4. The original 1Dc-contour speeds in positive-extension cases are roughly
   5.9-24.7 m/s, with variable fit quality. They are slow weakening contours,
   not independently established dynamic crack-tip speeds. Actual mu-map PNGs
   inspected for TS0352 and TS0355 are consistent with delayed, broad evolution.

In particular, TS0352's map currently labels a negative speed with R^2~0.035.
That fit is not evidence for a reverse rupture. It is a regression through
incoherent 1Dc crossings and should not be used scientifically. Likewise,
black in the current mu maps means coefficient <0.6, not "ruptured". An RSF
interface can support low shear traction with exponentially small velocity.
The two normal-phase bulk frames do not resolve normal-phase evolution; the
high-rate interface data, rather than those two frames, support this review.

## Two confounders prevent an energy-only interpretation

**The zero-length boundary condition changes locally.** With L_ext=0, original
y=0 is on the imposed-displacement face; for L_ext>0 it is no longer directly
constrained. The maximum normal-phase accumulated slip falls from 1.975 um in
TS0352 to numerical near-zero in the positive extensions. This changes the
loading-end state before shear loading, not just the amount of extra PMMA.

**The stop rule allows different pre-stop loading.** Stop displacement rises
from 0.4045 mm to 0.6450-0.8448 mm. Integrated shear-boundary work rises from
542.72 to approximately 1074-1568 model energy units. Extension-length effects
therefore include different nucleation times and received work. Identical
nominal displacement programs are not identical pre-rupture stress states.

In TS0366, the extension holds 106.75 units at stopping and releases at most
40.02. Total elastic-plus-interface energy falls by at most 246.93, while
normal-boundary work over the entire post-stop interval is +179.83. These
numbers refer to different extrema/intervals and must not be summed as an
energy balance. The diagnostic JSON also computes normal work and extension
release at the same total-energy minimum. Zero post-stop shear work does
not imply a mechanically isolated specimen.

## Numerical and diagnostic limitations

### Very localized fast slip needs convergence checks

Positive extensions have global saved slip-rate peaks of about 26-124 m/s,
localized around y=0..1 mm. These are particle-relative slip velocities, not
rupture propagation velocities. With the prescribed Dc and dt,

    max(V_saved * dt / Dc) = 0.61..2.90.

Ten of the fifteen positive extensions exceed one Dc per integration step
at a saved peak. This is a local temporal-accuracy warning, not by itself proof
of solver instability. An exact constant-velocity state update does not ensure
the coupled acceleration/contact problem is accurately resolved at that rate.
The 0.95 us interface output cadence is much longer than the 10 ns step, so
unsaved peaks can be larger and burst chronology can be unresolved.

Do not call TS0366 the best physical solution just because its peak and slip
are largest. A short high-rate-output dt/mesh convergence test around the
loading-end event is needed before choosing an extension for another sweep.

### Near-sticking signed-traction output still needs repair

Code inspection found a separate diagnostic issue in
`tatva/pmma/dynamics.py`, `apply_regularized_friction`: the magnitude returned
by the log-speed solve is multiplied by `sign(corrected_velocity)`. If the
physical velocity underflows float32 to zero, this erases finite traction
from saved `friction_strength` and the signed average-traction diagnostic.
The directly saved coefficient still uses the finite log-space strength.
The momentum update uses the velocity correction instead, so this observation
does not establish a force-update error or explain the whole rupture outcome.

The diagnostic script counts zero saved strength with nonzero coefficient at
arrest. Historical signed sticking traction cannot simply be reconstructed
from unsigned mu and overwritten. No old dump was rewritten, and this review
does not use that traction channel as a reliable near-sticking prestress.
The production diagnostic repair and its regression test remain a follow-up,
not an unreported change to this completed campaign.

## Recommended interpretation and next decision

Keep the extension idea as a useful change in boundary compliance, but the
0-30 mm experiment does not yet support the claim that it produces autonomous
high-speed rupture. Increasing length blindly is not justified by the
nonmonotonic results. Before another large campaign:

1. Resolve the local peak's timestep/spatial convergence and repair the
   near-sticking diagnostic channel; compare 0, 6 and 28 mm controls.
2. Compare actual stress, age, incremental stored energy and connected slipping
   patch at stopping. Separate the new y=0 constraint from extension storage.
3. If insufficient mature nucleation is confirmed, discuss a connected,
   persistent nucleation stop criterion or a physically motivated stress
   preparation. Changing the literal first-500 rule needs user agreement.

No new simulation campaign was launched as part of this analysis request.
~~~~~

### B. TS0368_TS0383_timestep_convergence.md

Source: `/Users/b09501028/.codex/worktrees/rsf-loading-rate-sweep-0919/tatva/docs/TS0368_TS0383_timestep_convergence.md`
SHA-256: `80d112876533b9c170ca9801409041d6140bd2384ac4e2ef80a13ce6c43e26ce`

~~~~~markdown
# TS0368-TS0383: short extension/timestep convergence campaign

Prepared 2026-09-29. Exactly 16 independent cases, one GB200 per case,
without MPI, animation, or animation frames. This implements the approved
`RSF_extension_short_convergence_plan.md`; submission and measured timing
are recorded below when available.

| Runs | Extension mm | dt ns in ascending run order |
| --- | ---: | --- |
| TS0368-TS0371 | 0 | 10, 5, 2.5, 1.25 |
| TS0372-TS0375 | 6 | 10, 5, 2.5, 1.25 |
| TS0376-TS0379 | 28 | 10, 5, 2.5, 1.25 |
| TS0380-TS0383 | 30 | 10, 5, 2.5, 1.25 |

## Unchanged physics

- Q4 mesh, h=0.5 mm, PMMA material and all RSF a/b/Dc profiles unchanged
  from TS0352-TS0367 (the original TS0343 friction/loading configuration).
- Full undamped explicit 40 ms normal phase, 20 ms ramp, 16 MPa applied
  normal traction. No prestress displacement or traction-consistent reset.
- Nominal half-cosine shear loading remains 0 to 2.45 mm in
  19.24225500323749 ms; stop at the first V>=500 mm/s in original y=5..25 mm
  with the same 1e-12 mm slip condition. No persistence/coverage change.
- Unloaded, noncontacting extension occupies -L_ext<=y<0. No normal load
  or friction acts there. Original fault remains y=0..500 mm.

Only the shear observation ends at 12 ms. A necessary schedule correction
permits observing a prefix of a longer nominal ramp without accelerating
it to the shorter observation interval. A regression compares this prefix
against the original long schedule exactly. A case that has not stopped
by 12 ms is explicitly flagged, not interpreted as a post-stop comparison.

## Common numerical corrections

All 16 cases, including the new 10 ns controls, use the same corrections:

1. Signed resisting traction uses the direction of the free relative
   velocity, not the projected velocity, which can underflow to zero while
   the impulse remains finite. This fixes saved traction diagnostics;
   the actual velocity projection is unchanged.
2. RSF theta storage and constant-rate ageing update use float64. Bulk
   displacement/velocity, FEM operators, and friction projection remain
   float32. Theta is cast to the bulk dtype for evaluating friction strength.
   This removes the lost at-rest dt increment in theta, not all possible
   float32 roundoff in displacement or cumulative slip.
3. Exact integer step indices define diagnostic time. The float32 running
   time is not used as the high-rate clock.

Manufactured ageing tests, tiny coupled runs, and interrupted/resumed runs
check these paths. A separate one-GPU GB200 pilot checks the actual backend
and times the full 0.5 mm / 30 mm-extension mesh at dt=1.25 ns. Its shortened
normal/shear phases are timing fixtures, not physical production results
or an additional TS case.

## Output and checkpoint

Each run uses `runs/TSxxxx/{input,data,stats,logs}`. Main dump:
`data/simulation.h5`.

- Bulk: 8 normal and 100 shear frames, displacement and stress only.
- Entire interface: 1000 normal and 120001 shear frames. The shear interval
  is at most 0.1 us for these timesteps.
- `integration_probes`: all 61 original interface nodes at y=0..30 mm,
  every integration step for the ENTIRE 12 ms shear phase. This deliberately
  supersedes the proposed narrow event windows: it also captures the late
  zero-extension peak without a fragile pre-trigger buffer.
- `values` stores eight float32 channels listed in `columns`: slip rate,
  total cumulative slip, signed plastic slip, mu, signed friction traction,
  normal overlap, normal traction, and actual post-constraint relative
  velocity. `state` stores float64 theta. `history` records the standard
  17 energy/loading/reaction channels at every shear step.
- Row i corresponds to shear step i+1; shear time=(i+1)*dt, absolute
  time=(normal_steps+i+1)*dt. Velocity is a staggered post-projection
  half-step value; displacement/normal overlap and state are full-step values.
- `saved_steps` indicates valid rows. Capacity is preallocated, so unread
  rows beyond this marker must not be treated as data after interruption.
- Host buffers are bounded to 4096 rows. Checkpoint creation flushes all
  pending diagnostics first. Resume checks dt, state dtype, coordinates,
  and dataset sizes, then safely overwrites rows after the checkpoint.
- Checkpoints every 10 wall-clock minutes and at phase ends, plus deadline
  and Slurm-signal handling. Runs start from t=0; no cross-dt restart.

Conservative raw array estimate: 0.265805 TB for all 16, about 8.30 to
29.43 GB/run. This is not an exact filesystem upper bound: chunk metadata,
checkpoints and compression overhead exist. Preflight additionally reserves
50 GB, and a running disk guard requests checkpointing below 25 GB free.
No compression saving is needed for the campaign to fit the 1.4 TB budget.

Streaming post-run summaries are stored in each run's
`stats/rsf_convergence_metrics.json`, with the campaign index at
`stats/TS0368_TS0383_convergence_summary.json`. They report exact stop time,
loading-end peaks with simultaneous contact stress, V*dt/Dc, slip integrals,
and separate post-stop shear/normal boundary work. A local peak velocity
is NOT a rupture-front velocity.

## Reproduction

```sh
python scripts/generate_ts0368_convergence_cases.py --check
python scripts/preflight_convergence_sweep.py
sbatch slurm/PMMA-RSF-GB200-CONVERGENCE-PILOT.slurm
# After a successful pilot, using its actual job ID/report:
sbatch --export=ALL,PILOT_REPORT=/work/gauss112/tatva/stats/convergence_pilot_JOBID.json \
  slurm/PMMA-RSF-GB200-R1-CONVERGENCE.slurm
```

The production launcher verifies the pilot solver/case fingerprint, exactly
16 cases, available storage, and one visible GPU per rank. The pilot adjusts
only its own pending dependent production job, using
`max(16, 2*ceil((1.25*predicted_finest_hours + 0.5)/2))` hours. Thus the
allowed limits are 16, 18, 20, 22, and 24 hours. A requirement above 24 hours
fails the pilot gate rather than silently starting an under-budget batch.
The initial 24-hour request is a conservative placeholder, not a measured
runtime or a guarantee that 16 hours is sufficient. The runner derives its
budget from the actual Slurm limit, minus one hour for checkpoint margin.
Completed physical cases exit rather than occupying their GPU with plotting.

## Submission record

### Current production submission (2026-09-29, 22:51 Taiwan time)

- **Job 457463**, `gb200-r1`, exactly TS0368-TS0383, 16 GPUs, no dependency.
- Solver/case fingerprint matches the successful numerical/timing portion
  of pilot 454906: `cb113eb923ad21fbfa7db36d9124457b5a9bfff9b0b9eb1cd101c3663b33a694`.
- The GPU mixed-precision/checkpoint tests PASSED. Measured full-mesh timing:
  normal 28.2132 s / 30720 steps; shear 16.0809 s / 12640 steps.
  Estimated finest-case duration is **11.5561 h**; adding 25% plus 0.5 h
  gives **14.9452 h**. These remain short-pilot extrapolations, not guarantees.
- Requested time limit: **16:00:00**. Runner checkpoints after at most
  15 hours, additionally capped to 30 minutes before the absolute cutoff.
- User deadline: **2026-10-01 00:00:00 Asia/Taipei**. Slurm scheduling
  deadline: **2026-09-30 23:50:00**, leaving ten minutes before the cutoff.
  With a full 16-hour reservation, latest eligible start is September 30
  at 07:50. Slurm may remove a job that can no longer finish in this window;
  neither queue availability nor completion of all physical cases is guaranteed.
- No additional per-rank pilot is run. The successful report fingerprint,
  case manifest, storage and one-GPU-per-task checks remain enabled.
- Pilot 454906's final scheduler-adjustment command was rejected by Slurm,
  so its batch status was FAILED even though both numerical validation and
  full-mesh timing had completed successfully. Dependent job 454914 was
  automatically cancelled without starting. Job 457463 supersedes it.
  Scheduler-update errors are now recorded separately and do not invalidate
  a successful numerical pilot.
- Production code at submission: `358ce72`.

### Earlier preparation

- Code: `1ff8143` (includes solver revision `6d517be` and backend checks).
- Timing/validation pilot: **454906**, `gb200-dev`, one GPU, 2-hour ceiling.
- Production: **454914**, `gb200-r1`, four nodes / 16 GPUs, exactly one
  independent TS case per GPU, dependency `afterok:454906`.
- At submission both are pending: dev nodes unavailable/reserved, production
  waiting for dependency. Production initially requests 24 hours, subject to
  the measured proportional adjustment above. No completed timing estimate
  is claimed yet.
- Pilot report: `/work/gauss112/tatva/stats/convergence_pilot_454906.json`.
- Production outputs: `/work/gauss112/tatva/runs/TS0368` through `TS0383`.
- Checkpoint interval: 10 minutes; Slurm warning: 30 minutes before timeout.
- Local regression: 44 tests passed; two additional scheduler-safety tests
  also passed. CPU normal- and shear-phase restarts agree bitwise.
- Earlier one-minute pilots 454886 and 454895 stopped on overly strict
  restart comparison assertions before the full-mesh timing phase. CUDA
  scatter/reduction roundoff is now compared separately per physical
  channel; the nearly cancelling signed mean shear traction uses the
  normal-contact stress scale for its absolute tolerance. Stop flags and
  actuator displacement still require exact equality. This changes the
  validation criterion, not the numerical solver. The earlier held
  production job 454903 was automatically cancelled on dependency failure
  and consumed no running allocation; it is not a second active sweep.

## Interpretation limits

This is a short temporal/precision diagnostic, not proof of full rupture
or spatial convergence. Compare event time AND event-relative waveforms,
matched-time energies, finite-width patch slip and traction impulses.
The finest step may still have V*dt/Dc too large during a sharp edge spike.
After inspecting this sweep, h=0.25 mm comparisons require a separate pilot
and approval; they are not part of these 16 cases.
~~~~~

### B. moving_block_extension_schematic.md

Source: `/Users/b09501028/.codex/worktrees/rsf-loading-rate-sweep-0919/tatva/docs/moving_block_extension_schematic.md`
SHA-256: `f548951b9ff371b8adb1f62db4cc45559697996694fbb06ea35f1d64c22db18c`

~~~~~markdown
# Moving-block extension toward -y: geometry for approval

This is a geometry proposal only. No simulation input, solver, or Slurm job
has been changed. The drawing is reproducible with
`draw_moving_block_extension_schematic.py` in this directory.

## Geometry

- Original moving block: x = 0..200 mm, y = 0..500 mm.
- Proposed moving block: x = 0..200 mm, y = -L_ext..500 mm.
- Stationary block unchanged: x = 200..345 mm, y = 0..550 mm.
- Original fault unchanged: x = 200 mm, y = 0..500 mm.
- Added material is continuously connected to the old moving block at y = 0;
  the dashed line in the drawing is not an additional contact interface.
- The extension is drawn with an illustrative length only. No sweep range,
  run IDs, or nominal extension length have been selected.

## Loading and contact

- Retain normal traction on x = 0 only for the original y = 0..500 mm face.
  The annotated 16 MPa is the existing reference load, not a new setting.
- The extension's side surfaces, y < 0, receive no normal traction and are free.
  This does NOT impose zero internal stress in the added material.
- Below y = 0 there is no stationary block, so there is no contact pair to
  which an RSF law should be applied. Mu = 0 in the drawing denotes the user's
  frictionless extension, not an artificial zero-friction overlap interface.
- Keep the existing RSF profile on the original 500 mm fault. Its profile
  must remain referenced to y = 0, not to the new moving-block origin.
- Move the prescribed shear-displacement face to y = -L_ext, over x = 0..200 mm,
  keeping the original +y direction. No displacement is prescribed on the
  now-internal y = 0 section. This is the assumed loading arrangement to confirm.
- Preserve the stationary outer-face normal-component supports: u_x = 0
  at x = 345 mm and u_y = 0 at y = 550 mm.

## Interpretation

The extension is assumed to retain the moving-block material unless changed
after approval. It represents additional series compliance, not an explicit
hydraulic-fluid model. Increasing length increases compliance, but does not
automatically increase stored energy when the imposed total displacement is
held fixed. In a simple axial-bar analogy, k = EA/L, U = F^2/(2k) at fixed
force, and U = k*u^2/2 at fixed displacement. The finite-block fault problem
and its stopping rule must be evaluated separately.

Implementation will need to mask the normal-load boundary by the original
fault coordinates, preserve the profile coordinates, and relocate the loading
face. Merely changing the block origin/dimensions would incorrectly extend
the currently whole-face normal load. None of these implementation changes
has been made yet.
~~~~~

### B. CZM-LSW-RSF.tex

Source: `/Users/b09501028/.codex/worktrees/rsf-loading-rate-sweep-0919/tatva/docs/CZM-LSW-RSF.tex`
SHA-256: `28f5ee535a83a341857ee5e652a0502c7784eaa1bbbb2e6ee9fc7e24f9d9d4e0`

~~~~~tex
% Length scales and friction parameters shared by the cohesive-zone,
% linear-slip-weakening and rate-and-state descriptions of the PMMA fault.
% Values are produced by CohesiveZoneModel/Lc_estimate.py.
\documentclass[11pt]{article}

\usepackage[a4paper, margin=1.3cm]{geometry}
\usepackage{booktabs}
\usepackage{array}
\usepackage{amsmath}
\usepackage{siunitx}
\usepackage[hidelinks]{hyperref}

% Ragged-right paragraph column, so the fixed-width cells below do not stretch.
\newcolumntype{L}[1]{>{\raggedright\arraybackslash}p{#1}}
\newcommand{\doi}[1]{\href{https://doi.org/#1}{\scriptsize\texttt{#1}}}
\title{From cohesive zone to slip weakening and rate and state}

\begin{document}
\maketitle

The cohesive-zone model is the anchor. It fixes the process-zone size $X_c$; the fracture energy $\Gamma$, the linear-slip-weakening (LSW) parameters and the rate-and-state (RSF) parameters all follow from it at the current friction coefficients. $D_c$ is therefore a derived quantity, and carrying an old $D_c$ across a change of $\mu_k$ silently rescales $\Gamma$.

Two kinds of quantity appear below and must not be confused. A \emph{slip} is a relative displacement across the fault, measured along the sliding direction; a \emph{fault length} is a distance measured along the fault plane. Both carry units of length, but they differ here by roughly four orders of magnitude. Conventions differ between sources as well: $L_c$ and $h^{*}$ are half-lengths, whereas $X_c$ and $L_b$ are full zone lengths. Comparing a half-length against a physical patch width requires the factor of two.

\begin{table}[htbp]
  \centering
  \footnotesize
  \caption{Length scales and friction parameters of the PMMA fault, anchored on
  $X_c = \SI{5}{\milli\meter}$ with $\mu_s = 0.8$, $\mu_k = 0.45$,
  $\sigma_n = \SI{16}{\mega\pascal}$, $E = \SI{7.662}{\giga\pascal}$ and
  $\nu = 0.2$. RSF values are quoted for the middle (rupture-carrying) zone,
  $a = 0.005$, $b = 0.02581940$.}
  \label{tab:czm-lsw-rsf}
  \setlength{\tabcolsep}{4pt}
  \begin{tabular}{@{}l L{2.6cm} l l l r L{2.5cm} L{4.0cm}@{}}
    \toprule
    Symbol & Quantity & Model & Type & Conv. & Value & Source & DOI \\
    \midrule
    $X_c$
      & Cohesive zone size
      & CZM & Length & Full
      & \SI{5}{\milli\meter}
      & Palmer \& Rice (1973); Kammer \& McLaskey (2019)
      & \doi{10.1098/rspa.1973.0040} \newline
        \doi{10.1016/j.epsl.2019.01.031} \\
    \addlinespace
    $\Gamma$
      & Fracture energy
      & Shared & Energy & ---
      & \SI{22.2348}{\joule\per\meter\squared}
      & $\Gamma = \Delta\tau D_c / 2$
      & --- \\
    \addlinespace
    $D_c$
      & Characteristic slip
      & LSW & \textbf{Slip} & ---
      & \SI{7.94099e-3}{\milli\meter}
      & Inverted from $X_c$
      & \doi{10.1098/rspa.1973.0040} \\
    \addlinespace
    $L_c$
      & Critical nucleation length
      & LSW & Length & \textbf{Half}
      & \SI{3.60253}{\milli\meter}
      & Andrews (1976)
      & \doi{10.1029/JB081i032p05679} \\
    $2L_c$
      & Smallest unstable patch
      & LSW & Length & Full
      & \SI{7.20506}{\milli\meter}
      & Andrews (1976)
      & \doi{10.1029/JB081i032p05679} \\
    \addlinespace
    $D_c^{\mathrm{RSF}}$
      & State evolution distance
      & RSF & \textbf{Slip} & ---
      & \SI{3.76505e-4}{\milli\meter}
      & Ageing law, matched on $\Gamma$
      & \doi{10.1029/JB084iB05p02161} \\
    \addlinespace
    $L_b$
      & Process zone size
      & RSF & Length & Full
      & \SI{3.63702}{\milli\meter}
      & Rubin \& Ampuero (2005)
      & \doi{10.1029/2005JB003686} \\
    \addlinespace
    $h^{*}_{\mathrm{RR}}$
      & Nucleation length, linear stability
      & RSF & Length & \textbf{Half}
      & \SI{3.54253}{\milli\meter}
      & Rice \& Ruina (1983)
      & \doi{10.1115/1.3167042} \\
    $h^{*}_{\mathrm{RA}}$
      & Nucleation length, ageing law
      & RSF & Length & \textbf{Half}
      & \SI{3.56108}{\milli\meter}
      & Rubin \& Ampuero (2005)
      & \doi{10.1029/2005JB003686} \\
    \bottomrule
  \end{tabular}
\end{table}


\newpage
\section*{Governing expressions}

With $\Delta\tau = (\mu_s - \mu_k)\sigma_n$ and the plane-strain combination
$\mu^{*} = \mu/(1-\nu)$, the entries above follow from
%
\begin{align}
  X_c &= \frac{9\pi}{16}\,\frac{\mu^{*}\Gamma}{\Delta\tau^{2}},
  &
  \Gamma &= \tfrac{1}{2}\Delta\tau D_c,
  \\
  L_c &= \frac{4}{\pi}\,\frac{\mu^{*}\Gamma}{\Delta\tau^{2}},
  &
  L_b &= \frac{\mu^{*} D_c^{\mathrm{RSF}}}{b\,\sigma_n},
  \\
  h^{*}_{\mathrm{RR}} &=
    \frac{\pi}{4}\,\frac{\mu^{*} D_c^{\mathrm{RSF}}}{(b-a)\,\sigma_n},
  &
  h^{*}_{\mathrm{RA}} &=
    \frac{2}{\pi}\,\frac{\mu^{*}\, b\, D_c^{\mathrm{RSF}}}{(b-a)^{2}\sigma_n}.
\end{align}
%
$h^{*}_{\mathrm{RR}}$ applies for $a/b$ well below $0.378$ and
$h^{*}_{\mathrm{RA}}$ as $a/b$ approaches unity; both are undefined where the
zone is velocity neutral or strengthening. The two nucleation estimates and
$L_c$ answer different questions --- a linear-stability size for a uniform RSF
fault against an energy balance for a slip-weakening crack --- so their close
agreement here should be read as coincidence rather than as mutual
confirmation.

\section*{Rate-and-state coefficients}

The RSF friction coefficient is
$\mu = f_0 + a\ln(V/V^{*}) + b\ln(V^{*}\theta/D_c^{\mathrm{RSF}})$, so $a$ is
the instantaneous (direct) response to a change of slip rate and $b$ is the
evolution effect that follows as the state variable $\theta$ relaxes over a
slip of order $D_c^{\mathrm{RSF}}$. The steady-state combination $a-b$ sets
stability.

\begin{table}[htbp]
  \centering
  \footnotesize
  \caption{Zone-wise rate-and-state coefficients. The friction drop alone fixes
  $a-b = (\mu_k-\mu_s)/\ln(V_2/V_1) = -0.0208194$ for the calibrated zone; $a$
  only decides how that drop is split between the direct and evolution terms.
  Velocities are $V_1 = \SI{1e-4}{\milli\meter\per\second}$ and
  $V_2 = \SI{2000}{\milli\meter\per\second}$.}
  \label{tab:rsf-zones}
  \begin{tabular}{@{}l r r r r l@{}}
    \toprule
    Zone & $a$ & $b$ & $a-b$ & $\mu(V_2)$ & Behaviour \\
    \midrule
    Loading & 0.004 & 0.004        & $0$          & 0.8000 & Velocity neutral \\
    Middle  & 0.005 & 0.02581940   & $-0.0208194$ & 0.4500 & Velocity weakening \\
    Leading & 0.008 & 0.005        & $+0.0030000$ & 0.8504 & Velocity strengthening \\
    \bottomrule
  \end{tabular}
\end{table}

Only the middle zone carries the rupture, so it is the one calibrated to reach
$\mu_k$ at $V_2$, and the shared $D_c^{\mathrm{RSF}}$ is matched on it. The
loading zone transmits load without weakening, and the leading zone acts as a
barrier. Because $L_b \propto b^{-2}$, the middle zone also binds the mesh: at
$L_b = \SI{3.63702}{\milli\meter}$ a \SI{0.5}{\milli\meter} cell gives $7.3$
cells across the process zone, against a usual floor of five. $L_b$ is the
quasi-static width and contracts as the rupture accelerates, so that margin
should not be spent.

\end{document}
~~~~~

### B. TS0117_TS0126_campaign.tex

Source: `/Users/b09501028/.codex/worktrees/rsf-loading-rate-sweep-0919/tatva/docs/TS0117_TS0126_campaign.tex`
SHA-256: `b38ce29c689fd259a62b3ad8fd125f8546f8909cdb626f37890cc3810f8ee15b`

~~~~~tex
% Parameter and strategy record for the PMMA-RSF production campaign.
% The source of truth for numerical values is cases/rsf_0117...rsf_0126.
\documentclass[11pt]{article}

\usepackage[a4paper,margin=1.55cm]{geometry}
\usepackage{amsmath}
\usepackage{array}
\usepackage{booktabs}
\usepackage{longtable}
\usepackage{pdflscape}
\usepackage{siunitx}
\usepackage[table]{xcolor}
\usepackage[hidelinks]{hyperref}
\usepackage{microtype}

\sisetup{detect-all}
\newcolumntype{L}[1]{>{\raggedright\arraybackslash}p{#1}}
\newcolumntype{C}[1]{>{\centering\arraybackslash}p{#1}}
\newcommand{\run}[1]{\texttt{TS#1}}
\newcommand{\file}[1]{\path{#1}}
\newcommand{\NA}{--}

\title{PMMA Rate-and-State Simulation Campaign\\
\large Parameter and strategy record from TS0117 to TS0126}
\author{Internal simulation note}
\date{1 September 2026}

\begin{document}
\maketitle

\begin{abstract}
This note records the controlled changes made in production runs \run{0117}
through \run{0126}.  It separates parameters read directly from the committed
TOML inputs from qualitative diagnoses made from the rupture maps and energy
histories.  The campaign first corrected time integration, loading amplitude,
and the rupture-stop criterion; restored the fully explicit normal-loading
history; then tested progressively slower shear loading and several
leading-edge rate-and-state profiles; and finally moved to a geometric
chamfer.  The principal conclusion is that slower displacement loading is
preferable for a physically interpretable experiment, but it is not by itself
a remedy for reverse rupture.  A rapid loading pulse may create a visually
clean front, but it changes the problem into a dynamically triggered rupture.
The recommended next design is slow prestressing followed by an immediate
fixed-displacement hold once a contiguous loading-end nucleus is detected.
\end{abstract}

\section{Scope and evidence}

The numerical values in this document were transcribed from the following
committed inputs:
\begin{quote}\small
\file{cases/rsf_0117_q4_explicit_10h.toml} through
\file{cases/rsf_0126_q4_chamfer20x5_12h.toml}.
\end{quote}
The workflow notes in \file{docs/HPC_CASES.md} and the Git history were used to
recover the purpose of each change.  Statements about forward or reverse
rupture are campaign observations from the corresponding
\file{mu_eff_map_phase_split}, animation, and energy figures; they are not
presented as new automated measurements.  At the time of writing, \run{0126}
had completed but its post-processing was still running, so its rupture
outcome is deliberately marked pending.

The standard run label is \run{0126}; ``TS00126'' is treated as a typographical
variant of the same run.

\section{Parameters held fixed}

Unless a row below states otherwise, all ten production runs used the common
values in Table~\ref{tab:fixed}.

\begin{table}[htbp]
  \centering
  \footnotesize
  \caption{Parameters held fixed across the production campaign.}
  \label{tab:fixed}
  \begin{tabular}{@{}L{5.0cm}L{5.2cm}L{4.2cm}@{}}
    \toprule
    Quantity & Value & Interpretation \\
    \midrule
    Moving block & $200\times500\ \mathrm{mm^2}$ & Loading end at $y=0$; leading end at $y=500\ \mathrm{mm}$ \\
    Stationary block & $145\times550\ \mathrm{mm^2}$ & Plane-strain two-block geometry \\
    Material & $E=7662\ \mathrm{MPa}$, $\nu=0.2$, $\rho=1.148\times10^{-9}\ \mathrm{tonne/mm^3}$ & PMMA model \\
    Normal load target & $u_n=0.6916209867\ \mathrm{mm}$ & Calibrated to approximately $16\ \mathrm{MPa}$ normal stress \\
    Element and mesh & Q4, $h=0.50\ \mathrm{mm}$ & Approximately 1.44 million displacement DOFs before the chamfer \\
    Explicit solver & \texttt{float32}, CFL $=0.35$, contact safety factor $=0.50$ & One global Tatva/JAX operator on one H200 \\
    Shear loading shape & Half cosine & Prescribed at the moving-block loading face \\
    Quasi-static shear fraction & 0 & All tangential loading is explicit dynamics \\
    Initial/reference friction & $f_0=0.8$ unless overridden locally & Low-speed reference value \\
    Reference velocities & $V_0=10^{-4}\ \mathrm{mm/s}$, $V_{\mathrm{cal}}=2000\ \mathrm{mm/s}$ & Middle zone is calibrated to $\mu=0.45$ at $V_{\mathrm{cal}}$ \\
    Shared state distance & $D_c=3.7650493\times10^{-4}\ \mathrm{mm}$ & Derived from the $X_c=5\ \mathrm{mm}$ cohesive-zone anchor \\
    Loading zone & $a=b=0.004$, length $30\ \mathrm{mm}$ & Velocity neutral, $a-b=0$ \\
    Middle zone & $a=0.005$, $b=0.0258194007$ & Velocity weakening, $a-b=-0.0208194007$ \\
    Boundary conditions & Loading face locked in shear during normal loading & Prevents tangential loading during the normal phase \\
    \bottomrule
  \end{tabular}
\end{table}

The elastic shear modulus and shear-wave transit time implied by these common
parameters are
\begin{equation}
  G=\frac{E}{2(1+\nu)}=3192.5\ \mathrm{MPa},\qquad
  c_s=\sqrt{G/\rho}=1668\ \mathrm{m/s},\qquad
  t_s=\frac{500\ \mathrm{mm}}{c_s}=0.300\ \mathrm{ms}.
  \label{eq:transit}
\end{equation}
These values are used below to distinguish slow elastic prestressing from a
rapid rupture process.

\section{Loading and numerical changes}

For a half-cosine displacement ramp of amplitude $D$ and duration $T$,
\begin{align}
  u(t) &= \frac{D}{2}\left[1-\cos\left(\frac{\pi t}{T}\right)\right],
  &0\leq t\leq T, \\
  v_{\max} &= \frac{\pi D}{2T},
  &|a(0)|=|a(T)|=\frac{\pi^2D}{2T^2}.
  \label{eq:halfcosine}
\end{align}
Table~\ref{tab:loading} includes the resulting peak boundary speed.  A
``relaxed'' normal phase means the short, damped normal-loading construction
used before \run{0120}; ``explicit'' means the restored 40-ms undamped history
with friction active and velocity carried continuously into shear.

\begin{landscape}
\begin{longtable}{@{}C{1.25cm}L{2.4cm}C{1.35cm}C{1.35cm}C{1.55cm}C{1.35cm}L{3.3cm}C{1.55cm}C{1.75cm}L{2.8cm}@{}}
  \caption{Loading, stopping, integration, and output changes. Times are in ms,
  displacement in mm, speed in mm/s, and $\Delta t$ in ns.}
  \label{tab:loading}\\
  \toprule
  Run & Normal construction & $D$ & $T_{\rm shear}$ & $v_{\max}$ & $\Delta t$ & Loading-stop criterion & Bulk shear frames & Interface shear frames & Dump changes \\
  \midrule
  \endfirsthead
  \toprule
  Run & Normal construction & $D$ & $T_{\rm shear}$ & $v_{\max}$ & $\Delta t$ & Loading-stop criterion & Bulk shear frames & Interface shear frames & Dump changes \\
  \midrule
  \endhead
  \bottomrule
  \endfoot
  \run{0117} & Relaxed: phase 3, ramp 0.5, damping time 0.2 & 2.45 & 10 ramp + 19 hold & 384.85 & 15 & One station at $y=440$: slip $\geq D_c$, $|V|\geq10$ & 36,000 & 300,000 & 1.20-TB cap; all standard bulk fields \\
  \run{0118} & Same relaxed normal phase & 2.22 & 29, no planned hold & 120.25 & 10 & Same single $y=440$ station & 36,000 & 300,000 & Same as \run{0117} \\
  \run{0119} & Same relaxed normal phase & 2.45 & 29 & 132.71 & 10 & 100\% coverage over $y=0.5$--499 plus $|V|\geq500$ & 36,000 & 300,000 & Same as \run{0118} \\
  \run{0120} & Undamped explicit: phase 40, ramp 20 & 2.45 & 29 & 132.71 & 10 & Same full-fault swept-front criterion & 36,000 & 300,000 & Sparse normal output; 1.20-TB cap \\
  \run{0121} & Same explicit normal phase & 2.45 & 43 & 89.50 & 10 & Same & 53,379 & 444,828 & Bulk strain omitted; physical shear sampling retained \\
  \run{0122} & Same explicit normal phase & 2.45 & 57 & 67.52 & 10 & Same & 70,759 & 589,655 & Bulk strain and velocity omitted \\
  \run{0123} & Same explicit normal phase & 2.45 & 75 & 51.31 & 10 & Same & 83,200 & 800,000 & Dump cap raised to 1.40 TB \\
  \run{0124} & Same explicit normal phase & 2.45 & 75 & 51.31 & 10 & Same & 83,200 & 800,000 & Same as \run{0123} \\
  \run{0125} & Same explicit normal phase & 2.45 & 75 & 51.31 & 10 & Same & 83,200 & 800,000 & Same as \run{0124} \\
  \run{0126} & Same explicit normal phase & 2.45 & 75 & 51.31 & 10 & Coverage ends at $y=479$ because contact ends at 480 & 83,200 & 800,000 & Estimated compressed dump 1.394 TB \\
\end{longtable}
\end{landscape}

Three changes in Table~\ref{tab:loading} must not be mistaken for friction-law
effects:
\begin{enumerate}
  \item \run{0118} reduced the step from 15 to 10 ns, reduced the target
  displacement from 2.45 to 2.22 mm, and spread the ramp over the full 29 ms.
  \item \run{0119} repaired a premature stopping rule.  A single far-edge
  station could be activated independently of the forward front, so the new
  rule required a contiguous full-fault sweep and raised the dynamic velocity
  threshold from 10 to 500 mm/s.
  \item \run{0120} changed the initial stress construction by restoring the
  40-ms fully explicit normal history.  It was therefore the first member of
  the later, directly comparable loading family.
\end{enumerate}

\section{Fault-profile and geometry strategies}

Table~\ref{tab:profile} records every production change to the terminal RSF
profile.  The middle zone and shared $D_c$ remained fixed.  Here $L_{\rm VS}$
is the length of the final plateau and $L_{\rm tr}$ is the half-cosine
transition immediately before it.  Until \run{0121}, the loading-end and
leading-end transition lengths were both 10 mm.  In \run{0122} the common
transition became 50 mm, so this run also smoothed the loading-end profile.
From \run{0124} onward the transitions were separated: the loading-end
transition stayed 50 mm while the leading-end transition became 100 mm.

\begin{table}[htbp]
  \centering
  \footnotesize
  \caption{Leading-edge RSF and geometry changes.  An omitted local $f_0$
  inherits the global value 0.8.}
  \label{tab:profile}
  \setlength{\tabcolsep}{4pt}
  \begin{tabular}{@{}C{1.5cm}C{0.85cm}C{0.85cm}C{1.5cm}C{1.8cm}C{1.15cm}C{1.15cm}L{5.6cm}@{}}
    \toprule
    Run & $f_{0,L}$ & $a_L$ & $b_L$ & $a_L-b_L$ & $L_{\rm VS}$ (mm) & $L_{\rm tr}$ (mm) & Intended strategy \\
    \midrule
    \run{0117}--\run{0120} & 0.80 & 0.008 & 0.005 & $+0.003$ & 30 & 10 & Baseline moderate velocity-strengthening (VS) barrier \\
    \run{0121} & 0.80 & 0.010 & 0.004 & $+0.006$ & 40 & 10 & Stronger and longer VS patch placed over the reverse nucleus near $y\simeq458$ mm \\
    \run{0122} & 0.70 & 0.012 & 0.004 & $+0.008$ & 50 & 50 & Low-$f_0$, strongly VS buffer intended to release prestress stably without unstable slip \\
    \run{0123} & 0.80 & 0.005 & 0.0258194 & $-0.0208194$ & 0 & \NA & Controlled ablation: make the terminal fault identical to the middle VW zone \\
    \run{0124} & 0.80 & 0.008 & 0.005 & $+0.003$ & 30 & 100 & Restore moderate VS but remove the sharp material-gradient scale with a long transition \\
    \run{0125} & 0.80 & 0.006 & 0.005 & $+0.001$ & 30 & 100 & Near-velocity-neutral (near-VN) terminal patch to reduce impedance while retaining weak stability \\
    \run{0126} & 0.80 & 0.008 & 0.005 & $+0.003$ & 30 & 100 & Restore \run{0124} friction; remove a $20\times5$ mm triangular wedge from the moving leading corner \\
    \bottomrule
  \end{tabular}
\end{table}

The \run{0126} chamfer is a continuous coordinate deformation of the Q4 mesh,
not a staircase deletion.  The moving block narrows linearly over the last
20 mm along the fault, reaching a 5-mm setback at $y=500$ mm.  The physical
contact ends at $y=480$ mm, whereas the RSF profile remains anchored to the
original 500-mm coordinate.  Consequently, every surviving contact station
has exactly the \run{0124} friction parameters; geometry is the only physical
intervention.

\section{Run-by-run purpose and observed response}

\begin{longtable}{@{}C{1.25cm}L{5.3cm}L{8.2cm}@{}}
  \caption{Purpose and current interpretation of each production run.}
  \label{tab:chronology}\\
  \toprule
  Run & Controlled question & Observation and interpretation \\
  \midrule
  \endfirsthead
  \toprule
  Run & Controlled question & Observation and interpretation \\
  \midrule
  \endhead
  \bottomrule
  \endfoot
  \run{0117} & Does the $X_c=5$ mm RSF calibration rupture on the target 0.5-mm Q4 mesh with a 2.45-mm, 10-ms ramp? & Rupture was reported to finish near 11 ms, leaving most of the 29-ms phase unused.  Propagation was not cleanly self-sustaining and appeared to stall in the middle.  The 15-ns step was judged too close to the stability limit.  This motivated a 10-ns step and a slower terminal ramp. \\
  \run{0118} & Can a lower 2.22-mm target and a 29-ms ramp reach full rupture with less excess loading? & A supporting 1-mm pilot nucleated dynamically at 21.208 ms, stopped the loading face at 25.051 ms and 2.120 mm, and reached the far end at 25.188 ms.  It stalled for 1.997 ms near $y=220$ mm.  Early-stop and 7-ms-hold pilots arrested near $y=137$--147 mm.  Thus the front was assisted by continuing edge loading and was not fully spontaneous.  A separate far-edge event also made the single-$y=440$ stop criterion unsafe. \\
  \run{0119} & Does a full-coverage stop rule remove false early stopping while restoring the 2.45-mm margin? & This run isolated stopping logic from the friction law.  The campaign record does not contain a separate quantitative rupture verdict; its main contribution was the robust swept-front criterion used thereafter. \\
  \run{0120} & Does restoring the original 40-ms fully explicit normal history recover the cleaner behavior of the earlier 0116 model? & Forward rupture improved, but a reverse rupture remained at the leading edge.  This was the first clear indication that terminal stress concentration, rather than only normal-state preparation or premature loading stop, controlled the unwanted second nucleus. \\
  \run{0121} & Will a 43-ms ramp plus a longer, twice-stronger VS barrier suppress the reverse nucleus? & Reverse rupture remained visible, and the energy release was less abrupt than in the desired LSW reference.  Stronger VS alone did not remove the terminal stress concentration. \\
  \run{0122} & Will a low-strength, strongly VS, broad RSF buffer creep stably and unload the terminal stress concentration? & Reverse rupture and the prolonged energy-release tail remained.  The combined $f_0$, VS amplitude, plateau length, transition length, and loading-rate changes make this result mechanistically informative but not a one-parameter test. \\
  \run{0123} & Is the VS heterogeneity itself creating the reverse rupture? & Removing the terminal VS region made reverse rupture worse.  Therefore the VS region had some suppressive value, but it was not sufficient in the earlier forms. \\
  \run{0124} & Can a moderate 30-mm VS plateau with a 100-mm transition suppress the interface-gradient stress riser? & The smoother transition still did not eliminate the leading-edge stress concentration or reverse rupture.  Attention shifted from friction-profile tuning to the physical corner geometry. \\
  \run{0125} & Does reducing the terminal patch from $a-b=+0.003$ to $+0.001$ permit enough stable release without creating a weak patch? & The result was reported as almost unchanged.  Near-VN tuning did not materially improve the reverse-rupture problem. \\
  \run{0126} & Does removing the moving-block corner stress singularity work better than further friction-law tuning? & Simulation complete; post-processing pending at the time of this note.  No rupture conclusion should be assigned until the phase-split map, energy history, and front chronology are available. \\
\end{longtable}

\section{Supporting pilot strategies}

The production sequence was supported by lower-cost pilot scans.  They should
be remembered because they constrain the interpretation of the production
runs even though they do not carry TS run numbers.

\begin{itemize}
  \item \textbf{Displacement and natural arrest.}  Target displacements around
  1.835, 1.850, 1.880, 1.900, and 2.220 mm were tested with 29-ms ramps.  The
  1.835--1.900-mm cases asked whether a front could propagate after the loading
  ramp ended naturally; the 2.220-mm case retained a far-end loading stop.
  \item \textbf{Ramp and hold.}  Ramps of 22, 25.5, and 29 ms were tested.  The
  22-ms cases included a 7-ms fixed-displacement hold.  Arrest during the hold
  showed that ending external work early can expose insufficient stored energy
  rather than merely ``cleaning'' the same rupture.
  \item \textbf{Loading-end nucleation zone.}  Velocity-neutral loading zones
  of 5 and 30 mm were examined.  Neutral direct/evolution coefficients included
  $a=b=0.002$, 0.003, 0.004, 0.005, and 0.0258194.  Additional pilots changed
  the middle direct effect while preserving the calibrated steady friction and
  fracture energy.  These tests motivated the production choice
  $a=b=0.004$ over 30 mm.
  \item \textbf{Cohesive-zone calibration.}  $X_c=3.5$, 4, and 5 mm anchors
  were bracketed, corresponding to shared RSF $D_c$ values from approximately
  $2.64\times10^{-4}$ to $3.77\times10^{-4}$ mm.  Production retained the
  5-mm anchor.
  \item \textbf{Stop position and event definition.}  Stops near $y=30$, 40,
  and 440 mm, natural no-stop cases, and eventually a full-fault contiguous
  coverage test were compared.  This progression separated true forward-front
  arrival from isolated corner or far-edge activation.
  \item \textbf{GPU scaling.}  One and two visible H200 GPUs took 268.995 and
  270.888 s in the scaling pilot.  The second GPU was idle because the current
  operator has no spatial domain decomposition; production therefore remained
  on one GPU.
\end{itemize}

\section{Is slower shear-displacement loading a good strategy?}

\subsection{What the present runs establish}

All of the imposed ramps are slow compared with bulk elastic communication.
The 10-ms ramp of \run{0117} already spans approximately 33 shear-wave transit
times, and the 75-ms ramp spans approximately 250.  The peak loading speed is
only $2.3\times10^{-4}c_s$ in \run{0117} and
$3.1\times10^{-5}c_s$ in \run{0123}--\run{0126}.  Therefore the distinction
between ``fast'' and ``slow'' in this campaign is not whether the blocks can
elastically equilibrate.  It is whether the boundary is still moving during
the rupture, how much dynamic acceleration is imposed, and how much external
work is added after nucleation.

Lengthening the 2.45-mm ramp from 29 to 75 ms reduced the peak boundary speed
from 132.7 to 51.3 mm/s (a 61.3\% reduction) and reduced endpoint acceleration
from 14.38 to 2.15 m/s$^2$ (an 85.1\% reduction).  Nevertheless, reverse
rupture persisted from \run{0120} through \run{0125}.  This is strong evidence
that loading rate is not the root cause of the reverse front.  It is not a
strict one-factor experiment, however, because the leading-edge RSF profile
also changed in \run{0121}--\run{0125}.

The \run{0118} pilot illustrates the external-work issue quantitatively.  With
the 2.22-mm, 29-ms half cosine, loading-end rupture began at 21.208 ms, when
the imposed displacement was approximately 1.847 mm.  The boundary was not
stopped until 25.051 ms and 2.120 mm.  Thus approximately 0.272 mm of additional
boundary displacement was imposed after dynamic nucleation.  Even though that
ramp was slower than \run{0117}, the rupture was still externally assisted.

\subsection{Why a deliberately fast trigger is risky}

A faster displacement ramp can make the loading-end disturbance dominate all
other nuclei and may therefore produce a visually cleaner one-way front.  That
does not necessarily demonstrate a cleaner spontaneous rupture.  It also:
\begin{itemize}
  \item increases boundary acceleration and elastic-wave content;
  \item raises instantaneous external power $P=F_{\rm reaction}\dot{u}$;
  \item can carry the front through a marginal or otherwise arresting region;
  \item makes rupture speed and energy release depend on the artificial drive;
  \item weakens comparison with a slowly driven laboratory experiment.
\end{itemize}
Such a run is useful as a diagnostic ``forced-rupture'' control, but it should
not be the primary physical case unless the experiment itself contains a
comparably rapid actuator pulse.

\subsection{Recommended loading protocol}

The recommended strategy is neither indefinite slow loading nor a rapid kick.
It is a separated preparation-and-event protocol:
\begin{enumerate}
  \item Build the normal stress with the established 40-ms fully explicit
  history.
  \item Apply the shear displacement slowly enough to keep the prestress field
  quasi-static.  The existing 75-ms half cosine is conservative; a 29--50-ms
  ramp is also quasi-static by the transit-time criterion and may reduce cost.
  \item Detect a \emph{contiguous loading-end nucleus}, not one corner node and
  not a far-edge station.  A practical criterion is a 10--20-mm-long band
  outside the known 0--6-mm corner-slip zone with slip $\geq D_c$ and dynamic
  $|V|\geq500\ \mathrm{mm/s}$.
  \item Freeze the loading-face displacement immediately when that nucleus is
  established.  Propagation after this point is powered by stored elastic
  energy, so arrest or full rupture becomes a physically meaningful outcome.
  \item Report the post-nucleation external work, the imposed displacement at
  nucleation, kinetic/stored-energy ratio, nucleation coordinate, and any
  reverse-front onset time for every run.
\end{enumerate}

This protocol directly satisfies the original requirement that the actuator
must not continue adding appreciable energy during rupture.  It also avoids
using a high-speed trigger to conceal the leading-edge stress concentration.
If the front arrests after the boundary is frozen, the correct conclusion is
that the current prestress and RSF profile do not support self-sustaining full
rupture; the remedy should then target prestress, geometry, or a physically
justified loading-end nucleation feature rather than loading faster.

\subsection{Minimal controlled loading-rate test}

The campaign does not yet contain a clean one-parameter loading-rate sweep at
fixed friction and geometry.  After \run{0126} post-processing, the least
ambiguous follow-up is a coarse-mesh pilot using the \run{0126} geometry and
\run{0124} RSF profile with $D=2.45$ mm and ramp durations 29, 50, and 75 ms.
All three should use the same contiguous loading-end stop described above.
Compare:
\begin{equation}
  y_{\rm nuc},\quad u_{\rm nuc},\quad
  \frac{E_k}{E_{\rm stored}}\bigg|_{\rm nuc},\quad
  W_{\rm ext}(t>t_{\rm nuc}),\quad
  c_R(y),\quad t_{\rm reverse}-t_{\rm nuc}.
\end{equation}
If these quantities converge as ramp duration increases, the shortest
converged ramp is the efficient choice.  If only the 29-ms case gives a clean
front and it has substantially larger post-nucleation work or kinetic energy,
that front should be classified as dynamically forced rather than selected as
the physical production solution.

\section{Campaign conclusions}

\begin{enumerate}
  \item The 10-ns step, fully explicit 40-ms normal phase, and full-fault event
  definition are numerical/workflow corrections that should remain fixed.
  \item Slowing the ramp reduced dynamic boundary forcing but did not eliminate
  reverse rupture.  The leading-edge stress concentration is the more likely
  controlling mechanism.
  \item Terminal VS has some suppressive effect: complete removal in
  \run{0123} made reverse rupture worse.  Increasing VS strength, lowering
  local $f_0$, broadening the transition, and approaching VN did not eliminate
  the problem.
  \item \run{0126} is the first production test that changes the physical
  corner geometry while restoring a previously tested RSF profile.  Its
  pending post-processing is therefore more diagnostic than another compound
  friction-profile change.
  \item Slow prestress followed by fixed-displacement rupture is preferred to
  a rapid trigger.  A fast-trigger case may still be retained as a clearly
  labelled control.
\end{enumerate}

\end{document}
~~~~~

### B. normal-sweep.tex

Source: `/Users/b09501028/.codex/worktrees/rsf-loading-rate-sweep-0919/tatva/docs/normal-sweep.tex`
SHA-256: `786a76ba1c7d63ab16a5dc85cbad3de75042e3418bab2625b445f362bc2ea8fc`

~~~~~tex
% Record of the two normal-displacement dip sweeps, TS0208--TS0239.
% Case TOMLs are the source of truth; run status was read on 11 September 2026.
\documentclass[11pt]{article}

\usepackage[a4paper,margin=1.55cm]{geometry}
\usepackage{amsmath}
\usepackage{array}
\usepackage{booktabs}
\usepackage{longtable}
\usepackage{pdflscape}
\usepackage{siunitx}
\usepackage[table]{xcolor}
\usepackage[hidelinks]{hyperref}
\usepackage{microtype}

\sisetup{detect-all}
\newcolumntype{L}[1]{>{\raggedright\arraybackslash}p{#1}}
\newcolumntype{C}[1]{>{\centering\arraybackslash}p{#1}}
\newcommand{\run}[1]{\texttt{TS#1}}
\newcommand{\file}[1]{\path{#1}}

\title{PMMA Rate-and-State Normal-Displacement Dip Sweeps\\
\large Configuration and execution record for TS0208--TS0239}
\author{Internal simulation note}
\date{11 September 2026}

\begin{document}
\maketitle

\begin{abstract}
This note records the 32 normal-displacement dip cases \run{0208} through
\run{0239}.  The prescribed displacement on the moving block's normal-loading
face varies linearly along the fault while its endpoint mean remains equal to
the calibrated uniform displacement.  The first 16 cases cover endpoint
deviations from $-10\%$ to $+10\%$; the second 16 add both orientations between
$10\%$ and $20\%$ without repeating a case.  All other geometry, material,
rate-and-state friction, shear loading, time integration, and output settings
are held fixed.  Of the 32 simulations, 29 completed and three stopped because
of GPU out-of-memory errors.
\end{abstract}

\section{Definition of the sweep}

Let $y=0$ be the loading end, $y=L=500\ \mathrm{mm}$ the leading end, and
$u_0=0.6916209867\ \mathrm{mm}$ the uniform normal-displacement calibration for
approximately $16\ \mathrm{MPa}$.  Each case prescribes
\begin{equation}
  u_n(y)=u_0\left[m_{\rm load}
  +(m_{\rm lead}-m_{\rm load})\frac{y}{L}\right].
  \label{eq:normal-dip}
\end{equation}
Every pair satisfies
\begin{equation}
  \frac{m_{\rm load}+m_{\rm lead}}{2}=1,
\end{equation}
so the line-average prescribed displacement is $u_0$.  The sweep therefore
changes the normal-load gradient and its orientation without intentionally
changing the mean compression.  This statement concerns the prescribed
boundary displacement; elastic edge effects mean that the resulting fault
normal stress need not be exactly linear or have an exactly uniform mean.

The two deterministic generators are
\begin{quote}\small
\file{scripts/generate_ts0163_normal_dip_sweep_cases.py},\\
\file{scripts/generate_ts0163_normal_dip20_outer_sweep_cases.py}.
\end{quote}
They use \file{cases/rsf_0163_leading_interp_04.toml} as the common source
case and explicitly remove its leading-edge chamfer.

\section{Parameters held fixed}

\begin{table}[htbp]
  \centering
  \footnotesize
  \caption{Configuration shared by all 32 normal-dip cases.}
  \label{tab:fixed}
  \begin{tabular}{@{}L{5.0cm}L{5.3cm}L{4.0cm}@{}}
    \toprule
    Quantity & Value & Interpretation \\
    \midrule
    Moving block & $200\times500\ \mathrm{mm^2}$ & Full rectangle; no chamfer \\
    Stationary block & $145\times550\ \mathrm{mm^2}$ & Plane-strain two-block geometry \\
    Material & $E=7662\ \mathrm{MPa}$, $\nu=0.2$, $\rho=1.148\times10^{-9}\ \mathrm{tonne/mm^3}$ & PMMA model \\
    Normal loading & Displacement control; $u_0=0.6916209867\ \mathrm{mm}$ & 40 ms phase, 20 ms linear ramp \\
    Shear loading & $0\rightarrow2.45\ \mathrm{mm}$, half cosine & 75 ms phase and 75 ms ramp; no hold \\
    Peak shear speed & $\pi(2.45)/(2\times0.075)=51.31\ \mathrm{mm/s}$ & Same loading rate in every case \\
    Quasi-static shear fraction & 0 & Fully explicit shear loading \\
    Element and mesh & Q4, $h=0.50\ \mathrm{mm}$ & Full rectangular contact \\
    Time integration & $\Delta t=10\ \mathrm{ns}$, CFL $=0.35$, contact factor $=0.50$ & \texttt{float32}; batch size 65,536 \\
    Rupture stop & Slip $\geq D_c$, $|V|\geq500\ \mathrm{mm/s}$, 100\% coverage & Active interval $y=0.5$--499 mm \\
    RSF loading/middle & $a=0.005$, $b=0.0258194007$ & Identical VW law; no loading-end VN zone \\
    RSF leading & $f_0=0.8$, $a=0.0067142857$, $b=0.005$ & 30 mm leading zone; $a-b>0$ \\
    State distance & $D_c=3.7650493\times10^{-4}\ \mathrm{mm}$ & Shared by all three RSF zones \\
    RSF transitions & Loading 50 mm; leading 100 mm & Half-cosine spatial interpolation \\
    Output targets & Bulk: 2 normal + 5,200 shear; interface: 100 normal + 50,000 shear & LZF; 0.10 TB limit per case \\
    \bottomrule
  \end{tabular}
\end{table}

The loading face is locked in shear during the normal phase.  Tangential
contact remains active, and no normal-relaxation or quasi-static damping stage
is used.  Consequently, changes across the sweep can be attributed to the
normal-displacement profile, subject to numerical failure or stochastic
hardware effects.

\section{Case matrix and execution status}

Table~\ref{tab:cases} lists the exact endpoint multipliers.  ``Complete'' and
``GPU OOM'' are taken from the F1 copies of each run's \file{status.json} on
11 September 2026.  A GPU OOM is an execution failure, not a physical outcome
of that parameter value.

\begin{landscape}
\footnotesize
\renewcommand{\arraystretch}{0.94}
\begin{longtable}{@{}C{1.5cm}C{1.4cm}C{1.8cm}C{1.8cm}C{2.1cm}L{6.5cm}@{}}
  \caption{Normal-displacement dip sweep.  Multipliers act on
  $u_0=0.6916209867\ \mathrm{mm}$.}
  \label{tab:cases}\\
  \toprule
  Run & Case & $m_{\rm load}$ & $m_{\rm lead}$ & Endpoint dip & Status \\
  \midrule
  \endfirsthead
  \toprule
  Run & Case & $m_{\rm load}$ & $m_{\rm lead}$ & Endpoint dip & Status \\
  \midrule
  \endhead
  \bottomrule
  \endfoot
  \run{0208} & 01/16 & 0.900000 & 1.100000 & $-10.000\%\rightarrow+10.000\%$ & Complete \\
  \run{0209} & 02/16 & 0.913333 & 1.086667 & $-8.667\%\rightarrow+8.667\%$ & Complete \\
  \run{0210} & 03/16 & 0.926667 & 1.073333 & $-7.333\%\rightarrow+7.333\%$ & Complete \\
  \run{0211} & 04/16 & 0.940000 & 1.060000 & $-6.000\%\rightarrow+6.000\%$ & Complete \\
  \run{0212} & 05/16 & 0.953333 & 1.046667 & $-4.667\%\rightarrow+4.667\%$ & Complete \\
  \run{0213} & 06/16 & 0.966667 & 1.033333 & $-3.333\%\rightarrow+3.333\%$ & Complete \\
  \run{0214} & 07/16 & 0.980000 & 1.020000 & $-2.000\%\rightarrow+2.000\%$ & Complete \\
  \run{0215} & 08/16 & 0.993333 & 1.006667 & $-0.667\%\rightarrow+0.667\%$ & Complete \\
  \run{0216} & 09/16 & 1.006667 & 0.993333 & $+0.667\%\rightarrow-0.667\%$ & Complete \\
  \run{0217} & 10/16 & 1.020000 & 0.980000 & $+2.000\%\rightarrow-2.000\%$ & Complete \\
  \run{0218} & 11/16 & 1.033333 & 0.966667 & $+3.333\%\rightarrow-3.333\%$ & Complete \\
  \run{0219} & 12/16 & 1.046667 & 0.953333 & $+4.667\%\rightarrow-4.667\%$ & Complete \\
  \run{0220} & 13/16 & 1.060000 & 0.940000 & $+6.000\%\rightarrow-6.000\%$ & Complete \\
  \run{0221} & 14/16 & 1.073333 & 0.926667 & $+7.333\%\rightarrow-7.333\%$ & Complete \\
  \run{0222} & 15/16 & 1.086667 & 0.913333 & $+8.667\%\rightarrow-8.667\%$ & Complete \\
  \run{0223} & 16/16 & 1.100000 & 0.900000 & $+10.000\%\rightarrow-10.000\%$ & Complete \\
  \midrule
  \run{0224} & 01/16 & 0.800000 & 1.200000 & $-20.000\%\rightarrow+20.000\%$ & Complete \\
  \run{0225} & 02/16 & 0.812500 & 1.187500 & $-18.750\%\rightarrow+18.750\%$ & Complete \\
  \run{0226} & 03/16 & 0.825000 & 1.175000 & $-17.500\%\rightarrow+17.500\%$ & Complete \\
  \run{0227} & 04/16 & 0.837500 & 1.162500 & $-16.250\%\rightarrow+16.250\%$ & Complete \\
  \run{0228} & 05/16 & 0.850000 & 1.150000 & $-15.000\%\rightarrow+15.000\%$ & GPU OOM before the shear history completed \\
  \run{0229} & 06/16 & 0.862500 & 1.137500 & $-13.750\%\rightarrow+13.750\%$ & GPU OOM before the shear history completed \\
  \run{0230} & 07/16 & 0.875000 & 1.125000 & $-12.500\%\rightarrow+12.500\%$ & Complete \\
  \run{0231} & 08/16 & 0.887500 & 1.112500 & $-11.250\%\rightarrow+11.250\%$ & Complete \\
  \run{0232} & 09/16 & 1.112500 & 0.887500 & $+11.250\%\rightarrow-11.250\%$ & GPU OOM before the shear history completed \\
  \run{0233} & 10/16 & 1.125000 & 0.875000 & $+12.500\%\rightarrow-12.500\%$ & Complete \\
  \run{0234} & 11/16 & 1.137500 & 0.862500 & $+13.750\%\rightarrow-13.750\%$ & Complete \\
  \run{0235} & 12/16 & 1.150000 & 0.850000 & $+15.000\%\rightarrow-15.000\%$ & Complete \\
  \run{0236} & 13/16 & 1.162500 & 0.837500 & $+16.250\%\rightarrow-16.250\%$ & Complete \\
  \run{0237} & 14/16 & 1.175000 & 0.825000 & $+17.500\%\rightarrow-17.500\%$ & Complete \\
  \run{0238} & 15/16 & 1.187500 & 0.812500 & $+18.750\%\rightarrow-18.750\%$ & Complete \\
  \run{0239} & 16/16 & 1.200000 & 0.800000 & $+20.000\%\rightarrow-20.000\%$ & Complete \\
\end{longtable}
\end{landscape}

\section{Data and analysis products}

Each run's standard static figures are stored in \file{runs/TSxxxx/Plot} and
tabular analysis products in \file{runs/TSxxxx/stats}.  The normal-loading
diagnostic added for this campaign is
\begin{quote}\small
\file{Plot/normal_phase_end_normal_stress_profiles.pdf},\\
\file{stats/normal_phase_end_normal_stress_profiles.csv},\\
\file{stats/normal_phase_end_normal_stress_profiles.json}.
\end{quote}
It samples compressive-positive $-\sigma_{xx}$ at the last normal-phase bulk
frame, both in the first moving-block element layer adjacent to the loading
boundary and 5 mm from the fault on the moving side.  For the $0.5\ \mathrm{mm}$
mesh, the actual element-center coordinates are $x=0.25\ \mathrm{mm}$ and the
average of $x=194.75$ and $195.25\ \mathrm{mm}$, respectively.  The three OOM
runs retained their normal-phase frames, so this normal-loading diagnostic is
valid even though their shear-dependent figures are incomplete.

At the time of the status audit, the F1 checkout retained status and plot
directories for all 32 cases, but the bulk HDF5 files for \run{0208}--\run{0223}
were no longer present under their standard run paths.  Reconstructing any new
bulk-field diagnostic for those 16 cases requires restoring their original
\file{data/simulation.h5} files.

\end{document}
~~~~~

### B. HPC_ARCHIVE_MANIFEST.md

Source: `/Volumes/Gauss-T7/SCEC-Code-Validation/tatva-simulation/HPC_ARCHIVE_MANIFEST.md`
SHA-256: `daf73a9440fe4fd11c6f16418e9b9b21af6017c666e731cdc0f48b43b51d31bb`

~~~~~markdown
# HPC job archive

Archive date: 2026-08-11

The archive is organized by numerical outcome rather than Slurm exit status. Files
are moved, not deleted. The active dynamic parity job is intentionally excluded.

| Job | Slurm state | Category | Notes |
| --- | --- | --- | --- |
| 1014419 | CANCELLED | `archive/jobs/cancelled` | Original 100 m serial allocation |
| 1014937 | CANCELLED | `archive/jobs/cancelled` | 100 m batch-size trial |
| 1014939 | CANCELLED | `archive/jobs/cancelled` | 100 m batch-size trial |
| 1015561 | CANCELLED | `archive/jobs/cancelled` | Initial MPI smoke attempt |
| 1015572 | COMPLETED | `archive/jobs/completed-tests` | MPI smoke test |
| 1015576 | COMPLETED | `archive/jobs/completed-tests` | 200 m MPI scaling and short parity test |
| 1015593 | FAILED | `archive/jobs/failed` | First 52-rank pilot, MPI exit 85 |
| 1015596 | COMPLETED | `archive/jobs/completed-tests` | Corrected 52-rank pilot |
| 1015602 | COMPLETED but invalid | `archive/jobs/invalid` | 100 m / 15 s run used an incorrect symmetry-plane normal gap |

Job 1015602 is not a valid TPV101 result. Its MPI solver doubled all three
interface displacement components. This introduced nonzero normal gap and up to
22.6778 MPa of artificial normal-stress variation, whereas TPV101 prescribes a
constant 120 MPa. Its dump and checkpoints are retained under
`output/archive/invalid/job-1015602_tpv101_100m_15s_mpi52` for diagnosis only.

The corrected production script writes to
`output/tpv101_100m_15s_mpi56_normalgapfix`, so it cannot resume the invalid
checkpoint accidentally.
~~~~~

### B. HPC_RUNBOOK.md

Source: `/Volumes/Gauss-T7/SCEC-Code-Validation/tatva-simulation/HPC_RUNBOOK.md`
SHA-256: `823139476252f7362643fe4c4a4c13ccdf43543f1397e002391eada9f4faea10`

~~~~~markdown
# TPV101 100 m / 15 s HPC Runbook

## Paths and resources

- Tatva source: `/work1/gauss112/tatva-v0.11.4-mpi`
- Validation root:
  `/work1/gauss112/SCEC-Code-Verification/SCEC-Code-Validation/tatva-simulation`
- Submission script: `/work1/gauss112/SCEC-Code-Verification/SCEC-Run.slurm`
- Resources: one `hm112` node, 56 MPI ranks, one physical core/rank, 320 GB RAM, 95.5 h
- Simulation: TPV101, 100 m mesh, 15 s, 0.005 s SCEC output interval
- Tatva operator batch size: 32,768 elements
- Restart: atomic checkpoint every 0.5 s of simulated time
- References: UGUCA (`ke`) and SPECFEM3D (`kaneko`), both at 100 m

The solver partitions the Hex8 mesh along strike and uses Tatva v0.11.4
`ExchangePlan` point-to-point ghost exchange. Slurm places 28 single-threaded
ranks on each NUMA socket; do not enable rank-local JAX or BLAS threading. The
200 m strong-scaling check reduced steady output time from 80.9 s at one rank to
12.2 s at 16 ranks while matching every diagnostic array to a maximum absolute
difference of about `3e-29`. A 52-rank 100 m pilot must pass before the full run.

The first completed 100 m MPI result (job 1015602) is archived as invalid because
its symmetry path introduced a nonzero normal gap. The corrected solver fixes the
normal jump to zero, and the validator requires a constant 120 MPa station normal
stress before comparison products are accepted.

## One-time environment setup

```bash
module load tools/miniconda3
conda activate tatva-mpi
python -m pip install -e '/work1/gauss112/tatva-v0.11.4-mpi[dev,mpi]'
```

## Pre-submit verification

```bash
cd /work1/gauss112/SCEC-Code-Verification/SCEC-Code-Validation/tatva-simulation
python -m pytest -q test_tpv101.py test_tpv101_mpi.py \
  /work1/gauss112/tatva-v0.11.4-mpi/tests/test_friction.py
mpirun --bind-to core --map-by ppr:28:package -np 56 \
  python tpv101_mpi.py --preset hpc-100m --duration 15 \
  --operator-batch-size 32768 --dry-run
```

The dry run must report a 100 m mesh, 49,501,773 displacement DOFs,
16,224,000 Hex8 elements, and symmetry reduction enabled.

## Submit and monitor

```bash
cd /work1/gauss112/SCEC-Code-Verification
JOB_ID=$(sbatch --parsable SCEC-Run.slurm)
echo "$JOB_ID"
squeue -j "$JOB_ID" -o '%.18i %.12P %.24j %.8T %.10M %.10l %.6D %R'
tail -f "slurm-${JOB_ID}.out"
```

After the job starts, inspect allocation and memory without interrupting it:

```bash
sstat -j "${JOB_ID}.batch" --format=JobID,AveCPU,AveRSS,MaxRSS
scontrol show job "$JOB_ID"
```

After completion:

```bash
sacct -j "$JOB_ID" --format=JobID,State,Elapsed,AllocCPUS,ReqMem,MaxRSS,ExitCode
cat SCEC-Code-Validation/tatva-simulation/output/\
tpv101_100m_15s_mpi56_normalgapfix_status.json
```

## Restart after timeout or interruption

Do not delete the checkpoint manifest or any rank file named
`tpv101_100m_15s_mpi56_normalgapfix_checkpoint.json.rankNNNN.npz`. Submit the
same script again:

```bash
cd /work1/gauss112/SCEC-Code-Verification
sbatch SCEC-Run.slurm
```

The script detects `tpv101_100m_15s_mpi56_normalgapfix_checkpoint.json` and adds
`--resume`.
It rejects a checkpoint whose complete simulation configuration or MPI rank
count differs from the current run.

## Completion products

- SCEC station histories and rupture contour:
  `output/tpv101_100m_15s_mpi56_normalgapfix/`
- Format and physical-invariant validation:
  `output/tpv101_100m_15s_mpi56_normalgapfix/validation_report.json`
- UGUCA metrics:
  `output/tpv101_100m_15s_mpi56_normalgapfix/uguca_reference_comparison.json`
- SPECFEM3D metrics:
  `output/tpv101_100m_15s_mpi56_normalgapfix/specfem3d_reference_comparison.json`
- Comparison figures:
  `Plot/tpv101_validation_uguca_specfem3d_100m_15s_mpi56_normalgapfix/`
- Job status: `output/tpv101_100m_15s_mpi56_normalgapfix_status.json`
- Archived invalid result and checkpoints:
  `output/archive/invalid/job-1015602_tpv101_100m_15s_mpi52/`
~~~~~

### B. README.md

Source: `/Volumes/Gauss-T7/SCEC-Code-Validation/tatva-simulation/README.md`
SHA-256: `d143c77bc8cb176fb9fc8e3efff82f2619f863bdf3faadec16e422eeddc0ded9`

~~~~~markdown
# Tatva SCEC TPV101 Rate-and-State Validation

這個目錄以 Tatva 的 3D `Hexahedron8` 有限元素 operator 實作 SCEC TPV101：
whole-space、regularized rate-and-state friction 與 Dieterich ageing law。它與原本
Velocity-weakening 專案使用的 linear slip-weakening law 是獨立的驗證案例。

目前的分層驗證結果與定量收斂限制整理在 [VALIDATION.md](VALIDATION.md)。

## 已實作的規格

- SCEC regularized RSF：
  `tau = a sigma asinh[V/(2 V0) exp((f0 + b ln(V0 theta/L))/a)]`。
- Ageing law：`theta_dot = 1 - V theta/L`，每個固定速度步採解析更新以保持
  `theta > 0`。
- 使用 TPV101 Equation (6) 反算空間變化的初始 `theta`，使全 fault 在
  `V=1e-12 m/s` 時精確對應 `tau=75 MPa`、`sigma=120 MPa`。
- `a(x,y)`、3 km 平滑 transition、25 MPa/3 km/1 s 平滑成核載入，以及
  `V > 1 mm/s` 的 rupture arrival 定義。
- Fault 兩側是分離的 3D Hex8 domains；接觸摩擦以局部隱式解求速度與 RSF
  強度的一致解，避免低速 direct-effect stiffness 造成顯式數值爆炸。
- 計算採初始應力的 increment formulation。有限計算域外緣使用 axis-aligned
  Lysmer dashpots 近似 whole-space 的非反射邊界。

## 執行

先做快速方程、格式及短時間動力測試：

```bash
cd /Volumes/Gauss-T7/SCEC-Code-Validation/tatva-simulation
conda run -n tatva pytest -q test_tpv101.py
conda run -n tatva python tpv101.py \
  --preset smoke \
  --output-dir output/tpv101_smoke_implicit
conda run -n tatva python validate_scec_dump.py \
  output/tpv101_smoke_implicit --allow-partial
```

產生 12 秒、1 km 的 coarse comparison dump：

```bash
conda run -n tatva python tpv101.py \
  --preset coarse \
  --output-dir output/tpv101_coarse_1km
conda run -n tatva python validate_scec_dump.py output/tpv101_coarse_1km
```

執行與 1 km、500 m checkpoint 相同範圍與時長的 200 m 案例：

```bash
conda run --no-capture-output -n tatva python tpv101.py \
  --preset hpc-200m --duration 2 \
  --output-dir output/tpv101_200m_2s
```

`hpc-200m` 使用 TPV101 對 `z=0` 的精確鏡像對稱，只配置一側 Tatva Hex8
domain；fault 的切向 slip 與 slip rate 是該側值的兩倍。1 km regression
顯示主要 station fields 與 rupture arrival 和完整雙側模型逐值相同。這項
降階把 200 m 案例縮成 2,028,000 elements、6,292,188 displacement DOF，
不改 constitutive law 或 Tatva operator。

長時間 fine-mesh 驗證可使用原子 checkpoint；中斷後以相同 command 加上
`--resume` 繼續：

```bash
conda run --no-capture-output -n tatva python tpv101.py \
  --preset hpc-160m --duration 15 \
  --checkpoint-path output/tpv101_160m_15s_checkpoint.npz \
  --checkpoint-interval 0.5 \
  --output-dir output/tpv101_160m_15s
```

下載 SCEC 公開區的 UGUCA 與 SPECFEM3D submissions、SCEC 網站產生的原始
GIF 圖，並做逐 station 與 rupture-time 比較。CVWS `User: ke` 的官方身分是
`Chun-Yu Ke - Spectral Boundary Integral - uguca`；`User: kaneko` 是
`SPECFEM3D (Kaneko, Lapusta, Ampuero)`：

```bash
conda run -n tatva python fetch_scec_reference.py --user ke
conda run -n tatva python fetch_scec_reference.py --user kaneko
conda run -n tatva python fetch_scec_site_plots.py --user all
conda run -n tatva python compare_scec_reference.py \
  output/tpv101_200m_2s reference/ke_100m \
  --output output/tpv101_200m_2s/uguca_reference_comparison.json
conda run -n tatva python compare_scec_reference.py \
  output/tpv101_200m_2s reference/kaneko_100m \
  --output output/tpv101_200m_2s/specfem3d_reference_comparison.json
```

`fetch_scec_reference.py --help` 列出的其他公開 submission 也能用相同流程下載。
比較報告寫入 candidate 目錄的 `reference_comparison.json`。

以 UGUCA 與 SPECFEM3D 為 references，重畫全部八個 station 變數、rupture
contours、station normalized-RMS heatmap 與 rupture-time 差異統計：

```bash
conda run -n tatva python plot_tpv101_validation.py \
  --reference-user ke \
  --reference-user kaneko \
  --output-dir Plot/tpv101_validation_uguca_specfem3d \
  --candidate 'Tatva 1 km=output/tpv101_coarse_1km_2s' \
  --candidate 'Tatva 500 m=output/tpv101_500m_2s' \
  --candidate 'Tatva 200 m=output/tpv101_200m_2s'
```

圖存於指定的 `Plot/` 目錄，PNG 與 PDF 內容相同；逐 station、彙總統計與
contour 數值比較另存於其 `stats/`。`station_normalized_rms_difference` 顯示
四個主要 waveform fields 的逐站差異，`rupture_time_difference_statistics`
顯示局部 arrival 與 fault-wide contour RMS、bias、maximum difference。移除
所有 `--reference-user` 可重畫六組公開解。各公開解由 CVWS 直接產生的 GIF
原圖則保留在 `reference/<user>_100m/site_plots/`。

查看 HPC preset 的規模而不配置 mesh：

```bash
conda run -n tatva python tpv101.py --preset hpc-500m --dry-run
conda run -n tatva python tpv101.py --preset hpc-200m --dry-run
conda run -n tatva python tpv101.py --preset hpc-150m --dry-run
conda run -n tatva python tpv101.py --preset hpc-160m --dry-run
conda run -n tatva python tpv101.py --preset hpc-100m --dry-run
```

可用 `--mesh-size`、`--z-extent`、`--duration`、`--output-dt` 和
`--operator-batch-size` 覆寫 preset。

## SCEC Dump

每個 output 目錄包含：

- 九個 `faultst*.txt`：`t h-slip h-slip-rate h-shear-stress v-slip
  v-slip-rate v-shear-stress n-stress log-theta`，單位與正負號依 SCEC 規格。
- `tpv101_rupture_time.txt`：欄位 `j k t`；未破裂節點為 `1.0E+09`。
- `validation_report.json`：獨立格式與初始條件檢查結果。
- `summary.json`：網格、時間步、邊界近似與輸出路徑。
- `tpv101_internal_diagnostics.npz`：供本地診斷，不需要上傳 SCEC。

## 驗證層級與限制

`smoke` 只驗證方程、積分穩定性與輸出，不能解析 3 km 成核區。
`coarse` 可用來檢查完整 12 秒的 rupture 行為，但 1 km 網格仍不是收斂解。
定量比較其他 code 前，至少應比較 1 km、500 m 與更細網格，並增加
`z_extent` 檢查人工邊界的影響。

對稱降階後，100 m preset 仍約有 4,950 萬自由度與 1,622 萬個 Hex8 elements；
24 GB 工作站的首次輸出測試已產生約 15.4 GiB swap，因此必須留給 HPC。實際
158.537 m preset 約有 1,243 萬自由度與 403 萬 elements，通過五輸出、零
swapout 的本機壓力測試，供完整 15 s 中間驗證使用。Tatva 尚未提供原生
PML/MPI domain decomposition，因此目前 whole-space 使用有限域加 Lysmer
dashpots；這項近似必須與網格收斂結果一起揭露，不能把較粗 dump 當成 SCEC
reference-quality 解。
~~~~~

### B. TPV101_TPV102_EXPANDED_DOMAIN_DIMENSIONS.md

Source: `/Volumes/Gauss-T7/SCEC-Code-Validation/tatva-simulation/TPV101_TPV102_EXPANDED_DOMAIN_DIMENSIONS.md`
SHA-256: `b7f560a83d511f8794604ef76447702d9cd841d16f2d4b5ce4b554d4a482f554`

~~~~~markdown
# TPV101 and TPV102 expanded-domain dimensions

This document records the exact geometry used by the 100 m, 15 s expanded-domain
Tatva runs submitted on 2026-08-14:

- TPV101: Slurm job `260896`, run name
  `tpv101_100m_15s_xy_expanded_gpu1_h200`
- TPV102: Slurm job `260897`, run name
  `tpv102_100m_15s_xy_expanded_gpu1_h200`

The local and NANO4 copies of `tpv101.py`, `tpv102.py`, the two base GPU Slurm
scripts, and the two expanded-domain Slurm scripts had identical SHA-256 hashes
when this document was prepared.

## Coordinate convention and symmetry

| Coordinate | Meaning |
| --- | --- |
| `x` | Along strike on the fault |
| `y` | Down-dip/depth coordinate on the fault |
| `z` | Fault-normal coordinate |

The fault is the plane `z = 0`. Both runs use fault-symmetry reduction and
explicitly mesh only the `z >= 0` block. Therefore, the listed computational
domain is the represented half-domain. The equivalent full physical domain is
obtained by reflecting it across `z = 0`.

TPV101 is a finite full-space problem in `y`: both `y` boundaries are absorbing.
TPV102 is a half-space problem: `y = 0` is a traction-free surface and is not an
absorbing boundary.

## Overall computational domains

All lengths in this section are kilometres.

| Quantity | TPV101 expanded | TPV102 expanded |
| --- | ---: | ---: |
| `x` extent | `[-30, 30]` | `[-30, 30]` |
| `y` extent | `[-16, 30]` | `[0, 32]` |
| Meshed `z` extent | `[0, 8]` | `[0, 12]` |
| Half-domain size | `60 x 46 x 8` | `60 x 32 x 12` |
| Equivalent full size | `60 x 46 x 16` | `60 x 32 x 24` |
| Meshed half-domain volume | `22,080 km^3` | `23,040 km^3` |
| Fault-plane size | `60 x 46` | `60 x 32` |
| Fault-plane area | `2,760 km^2` | `1,920 km^2` |

The expanded scripts change only the in-plane `x` and `y` extents. The
fault-normal `z` extents remain those of the validated `hpc-100m` presets.

### Difference from the original 100 m domains

| Quantity | TPV101 original | TPV101 expanded | TPV102 original | TPV102 expanded |
| --- | ---: | ---: | ---: | ---: |
| Domain size, represented half | `52 x 39 x 8 km` | `60 x 46 x 8 km` | `52 x 27 x 12 km` | `60 x 32 x 12 km` |
| `x` extent | `[-26, 26] km` | `[-30, 30] km` | `[-26, 26] km` | `[-30, 30] km` |
| `y` extent | `[-12, 27] km` | `[-16, 30] km` | `[0, 27] km` | `[0, 32] km` |
| Meshed half-domain volume | `16,224 km^3` | `22,080 km^3` | `16,848 km^3` | `23,040 km^3` |

## Mesh and problem size

Both cases use uniform `100 m` Hexahedron8 elements.

| Quantity | TPV101 expanded | TPV102 expanded |
| --- | ---: | ---: |
| Cells in `x` | 600 | 600 |
| Cells in `y` | 460 | 320 |
| Cells in represented `z` half | 80 | 120 |
| Elements | 22,080,000 | 23,040,000 |
| Nodes | 22,441,941 | 23,343,441 |
| Displacement DOFs | 67,325,823 | 70,030,323 |
| Fault nodes | 277,061 | 192,921 |
| Duration | 15 s | 15 s |
| Output interval | 0.005 s | 0.005 s |
| Internal time step | 0.000555556 s | 0.000555556 s |
| Outputs | 3,001 | 3,001 |

## RSF regions on the fault

Rate-and-state friction is evaluated on the entire meshed fault plane. The
finite rectangle below is specifically the velocity-weakening core, not the
only part of the fault where RSF is active.

The spatial profile is centred at `(x, y) = (0, 7.5 km)`.

| Region/property | TPV101 | TPV102 |
| --- | ---: | ---: |
| Velocity-weakening core | `x = [-15, 15] km`, `y = [0, 15] km` | Same |
| Core size | `30 x 15 km` | `30 x 15 km` |
| Core area | `450 km^2` | `450 km^2` |
| Transition width | 3 km on each available side | 3 km on each available side |
| Non-fully-strengthening envelope | `x = (-18, 18) km`, `y = (-3, 18) km` | `x = (-18, 18) km`, `y = [0, 18) km` inside the half-space |
| Fully velocity-strengthening region | Outside the transition envelope | Outside the in-domain transition envelope |

For TPV102, the nominal lower `y` transition from `-3` to `0 km` lies outside
the half-space. The velocity-weakening core therefore reaches the free-surface
edge at `y = 0`; only the upper `y = 15` to `18 km` transition is represented.

### Friction values

| Property | Value |
| --- | ---: |
| Core direct effect `a` | 0.008 |
| State effect `b` | 0.012 |
| Core `a - b` | -0.004, velocity weakening |
| Far-field direct effect `a` | 0.016 |
| Far-field `a - b` | +0.004, velocity strengthening |
| Characteristic slip `D_c` | 0.02 m |
| Reference friction | 0.6 |
| Reference velocity | `1e-6 m/s` |
| Initial normal stress | 120 MPa |
| Initial shear stress | 75 MPa |

The 3 km transition is a smooth boxcar profile. At transition corners the
one-dimensional `x` and `y` weights are multiplied, so the profile is smooth
rather than a piecewise rectangular step.

### Nucleation region

Both cases use the same circular nucleation perturbation:

- Centre: `(x, y) = (0, 7.5 km)`
- Radius: `3 km` (diameter `6 km`)
- Maximum shear-stress perturbation: `25 MPa`
- Temporal ramp time: `1 s`

## Absorbing boundaries and dimensions

There is no finite-thickness PML or sponge volume in these runs. Absorption is
implemented by zero-thickness, axis-aligned Lysmer dashpots on the outer mesh
surfaces. Consequently, an "absorbing-region thickness" is not defined.

For each absorbing face, the normal velocity component uses `rho * c_p * A`
and the two tangential components use `rho * c_s * A`. Contributions are added
at edges and corners. The fault plane `z = 0` never receives an absorbing
dashpot.

### TPV101 absorbing faces

| Face | Surface extent | Face size |
| --- | --- | ---: |
| `x = -30 km` | `y = [-16, 30]`, `z = [0, 8] km` | `46 x 8 km` |
| `x = +30 km` | `y = [-16, 30]`, `z = [0, 8] km` | `46 x 8 km` |
| `y = -16 km` | `x = [-30, 30]`, `z = [0, 8] km` | `60 x 8 km` |
| `y = +30 km` | `x = [-30, 30]`, `z = [0, 8] km` | `60 x 8 km` |
| `z = +8 km` | `x = [-30, 30]`, `y = [-16, 30] km` | `60 x 46 km` |

Distances from the outer edge of the RSF transition envelope to an absorbing
boundary are `12 km` in both `x` directions, `13 km` toward `y = -16 km`,
`12 km` toward `y = +30 km`, and `8 km` in the fault-normal direction.

### TPV102 absorbing and free surfaces

| Face | Type | Surface extent | Face size |
| --- | --- | --- | ---: |
| `x = -30 km` | Lysmer absorbing | `y = [0, 32]`, `z = [0, 12] km` | `32 x 12 km` |
| `x = +30 km` | Lysmer absorbing | `y = [0, 32]`, `z = [0, 12] km` | `32 x 12 km` |
| `y = +32 km` | Lysmer absorbing | `x = [-30, 30]`, `z = [0, 12] km` | `60 x 12 km` |
| `z = +12 km` | Lysmer absorbing | `x = [-30, 30]`, `y = [0, 32] km` | `60 x 32 km` |
| `y = 0 km` | Traction-free, not absorbing | `x = [-30, 30]`, `z = [0, 12] km` | `60 x 12 km` |

Distances from the outer edge of the represented RSF transition envelope to an
absorbing boundary are `12 km` in both `x` directions, `14 km` toward
`y = +32 km`, and `12 km` in the fault-normal direction. There is no lower `y`
absorbing buffer because `y = 0` is the physical free surface.

## Source files

The dimensions above are defined by:

- `tpv101.py`: base geometry, RSF profile, mesh, and Lysmer dashpots
- `tpv102.py`: TPV102 free-surface and fault-normal extent overrides
- `Tatva-TPV101-GPU-100m-15s-expanded.slurm`: TPV101 expanded `x/y` overrides
- `Tatva-TPV102-GPU-100m-15s-expanded.slurm`: TPV102 expanded `x/y` overrides
- `Tatva-TPV101-GPU-100m-15s.slurm` and
  `Tatva-TPV102-GPU-100m-15s.slurm`: common 100 m, 15 s launch settings
~~~~~

### B. TPV101_TPV102_GRADED_LARGE_DOMAIN.md

Source: `/Volumes/Gauss-T7/SCEC-Code-Validation/tatva-simulation/TPV101_TPV102_GRADED_LARGE_DOMAIN.md`
SHA-256: `30ec9d1f8fd8a4bed5f2a83a95243fb8fd01e8837569cc0dfba1b98257b49e79`

~~~~~markdown
# TPV101/TPV102 graded large-domain runs

These runs test whether the late horizontal-shear-stress mismatch is caused by
reflections from the finite Tatva domain. They retain the validated 100 m mesh
around the RSF fault and all requested stations, then grade smoothly toward a
larger outer boundary.

## Shared mesh rules

- Minimum cell size: 100 m
- Maximum cell size: 750 m
- Maximum adjacent-cell growth ratio: 1.05
- Element: conforming Tatva `Hexahedron8`; there are no hanging nodes
- Time step: based on the unchanged 100 m minimum cell and local contact
  mass/area ratio
- Outer boundary: axis-aligned Lysmer dashpots
- Duration: 15 s
- GPU allocation: one NVIDIA H200, with an 8 hour Slurm limit

The full RSF transition envelope remains in the 100 m region. TPV102 also
retains 100 m cells through z=12 km so all free-surface stations remain in the
fine mesh.

## TPV101

| Quantity | Value |
|---|---:|
| Domain x | -50 to 50 km |
| Domain y | -35 to 50 km |
| Positive-z half-domain | 0 to 30 km |
| 100 m x interval | -18 to 18 km |
| 100 m y interval | -3 to 18 km |
| 100 m z interval | 0 to 8 km |
| Cells (x, y, z) | 494, 344, 134 |
| Elements | 22,771,424 |
| Degrees of freedom | 69,163,875 |

The nearest outer boundary is 32 km from the RSF transition envelope in x and
y. A reflected shear wave therefore needs about 18.5 s for a round trip. The
z-boundary round trip is about 17.3 s. Both exceed the 15 s validation window.

The preceding uniform-expanded run used 22,080,000 elements and took 5:13:10.
Element-count scaling predicts about 5:23 for the simulation, leaving more than
two hours for compilation, validation, comparison, and plotting.

## TPV102

| Quantity | Value |
|---|---:|
| Domain x | -50 to 50 km |
| Domain y | 0 to 50 km |
| Positive-z half-domain | 0 to 30 km |
| 100 m x interval | -18 to 18 km |
| 100 m y interval | 0 to 18 km |
| 100 m z interval | 0 to 12 km |
| Cells (x, y, z) | 494, 247, 168 |
| Elements | 20,499,024 |
| Degrees of freedom | 62,239,320 |

The x and upper-y shear-wave round trips are about 18.5 s, and the z-boundary
round trip is about 17.3 s. The physical free surface at y=0 is unchanged.

The preceding uniform-expanded run used 23,040,000 elements and took 5:28:13.
Element-count scaling predicts about 4:52 for the new simulation.

## Reproduction

Submit the following scripts from the NANO4 project directory:

```bash
sbatch Tatva-TPV101-GPU-100m-15s-graded-large.slurm
sbatch Tatva-TPV102-GPU-100m-15s-graded-large.slurm
```

Each script compares its output against UGUCA, SPECFEM3D, and the corresponding
uniform-expanded Tatva result. Checkpoints are written every 0.5 simulation
seconds and are resumed automatically when the same run is resubmitted.
~~~~~

### B. VALIDATION.md

Source: `/Volumes/Gauss-T7/SCEC-Code-Validation/tatva-simulation/VALIDATION.md`
SHA-256: `c57dfbd1888884b10d17505c7799d05c94c16ea6b3e030b77c72a0fe267d3f7a`

~~~~~markdown
# TPV101 Validation Status

Validation date: 2026-08-11

Long-duration follow-up started on 2026-08-08. The symmetry-reduced 100 m
first-step preflight was terminated after severe compression and approximately
15.4 GiB of swap use on the 24 GB workstation. A 149.425 m first-output test
completed, but sustained stepping continued to swap at roughly 170--200 MB/min.
The minimally coarser 158.537 m case completed the full 15 s simulation on
2026-08-09 in 134,019 s (37.23 h). Its nine station files, complete rupture
contour, and SCEC ASCII format pass validation.

## Scope

This workflow verifies the SCEC TPV101 regularized rate-and-state friction law,
the Dieterich ageing-state update, Tatva contact integration, and SCEC-compatible
output. Dynamic convergence is assessed against six public submissions downloaded
from the SCEC/USGS comparison server: FaultMod, DFM, MDSBI, SPECFEM3D, UGUCA,
and BI. Their native fault spacing is 50--100 m. The primary implementation
reference is CVWS `User: ke`, listed by SCEC as `Chun-Yu Ke - Spectral Boundary
Integral - uguca`; the other five submissions are secondary cross-checks.

## Results

| Check | Result |
| --- | --- |
| Exact RSF strength and Equation (6) inverse | Pass |
| Initial `theta` in the VW region | `1.606238999213454e9 s` |
| Recovered initial traction | `75 MPa` at `V=1e-12 m/s`, `sigma=120 MPa` |
| Ageing-law positivity and JIT compatibility | Pass |
| 0.1 s smoke dynamics | Pass; no spurious rupture |
| Nine station files and rupture contour schema | Pass |
| Complete 1 km dump from 0 to 12 s | Pass format; not dynamically converged |
| Six public raw submissions | Pass; nine stations plus rupture contour per code |
| Official CVWS-generated public plots | Pass; 438 GIF files (73 per code) |
| One-half symmetry reduction | Pass; 1 km primary fields and rupture arrivals equal full domain |
| Complete 158.537 m dump from 0 to 15 s | Pass; 3,001 samples at all nine stations |
| 158.537 m fault rupture | Pass; all 17,955 VW nodes ruptured by 8.065 s |

The SCEC upload convention defines normal stress as positive in compression.
Tatva follows this convention. Three historical public submissions store normal
compression with the opposite sign, so the comparison/plotting layer normalizes
only that column before plotting or computing station RMS. Downloaded source files
and official CVWS GIF plots are preserved byte-for-byte.

The local nucleation and early rupture show clear convergence toward the primary
UGUCA 100 m reference:

| Mesh | Duration | Center arrival | Difference from UGUCA | Contour RMS vs UGUCA | Tatva/UGUCA ruptured nodes |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 km | 2 s | 0.594643 s | +26.021 ms | 189.871 ms | 12 / 16 |
| 500 m | 2 s | 0.570297 s | +1.675 ms | 59.607 ms | 51 / 75 |
| 200 m | 2 s | 0.570256 s | +1.634 ms | 24.227 ms | 438 / 472 |

At the hypocentral center station, the 200 m normalized RMS differences from
UGUCA over 0--2 s are 1.73% for horizontal slip, 6.30% for slip rate, 1.76% for
horizontal shear stress, and 1.68% for log-theta. Across all six public
submissions, the median early-contour RMS decreases from 189.3 ms at 1 km, to
59.5 ms at 500 m, and 25.1 ms at 200 m. The 200 m run completed in 18,798 s
(5.22 h) with 6.82 GB peak resident memory and no swap reported by `/usr/bin/time`.

This is a strong early-time result, not a completed TPV101 validation. The 2 s
run reaches only the hypocentral one of the nine required stations; UGUCA reaches
the remaining stations at approximately 3.14--6.33 s. RSF must not be promoted
to the PMMA model on this evidence alone. The validation gate is a long-duration
fine-mesh run that reproduces all nine UGUCA station histories and the complete
rupture-time contour, followed by the recommended 100 m mesh check.

The 1 km long-duration solution propagates much too slowly and must not be used
as a reference-quality TPV101 result. Its purpose is to prove that the entire
Tatva-to-SCEC workflow runs and produces valid files. The 500 m checkpoint is a
positive convergence result, but it still under-resolves the approximately
200--270 m process-zone widths reported by the SCEC reference submissions. The
200 m result resolves that scale with only about one element: its convergence is
substantially better, but it is not a substitute for the recommended 100 m run.

### Full-duration 158.537 m comparison

The completed intermediate run follows both 100 m public references closely but
is systematically slower. Against UGUCA, its fault-wide rupture-time RMS, bias,
and maximum absolute difference are 137.6, +119.5, and 294.7 ms. Against
SPECFEM3D they are 175.5, +156.0, and 374.6 ms. The positive bias means that the
Tatva rupture front arrives later. All nodes rupture in both Tatva and each
reference over their common coordinate support.

Across the nine stations, the median Tatva arrival delay is 35.1 ms relative to
UGUCA and 40.4 ms relative to SPECFEM3D. Median normalized RMS waveform
differences for horizontal slip, slip rate, shear stress, and log-theta are
4.30%, 5.83%, 5.44%, and 7.28% against UGUCA, and 4.34%, 7.14%, 6.97%, and
7.58% against SPECFEM3D. The larger errors occur at the outer stations, while
the hypocentral station agrees closely. The comparison figures and complete
CSV/JSON statistics are in
`Plot/tpv101_validation_uguca_specfem3d_160m_15s/`.

### Invalidated 100 m MPI run

The first complete 100 m / 15 s MPI run (Slurm job 1015602) is invalid. The MPI
symmetry path doubled the fault-normal interface displacement along with the two
tangential components. The serial symmetry path correctly prescribes zero normal
gap. The MPI error produced up to 22.6778 MPa of artificial normal-stress
variation at the outer stations, changed the RSF strength, and made off-axis
rupture arrivals systematically early.

The near-hypocenter arrival remained close to UGUCA, but the median Tatva arrival
became 0.51--0.65 s early at radii of 10--14 km. This is a formulation error, not
evidence that a 100 m mesh converged to a faster rupture speed. The result and
its checkpoints are retained under `output/archive/invalid/` for diagnosis only.

The MPI implementation now doubles only the two tangential components and fixes
the normal jump to zero. The validator independently requires all station normal
stress histories to remain at the prescribed 120 MPa. A 3 s, 500 m serial/MPI
dynamic parity job crosses nucleation and the central MPI partition boundary and
is the regression gate before repeating the formal 100 m run. Operator batch
sizes 4,096 and 32,768 produced byte-identical 200 m
benchmark contours, so batching is not a numerical reduction behind the timing
difference.

## Required Next Level

The SCEC documentation recommends 100 m element size. After exact fault-plane
symmetry reduction, the `hpc-100m` preset still has approximately 49.5 million
displacement degrees of freedom and 16.2 million Hex8 elements. Its local
preflight exhausted practical memory, so the complete 100 m check remains an HPC
requirement. The 158.537 m run is an intermediate full-duration validation, not
a substitute for the recommended 100 m run. A publishable validation claim also
requires checks on finite-domain/Lysmer-boundary sensitivity. The six-code
comparison and a UGUCA-only primary comparison are automated by
`plot_tpv101_validation.py`.

Tatva v0.11.4 provides the `ExchangePlan` communication primitive used by this
workflow's along-strike MPI decomposition. Tatva currently has no native PML in
this checkout, so the implementation approximates the whole-space using a finite
3D domain with axis-aligned Lysmer dashpots. That approximation is separate from
the RSF constitutive verification and must remain explicit in any report.

## Reproduce

```bash
cd /Volumes/Gauss-T7/SCEC-Code-Validation/tatva-simulation
conda run -n tatva pytest -q test_tpv101.py
conda run -n tatva pytest -q /Volumes/Gauss-T7/tatva/tests/test_friction.py
conda run -n tatva python validate_scec_dump.py output/tpv101_coarse_1km
conda run -n tatva python compare_scec_reference.py \
  output/tpv101_200m_2s reference/ke_100m \
  --output output/tpv101_200m_2s/uguca_reference_comparison.json
conda run -n tatva python fetch_scec_site_plots.py --user all
conda run -n tatva python plot_tpv101_validation.py \
  --reference-user ke \
  --output-dir Plot/tpv101_validation_uguca \
  --candidate 'Tatva 1 km=output/tpv101_coarse_1km_2s' \
  --candidate 'Tatva 500 m=output/tpv101_500m_2s' \
  --candidate 'Tatva 200 m=output/tpv101_200m_2s'
```
~~~~~

### B. ZINFANDEL_TS0126.md

Source: `/Volumes/Gauss-T7/tatva/docs/ZINFANDEL_TS0126.md`
SHA-256: `784ea33dd30e2fde90110f184ed04ffea8b18de244a63849967f6c45fc1ef293`

~~~~~markdown
# TS0126 on zinfandel

This note records the reproducible CPU/MPI setup for the zinfandel TS0126
completion test. The simulation physics match `rsf_0126_q4_chamfer20x5_12h.toml`;
only output sampling is reduced to respect the 100 GB home quota.

## Scheduler and storage

- Follow the site [Slurm guidance](https://hpc.aiengineer.tw/scheduling.html).
- Use `cpu-2g`; the 96-core node has approximately 512 GB RAM and permits a
  28-day wall time.
- The production script requests 64 cores and 128 GB, leaving the remaining
  node resources available to the scheduler.
- `cases/rsf_0126_q4_chamfer20x5_zinfandel_sparse.toml` conservatively estimates
  19.906 GB uncompressed and approximately 19.010 GB after LZF compression. Check
  `df -h "$HOME"` before submission; this zinfandel job preserves a 25 GB
  free-space reserve.
- Only MPI rank 0 writes persistent HDF5/checkpoint files. Other ranks write to
  node-local `/tmp` and remove those copies after a clean completion or checkpoint.

## Environment

Create the Python 3.12 environment without using the Anaconda default channels:

```bash
conda create -y -n tatva -c conda-forge --override-channels python=3.12
conda activate tatva
```

Build `mpi4jax` against the same Intel MPI module used at runtime. Do not load
the site's `opt` module here: its include variables duplicate `/usr/include`
and break the C++ `#include_next` search used while building `mpi4jax`.

```bash
module purge
module load mpi/2021.15
unset CPATH CPLUS_INCLUDE_PATH C_INCLUDE_PATH
MPICC="$(command -v mpicc)" python -m pip install -e '.[mpi,dev]'
```

The web-page example currently names `mpi/latest`, but that alias is not
available on zinfandel. `mpi/2021.15` was verified with both `mpi4py` and
`mpi4jax`.

## Validation

Run the MPI element-assembly test with at least two ranks:

```bash
module purge
module load mpi/2021.15
unset CPATH CPLUS_INCLUDE_PATH C_INCLUDE_PATH
mpirun -n 2 -ppn 2 python -m pytest -q tests/test_pmma_mpi.py
```

`cases/rsf_mpi_smoke.toml` exercises the complete PMMA contact/RSF/HDF5 path.
Compare its serial and MPI outputs with:

```bash
python scripts/compare_mpi_smoke.py \
  runs-zinfandel/smoke-serial/data/simulation.h5 \
  runs-zinfandel/smoke-mpi2/data/simulation.h5 \
  --json runs-zinfandel/mpi-smoke-comparison.json
```

The 2026-09-01 validation compared 47 numeric datasets and passed every
field-specific tolerance. The largest bulk-stress difference was
`2.41e-6 MPa`; the largest friction-strength difference was `6.78e-11`.

The production mesh/kernel scaling benchmark used the same 96-core node and
4,001 explicit steps for every layout:

| Layout | Wall time | Speedup vs serial |
| --- | ---: | ---: |
| Serial | 922.6 s | 1.00x |
| 4 MPI ranks x 24 threads | 550.9 s | 1.67x |
| 8 MPI ranks x 12 threads | 536.2 s | 1.72x |
| 12 MPI ranks x 8 threads | 464.0 s | 1.99x |
| 16 MPI ranks x 6 threads | 356.8 s | 2.59x |
| 24 MPI ranks x 4 threads | 413.3 s | 2.23x |

Sixteen ranks are the measured optimum. Twenty-four ranks add collective
communication without increasing useful CPU throughput. The full sparse run
is expected to take approximately 12-14 days; the 28-day allocation leaves
enough margin for output and checkpoint overhead.

The original 96-core production trial sustained a node load of only about 64
cores and unnecessarily made the node exclusive. A shared-node follow-up with
16 ranks x 4 threads completed the same benchmark in 417.6 s. It is 17% slower
than the 96-core result, but uses 33% fewer allocated cores and approximately
22% fewer core-seconds. A 32-rank x 2-thread trial exceeded 435 s without
finishing and was stopped. Production therefore uses 64 cores with 16 ranks.

The serial and 16-rank outputs from this production-size benchmark also passed
all 47 dataset comparisons. The maximum bulk-stress difference was
`2.91e-5 MPa`; the global relative differences were `2.67e-4` for slip rate
and `6.21e-6` for RSF state. The comparison report is written to
`runs-zinfandel/bench-serial-vs-mpi16.json` on zinfandel.

## Submission

Check out the validation branch and submit the production script:

```bash
git switch zinfandel-ts0126
git pull --ff-only
sbatch slurm/PMMA-RSF-ZINFANDEL-CPU.slurm
```

The script defaults to:

- case: `cases/rsf_0126_q4_chamfer20x5_zinfandel_sparse.toml`
- run directory: `runs-zinfandel/TS0126`
- resources: 64 cores, 128 GB, 28 days
- MPI layout: 16 ranks x 4 threads
- output estimate: 19.906 GB uncompressed, approximately 19.010 GB compressed
- checkpoint interval: 10 minutes, evaluated at short output-chunk boundaries
- wall-time checkpoint: the runner exits cleanly 20 minutes before Slurm time

Intel MPI does not handle a broadcast `scancel --signal=USR1` cleanly. For a
manual stop, verify that `checkpoint.npz` is recent and then use ordinary
`scancel`; at most one 10-minute checkpoint interval is lost. The internal
deadline provides the clean wall-time exit without an external Slurm signal.

Override the MPI layout without changing the script:

```bash
sbatch --export=ALL,MPI_RANKS=12 slurm/PMMA-RSF-ZINFANDEL-CPU.slurm
```

`MPI_RANKS` must divide 64. Each rank uses `64 / MPI_RANKS` CPU threads, and
the script pins each Intel MPI rank to its OpenMP domain.

Monitor the run and quota with:

```bash
squeue -u "$USER"
tail -f runs-zinfandel/TS0126/logs/job.log
df -h "$HOME"
```

To resume a clean wall-time checkpoint, submit the same case and run directory:

```bash
sbatch --export=ALL,RESUME_DIR="$HOME/PMMA-RSF/runs-zinfandel/TS0126" \
  slurm/PMMA-RSF-ZINFANDEL-CPU.slurm
```
~~~~~

<a id="handoff-appendix-c"></a>

## Appendix C. Local Run Metadata Audit

2026-10-07 唯讀盤點 `/Volumes/Gauss-T7/tatva/runs`；這些是搬回本機的副本，不能當作今天 F1/NANO4 的即時 queue 狀態。`local_dump_present` 僅表示檔案存在，沒有讀取大體積內容或驗證完整性。

`actual_input_differences` 列出實跑 input 相對 active checkout 對應 TOML 的完整解析差異；空物件表示欄位相同（不比較註解）。status 保留原字串；summary 是主要數值摘要，完整 summary 原檔路徑為各 run 的 `stats/summary.json`。如 error 太長以 error_excerpt 保留前 1200 字，其餘請读原 status/log，不宣稱已保存所有 traceback。

```json
[
  {
    "run": "TS0117",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0117",
    "status": {
      "status": "complete",
      "started_utc": "2026-08-24T09:59:40.145803+00:00",
      "resumed_utc": null,
      "slurm_job_id": "296679",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 34800,
      "completed_utc": "2026-08-24T14:01:28.882957+00:00"
    },
    "summary": {
      "dt": 1.5e-8,
      "saved_frames": 36002,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 36000,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.8115949034690857,
      "final_avg_tau": 11.040735244750977,
      "final_avg_sigma_n": 20.05164909362793,
      "shear_loading_stop_time": 0.010791375301778316,
      "shear_loading_stop_displacement": 2.166743040084839
    },
    "input_sha256": "edb3525d1c76d42295b168353731aa49c275059a90521b84ff06b7aa838de6c9",
    "compared_committed_case": "cases/rsf_0117_q4_explicit_10h.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0118",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0118",
    "status": {
      "status": "complete",
      "started_utc": "2026-08-25T15:42:41.701198+00:00",
      "resumed_utc": null,
      "slurm_job_id": "300382",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 34800,
      "completed_utc": "2026-08-25T20:07:11.989937+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 36002,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 36000,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.45008644461631775,
      "final_avg_tau": 10.674971580505371,
      "final_avg_sigma_n": 20.500364303588867,
      "shear_loading_stop_time": 0.025846080854535103,
      "shear_loading_stop_displacement": 1.982334017753601
    },
    "input_sha256": "747a83d39a760c378a79350b475246fa318d53e4f3cc6461117f4dd375cf0ec5",
    "compared_committed_case": "cases/rsf_0118_q4_explicit_10h.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0119",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0119",
    "status": {
      "status": "checkpointed",
      "started_utc": "2026-08-26T05:12:42.979804+00:00",
      "resumed_utc": null,
      "slurm_job_id": "301207",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 34800,
      "checkpointed_utc": "2026-08-26T05:19:50.794852+00:00",
      "checkpoint": "/work/gauss112/tatva/runs/TS0119/checkpoint.npz",
      "message": "Checkpoint saved at phase 2, step 24013: /work/gauss112/tatva/runs/TS0119/checkpoint.npz"
    },
    "input_sha256": "8968161249fca6c52bbee98167edc1593c594961fb4f10c0fd570bd5fe9c7152",
    "compared_committed_case": "cases/rsf_0119_q4_explicit_10h.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0120",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0120",
    "status": {
      "status": "complete",
      "started_utc": "2026-08-26T05:27:56.500916+00:00",
      "resumed_utc": null,
      "slurm_job_id": "301222",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 42000,
      "completed_utc": "2026-08-26T10:50:27.567714+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 36002,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 36000,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.5049923658370972,
      "final_avg_tau": 10.515719413757324,
      "final_avg_sigma_n": 20.47369384765625,
      "shear_loading_stop_time": 0.058652281761169434,
      "shear_loading_stop_displacement": 1.7576287984848022
    },
    "input_sha256": "e536012190ec4fa2f9f3ada0c0647f89fdb94c369258001da5676c53254142a1",
    "compared_committed_case": "cases/rsf_0120_q4_fully_explicit_12h.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0121",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0121",
    "status": {
      "status": "complete",
      "started_utc": "2026-08-26T16:24:35.315202+00:00",
      "resumed_utc": null,
      "slurm_job_id": "303235",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 42000,
      "completed_utc": "2026-08-26T22:25:34.990894+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 53381,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 53379,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.6419500112533569,
      "final_avg_tau": 10.530549049377441,
      "final_avg_sigma_n": 20.331226348876953,
      "shear_loading_stop_time": 0.06866083294153214,
      "shear_loading_stop_displacement": 1.8370442390441895
    },
    "input_sha256": "67c3adbd971b0e9eaaf7fc7c908e94bc8f90c193df8c8cf06c8bb841ed1a6bdd",
    "compared_committed_case": "cases/rsf_0121_q4_slow_strong_vs_12h.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0122",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0122",
    "status": {
      "status": "complete",
      "started_utc": "2026-08-27T15:27:17.731482+00:00",
      "resumed_utc": null,
      "slurm_job_id": "306473",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 42000,
      "completed_utc": "2026-08-27T22:14:34.562950+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 70761,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 70759,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.6142177581787109,
      "final_avg_tau": 10.386069297790527,
      "final_avg_sigma_n": 20.38652801513672,
      "shear_loading_stop_time": 0.07749591022729874,
      "shear_loading_stop_displacement": 1.8077900409698486
    },
    "input_sha256": "3e1ecc85e08a6e20bae97fc00dae11b6522f2c844326bbd32c6bee859c6a9eab",
    "compared_committed_case": "cases/rsf_0122_q4_slow_rsf_buffer_12h.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0123",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0123",
    "status": {
      "status": "complete",
      "started_utc": "2026-08-28T08:10:13.069929+00:00",
      "resumed_utc": null,
      "slurm_job_id": "309032",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 42000,
      "completed_utc": "2026-08-28T16:56:55.058478+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 83202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 83200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.5766156315803528,
      "final_avg_tau": 8.739903450012207,
      "final_avg_sigma_n": 19.330280303955078,
      "shear_loading_stop_time": 0.08234018087387085,
      "shear_loading_stop_displacement": 1.4716640710830688
    },
    "input_sha256": "a554425f5fc8b2258f20271e4bf7c9a0de6b3fc9e4488022f763531bcffc815c",
    "compared_committed_case": "cases/rsf_0123_q4_uniform_leading_slow_12h.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0124",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0124",
    "status": {
      "status": "complete",
      "started_utc": "2026-08-29T04:12:06.840596+00:00",
      "resumed_utc": null,
      "slurm_job_id": "312303",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 42000,
      "completed_utc": "2026-08-29T12:24:57.805461+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 83202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 83200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.7009284496307373,
      "final_avg_tau": 10.235044479370117,
      "final_avg_sigma_n": 20.079158782958984,
      "shear_loading_stop_time": 0.08966731280088425,
      "shear_loading_stop_displacement": 1.8226532936096191
    },
    "input_sha256": "bf40c0c3d93be12204042df20f5de0e3e99a5f75d8ac913b2a6015b305650d14",
    "compared_committed_case": "cases/rsf_0124_q4_vs30_long_transition_12h.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0125",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0125",
    "status": {
      "status": "complete",
      "started_utc": "2026-08-29T16:02:46.109217+00:00",
      "resumed_utc": null,
      "slurm_job_id": "313922",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 42000,
      "completed_utc": "2026-08-30T00:16:49.909320+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 83202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 83200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.6362665295600891,
      "final_avg_tau": 10.141271591186523,
      "final_avg_sigma_n": 20.070585250854492,
      "shear_loading_stop_time": 0.08813515305519104,
      "shear_loading_stop_displacement": 1.7528454065322876
    },
    "input_sha256": "b06355fe2192283eccb6aeef8cfdd5bb4b2a39745187a2ab714c8ffec184ef0e",
    "compared_committed_case": "cases/rsf_0125_q4_near_vn_leading_12h.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0126",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0126",
    "status": {
      "status": "complete",
      "started_utc": "2026-08-30T08:50:54.879003+00:00",
      "resumed_utc": null,
      "slurm_job_id": "316001",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 42000,
      "completed_utc": "2026-08-30T17:12:04.419181+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 83202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 83200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.7205561995506287,
      "final_avg_tau": 10.19832992553711,
      "final_avg_sigma_n": 20.298921585083008,
      "shear_loading_stop_time": 0.0895552784204483,
      "shear_loading_stop_displacement": 1.817631721496582
    },
    "input_sha256": "6c3e3c482f82e3e5397df08e15b895f69101caaf00eb9921f558d4ec8daf5cc4",
    "compared_committed_case": "cases/rsf_0126_q4_chamfer20x5_12h.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0127",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0127",
    "status": {
      "status": "checkpointed",
      "started_utc": "2026-09-01T11:29:10.420057+00:00",
      "resumed_utc": null,
      "slurm_job_id": "323702",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 6600,
      "checkpointed_utc": "2026-09-01T13:18:51.120726+00:00",
      "checkpoint": "/work/gauss112/tatva/runs/TS0127/checkpoint.npz",
      "message": "Checkpoint saved at phase 2, step 726121: /work/gauss112/tatva/runs/TS0127/checkpoint.npz"
    },
    "input_sha256": "283d9a8eba849f76df79673e7e4c78298664ff271787011e079db8dbafcbf4a4",
    "compared_committed_case": "cases/rsf_0127_q4_chamfer20x5_gb200_8h.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0128",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0128",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-03T06:22:35.605524+00:00",
      "resumed_utc": null,
      "slurm_job_id": "330710",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-03T09:31:41.328675+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.7253735065460205,
      "final_avg_tau": 10.130176544189453,
      "final_avg_sigma_n": 20.35207748413086,
      "shear_loading_stop_time": 0.08940649032592773,
      "shear_loading_stop_displacement": 1.8109031915664673
    },
    "input_sha256": "893bd6178f94dd9dac7dd321e63f3c9efbd68e9f847934643c83f69cffd00b01",
    "compared_committed_case": "cases/rsf_0128_loading_interp_01.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0129",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0129",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-03T06:22:35.724534+00:00",
      "resumed_utc": null,
      "slurm_job_id": "330710",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-03T09:58:23.633696+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.7353728413581848,
      "final_avg_tau": 10.115835189819336,
      "final_avg_sigma_n": 20.326000213623047,
      "shear_loading_stop_time": 0.08920848369598389,
      "shear_loading_stop_displacement": 1.8019448518753052
    },
    "input_sha256": "1225a15ee203c287ccb5030e6f466d0d36d3d3e8107748f18f51fda6568f2781",
    "compared_committed_case": "cases/rsf_0129_loading_interp_02.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0130",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0130",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-03T06:22:35.904463+00:00",
      "resumed_utc": null,
      "slurm_job_id": "330710",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-03T10:01:23.723475+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.7427867650985718,
      "final_avg_tau": 10.180889129638672,
      "final_avg_sigma_n": 20.201770782470703,
      "shear_loading_stop_time": 0.08988949656486511,
      "shear_loading_stop_displacement": 1.8325339555740356
    },
    "input_sha256": "6db8842d3615edaf655e15c1182789fc558dfc451b30bc748329f3be0e02636d",
    "compared_committed_case": "cases/rsf_0130_loading_interp_03.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0131",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0131",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-03T06:22:35.590220+00:00",
      "resumed_utc": null,
      "slurm_job_id": "330710",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-03T09:31:55.793539+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.7437615394592285,
      "final_avg_tau": 10.206337928771973,
      "final_avg_sigma_n": 20.450027465820312,
      "shear_loading_stop_time": 0.08967048674821854,
      "shear_loading_stop_displacement": 1.8227428197860718
    },
    "input_sha256": "d451686306ce1ff7ae97155a5c9b9e7b899679595b2363a0c16c361b4850f52a",
    "compared_committed_case": "cases/rsf_0131_loading_interp_04.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0132",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0132",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-03T06:22:34.392540+00:00",
      "resumed_utc": null,
      "slurm_job_id": "330710",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-03T09:32:15.646763+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.7379571199417114,
      "final_avg_tau": 10.028973579406738,
      "final_avg_sigma_n": 20.28865623474121,
      "shear_loading_stop_time": 0.08902247995138168,
      "shear_loading_stop_displacement": 1.7935534715652466
    },
    "input_sha256": "cdac66e3dd91981b3677716505c9a35bd4e0303f4ce8dd34bcb83e26f63d09e5",
    "compared_committed_case": "cases/rsf_0132_loading_interp_05.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0133",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0133",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-03T06:22:34.021360+00:00",
      "resumed_utc": null,
      "slurm_job_id": "330710",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-03T10:05:24.470680+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.7808482050895691,
      "final_avg_tau": 9.910143852233887,
      "final_avg_sigma_n": 20.369197845458984,
      "shear_loading_stop_time": 0.08923397958278656,
      "shear_loading_stop_displacement": 1.8031160831451416
    },
    "input_sha256": "76b0d6f42fac358ea3b2b981c11d85b222f92a7106ed0098b898ffd5cba437a2",
    "compared_committed_case": "cases/rsf_0133_loading_interp_06.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0134",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0134",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-03T06:22:34.297730+00:00",
      "resumed_utc": null,
      "slurm_job_id": "330710",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-03T09:52:39.085348+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.7730571627616882,
      "final_avg_tau": 9.977869033813477,
      "final_avg_sigma_n": 20.2790584564209,
      "shear_loading_stop_time": 0.08918148279190063,
      "shear_loading_stop_displacement": 1.8007519245147705
    },
    "input_sha256": "d2457c3e57134096606ca323cf62a5dad23fd92cc4868706919d50945e4379a8",
    "compared_committed_case": "cases/rsf_0134_loading_interp_07.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0135",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0135",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-02T17:46:36.379365+00:00",
      "resumed_utc": "2026-09-03T03:30:42.551060+00:00",
      "slurm_job_id": "330256",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 1,
      "time_limit_seconds": 55800,
      "completed_utc": "2026-09-03T05:49:59.487194+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.7687298655509949,
      "final_avg_tau": 9.853445053100586,
      "final_avg_sigma_n": 20.10606575012207,
      "shear_loading_stop_time": 0.08903297781944275,
      "shear_loading_stop_displacement": 1.7939705848693848
    },
    "input_sha256": "aaa14a033c348311ccec4695b492832a5731f53a5b7c78a6927e0310f696b5c7",
    "compared_committed_case": "cases/rsf_0135_loading_interp_08.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0136",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0136",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-03T06:22:35.193151+00:00",
      "resumed_utc": null,
      "slurm_job_id": "330710",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-03T09:33:10.659221+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.7813568115234375,
      "final_avg_tau": 9.831183433532715,
      "final_avg_sigma_n": 20.31873893737793,
      "shear_loading_stop_time": 0.08872547000646591,
      "shear_loading_stop_displacement": 1.7799770832061768
    },
    "input_sha256": "5ab4f39f4fd882a94b6fec0ba21cd5d59f62ef1c2a2447463b9c9098d3186b5f",
    "compared_committed_case": "cases/rsf_0136_loading_interp_09.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0137",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0137",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-03T06:22:34.820009+00:00",
      "resumed_utc": null,
      "slurm_job_id": "330710",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-03T09:58:09.109634+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.7881010174751282,
      "final_avg_tau": 9.874351501464844,
      "final_avg_sigma_n": 20.141643524169922,
      "shear_loading_stop_time": 0.08897598087787628,
      "shear_loading_stop_displacement": 1.7913941144943237
    },
    "input_sha256": "5f4f7c17644c11c7c9575b9215759edb3ff620f6b641e53f0f3f6666c7bf5d73",
    "compared_committed_case": "cases/rsf_0137_loading_interp_10.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0138",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0138",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-03T06:22:35.063051+00:00",
      "resumed_utc": null,
      "slurm_job_id": "330710",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-03T09:59:32.637287+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.8220941424369812,
      "final_avg_tau": 9.761768341064453,
      "final_avg_sigma_n": 20.29507827758789,
      "shear_loading_stop_time": 0.08895798027515411,
      "shear_loading_stop_displacement": 1.790570616722107
    },
    "input_sha256": "41aecdef3ec5daed4650e94c9b256c457280103b8ad90e0ef70d2405dec4738d",
    "compared_committed_case": "cases/rsf_0138_loading_interp_11.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0139",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0139",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-03T06:22:34.566239+00:00",
      "resumed_utc": null,
      "slurm_job_id": "330710",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-03T09:33:18.782167+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.8224390745162964,
      "final_avg_tau": 9.785379409790039,
      "final_avg_sigma_n": 20.36359214782715,
      "shear_loading_stop_time": 0.0889819785952568,
      "shear_loading_stop_displacement": 1.7916958332061768
    },
    "input_sha256": "d4209faee290b2ea4c58defe0d4373cc2bf029a04608492edd0dd9abd81f4471",
    "compared_committed_case": "cases/rsf_0139_loading_interp_12.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0140",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0140",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-03T06:22:35.366722+00:00",
      "resumed_utc": null,
      "slurm_job_id": "330710",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-03T09:28:21.880666+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.8269444108009338,
      "final_avg_tau": 9.707869529724121,
      "final_avg_sigma_n": 20.067453384399414,
      "shear_loading_stop_time": 0.08882748335599899,
      "shear_loading_stop_displacement": 1.7846572399139404
    },
    "input_sha256": "9e64635570aff01465a272ee773ec06eec6305d826be48b8d2cb7bd284b727dc",
    "compared_committed_case": "cases/rsf_0140_loading_interp_13.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0141",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0141",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-03T06:22:34.948916+00:00",
      "resumed_utc": null,
      "slurm_job_id": "330710",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-03T09:59:32.520458+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.8313382863998413,
      "final_avg_tau": 9.548855781555176,
      "final_avg_sigma_n": 20.01154899597168,
      "shear_loading_stop_time": 0.08866997063159943,
      "shear_loading_stop_displacement": 1.7774513959884644
    },
    "input_sha256": "b0a5c0fbf23787b098233ed18d88e72ebeb8f47aafdb8268d8dcb668e696f1a6",
    "compared_committed_case": "cases/rsf_0141_loading_interp_14.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0142",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0142",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-03T06:22:35.474199+00:00",
      "resumed_utc": null,
      "slurm_job_id": "330710",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-03T09:58:31.369241+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.8625653982162476,
      "final_avg_tau": 9.618264198303223,
      "final_avg_sigma_n": 20.078901290893555,
      "shear_loading_stop_time": 0.08911097794771194,
      "shear_loading_stop_displacement": 1.7975236177444458
    },
    "input_sha256": "f55467ec6c3f4dee5f251909f8293c6750762582c0ef80f995c59ae2df488183",
    "compared_committed_case": "cases/rsf_0142_loading_interp_15.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0143",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0143",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-03T06:22:35.479365+00:00",
      "resumed_utc": null,
      "slurm_job_id": "330710",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-03T09:42:14.160204+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.864706814289093,
      "final_avg_tau": 9.650826454162598,
      "final_avg_sigma_n": 20.201139450073242,
      "shear_loading_stop_time": 0.0893089771270752,
      "shear_loading_stop_displacement": 1.8064876794815063
    },
    "input_sha256": "70ef875b7d3498dee26b22eb4c6535e9c1d7de40640b57e80ba0dc92608eea4f",
    "compared_committed_case": "cases/rsf_0143_loading_interp_16.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0144",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0144",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-03T11:46:54.087745+00:00",
      "resumed_utc": null,
      "slurm_job_id": "331977",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-03T14:53:16.808594+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.7189717888832092,
      "final_avg_tau": 10.094239234924316,
      "final_avg_sigma_n": 20.256385803222656,
      "shear_loading_stop_time": 0.08940049260854721,
      "shear_loading_stop_displacement": 1.810630202293396
    },
    "input_sha256": "093888064250f305fc4a43774bad0c9290ec04d4f7793fa170bc399e72392803",
    "compared_committed_case": "cases/rsf_0144_shear_rate_01.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0145",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0145",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-03T11:46:54.288840+00:00",
      "resumed_utc": null,
      "slurm_job_id": "331977",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-03T15:21:04.308693+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.7471738457679749,
      "final_avg_tau": 10.128508567810059,
      "final_avg_sigma_n": 20.277576446533203,
      "shear_loading_stop_time": 0.08395837992429733,
      "shear_loading_stop_displacement": 1.8294250965118408
    },
    "input_sha256": "d7912f16e0ebb8eaf56626515c3d6f06fe0f42ba160a0eae13cf1b1b229c3ae2",
    "compared_committed_case": "cases/rsf_0145_shear_rate_02.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0146",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0146",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-03T11:46:53.738433+00:00",
      "resumed_utc": null,
      "slurm_job_id": "331977",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-03T15:20:04.118504+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.7622748613357544,
      "final_avg_tau": 10.15949821472168,
      "final_avg_sigma_n": 20.363248825073242,
      "shear_loading_stop_time": 0.07980179786682129,
      "shear_loading_stop_displacement": 1.8558287620544434
    },
    "input_sha256": "a08f9ac1680f13d3d263c685314666f2e0e4468ba813c5de2fbfb98c19497311",
    "compared_committed_case": "cases/rsf_0146_shear_rate_03.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0147",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0147",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-03T11:46:54.367264+00:00",
      "resumed_utc": null,
      "slurm_job_id": "331977",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-03T14:53:13.037205+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.7874600291252136,
      "final_avg_tau": 10.244139671325684,
      "final_avg_sigma_n": 20.436716079711914,
      "shear_loading_stop_time": 0.076378732919693,
      "shear_loading_stop_displacement": 1.8783047199249268
    },
    "input_sha256": "7c966316ce079aec6c2367cf20670bdf133fd9ed8ecb5f2d456a91144089627e",
    "compared_committed_case": "cases/rsf_0147_shear_rate_04.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0148",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0148",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-03T11:46:54.788640+00:00",
      "resumed_utc": null,
      "slurm_job_id": "331977",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-03T14:59:11.396229+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.7883695960044861,
      "final_avg_tau": 10.272929191589355,
      "final_avg_sigma_n": 20.23975944519043,
      "shear_loading_stop_time": 0.07350316643714905,
      "shear_loading_stop_displacement": 1.897351861000061
    },
    "input_sha256": "7309470f4651329e1ff31a461ddf5eb97390b739d700cbcf6dd025de1cab9330",
    "compared_committed_case": "cases/rsf_0148_shear_rate_05.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0149",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0149",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-03T11:46:54.889138+00:00",
      "resumed_utc": null,
      "slurm_job_id": "331977",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-03T15:28:15.160165+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.8054229021072388,
      "final_avg_tau": 10.184578895568848,
      "final_avg_sigma_n": 20.25764274597168,
      "shear_loading_stop_time": 0.07098911702632904,
      "shear_loading_stop_displacement": 1.909193515777588
    },
    "input_sha256": "f7a3d399b848334001644514dae6ac82a048e457cc09a05784d1587db14ac72a",
    "compared_committed_case": "cases/rsf_0149_shear_rate_06.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0150",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0150",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-03T11:46:54.857081+00:00",
      "resumed_utc": null,
      "slurm_job_id": "331977",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-03T15:25:21.277452+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.823789119720459,
      "final_avg_tau": 10.225470542907715,
      "final_avg_sigma_n": 20.48551368713379,
      "shear_loading_stop_time": 0.06887108087539673,
      "shear_loading_stop_displacement": 1.9227172136306763
    },
    "input_sha256": "ad851e6be9f46f37fe6abc41d3cc87255cc01e0a9c2c27b3089169a7234c3263",
    "compared_committed_case": "cases/rsf_0150_shear_rate_07.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0151",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0151",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-03T11:46:54.210228+00:00",
      "resumed_utc": null,
      "slurm_job_id": "331977",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-03T15:01:20.793940+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.8150749206542969,
      "final_avg_tau": 10.194522857666016,
      "final_avg_sigma_n": 20.095252990722656,
      "shear_loading_stop_time": 0.06700654327869415,
      "shear_loading_stop_displacement": 1.9329849481582642
    },
    "input_sha256": "0f8b9f0989b0eb86f0ce7b0475982e63cb01afd9fe9a2972737eada8684db25b",
    "compared_committed_case": "cases/rsf_0151_shear_rate_08.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0152",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0152",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-03T11:46:55.199344+00:00",
      "resumed_utc": null,
      "slurm_job_id": "331977",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-03T15:01:25.972082+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.858660101890564,
      "final_avg_tau": 10.14669418334961,
      "final_avg_sigma_n": 20.26560401916504,
      "shear_loading_stop_time": 0.0653115063905716,
      "shear_loading_stop_displacement": 1.93703293800354
    },
    "input_sha256": "0b95c572fb0a90a552f04266b0367b97b68c1862b8ab5bfd615ca69391b1a636",
    "compared_committed_case": "cases/rsf_0152_shear_rate_09.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0153",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0153",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-03T11:46:54.899686+00:00",
      "resumed_utc": null,
      "slurm_job_id": "331977",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-03T15:15:51.392105+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.8486354947090149,
      "final_avg_tau": 10.13510799407959,
      "final_avg_sigma_n": 20.236865997314453,
      "shear_loading_stop_time": 0.06397797912359238,
      "shear_loading_stop_displacement": 1.9554150104522705
    },
    "input_sha256": "bbaae37b71b449b21fa4164bf8139d8f1c5dcb7f5b7fa5c8c1beb8ff703dbcd3",
    "compared_committed_case": "cases/rsf_0153_shear_rate_10.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0154",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0154",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-03T11:46:54.335547+00:00",
      "resumed_utc": null,
      "slurm_job_id": "331977",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-03T15:20:40.911374+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.8338707685470581,
      "final_avg_tau": 10.198559761047363,
      "final_avg_sigma_n": 20.440439224243164,
      "shear_loading_stop_time": 0.06259644776582718,
      "shear_loading_stop_displacement": 1.9543421268463135
    },
    "input_sha256": "165686b173ab9e26955fb028bfe898545aa921bdd3f374965f58c38e1fab9b69",
    "compared_committed_case": "cases/rsf_0154_shear_rate_11.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0155",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0155",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-03T11:46:54.739737+00:00",
      "resumed_utc": null,
      "slurm_job_id": "331977",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-03T14:50:19.638340+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.877020001411438,
      "final_avg_tau": 10.189716339111328,
      "final_avg_sigma_n": 20.3258113861084,
      "shear_loading_stop_time": 0.061369430273771286,
      "shear_loading_stop_displacement": 1.9537252187728882
    },
    "input_sha256": "73f93ac543e0015b1899863dcd9b116c4d367527019c196deeb3f84158651369",
    "compared_committed_case": "cases/rsf_0155_shear_rate_12.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0156",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0156",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-03T11:46:55.307206+00:00",
      "resumed_utc": null,
      "slurm_job_id": "331977",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-03T14:58:00.997447+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.8656103610992432,
      "final_avg_tau": 10.164528846740723,
      "final_avg_sigma_n": 20.164033889770508,
      "shear_loading_stop_time": 0.06030290946364403,
      "shear_loading_stop_displacement": 1.9568111896514893
    },
    "input_sha256": "1f4198da6e43930176641d8a79b4f787cc10e02edd9560c4ba7e2787dde81c76",
    "compared_committed_case": "cases/rsf_0156_shear_rate_13.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0157",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0157",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-03T11:46:55.230053+00:00",
      "resumed_utc": null,
      "slurm_job_id": "331977",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-03T15:28:57.012929+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.8724819421768188,
      "final_avg_tau": 10.217371940612793,
      "final_avg_sigma_n": 20.300519943237305,
      "shear_loading_stop_time": 0.05926338955760002,
      "shear_loading_stop_displacement": 1.9512978792190552
    },
    "input_sha256": "9ef2432cde032af96eff2c97017c949e9565685ae70012ff6d63a32e564f6fae",
    "compared_committed_case": "cases/rsf_0157_shear_rate_14.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0158",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0158",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-03T11:46:55.223475+00:00",
      "resumed_utc": null,
      "slurm_job_id": "331977",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-03T15:18:53.720241+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.8728753328323364,
      "final_avg_tau": 10.190672874450684,
      "final_avg_sigma_n": 20.16714096069336,
      "shear_loading_stop_time": 0.0585358701646328,
      "shear_loading_stop_displacement": 1.9711720943450928
    },
    "input_sha256": "1447b2597e9e3dd9dacdffb2fff196d6ec0e2ed20dfb344c32d4e2a39308707f",
    "compared_committed_case": "cases/rsf_0158_shear_rate_15.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0159",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0159",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-03T11:46:55.230373+00:00",
      "resumed_utc": null,
      "slurm_job_id": "331977",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-03T15:01:31.876240+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.8860591650009155,
      "final_avg_tau": 10.163875579833984,
      "final_avg_sigma_n": 20.494789123535156,
      "shear_loading_stop_time": 0.057754360139369965,
      "shear_loading_stop_displacement": 1.9761708974838257
    },
    "input_sha256": "f60567a80755806f12acaa5e24ebd64b6361be7391dcef2504c9ed4004c5bdb5",
    "compared_committed_case": "cases/rsf_0159_shear_rate_16.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0160",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0160",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-04T06:36:47.903252+00:00",
      "resumed_utc": null,
      "slurm_job_id": "335318",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-04T09:44:47.870308+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 1.0002026557922363,
      "final_avg_tau": 9.45569896697998,
      "final_avg_sigma_n": 20.19869041442871,
      "shear_loading_stop_time": 0.057013340294361115,
      "shear_loading_stop_displacement": 1.8830361366271973
    },
    "input_sha256": "4c29462e9d657b215ca03403a2822ecac36c66df3fa7367e57d8b3a7a849c923",
    "compared_committed_case": "cases/rsf_0160_leading_interp_01.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0161",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0161",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-04T06:36:47.834327+00:00",
      "resumed_utc": null,
      "slurm_job_id": "335318",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-04T10:09:12.889479+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.974098265171051,
      "final_avg_tau": 9.537839889526367,
      "final_avg_sigma_n": 20.207834243774414,
      "shear_loading_stop_time": 0.05700433999300003,
      "shear_loading_stop_displacement": 1.881834626197815
    },
    "input_sha256": "4e9ef1511a26ee55df24d4b5859d5d69c4f0f91acc522d19046a1d86eeeb5a5e",
    "compared_committed_case": "cases/rsf_0161_leading_interp_02.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0162",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0162",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-04T06:36:47.944975+00:00",
      "resumed_utc": null,
      "slurm_job_id": "335318",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-04T10:11:58.478602+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.9951796531677246,
      "final_avg_tau": 9.403346061706543,
      "final_avg_sigma_n": 19.842456817626953,
      "shear_loading_stop_time": 0.056989338248968124,
      "shear_loading_stop_displacement": 1.8799102306365967
    },
    "input_sha256": "f1a9569651cdafabf3c157eda254c478bbe9b11226ee770207727115b2a5f4fd",
    "compared_committed_case": "cases/rsf_0162_leading_interp_03.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0163",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0163",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-04T06:36:47.388998+00:00",
      "resumed_utc": null,
      "slurm_job_id": "335318",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-04T09:45:13.484136+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.8743166923522949,
      "final_avg_tau": 9.438709259033203,
      "final_avg_sigma_n": 20.030296325683594,
      "shear_loading_stop_time": 0.05618833005428314,
      "shear_loading_stop_displacement": 1.7725565433502197
    },
    "input_sha256": "9baee5863297a4b988e758c6ccb72bef926fb72d898e997da5da9a80c30c96d6",
    "compared_committed_case": "cases/rsf_0163_leading_interp_04.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0164",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0164",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-04T06:36:48.617366+00:00",
      "resumed_utc": null,
      "slurm_job_id": "335318",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-04T09:46:40.846143+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.9566749930381775,
      "final_avg_tau": 9.38694953918457,
      "final_avg_sigma_n": 20.001296997070312,
      "shear_loading_stop_time": 0.05680033937096596,
      "shear_loading_stop_displacement": 1.8551855087280273
    },
    "input_sha256": "e7800e379e32e5ca4d8ed8f8fff929f051bb30f2f9d4fd1425aa3901e5af19f2",
    "compared_committed_case": "cases/rsf_0164_leading_interp_05.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0165",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0165",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-04T06:36:48.119399+00:00",
      "resumed_utc": null,
      "slurm_job_id": "335318",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-04T10:09:33.879681+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.9492329359054565,
      "final_avg_tau": 9.423249244689941,
      "final_avg_sigma_n": 19.85763931274414,
      "shear_loading_stop_time": 0.056858841329813004,
      "shear_loading_stop_displacement": 1.862844705581665
    },
    "input_sha256": "b869740c40df9269928d88bec063bcf224ca21498e7d07695ab3b083bbbc3d5f",
    "compared_committed_case": "cases/rsf_0165_leading_interp_06.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0166",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0166",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-04T06:36:48.490884+00:00",
      "resumed_utc": null,
      "slurm_job_id": "335318",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-04T10:10:19.572279+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.9719535708427429,
      "final_avg_tau": 9.33384895324707,
      "final_avg_sigma_n": 19.817522048950195,
      "shear_loading_stop_time": 0.0566803403198719,
      "shear_loading_stop_displacement": 1.8392152786254883
    },
    "input_sha256": "81b616ce72ca4f9a50070c34d6fb07ae3dbd7d661954fd24c5a85d8f63214c26",
    "compared_committed_case": "cases/rsf_0166_leading_interp_07.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0167",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0167",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-04T06:36:48.601401+00:00",
      "resumed_utc": null,
      "slurm_job_id": "335318",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-04T09:44:43.199252+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.8890512585639954,
      "final_avg_tau": 9.424479484558105,
      "final_avg_sigma_n": 19.93341827392578,
      "shear_loading_stop_time": 0.056173328310251236,
      "shear_loading_stop_displacement": 1.7704392671585083
    },
    "input_sha256": "65f3d831f9ae81f02e5f0845b47251c29fbe1577314a8c856cbe197344d77311",
    "compared_committed_case": "cases/rsf_0167_leading_interp_08.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0168",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0168",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-04T06:36:48.150784+00:00",
      "resumed_utc": null,
      "slurm_job_id": "335318",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-04T09:43:07.863219+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.883510172367096,
      "final_avg_tau": 9.245980262756348,
      "final_avg_sigma_n": 19.941194534301758,
      "shear_loading_stop_time": 0.056009821593761444,
      "shear_loading_stop_displacement": 1.7479450702667236
    },
    "input_sha256": "6aeee7496b7b73212d1eb1dcdcba398df09264e1941c8d7febe012be8821f465",
    "compared_committed_case": "cases/rsf_0168_leading_interp_09.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0169",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0169",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-04T06:36:47.480705+00:00",
      "resumed_utc": null,
      "slurm_job_id": "335318",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-04T10:08:57.346728+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.8351352214813232,
      "final_avg_tau": 9.157607078552246,
      "final_avg_sigma_n": 20.133365631103516,
      "shear_loading_stop_time": 0.05561082065105438,
      "shear_loading_stop_displacement": 1.6916441917419434
    },
    "input_sha256": "dfd559ccd0da4de157c925f6fe17ec727f091765018c4383ee171eb3fad2e9b6",
    "compared_committed_case": "cases/rsf_0169_leading_interp_10.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0170",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0170",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-04T06:36:48.273893+00:00",
      "resumed_utc": null,
      "slurm_job_id": "335318",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-04T10:11:18.151764+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.8015841841697693,
      "final_avg_tau": 9.065385818481445,
      "final_avg_sigma_n": 20.104997634887695,
      "shear_loading_stop_time": 0.05542631074786186,
      "shear_loading_stop_displacement": 1.6652090549468994
    },
    "input_sha256": "49833bec652faf8fc0dd56f00810c15d266656547fd7c26a33f86e917c82d53f",
    "compared_committed_case": "cases/rsf_0170_leading_interp_11.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0171",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0171",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-04T06:36:48.196873+00:00",
      "resumed_utc": null,
      "slurm_job_id": "335318",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-04T09:44:57.241229+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.7903052568435669,
      "final_avg_tau": 8.74206829071045,
      "final_avg_sigma_n": 19.694650650024414,
      "shear_loading_stop_time": 0.05509629845619202,
      "shear_loading_stop_displacement": 1.6175779104232788
    },
    "input_sha256": "cbf1ea3da09600bbb3d57c06d29bcc12032be65aeb21efcea9c1ddb51608d64d",
    "compared_committed_case": "cases/rsf_0171_leading_interp_12.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0172",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0172",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-04T06:36:48.812410+00:00",
      "resumed_utc": null,
      "slurm_job_id": "335318",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-04T09:49:07.826966+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.7465651035308838,
      "final_avg_tau": 8.794061660766602,
      "final_avg_sigma_n": 19.943092346191406,
      "shear_loading_stop_time": 0.054961301386356354,
      "shear_loading_stop_displacement": 1.5977708101272583
    },
    "input_sha256": "94c7442ae30a4a86e0421bbe94321fe5e4bc51c4986c4defafba31316431565d",
    "compared_committed_case": "cases/rsf_0172_leading_interp_13.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0173",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0173",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-04T06:36:48.815754+00:00",
      "resumed_utc": null,
      "slurm_job_id": "335318",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-04T10:11:43.082441+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.725161612033844,
      "final_avg_tau": 8.563005447387695,
      "final_avg_sigma_n": 19.701017379760742,
      "shear_loading_stop_time": 0.05466580018401146,
      "shear_loading_stop_displacement": 1.5542280673980713
    },
    "input_sha256": "d118d9ec4e2967bd372eeb8581021ab92e8663e8201df687c755a8cc61a1a2a7",
    "compared_committed_case": "cases/rsf_0173_leading_interp_14.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0174",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0174",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-04T06:36:48.801881+00:00",
      "resumed_utc": null,
      "slurm_job_id": "335318",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-04T10:11:20.675993+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.7972531914710999,
      "final_avg_tau": 8.27997875213623,
      "final_avg_sigma_n": 19.518898010253906,
      "shear_loading_stop_time": 0.05469429865479469,
      "shear_loading_stop_displacement": 1.5583956241607666
    },
    "input_sha256": "52a8d4f1ea4084b2edbafd9727d710723659369eb922a1a7a8fcad494f513a7e",
    "compared_committed_case": "cases/rsf_0174_leading_interp_15.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0175",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0175",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-04T06:36:48.820231+00:00",
      "resumed_utc": null,
      "slurm_job_id": "335318",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-04T09:44:42.607873+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.8999243378639221,
      "final_avg_tau": 8.036545753479004,
      "final_avg_sigma_n": 19.411176681518555,
      "shear_loading_stop_time": 0.0549268014729023,
      "shear_loading_stop_displacement": 1.5927379131317139
    },
    "input_sha256": "942754c79a42da06b1bc48350deebe491309a28be9185ded32addea70ef8f2ef",
    "compared_committed_case": "cases/rsf_0175_leading_interp_16.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0176",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0176",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-06T01:52:31.380986+00:00",
      "resumed_utc": null,
      "slurm_job_id": "344701",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-06T05:00:02.768820+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.9228523373603821,
      "final_avg_tau": 9.423110008239746,
      "final_avg_sigma_n": 19.87165641784668,
      "shear_loading_stop_time": 0.05648833140730858,
      "shear_loading_stop_displacement": 1.8134946823120117
    },
    "input_sha256": "ed7ee6908e3d3aa56472e7f310414880618ae3b51d4e3c541e437d79b701bc30",
    "compared_committed_case": "cases/rsf_0176_ramp_time_01.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0177",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0177",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-06T01:52:30.683919+00:00",
      "resumed_utc": null,
      "slurm_job_id": "344701",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-06T05:29:32.289009+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.9749326109886169,
      "final_avg_tau": 9.509157180786133,
      "final_avg_sigma_n": 20.075693130493164,
      "shear_loading_stop_time": 0.05909688025712967,
      "shear_loading_stop_displacement": 1.8617538213729858
    },
    "input_sha256": "a693145b3e3b4357c96c44d2f5d6d26d2c24509950c01958ebe6e67a9cf4d3ee",
    "compared_committed_case": "cases/rsf_0177_ramp_time_02.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0178",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0178",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-06T01:52:31.357603+00:00",
      "resumed_utc": null,
      "slurm_job_id": "344701",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-06T05:26:33.209153+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.9568931460380554,
      "final_avg_tau": 9.416423797607422,
      "final_avg_sigma_n": 19.86472511291504,
      "shear_loading_stop_time": 0.061147429049015045,
      "shear_loading_stop_displacement": 1.8412665128707886
    },
    "input_sha256": "5a90a9f542692e1b2dcefb87bd77abde31aa94a9b384e4cd26ec6c69eb47610d",
    "compared_committed_case": "cases/rsf_0178_ramp_time_03.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0179",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0179",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-06T01:52:31.450555+00:00",
      "resumed_utc": null,
      "slurm_job_id": "344701",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-06T05:04:26.388039+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.9591529965400696,
      "final_avg_tau": 9.444843292236328,
      "final_avg_sigma_n": 20.084592819213867,
      "shear_loading_stop_time": 0.0636884793639183,
      "shear_loading_stop_displacement": 1.870872139930725
    },
    "input_sha256": "1332294769832da3f9fd560bd7496ef172cef2eeb58105c8c85fa1546eb5a888",
    "compared_committed_case": "cases/rsf_0179_ramp_time_04.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0180",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0180",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-06T01:52:31.431551+00:00",
      "resumed_utc": null,
      "slurm_job_id": "344701",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-06T05:05:55.376310+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.9619030952453613,
      "final_avg_tau": 9.442529678344727,
      "final_avg_sigma_n": 20.043132781982422,
      "shear_loading_stop_time": 0.0658470168709755,
      "shear_loading_stop_displacement": 1.8626426458358765
    },
    "input_sha256": "6318e55e2aaa749663e404a076d10fde7cf5ba96c4bb93ebf0f8c6320b817c5d",
    "compared_committed_case": "cases/rsf_0180_ramp_time_05.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0181",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0181",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-06T01:52:31.393930+00:00",
      "resumed_utc": null,
      "slurm_job_id": "344701",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-06T05:41:23.215823+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.9284253716468811,
      "final_avg_tau": 9.537848472595215,
      "final_avg_sigma_n": 20.197036743164062,
      "shear_loading_stop_time": 0.06787055730819702,
      "shear_loading_stop_displacement": 1.8448082208633423
    },
    "input_sha256": "4807ac7d1c92b1e7bea5fdc868f258fa644d9f9905aadf0e1fc54ed5b40e9141",
    "compared_committed_case": "cases/rsf_0181_ramp_time_06.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0182",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0182",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-06T01:52:31.560621+00:00",
      "resumed_utc": null,
      "slurm_job_id": "344701",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-06T05:32:13.254638+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.9314860105514526,
      "final_avg_tau": 9.335691452026367,
      "final_avg_sigma_n": 19.93031883239746,
      "shear_loading_stop_time": 0.0696960911154747,
      "shear_loading_stop_displacement": 1.8148400783538818
    },
    "input_sha256": "12acb7a4a99ce0e90ddfa028bd55326c810f2fe2bb549f8154c76da58ecd2d6d",
    "compared_committed_case": "cases/rsf_0182_ramp_time_07.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0183",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0183",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-06T01:52:31.390765+00:00",
      "resumed_utc": null,
      "slurm_job_id": "344701",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-06T05:11:14.464672+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.9242396354675293,
      "final_avg_tau": 9.509464263916016,
      "final_avg_sigma_n": 20.351131439208984,
      "shear_loading_stop_time": 0.07206463813781738,
      "shear_loading_stop_displacement": 1.826559066772461
    },
    "input_sha256": "ce3dfdc209764ae556b183f67af0662fcbdc897ca98e538462453cb466a0b014",
    "compared_committed_case": "cases/rsf_0183_ramp_time_08.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0184",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0184",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-06T01:52:31.660697+00:00",
      "resumed_utc": null,
      "slurm_job_id": "344701",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-06T05:03:19.948288+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.8990779519081116,
      "final_avg_tau": 9.53100872039795,
      "final_avg_sigma_n": 20.000356674194336,
      "shear_loading_stop_time": 0.0741271823644638,
      "shear_loading_stop_displacement": 1.8168468475341797
    },
    "input_sha256": "068fc7bc5825037b92d2a18df580399c433bb119ceaab3935b9b9f445d11c997",
    "compared_committed_case": "cases/rsf_0184_ramp_time_09.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0185",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0185",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-06T01:52:31.814503+00:00",
      "resumed_utc": null,
      "slurm_job_id": "344701",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-06T05:26:24.938130+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.9126901030540466,
      "final_avg_tau": 9.5297269821167,
      "final_avg_sigma_n": 20.211421966552734,
      "shear_loading_stop_time": 0.07636673003435135,
      "shear_loading_stop_displacement": 1.819146990776062
    },
    "input_sha256": "fe0df5827a269ca47d013ef451d7111114c9e9db91eb0e7e85f609fb985b1bd4",
    "compared_committed_case": "cases/rsf_0185_ramp_time_10.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0186",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0186",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-06T01:52:31.619993+00:00",
      "resumed_utc": null,
      "slurm_job_id": "344701",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-06T05:30:25.332938+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.8756225109100342,
      "final_avg_tau": 9.592875480651855,
      "final_avg_sigma_n": 20.20928382873535,
      "shear_loading_stop_time": 0.07821475714445114,
      "shear_loading_stop_displacement": 1.7985212802886963
    },
    "input_sha256": "83ed1a8361c0f7d261b5c49d52eccb38ce6bc9285d8bb8a5ee5d6d4673c55b3a",
    "compared_committed_case": "cases/rsf_0186_ramp_time_11.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0187",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0187",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-06T01:52:30.982071+00:00",
      "resumed_utc": null,
      "slurm_job_id": "344701",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-06T05:04:35.178029+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.8703054189682007,
      "final_avg_tau": 9.498175621032715,
      "final_avg_sigma_n": 20.22605323791504,
      "shear_loading_stop_time": 0.08005080372095108,
      "shear_loading_stop_displacement": 1.779255986213684
    },
    "input_sha256": "f11bab01d0bc2482e83e2cf3697985fd1a0680386c466710ba52e75276ed6655",
    "compared_committed_case": "cases/rsf_0187_ramp_time_12.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0188",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0188",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-06T01:52:31.662429+00:00",
      "resumed_utc": null,
      "slurm_job_id": "344701",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-06T05:03:25.764503+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.8749579191207886,
      "final_avg_tau": 9.542644500732422,
      "final_avg_sigma_n": 20.364099502563477,
      "shear_loading_stop_time": 0.08229935169219971,
      "shear_loading_stop_displacement": 1.7836883068084717
    },
    "input_sha256": "d7b5bbad59e554b855104ecfb285a7df530c81410bb37a7d074ae3353996e946",
    "compared_committed_case": "cases/rsf_0188_ramp_time_13.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0189",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0189",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-06T01:52:31.583614+00:00",
      "resumed_utc": null,
      "slurm_job_id": "344701",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-06T05:27:32.020471+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.8473581075668335,
      "final_avg_tau": 9.449108123779297,
      "final_avg_sigma_n": 20.04161262512207,
      "shear_loading_stop_time": 0.08384738117456436,
      "shear_loading_stop_displacement": 1.752342700958252
    },
    "input_sha256": "9099dea47f5ff748e127d2419cd6474a6de5977f7365cd164331a6f03ac3c09a",
    "compared_committed_case": "cases/rsf_0189_ramp_time_14.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0190",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0190",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-06T01:52:30.997627+00:00",
      "resumed_utc": null,
      "slurm_job_id": "344701",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-06T05:27:58.900129+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.8521618247032166,
      "final_avg_tau": 9.412732124328613,
      "final_avg_sigma_n": 20.00151252746582,
      "shear_loading_stop_time": 0.08608991652727127,
      "shear_loading_stop_displacement": 1.7573912143707275
    },
    "input_sha256": "d285bd9cf54b3b855da9db24ffb1f9d3fdaad9b7683b16b65d060526bf2fb039",
    "compared_committed_case": "cases/rsf_0190_ramp_time_15.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0191",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0191",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-06T01:52:31.698790+00:00",
      "resumed_utc": null,
      "slurm_job_id": "344701",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-06T05:04:57.098936+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.8532226085662842,
      "final_avg_tau": 9.537036895751953,
      "final_avg_sigma_n": 20.01796531677246,
      "shear_loading_stop_time": 0.08850797265768051,
      "shear_loading_stop_displacement": 1.7700092792510986
    },
    "input_sha256": "1d3546a318c8cbe52321aaee040801b7609a484600c6861315a2b48480945b25",
    "compared_committed_case": "cases/rsf_0191_ramp_time_16.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0192",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0192",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-06T20:18:27.347927+00:00",
      "resumed_utc": null,
      "slurm_job_id": "347830",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-06T23:27:02.574047+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.9543071985244751,
      "final_avg_tau": 9.580547332763672,
      "final_avg_sigma_n": 19.923870086669922,
      "shear_loading_stop_time": 0.05685583874583244,
      "shear_loading_stop_displacement": 1.862363576889038
    },
    "input_sha256": "6824b751088d008c249a4f9708e0105b56e74470809b6a1ae26f74ca06262b84",
    "compared_committed_case": "cases/rsf_0192_chamfer_depth_01.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0193",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0193",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-06T20:18:26.761989+00:00",
      "resumed_utc": null,
      "slurm_job_id": "347830",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-06T23:52:28.052090+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.9137063026428223,
      "final_avg_tau": 9.442240715026855,
      "final_avg_sigma_n": 19.810087203979492,
      "shear_loading_stop_time": 0.05644483119249344,
      "shear_loading_stop_displacement": 1.8075140714645386
    },
    "input_sha256": "39042b48ebfeaed5443a5aabeb9058b53b1016ea13cc50030f8dd63afef4ce3c",
    "compared_committed_case": "cases/rsf_0193_chamfer_depth_02.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0194",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0194",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-06T20:18:27.422852+00:00",
      "resumed_utc": null,
      "slurm_job_id": "347830",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-06T23:49:33.225212+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.9711132645606995,
      "final_avg_tau": 9.420351028442383,
      "final_avg_sigma_n": 20.15895652770996,
      "shear_loading_stop_time": 0.05691434070467949,
      "shear_loading_stop_displacement": 1.8700772523880005
    },
    "input_sha256": "c81d640d318935bbb698d62f721551e7f2d2b9abdf4f1a9dd181c78a1ac677d1",
    "compared_committed_case": "cases/rsf_0194_chamfer_depth_03.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0195",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0195",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-06T20:18:27.450373+00:00",
      "resumed_utc": null,
      "slurm_job_id": "347830",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-06T23:27:08.873931+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.9864993095397949,
      "final_avg_tau": 9.410676956176758,
      "final_avg_sigma_n": 19.93459701538086,
      "shear_loading_stop_time": 0.05693084001541138,
      "shear_loading_stop_displacement": 1.8722797632217407
    },
    "input_sha256": "99e914810c9805734960ceb083f4d1205b86c7b09902be40251889b66982b225",
    "compared_committed_case": "cases/rsf_0195_chamfer_depth_04.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0196",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0196",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-06T20:18:28.253323+00:00",
      "resumed_utc": null,
      "slurm_job_id": "347830",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-06T23:26:11.386956+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.9205519556999207,
      "final_avg_tau": 9.481534004211426,
      "final_avg_sigma_n": 20.200849533081055,
      "shear_loading_stop_time": 0.05646283179521561,
      "shear_loading_stop_displacement": 1.8099976778030396
    },
    "input_sha256": "7036052b8b1fcb4003275b3ee5ca0c7372a4edcf486fef36223444d8bec473cc",
    "compared_committed_case": "cases/rsf_0196_chamfer_depth_05.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0197",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0197",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-06T20:18:27.653094+00:00",
      "resumed_utc": null,
      "slurm_job_id": "347830",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-06T23:53:10.495316+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.9174985289573669,
      "final_avg_tau": 9.391523361206055,
      "final_avg_sigma_n": 20.16341209411621,
      "shear_loading_stop_time": 0.056369829922914505,
      "shear_loading_stop_displacement": 1.7973711490631104
    },
    "input_sha256": "5951b76638122f74b514bba491a7731b9cb1456d48128aa1bc0e9a6e097957f0",
    "compared_committed_case": "cases/rsf_0197_chamfer_depth_06.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0198",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0198",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-06T20:18:28.344676+00:00",
      "resumed_utc": null,
      "slurm_job_id": "347830",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-06T23:53:37.038405+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.9202345013618469,
      "final_avg_tau": 9.381818771362305,
      "final_avg_sigma_n": 19.960365295410156,
      "shear_loading_stop_time": 0.05638632923364639,
      "shear_loading_stop_displacement": 1.7996199131011963
    },
    "input_sha256": "1708fc057dd0bf632819839a32209e0ec87bd79390c970884940a198100e0345",
    "compared_committed_case": "cases/rsf_0198_chamfer_depth_07.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0199",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0199",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-06T20:18:28.327911+00:00",
      "resumed_utc": null,
      "slurm_job_id": "347830",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-06T23:29:51.618192+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.9652199745178223,
      "final_avg_tau": 9.542125701904297,
      "final_avg_sigma_n": 20.212032318115234,
      "shear_loading_stop_time": 0.05704633891582489,
      "shear_loading_stop_displacement": 1.8873695135116577
    },
    "input_sha256": "bf1a19d1a2e9692228248aa05d850f0274571dbe60348e41f0cdcf6c55636326",
    "compared_committed_case": "cases/rsf_0199_chamfer_depth_08.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0200",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0200",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-06T20:18:28.315950+00:00",
      "resumed_utc": null,
      "slurm_job_id": "347830",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-06T23:27:57.567970+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.9746161103248596,
      "final_avg_tau": 9.380249977111816,
      "final_avg_sigma_n": 19.952266693115234,
      "shear_loading_stop_time": 0.05682734027504921,
      "shear_loading_stop_displacement": 1.8586392402648926
    },
    "input_sha256": "a36f257c3da279b94aa6e4ed74d02947098f9fea8bed4133e9c6bb56b2b7cc89",
    "compared_committed_case": "cases/rsf_0200_chamfer_depth_09.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0201",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0201",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-06T20:18:28.154744+00:00",
      "resumed_utc": null,
      "slurm_job_id": "347830",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-06T23:55:12.086438+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.9020906090736389,
      "final_avg_tau": 9.494974136352539,
      "final_avg_sigma_n": 20.03742790222168,
      "shear_loading_stop_time": 0.056480828672647476,
      "shear_loading_stop_displacement": 1.8123711347579956
    },
    "input_sha256": "86974e3928ce6cacd858d75d368bcc2406ac64e72b4cf047ad50b027ca02c335",
    "compared_committed_case": "cases/rsf_0201_chamfer_depth_10.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0202",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0202",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-06T20:18:28.374740+00:00",
      "resumed_utc": null,
      "slurm_job_id": "347830",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-06T23:52:00.334439+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.9209244251251221,
      "final_avg_tau": 9.56311321258545,
      "final_avg_sigma_n": 20.255512237548828,
      "shear_loading_stop_time": 0.056521330028772354,
      "shear_loading_stop_displacement": 1.8178722858428955
    },
    "input_sha256": "c9247dccb9cea5ea970c1e9a5395262968f8dcbd746ea2b4ffddf69263fbcd3d",
    "compared_committed_case": "cases/rsf_0202_chamfer_depth_11.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0203",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0203",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-06T20:18:28.154510+00:00",
      "resumed_utc": null,
      "slurm_job_id": "347830",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-06T23:29:21.561006+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.9454377293586731,
      "final_avg_tau": 9.523344039916992,
      "final_avg_sigma_n": 20.24747085571289,
      "shear_loading_stop_time": 0.056689340621232986,
      "shear_loading_stop_displacement": 1.8404957056045532
    },
    "input_sha256": "b110c71ecef70bddea4330e0835c356e1ad8f49bd8524b24217cc69dc4e9289a",
    "compared_committed_case": "cases/rsf_0203_chamfer_depth_12.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0204",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0204",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-06T20:18:28.419929+00:00",
      "resumed_utc": null,
      "slurm_job_id": "347830",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-06T23:30:49.967317+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.8820679187774658,
      "final_avg_tau": 9.45284652709961,
      "final_avg_sigma_n": 20.260576248168945,
      "shear_loading_stop_time": 0.05618983134627342,
      "shear_loading_stop_displacement": 1.772710919380188
    },
    "input_sha256": "4250690aed525d78858779217f552ffae614834c5ac1e138b6e0c803471202d7",
    "compared_committed_case": "cases/rsf_0204_chamfer_depth_13.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0205",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0205",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-06T20:18:28.384967+00:00",
      "resumed_utc": null,
      "slurm_job_id": "347830",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-06T23:54:59.999994+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.909276008605957,
      "final_avg_tau": 9.365052223205566,
      "final_avg_sigma_n": 19.75618553161621,
      "shear_loading_stop_time": 0.056371331214904785,
      "shear_loading_stop_displacement": 1.7976679801940918
    },
    "input_sha256": "bd8506d6a5d066dbcca97ba6233b73b608ab6ee668a148cb3d4acde66d6b929f",
    "compared_committed_case": "cases/rsf_0205_chamfer_depth_14.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0206",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0206",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-06T20:18:28.358450+00:00",
      "resumed_utc": null,
      "slurm_job_id": "347830",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-06T23:59:03.704158+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.9493924975395203,
      "final_avg_tau": 9.508580207824707,
      "final_avg_sigma_n": 20.244243621826172,
      "shear_loading_stop_time": 0.05682583898305893,
      "shear_loading_stop_displacement": 1.8585469722747803
    },
    "input_sha256": "a2215281f693b42fd03c577f6d2c8295bf97c315f66824d7e5e773e3e39e790c",
    "compared_committed_case": "cases/rsf_0206_chamfer_depth_15.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0207",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0207",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-06T20:18:27.926734+00:00",
      "resumed_utc": null,
      "slurm_job_id": "347830",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-06T23:30:02.893255+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.9103319644927979,
      "final_avg_tau": 9.532768249511719,
      "final_avg_sigma_n": 20.2957820892334,
      "shear_loading_stop_time": 0.05650782957673073,
      "shear_loading_stop_displacement": 1.8160057067871094
    },
    "input_sha256": "24744ad945c77b288c441f54553451c6edfbf075bf0dc0df1094f2ea57260d62",
    "compared_committed_case": "cases/rsf_0207_chamfer_depth_16.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0208",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0208",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-07T10:42:43.907916+00:00",
      "resumed_utc": null,
      "slurm_job_id": "351867",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-07T13:54:26.949463+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.9920753240585327,
      "final_avg_tau": 9.614864349365234,
      "final_avg_sigma_n": 20.1543025970459,
      "shear_loading_stop_time": 0.09034700691699982,
      "shear_loading_stop_displacement": 1.8528081178665161
    },
    "input_sha256": "b2ff78f8ee912729ccda4e6cc59e782c133e7b5ca917419df9787710132b4ba3",
    "compared_committed_case": "cases/rsf_0208_normal_dip_01.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0209",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0209",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-07T10:42:44.134927+00:00",
      "resumed_utc": null,
      "slurm_job_id": "351867",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-07T14:16:15.410420+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.9742867350578308,
      "final_avg_tau": 9.675185203552246,
      "final_avg_sigma_n": 19.99953842163086,
      "shear_loading_stop_time": 0.09004999697208405,
      "shear_loading_stop_displacement": 1.8396676778793335
    },
    "input_sha256": "94dc0030a7f6916a2775b9b46fe7a8b0fdef99fa01dad9c86f714332b25dcf8f",
    "compared_committed_case": "cases/rsf_0209_normal_dip_02.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0210",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0210",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-07T10:42:43.750850+00:00",
      "resumed_utc": null,
      "slurm_job_id": "351867",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-07T14:20:20.711352+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.9513914585113525,
      "final_avg_tau": 9.71506118774414,
      "final_avg_sigma_n": 20.111576080322266,
      "shear_loading_stop_time": 0.09049700945615768,
      "shear_loading_stop_displacement": 1.8594143390655518
    },
    "input_sha256": "bf1c80e9d80044298ac552728cdf3fd84a8ae711c9f73b48b7dd9d40cffb9360",
    "compared_committed_case": "cases/rsf_0210_normal_dip_03.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0211",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0211",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-07T10:42:43.465539+00:00",
      "resumed_utc": null,
      "slurm_job_id": "351867",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-07T13:48:54.596255+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.9556393027305603,
      "final_avg_tau": 9.632711410522461,
      "final_avg_sigma_n": 20.070505142211914,
      "shear_loading_stop_time": 0.08969298750162125,
      "shear_loading_stop_displacement": 1.8238022327423096
    },
    "input_sha256": "0859329ee6f8397d96ae6439aadef3e46d06688478c946e329c97279dc1a8789",
    "compared_committed_case": "cases/rsf_0211_normal_dip_04.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0212",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0212",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-07T10:42:44.611179+00:00",
      "resumed_utc": null,
      "slurm_job_id": "351867",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-07T13:57:31.071728+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.8972832560539246,
      "final_avg_tau": 9.624053001403809,
      "final_avg_sigma_n": 20.032556533813477,
      "shear_loading_stop_time": 0.08893097937107086,
      "shear_loading_stop_displacement": 1.7893500328063965
    },
    "input_sha256": "64e767e96b0693c52f063e99b2cd0f8e8c2b175086eb58cc1cc25df9466af2ca",
    "compared_committed_case": "cases/rsf_0212_normal_dip_05.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0213",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0213",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-07T10:42:44.512797+00:00",
      "resumed_utc": null,
      "slurm_job_id": "351867",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-07T14:25:13.887204+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.8829912543296814,
      "final_avg_tau": 9.607359886169434,
      "final_avg_sigma_n": 19.88301658630371,
      "shear_loading_stop_time": 0.08890698105096817,
      "shear_loading_stop_displacement": 1.7882870435714722
    },
    "input_sha256": "f686ba486cb161c15f540ceccc436ec027ab3cef13cd3d43fb222c838b7323a2",
    "compared_committed_case": "cases/rsf_0213_normal_dip_06.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0214",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0214",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-07T10:42:44.486423+00:00",
      "resumed_utc": null,
      "slurm_job_id": "351867",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-07T14:22:11.005478+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.8528962731361389,
      "final_avg_tau": 9.656256675720215,
      "final_avg_sigma_n": 20.18146514892578,
      "shear_loading_stop_time": 0.08862946927547455,
      "shear_loading_stop_displacement": 1.7756032943725586
    },
    "input_sha256": "c988c13a7b3bca724400c26587ded7583c63b8dfd60c96be528f1f5ad27c84e7",
    "compared_committed_case": "cases/rsf_0214_normal_dip_07.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0215",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0215",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-07T10:42:44.760293+00:00",
      "resumed_utc": null,
      "slurm_job_id": "351867",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-07T13:57:11.156042+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.8479446172714233,
      "final_avg_tau": 9.639338493347168,
      "final_avg_sigma_n": 20.22722816467285,
      "shear_loading_stop_time": 0.08856196701526642,
      "shear_loading_stop_displacement": 1.772459864616394
    },
    "input_sha256": "d5ae4d133809078742d116349e45e6605a1ce97910a60a7a3269bdef6dcc3a92",
    "compared_committed_case": "cases/rsf_0215_normal_dip_08.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0216",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0216",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-07T10:42:44.122514+00:00",
      "resumed_utc": null,
      "slurm_job_id": "351867",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-07T13:56:48.405489+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.8041795492172241,
      "final_avg_tau": 9.388473510742188,
      "final_avg_sigma_n": 19.756179809570312,
      "shear_loading_stop_time": 0.08749844878911972,
      "shear_loading_stop_displacement": 1.7231192588806152
    },
    "input_sha256": "a8357860de88e802a23eb1244591a43dca50b3e11e08eba8d1c3eade9a0753ad",
    "compared_committed_case": "cases/rsf_0216_normal_dip_09.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0217",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0217",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-07T10:42:44.156791+00:00",
      "resumed_utc": null,
      "slurm_job_id": "351867",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-07T14:16:29.338369+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.7785851359367371,
      "final_avg_tau": 9.68382453918457,
      "final_avg_sigma_n": 19.938207626342773,
      "shear_loading_stop_time": 0.08791995793581009,
      "shear_loading_stop_displacement": 1.7428144216537476
    },
    "input_sha256": "098852003f3fad958597b28a26183e5752aeef6ca68e0389df47b47fa4c905a5",
    "compared_committed_case": "cases/rsf_0217_normal_dip_10.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0218",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0218",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-07T10:42:43.460927+00:00",
      "resumed_utc": null,
      "slurm_job_id": "351867",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-07T14:15:43.132236+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.7634050250053406,
      "final_avg_tau": 9.509796142578125,
      "final_avg_sigma_n": 19.987634658813477,
      "shear_loading_stop_time": 0.08711893856525421,
      "shear_loading_stop_displacement": 1.705257773399353
    },
    "input_sha256": "58fb53721ba064f650b924804adb5d7fb9ff60c4dc9ab6ac45d336ebd4ef9b5c",
    "compared_committed_case": "cases/rsf_0218_normal_dip_11.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0219",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0219",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-07T10:42:44.025190+00:00",
      "resumed_utc": null,
      "slurm_job_id": "351867",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-07T13:50:52.067951+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.7400414943695068,
      "final_avg_tau": 9.541881561279297,
      "final_avg_sigma_n": 19.967039108276367,
      "shear_loading_stop_time": 0.08694194257259369,
      "shear_loading_stop_displacement": 1.696953535079956
    },
    "input_sha256": "200dea0c65d7dcde7c0ac3c0cb8169926e3021e3dd533cf2fa9e55342a9ae9af",
    "compared_committed_case": "cases/rsf_0219_normal_dip_12.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0220",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0220",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-07T10:42:44.031419+00:00",
      "resumed_utc": null,
      "slurm_job_id": "351867",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-07T13:52:55.215260+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.7268763780593872,
      "final_avg_tau": 9.593659400939941,
      "final_avg_sigma_n": 19.87065887451172,
      "shear_loading_stop_time": 0.08728093653917313,
      "shear_loading_stop_displacement": 1.7129613161087036
    },
    "input_sha256": "6349a90834d9cbab84fc9855ec713f59d680fc4391e25ca84c177ff4c0871511",
    "compared_committed_case": "cases/rsf_0220_normal_dip_13.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0221",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0221",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-07T10:42:43.340154+00:00",
      "resumed_utc": null,
      "slurm_job_id": "351867",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-07T14:19:56.227400+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.6726288199424744,
      "final_avg_tau": 9.535358428955078,
      "final_avg_sigma_n": 19.948469161987305,
      "shear_loading_stop_time": 0.08625192195177078,
      "shear_loading_stop_displacement": 1.6640273332595825
    },
    "input_sha256": "70cda151fb7e2a98cbf9c9c9cbaf2a9f0db81f307ac731f98c45af9e48eab617",
    "compared_committed_case": "cases/rsf_0221_normal_dip_14.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0222",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0222",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-07T10:42:43.882646+00:00",
      "resumed_utc": null,
      "slurm_job_id": "351867",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-07T14:15:35.615187+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.6891810894012451,
      "final_avg_tau": 9.538521766662598,
      "final_avg_sigma_n": 19.894014358520508,
      "shear_loading_stop_time": 0.0862504169344902,
      "shear_loading_stop_displacement": 1.663985252380371
    },
    "input_sha256": "e03fcba6c4050b6a9868f1b5f12f664e6acceac998cd790aacff8a7a4eba6f64",
    "compared_committed_case": "cases/rsf_0222_normal_dip_15.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0223",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0223",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-07T10:42:43.738339+00:00",
      "resumed_utc": null,
      "slurm_job_id": "351867",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-07T13:58:16.575272+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.6638837456703186,
      "final_avg_tau": 9.42446517944336,
      "final_avg_sigma_n": 19.755048751831055,
      "shear_loading_stop_time": 0.08573740720748901,
      "shear_loading_stop_displacement": 1.6393001079559326
    },
    "input_sha256": "e088c87b93b28daf4a3fe658ef3dd17ee0d1f867cc36c65596710d8f87748b69",
    "compared_committed_case": "cases/rsf_0223_normal_dip_16.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0224",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0224",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-09T09:45:03.967034+00:00",
      "resumed_utc": null,
      "slurm_job_id": "357396",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-09T12:58:55.510285+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 1.1409077644348145,
      "final_avg_tau": 9.996138572692871,
      "final_avg_sigma_n": 20.224464416503906,
      "shear_loading_stop_time": 0.0941285789012909,
      "shear_loading_stop_displacement": 2.0108625888824463
    },
    "input_sha256": "8e29456f0c49eb6e9a317dbf33c516bed04d8f68c4152d4460598b0a1da976e0",
    "compared_committed_case": "cases/rsf_0224_normal_dip20_outer_01.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0225",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0225",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-09T09:45:03.962378+00:00",
      "resumed_utc": null,
      "slurm_job_id": "357396",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-09T13:22:36.236056+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 1.1383763551712036,
      "final_avg_tau": 9.966721534729004,
      "final_avg_sigma_n": 20.166860580444336,
      "shear_loading_stop_time": 0.09395308047533035,
      "shear_loading_stop_displacement": 2.0039525032043457
    },
    "input_sha256": "4046b7f35a037f84f2af6dbdd47878bfc99a21ca16b353dd50388b3188a44862",
    "compared_committed_case": "cases/rsf_0225_normal_dip20_outer_02.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0226",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0226",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-09T09:45:03.859784+00:00",
      "resumed_utc": null,
      "slurm_job_id": "357396",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-09T13:19:24.411207+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 1.117897868156433,
      "final_avg_tau": 9.847365379333496,
      "final_avg_sigma_n": 20.19581413269043,
      "shear_loading_stop_time": 0.09355857223272324,
      "shear_loading_stop_displacement": 1.98824942111969
    },
    "input_sha256": "2277d8bad035a2ebc598fe2186fd57c9b17abc2571fcf6a2c89ec6e3759eb6ef",
    "compared_committed_case": "cases/rsf_0226_normal_dip20_outer_03.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0227",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0227",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-09T09:45:03.496951+00:00",
      "resumed_utc": null,
      "slurm_job_id": "357396",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-09T12:58:58.008919+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 1.0952709913253784,
      "final_avg_tau": 9.893365859985352,
      "final_avg_sigma_n": 20.100143432617188,
      "shear_loading_stop_time": 0.09331105649471283,
      "shear_loading_stop_displacement": 1.978226661682129
    },
    "input_sha256": "717c95f33897b4c48e2b30d4a3a304ff158068afc27a6445b853865c5808c706",
    "compared_committed_case": "cases/rsf_0227_normal_dip20_outer_04.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0228",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0228",
    "status": {
      "status": "failed",
      "started_utc": "2026-09-09T09:45:03.164008+00:00",
      "resumed_utc": null,
      "slurm_job_id": "357396",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "failed_utc": "2026-09-09T10:37:22.875407+00:00",
      "error": "JaxRuntimeError: RESOURCE_EXHAUSTED: [0] Failed to load in-memory CUBIN (compiled for a different GPU?).: CUDA_ERROR_OUT_OF_MEMORY: out of memory [executable_name='jit_squeeze']"
    },
    "input_sha256": "f464bd637b85dc140c7fbe60115121458784960da206d880c2882a0008e42620",
    "compared_committed_case": "cases/rsf_0228_normal_dip20_outer_05.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0229",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0229",
    "status": {
      "status": "failed",
      "started_utc": "2026-09-09T09:45:03.711537+00:00",
      "resumed_utc": null,
      "slurm_job_id": "357396",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "failed_utc": "2026-09-09T10:45:52.743530+00:00",
      "error": "JaxRuntimeError: RESOURCE_EXHAUSTED: [0] Failed to load in-memory CUBIN (compiled for a different GPU?).: CUDA_ERROR_OUT_OF_MEMORY: out of memory [executable_name='jit_squeeze']"
    },
    "input_sha256": "047c5ab096badbcd99e2061f726efca948fca5276ab9f8a98e676c0f51ff9163",
    "compared_committed_case": "cases/rsf_0229_normal_dip20_outer_06.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0230",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0230",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-09T09:45:03.711998+00:00",
      "resumed_utc": null,
      "slurm_job_id": "357396",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-09T13:25:38.860415+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 1.0211490392684937,
      "final_avg_tau": 9.695457458496094,
      "final_avg_sigma_n": 20.029098510742188,
      "shear_loading_stop_time": 0.09089601784944534,
      "shear_loading_stop_displacement": 1.8768476247787476
    },
    "input_sha256": "9b707bf5979fe1e62612a45407bfa557bd21f1f8694b3178376f0fd40b7d273d",
    "compared_committed_case": "cases/rsf_0230_normal_dip20_outer_07.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0231",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0231",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-09T09:45:03.772596+00:00",
      "resumed_utc": null,
      "slurm_job_id": "357396",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-09T13:00:57.691544+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 1.0423980951309204,
      "final_avg_tau": 9.641324996948242,
      "final_avg_sigma_n": 20.211395263671875,
      "shear_loading_stop_time": 0.09130101650953293,
      "shear_loading_stop_displacement": 1.8943322896957397
    },
    "input_sha256": "d9c7e4ac43047f92eb53c3ce0d4538b2a23961efe513c8380d62baa9a9259807",
    "compared_committed_case": "cases/rsf_0231_normal_dip20_outer_08.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0232",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0232",
    "status": {
      "status": "failed",
      "started_utc": "2026-09-09T09:45:02.724520+00:00",
      "resumed_utc": null,
      "slurm_job_id": "357396",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "failed_utc": "2026-09-09T10:36:49.768804+00:00",
      "error": "JaxRuntimeError: RESOURCE_EXHAUSTED: [0] Failed to load in-memory CUBIN (compiled for a different GPU?).: CUDA_ERROR_OUT_OF_MEMORY: out of memory [executable_name='jit_squeeze']"
    },
    "input_sha256": "460000a7875c955f4f5d33a12cfce10900b04b04605a4e760eab9efb966a2c5b",
    "compared_committed_case": "cases/rsf_0232_normal_dip20_outer_09.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0233",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0233",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-09T09:45:02.282592+00:00",
      "resumed_utc": null,
      "slurm_job_id": "357396",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-09T13:22:08.883944+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.6244913935661316,
      "final_avg_tau": 9.457490921020508,
      "final_avg_sigma_n": 19.77810287475586,
      "shear_loading_stop_time": 0.08577641099691391,
      "shear_loading_stop_displacement": 1.6411967277526855
    },
    "input_sha256": "23560b7bda32ca6bc04e08c10462c2cffe448d89b9df519cf43aaabf528f5156",
    "compared_committed_case": "cases/rsf_0233_normal_dip20_outer_10.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0234",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0234",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-09T09:45:02.832270+00:00",
      "resumed_utc": null,
      "slurm_job_id": "357396",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-09T13:25:24.696222+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.594499409198761,
      "final_avg_tau": 9.613368034362793,
      "final_avg_sigma_n": 19.864730834960938,
      "shear_loading_stop_time": 0.08557990938425064,
      "shear_loading_stop_displacement": 1.6317082643508911
    },
    "input_sha256": "412841f9e6becd624940f423a6b12ce117c88ad5b1d127d8404999513a19a0ab",
    "compared_committed_case": "cases/rsf_0234_normal_dip20_outer_11.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0235",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0235",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-09T09:45:02.362693+00:00",
      "resumed_utc": null,
      "slurm_job_id": "357396",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-09T12:54:26.000359+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.5751206874847412,
      "final_avg_tau": 9.508271217346191,
      "final_avg_sigma_n": 19.81775665283203,
      "shear_loading_stop_time": 0.08520639687776566,
      "shear_loading_stop_displacement": 1.6136001348495483
    },
    "input_sha256": "6b007d57a35f83403db4ee8c70fd43af7438375ab3a599972584118d6da38063",
    "compared_committed_case": "cases/rsf_0235_normal_dip20_outer_12.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0236",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0236",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-09T09:45:03.802513+00:00",
      "resumed_utc": null,
      "slurm_job_id": "357396",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-09T12:54:57.472284+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.557550311088562,
      "final_avg_tau": 9.434618949890137,
      "final_avg_sigma_n": 19.73223876953125,
      "shear_loading_stop_time": 0.08460938930511475,
      "shear_loading_stop_displacement": 1.5844229459762573
    },
    "input_sha256": "f223cd05f6b86844decfe81b0171ade394746c8a651dc584635e4d0957ce731c",
    "compared_committed_case": "cases/rsf_0236_normal_dip20_outer_13.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0237",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0237",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-09T09:45:04.055225+00:00",
      "resumed_utc": null,
      "slurm_job_id": "357396",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-09T13:18:04.574734+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.5565697550773621,
      "final_avg_tau": 9.660637855529785,
      "final_avg_sigma_n": 20.171184539794922,
      "shear_loading_stop_time": 0.08523190021514893,
      "shear_loading_stop_displacement": 1.6147907972335815
    },
    "input_sha256": "ff5842db410c436224f38d4ce61777ff97a997806b6d7bc5fefa5da940fde3cb",
    "compared_committed_case": "cases/rsf_0237_normal_dip20_outer_14.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0238",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0238",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-09T09:45:03.498278+00:00",
      "resumed_utc": null,
      "slurm_job_id": "357396",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-09T13:22:54.658010+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.5458155870437622,
      "final_avg_tau": 9.586414337158203,
      "final_avg_sigma_n": 20.022687911987305,
      "shear_loading_stop_time": 0.08501590043306351,
      "shear_loading_stop_displacement": 1.60428786277771
    },
    "input_sha256": "0bb59a57cb6c7755fe7d9a297de602eaa5c0fb46cd050858945407ffde88df2c",
    "compared_committed_case": "cases/rsf_0238_normal_dip20_outer_15.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0239",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0239",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-09T09:45:04.143181+00:00",
      "resumed_utc": null,
      "slurm_job_id": "357396",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-09T12:53:59.228626+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.5392873287200928,
      "final_avg_tau": 9.578230857849121,
      "final_avg_sigma_n": 20.08419418334961,
      "shear_loading_stop_time": 0.08498740196228027,
      "shear_loading_stop_displacement": 1.6029183864593506
    },
    "input_sha256": "d7ba5583951dd8657ace4f9fc474f8756d4b06b59b2f525549f7620f29e03efa",
    "compared_committed_case": "cases/rsf_0239_normal_dip20_outer_16.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0240",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0240",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-12T02:10:57.988328+00:00",
      "resumed_utc": null,
      "slurm_job_id": "377760",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-12T05:22:06.655384+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 1.2684425115585327,
      "final_avg_tau": 8.19282054901123,
      "final_avg_sigma_n": 16.796899795532227,
      "shear_loading_stop_time": 0.09101302176713943,
      "shear_loading_stop_displacement": 1.8819488286972046
    },
    "input_sha256": "c5618ee9a6c6e0155ef489bdba9e4e29aea705b85f10b922e2b58093e7332e06",
    "compared_committed_case": "cases/rsf_0240_normal_stress_01.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0241",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0241",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-12T02:10:58.066882+00:00",
      "resumed_utc": null,
      "slurm_job_id": "377760",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-12T05:54:22.533149+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 1.3269176483154297,
      "final_avg_tau": 8.691728591918945,
      "final_avg_sigma_n": 17.686254501342773,
      "shear_loading_stop_time": 0.09301255643367767,
      "shear_loading_stop_displacement": 1.9661213159561157
    },
    "input_sha256": "80a787a55e439c96513dee079af7c9bb8cd38ec4245728bbb39d26d537660f97",
    "compared_committed_case": "cases/rsf_0241_normal_stress_02.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0242",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0242",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-12T02:10:58.048271+00:00",
      "resumed_utc": null,
      "slurm_job_id": "377760",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-12T05:50:36.127781+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 1.373571515083313,
      "final_avg_tau": 9.159491539001465,
      "final_avg_sigma_n": 18.785512924194336,
      "shear_loading_stop_time": 0.09552060812711716,
      "shear_loading_stop_displacement": 2.0642881393432617
    },
    "input_sha256": "c10a479c9e07af1d77bbf642ee62f124b885aeb0caa0bdebefb5464827564488",
    "compared_committed_case": "cases/rsf_0242_normal_stress_03.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0243",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0243",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-12T02:10:57.546616+00:00",
      "resumed_utc": null,
      "slurm_job_id": "377760",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-12T05:26:20.145586+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 1.4377994537353516,
      "final_avg_tau": 9.785614967346191,
      "final_avg_sigma_n": 19.775114059448242,
      "shear_loading_stop_time": 0.09846816956996918,
      "shear_loading_stop_displacement": 2.1678054332733154
    },
    "input_sha256": "811cfd0542d6d28aff0887aa489cfd905e657d7fe85431859624d0333e342ed6",
    "compared_committed_case": "cases/rsf_0243_normal_stress_04.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0244",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0244",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-12T02:10:57.872054+00:00",
      "resumed_utc": null,
      "slurm_job_id": "377760",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-12T05:18:49.399499+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 1.4767100811004639,
      "final_avg_tau": 10.292813301086426,
      "final_avg_sigma_n": 20.685251235961914,
      "shear_loading_stop_time": 0.10218673944473267,
      "shear_loading_stop_displacement": 2.277751922607422
    },
    "input_sha256": "57fba100521e6d539dadb9b6d149c54a6ccf45d8cbd40636e90eaffb5a403fb3",
    "compared_committed_case": "cases/rsf_0244_normal_stress_05.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0245",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0245",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-12T02:10:57.736618+00:00",
      "resumed_utc": null,
      "slurm_job_id": "377760",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-12T05:49:59.432335+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 1.5047699213027954,
      "final_avg_tau": 10.6891450881958,
      "final_avg_sigma_n": 21.503164291381836,
      "shear_loading_stop_time": 0.10476379096508026,
      "shear_loading_stop_displacement": 2.339081287384033
    },
    "input_sha256": "2afb4b6ca113d3bed70a2135b793826658b91def49a95618707c1e3570b9b7f9",
    "compared_committed_case": "cases/rsf_0245_normal_stress_06.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0246",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0246",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-12T02:10:57.769735+00:00",
      "resumed_utc": null,
      "slurm_job_id": "377760",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-12T05:46:31.236752+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 1.5059010982513428,
      "final_avg_tau": 11.277653694152832,
      "final_avg_sigma_n": 22.296123504638672,
      "shear_loading_stop_time": 0.10935088247060776,
      "shear_loading_stop_displacement": 2.415860176086426
    },
    "input_sha256": "d2851518cb4dcad8d756eb51f624f98671504202b40f982967492c0d763e9f1d",
    "compared_committed_case": "cases/rsf_0246_normal_stress_07.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0247",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0247",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-12T02:10:57.142343+00:00",
      "resumed_utc": null,
      "slurm_job_id": "377760",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-12T05:28:08.700038+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 1.4710158109664917,
      "final_avg_tau": 11.83879566192627,
      "final_avg_sigma_n": 23.3287353515625,
      "shear_loading_stop_time": 0.11483199149370193,
      "shear_loading_stop_displacement": 2.4499692916870117
    },
    "input_sha256": "8ff8e625fb6e217b3c40fddcd316e941e15268df3469162429c92da6edde9ee8",
    "compared_committed_case": "cases/rsf_0247_normal_stress_08.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0248",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0248",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-12T02:10:57.985595+00:00",
      "resumed_utc": null,
      "slurm_job_id": "377760",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-12T05:25:35.266038+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 1.393791675567627,
      "final_avg_tau": 12.393259048461914,
      "final_avg_sigma_n": 24.564504623413086,
      "shear_loading_stop_time": null,
      "shear_loading_stop_displacement": null
    },
    "input_sha256": "72042c20e545f0e231470abf062c204b1930bb9cc83c7f60806f75959ba5e48f",
    "compared_committed_case": "cases/rsf_0248_normal_stress_09.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0249",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0249",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-12T02:10:57.379808+00:00",
      "resumed_utc": null,
      "slurm_job_id": "377760",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-12T05:47:51.595056+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 1.3396718502044678,
      "final_avg_tau": 12.87565803527832,
      "final_avg_sigma_n": 25.47616958618164,
      "shear_loading_stop_time": null,
      "shear_loading_stop_displacement": null
    },
    "input_sha256": "a5ff60bedd4c96719537e1dbe3a5e1b3804ac55001f4b03597c4f41033544d69",
    "compared_committed_case": "cases/rsf_0249_normal_stress_10.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0250",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0250",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-12T02:10:58.050411+00:00",
      "resumed_utc": null,
      "slurm_job_id": "377760",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-12T05:50:16.650991+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 1.2509067058563232,
      "final_avg_tau": 13.379622459411621,
      "final_avg_sigma_n": 26.63979148864746,
      "shear_loading_stop_time": null,
      "shear_loading_stop_displacement": null
    },
    "input_sha256": "de28429224858d78e42c159b63073c4e02ebff9bf3e293c1e85a412f2b4ea40d",
    "compared_committed_case": "cases/rsf_0250_normal_stress_11.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0251",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0251",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-12T02:10:57.455651+00:00",
      "resumed_utc": null,
      "slurm_job_id": "377760",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-12T05:19:46.298525+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 1.2139575481414795,
      "final_avg_tau": 13.72403621673584,
      "final_avg_sigma_n": 27.3480281829834,
      "shear_loading_stop_time": null,
      "shear_loading_stop_displacement": null
    },
    "input_sha256": "1bc124e2336b7f911d9f6c61adb2f391686dcffc835926fa1400ab873c780f63",
    "compared_committed_case": "cases/rsf_0251_normal_stress_12.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0252",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0252",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-12T02:10:57.975500+00:00",
      "resumed_utc": null,
      "slurm_job_id": "377760",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-12T05:19:47.078948+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 1.1934430599212646,
      "final_avg_tau": 14.183801651000977,
      "final_avg_sigma_n": 28.644954681396484,
      "shear_loading_stop_time": null,
      "shear_loading_stop_displacement": null
    },
    "input_sha256": "e547c5160161490516a483d407133e5ceeb38217a92cc46167e8a175f7fb9786",
    "compared_committed_case": "cases/rsf_0252_normal_stress_13.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0253",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0253",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-12T02:10:58.065408+00:00",
      "resumed_utc": null,
      "slurm_job_id": "377760",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-12T05:50:08.103396+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 1.215369462966919,
      "final_avg_tau": 14.372161865234375,
      "final_avg_sigma_n": 30.016630172729492,
      "shear_loading_stop_time": null,
      "shear_loading_stop_displacement": null
    },
    "input_sha256": "8145e9f6f763b64f3d83097c804346e419ee72194cba74b74fa66aa1b47b9278",
    "compared_committed_case": "cases/rsf_0253_normal_stress_14.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0254",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0254",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-12T02:10:58.285465+00:00",
      "resumed_utc": null,
      "slurm_job_id": "377760",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-12T05:51:00.982136+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 1.2222535610198975,
      "final_avg_tau": 14.595646858215332,
      "final_avg_sigma_n": 30.805185317993164,
      "shear_loading_stop_time": null,
      "shear_loading_stop_displacement": null
    },
    "input_sha256": "bd36b499d8bb864a5af5f1b210285b3c5fa92d9610738dbbec354c680fb86824",
    "compared_committed_case": "cases/rsf_0254_normal_stress_15.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0255",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0255",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-12T02:10:57.979204+00:00",
      "resumed_utc": null,
      "slurm_job_id": "377760",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-12T05:26:55.816270+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 1.2429137229919434,
      "final_avg_tau": 14.902139663696289,
      "final_avg_sigma_n": 32.13766098022461,
      "shear_loading_stop_time": null,
      "shear_loading_stop_displacement": null
    },
    "input_sha256": "427139d28109084bcd901f8e3978ac11a1c3735f1ffd668d61859bb0204e3428",
    "compared_committed_case": "cases/rsf_0255_normal_stress_16.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0256",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0256",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-15T06:59:31.696352+00:00",
      "resumed_utc": null,
      "slurm_job_id": "387936",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-15T10:06:29.755863+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 1.1939189434051514,
      "final_avg_tau": 7.738452911376953,
      "final_avg_sigma_n": 15.728978157043457,
      "shear_loading_stop_time": 0.08854846656322479,
      "shear_loading_stop_displacement": 1.7718784809112549
    },
    "input_sha256": "f403f89f11e135a4c3f1f3a26683142f02fc1771c2054ef205599ed7c90b4b34",
    "compared_committed_case": "cases/rsf_0256_leading_transition_01.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0257",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0257",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-15T06:59:31.610824+00:00",
      "resumed_utc": null,
      "slurm_job_id": "387936",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-15T11:40:11.242994+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 1.1652920246124268,
      "final_avg_tau": 7.665896892547607,
      "final_avg_sigma_n": 15.748586654663086,
      "shear_loading_stop_time": 0.08801595866680145,
      "shear_loading_stop_displacement": 1.7472529411315918
    },
    "input_sha256": "d47c44957d494ea806fabdcb2dce936d779c79a11b8a45dd135bcffc61408d17",
    "compared_committed_case": "cases/rsf_0257_leading_transition_02.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0258",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0258",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-15T06:59:31.806889+00:00",
      "resumed_utc": null,
      "slurm_job_id": "387936",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-15T10:36:04.886856+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 1.194219708442688,
      "final_avg_tau": 7.704245567321777,
      "final_avg_sigma_n": 15.885099411010742,
      "shear_loading_stop_time": 0.08839397132396698,
      "shear_loading_stop_displacement": 1.7647435665130615
    },
    "input_sha256": "5774fa56f2bbb0c699d93b84633f73acdf21ce467304b481ca7a74dddd73520c",
    "compared_committed_case": "cases/rsf_0258_leading_transition_03.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0259",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0259",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-15T06:59:31.201141+00:00",
      "resumed_utc": null,
      "slurm_job_id": "387936",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-15T10:15:12.486030+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 1.1737933158874512,
      "final_avg_tau": 7.619418621063232,
      "final_avg_sigma_n": 15.740490913391113,
      "shear_loading_stop_time": 0.08803246170282364,
      "shear_loading_stop_displacement": 1.7480345964431763
    },
    "input_sha256": "27fe25e1dfe60d73b82c265268beda3d4e7c0c60eb8cc6ef780d7bc9a6b857dc",
    "compared_committed_case": "cases/rsf_0259_leading_transition_04.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0260",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0260",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-15T06:59:32.285313+00:00",
      "resumed_utc": null,
      "slurm_job_id": "387936",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-15T10:12:07.262300+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 1.1350133419036865,
      "final_avg_tau": 7.6655402183532715,
      "final_avg_sigma_n": 16.01402473449707,
      "shear_loading_stop_time": 0.08696894347667694,
      "shear_loading_stop_displacement": 1.6982073783874512
    },
    "input_sha256": "478070433bd2317e374709e1e9deceee92c301cf7ed688df40f9318fb49f8caf",
    "compared_committed_case": "cases/rsf_0260_leading_transition_05.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0261",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0261",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-15T06:59:32.267518+00:00",
      "resumed_utc": null,
      "slurm_job_id": "387936",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-15T10:42:12.088260+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 1.1399587392807007,
      "final_avg_tau": 7.583066463470459,
      "final_avg_sigma_n": 15.708919525146484,
      "shear_loading_stop_time": 0.08741745352745056,
      "shear_loading_stop_displacement": 1.719359040260315
    },
    "input_sha256": "0175de9dc31a26a20617f5c86a164b9b08ecc156bd2537343ab05f788ee6006c",
    "compared_committed_case": "cases/rsf_0261_leading_transition_06.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0262",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0262",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-15T06:59:32.185093+00:00",
      "resumed_utc": null,
      "slurm_job_id": "387936",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-15T10:38:20.542027+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 1.1389104127883911,
      "final_avg_tau": 7.607100009918213,
      "final_avg_sigma_n": 15.656625747680664,
      "shear_loading_stop_time": 0.08740995079278946,
      "shear_loading_stop_displacement": 1.7190041542053223
    },
    "input_sha256": "395f7ec86951fb8d6684482aa6e8cfca592c59aa436217b76cc57e22bca71ff5",
    "compared_committed_case": "cases/rsf_0262_leading_transition_07.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0263",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0263",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-15T06:59:31.810017+00:00",
      "resumed_utc": null,
      "slurm_job_id": "387936",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-15T10:15:18.726171+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 1.1364094018936157,
      "final_avg_tau": 7.558698654174805,
      "final_avg_sigma_n": 15.748541831970215,
      "shear_loading_stop_time": 0.08737695217132568,
      "shear_loading_stop_displacement": 1.7174352407455444
    },
    "input_sha256": "b5824dc96372b706d5400294b2a2ecace24aad96088b5bf2101afefd42a5e020",
    "compared_committed_case": "cases/rsf_0263_leading_transition_08.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0264",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0264",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-15T06:59:31.840412+00:00",
      "resumed_utc": null,
      "slurm_job_id": "387936",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-15T10:14:28.257177+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 1.096235990524292,
      "final_avg_tau": 7.5685014724731445,
      "final_avg_sigma_n": 15.819682121276855,
      "shear_loading_stop_time": 0.08635693043470383,
      "shear_loading_stop_displacement": 1.6690819263458252
    },
    "input_sha256": "d9a8963f0c5d9e75c786af84d4ad1833f43f01854cfcf5afafc40a4d01ff71c8",
    "compared_committed_case": "cases/rsf_0264_leading_transition_09.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0265",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0265",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-15T06:59:32.374590+00:00",
      "resumed_utc": null,
      "slurm_job_id": "387936",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-15T10:35:15.082619+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 1.0971248149871826,
      "final_avg_tau": 7.461377143859863,
      "final_avg_sigma_n": 15.527128219604492,
      "shear_loading_stop_time": 0.08649642765522003,
      "shear_loading_stop_displacement": 1.675732135772705
    },
    "input_sha256": "0492724fe860984f69423b5a7fe040f6c292e478a6b96e1059275c91c4b166c3",
    "compared_committed_case": "cases/rsf_0265_leading_transition_10.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0266",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0266",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-15T06:59:32.386499+00:00",
      "resumed_utc": null,
      "slurm_job_id": "387936",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-15T11:41:16.044439+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 1.0954277515411377,
      "final_avg_tau": 7.518389701843262,
      "final_avg_sigma_n": 15.838421821594238,
      "shear_loading_stop_time": 0.08635693043470383,
      "shear_loading_stop_displacement": 1.6690618991851807
    },
    "input_sha256": "35f41bfcc2b8f3ff7199e9cfc43a7720bef97daff726f1ebc8754155a670a0b7",
    "compared_committed_case": "cases/rsf_0266_leading_transition_11.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0267",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0267",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-15T06:59:32.507194+00:00",
      "resumed_utc": null,
      "slurm_job_id": "387936",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-15T10:11:02.817956+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 1.0713274478912354,
      "final_avg_tau": 7.388880252838135,
      "final_avg_sigma_n": 15.480347633361816,
      "shear_loading_stop_time": 0.0858469232916832,
      "shear_loading_stop_displacement": 1.644577145576477
    },
    "input_sha256": "91204a37f9ee33693f73e4f1617ae077959d1a8f9e8d06595f2f010cd33d3e85",
    "compared_committed_case": "cases/rsf_0267_leading_transition_12.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0268",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0268",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-15T06:59:32.221168+00:00",
      "resumed_utc": null,
      "slurm_job_id": "387936",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-15T10:12:44.246025+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 1.0497863292694092,
      "final_avg_tau": 7.36370325088501,
      "final_avg_sigma_n": 15.522348403930664,
      "shear_loading_stop_time": 0.08533091098070145,
      "shear_loading_stop_displacement": 1.6196568012237549
    },
    "input_sha256": "d1b1d2faf17449ad461a2dd0b38290fa9db110b6a6f67d6ea7df449689875d0e",
    "compared_committed_case": "cases/rsf_0268_leading_transition_13.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0269",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0269",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-15T06:59:32.153983+00:00",
      "resumed_utc": null,
      "slurm_job_id": "387936",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-15T10:39:12.665918+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 1.0322049856185913,
      "final_avg_tau": 7.343774318695068,
      "final_avg_sigma_n": 15.725010871887207,
      "shear_loading_stop_time": 0.08503840118646622,
      "shear_loading_stop_displacement": 1.6053820848464966
    },
    "input_sha256": "f7510ce2c400bb79a4728c64f79d247f08ceb8803a1894d31d1d322d722b9011",
    "compared_committed_case": "cases/rsf_0269_leading_transition_14.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0270",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0270",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-15T06:59:32.305188+00:00",
      "resumed_utc": null,
      "slurm_job_id": "387936",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-15T10:38:54.303705+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 1.0260964632034302,
      "final_avg_tau": 7.364905834197998,
      "final_avg_sigma_n": 15.75478744506836,
      "shear_loading_stop_time": 0.08502639830112457,
      "shear_loading_stop_displacement": 1.604824185371399
    },
    "input_sha256": "3b7cb0e3770300beeb8a809e1664836688b96a9db94634f1600d314db4179de2",
    "compared_committed_case": "cases/rsf_0270_leading_transition_15.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0271",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0271",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-15T06:59:31.692990+00:00",
      "resumed_utc": null,
      "slurm_job_id": "387936",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-15T10:14:05.171922+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.9773110747337341,
      "final_avg_tau": 7.340963363647461,
      "final_avg_sigma_n": 15.802821159362793,
      "shear_loading_stop_time": 0.08404538035392761,
      "shear_loading_stop_displacement": 1.5566046237945557
    },
    "input_sha256": "3a02a38f6411eaf9b79b4cf7f662d45685f76927e31829c3e8a7cf17792cfd75",
    "compared_committed_case": "cases/rsf_0271_leading_transition_16.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0272",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0272",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-17T10:59:12.617775+00:00",
      "resumed_utc": null,
      "slurm_job_id": "397138",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-17T14:12:45.193137+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 1.0075403451919556,
      "final_avg_tau": 7.365307807922363,
      "final_avg_sigma_n": 15.964119911193848,
      "shear_loading_stop_time": 0.08442939072847366,
      "shear_loading_stop_displacement": 1.575589656829834
    },
    "input_sha256": "7aeaace3335f64a647cbb054e3cd327e743b8d99918a13d20f691e08423f4bd3",
    "compared_committed_case": "cases/rsf_0272_czm_xc_01.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0273",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0273",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-17T10:59:11.966079+00:00",
      "resumed_utc": null,
      "slurm_job_id": "397138",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-17T14:32:45.695270+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.98365718126297,
      "final_avg_tau": 7.372114181518555,
      "final_avg_sigma_n": 15.726178169250488,
      "shear_loading_stop_time": 0.08430489152669907,
      "shear_loading_stop_displacement": 1.5694270133972168
    },
    "input_sha256": "e9df298c25b8a125a03cd20cd8aaba3e990c4da349de7f3b7c46be7b49d370ec",
    "compared_committed_case": "cases/rsf_0273_czm_xc_02.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0274",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0274",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-17T10:59:12.696333+00:00",
      "resumed_utc": null,
      "slurm_job_id": "397138",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-17T14:34:35.162713+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.9909236431121826,
      "final_avg_tau": 7.369685173034668,
      "final_avg_sigma_n": 15.690032958984375,
      "shear_loading_stop_time": 0.08430489152669907,
      "shear_loading_stop_displacement": 1.5694406032562256
    },
    "input_sha256": "4fe4f69700aad246d3befc1b79d588fa94dd3913bac117d4adca8da297dc1fb0",
    "compared_committed_case": "cases/rsf_0274_czm_xc_03.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0275",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0275",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-17T10:59:12.129062+00:00",
      "resumed_utc": null,
      "slurm_job_id": "397138",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-17T14:07:11.117913+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.9876976013183594,
      "final_avg_tau": 7.3805832862854,
      "final_avg_sigma_n": 15.807682037353516,
      "shear_loading_stop_time": 0.08395688235759735,
      "shear_loading_stop_displacement": 1.5522615909576416
    },
    "input_sha256": "9fabe360fa12dc5aae0b80b9056312092ad37a27e30348558d40cae432143b72",
    "compared_committed_case": "cases/rsf_0275_czm_xc_04.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0276",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0276",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-17T10:59:13.261791+00:00",
      "resumed_utc": null,
      "slurm_job_id": "397138",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-17T14:08:02.010407+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.9940014481544495,
      "final_avg_tau": 7.301858425140381,
      "final_avg_sigma_n": 15.748600959777832,
      "shear_loading_stop_time": 0.08406487852334976,
      "shear_loading_stop_displacement": 1.5575765371322632
    },
    "input_sha256": "ccb1f403bc69b84698a760b16c30fcc82b28debdd2daf4b076d9215f2c394c7f",
    "compared_committed_case": "cases/rsf_0276_czm_xc_05.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0277",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0277",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-17T10:59:13.344610+00:00",
      "resumed_utc": null,
      "slurm_job_id": "397138",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-17T14:38:27.103825+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.9980717301368713,
      "final_avg_tau": 7.309611797332764,
      "final_avg_sigma_n": 15.665630340576172,
      "shear_loading_stop_time": 0.08432138711214066,
      "shear_loading_stop_displacement": 1.5702190399169922
    },
    "input_sha256": "612519b48c29ccf3b97267396605007fe3c93aacdb66237cc580762c086ed3ab",
    "compared_committed_case": "cases/rsf_0277_czm_xc_06.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0278",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0278",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-17T10:59:13.332386+00:00",
      "resumed_utc": null,
      "slurm_job_id": "397138",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-17T14:36:04.250236+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.9935585260391235,
      "final_avg_tau": 7.364865303039551,
      "final_avg_sigma_n": 15.94653034210205,
      "shear_loading_stop_time": 0.08429738879203796,
      "shear_loading_stop_displacement": 1.5690300464630127
    },
    "input_sha256": "add00749ff2aa534ac170e567d520fdc12e5bbae28054f9bb78b598fd6860f0e",
    "compared_committed_case": "cases/rsf_0278_czm_xc_07.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0279",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0279",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-17T10:59:12.752618+00:00",
      "resumed_utc": null,
      "slurm_job_id": "397138",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-17T14:13:51.772021+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.9822105169296265,
      "final_avg_tau": 7.332325458526611,
      "final_avg_sigma_n": 15.86147403717041,
      "shear_loading_stop_time": 0.08403337746858597,
      "shear_loading_stop_displacement": 1.5560636520385742
    },
    "input_sha256": "31c6246cd3b770ca0035ce02156f7cf9bfd147c42851793247f7d99c654d9391",
    "compared_committed_case": "cases/rsf_0279_czm_xc_08.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0280",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0280",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-17T10:59:13.001296+00:00",
      "resumed_utc": null,
      "slurm_job_id": "397138",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-17T14:12:23.431107+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.9927125573158264,
      "final_avg_tau": 7.370337009429932,
      "final_avg_sigma_n": 15.721944808959961,
      "shear_loading_stop_time": 0.08444289118051529,
      "shear_loading_stop_displacement": 1.5762180089950562
    },
    "input_sha256": "9ded9a0317bf0e6b5148b9a0cb3e948aae8d4479f5727f55e376110372417681",
    "compared_committed_case": "cases/rsf_0280_czm_xc_09.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0281",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0281",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-17T10:59:13.100535+00:00",
      "resumed_utc": null,
      "slurm_job_id": "397138",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-17T14:36:26.618615+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.9942534565925598,
      "final_avg_tau": 7.34513521194458,
      "final_avg_sigma_n": 15.599530220031738,
      "shear_loading_stop_time": 0.08448638767004013,
      "shear_loading_stop_displacement": 1.5783250331878662
    },
    "input_sha256": "41ab9963d2d4491a740a83415d4b1213830450878810f019a73638e0ca87ea1c",
    "compared_committed_case": "cases/rsf_0281_czm_xc_10.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0282",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0282",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-17T10:59:12.345966+00:00",
      "resumed_utc": null,
      "slurm_job_id": "397138",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-17T14:32:36.092818+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.9973227381706238,
      "final_avg_tau": 7.34131383895874,
      "final_avg_sigma_n": 15.564705848693848,
      "shear_loading_stop_time": 0.08432438969612122,
      "shear_loading_stop_displacement": 1.5704269409179688
    },
    "input_sha256": "2f299a869ffe54272657a60ba027dd61a38a70ec6481d027e82955bcbe768aa3",
    "compared_committed_case": "cases/rsf_0282_czm_xc_11.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0283",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0283",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-17T10:59:13.007459+00:00",
      "resumed_utc": null,
      "slurm_job_id": "397138",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-17T14:11:55.024966+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 1.0136672258377075,
      "final_avg_tau": 7.339528560638428,
      "final_avg_sigma_n": 15.733770370483398,
      "shear_loading_stop_time": 0.08454488962888718,
      "shear_loading_stop_displacement": 1.581199049949646
    },
    "input_sha256": "77653261c3b959c660ca5d1e10553ad6c5f412787c75c8aaae53ffc493412698",
    "compared_committed_case": "cases/rsf_0283_czm_xc_12.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0284",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0284",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-17T10:59:12.728947+00:00",
      "resumed_utc": null,
      "slurm_job_id": "397138",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-17T14:09:32.060564+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 1.0135308504104614,
      "final_avg_tau": 7.344542503356934,
      "final_avg_sigma_n": 15.649187088012695,
      "shear_loading_stop_time": 0.08484789729118347,
      "shear_loading_stop_displacement": 1.5960756540298462
    },
    "input_sha256": "ca5749ad2119d82132c042441e6a1d07e7cd0702fa57a09c51f789cdc2acb94c",
    "compared_committed_case": "cases/rsf_0284_czm_xc_13.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0285",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0285",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-17T10:59:13.083776+00:00",
      "resumed_utc": null,
      "slurm_job_id": "397138",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-17T14:37:29.144317+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.9966920018196106,
      "final_avg_tau": 7.402392864227295,
      "final_avg_sigma_n": 15.615992546081543,
      "shear_loading_stop_time": 0.08449538797140121,
      "shear_loading_stop_displacement": 1.5788333415985107
    },
    "input_sha256": "ff325aa2c0871fcd19ab54a5442064d74b5058cbf5f9a0c4891492980621d202",
    "compared_committed_case": "cases/rsf_0285_czm_xc_14.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0286",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0286",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-17T10:59:13.207494+00:00",
      "resumed_utc": null,
      "slurm_job_id": "397138",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-17T14:32:15.726615+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 1.0097076892852783,
      "final_avg_tau": 7.33848762512207,
      "final_avg_sigma_n": 15.554998397827148,
      "shear_loading_stop_time": 0.08442339301109314,
      "shear_loading_stop_displacement": 1.5752732753753662
    },
    "input_sha256": "3acfa49e241b539fc594655b5291597c7f2cd4359126cb88e0d0bb6b3f6484bd",
    "compared_committed_case": "cases/rsf_0286_czm_xc_15.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  },
  {
    "run": "TS0287",
    "path": "/Volumes/Gauss-T7/tatva/runs/TS0287",
    "status": {
      "status": "complete",
      "started_utc": "2026-09-17T10:59:12.335934+00:00",
      "resumed_utc": null,
      "slurm_job_id": "397138",
      "animation": "disabled by PMMA HPC runner",
      "resume_count": 0,
      "time_limit_seconds": 54000,
      "completed_utc": "2026-09-17T14:10:26.140532+00:00"
    },
    "summary": {
      "dt": 1e-8,
      "saved_frames": 5202,
      "pressure_frames_saved": 2,
      "shear_frames_saved": 5200,
      "friction_law": "rate-state-regularized",
      "mesh_size": 0.5,
      "final_max_slip": 0.9918844699859619,
      "final_avg_tau": 7.289244174957275,
      "final_avg_sigma_n": 15.528188705444336,
      "shear_loading_stop_time": 0.08431839197874069,
      "shear_loading_stop_displacement": 1.57009756565094
    },
    "input_sha256": "abc9580ab1f1a04dd6e91c49dc9e36964957cead106ebebde0d307da82d51b4b",
    "compared_committed_case": "cases/rsf_0287_czm_xc_16.toml",
    "actual_input_differences": {},
    "local_dump_present": false
  }
]
```

<a id="handoff-appendix-d"></a>

## Appendix D. Active Branch Commit History

來源：active checkout `36fb3a7`，最近至多160個commit（此專案現有可追溯鏈）。包含merge，不代表每個commit是一個單變數實驗；用 `git show SHA` 查完整diff。這是source歷史，非Slurm完整執行歷史。

```text
36fb3a798c8f597962e4283aa8169b4bc06f94a7 | 2026-10-07T10:06:12+08:00 | Clarify F1 wallet and submission balance discrepancy
81abba799385d6c43ef44311cf49db8be7d8731b | 2026-10-07T01:49:31+08:00 | Record LSW MPI validation, CPU estimate, and F1 credit blocker
8b7a880ad0487e737f3d37acd9d40409b1f26383 | 2026-10-07T01:46:12+08:00 | Keep F1 MPI ranks within CPU packages and reuse validated benchmarks
8d0e15dea3c00435394215d587fb3a49f4b0df74 | 2026-10-06T20:18:25+08:00 | Restore 0114 LSW pressure case with root-only MPI output and validation
7b210060a597de49182695a1d013320559f4dc20 | 2026-09-29T22:51:12+08:00 | Record validated direct submission and October 1 cutoff
358ce72df7b308934e8c204faf93ddfff2b608c6 | 2026-09-29T22:49:46+08:00 | Keep successful GPU validation independent of scheduler update permissions
25d048750651b967ebe43f18d37aa28cd5dfee5d | 2026-09-29T17:51:12+08:00 | Honor direct launch without running the per-rank pilot again
8f1deb0cfb0621bb0518ca7f8aa24fd742d9f8da | 2026-09-29T17:50:11+08:00 | Allow requested direct production with an absolute checkpoint deadline
3b16532e424ff9b7497c8e939530907a67f21e06 | 2026-09-29T17:47:50+08:00 | Record queued convergence jobs and measured walltime gate
1ff8143fdcba69ad63db895114120c3c96c67f19 | 2026-09-29T17:46:27+08:00 | Size the dependent sweep walltime automatically from its GPU pilot
0a60bb121df96be2213cbfa567fa0f146a59e396 | 2026-09-29T17:42:15+08:00 | Use contact stress scale for cancellation-sensitive GPU restart checks
4284093a508bfdd92635d824f2434282e5a9907b | 2026-09-29T17:38:38+08:00 | Validate GPU restarts at floating-point tolerance and document convergence output
6d517be4306e46ea44086e99a5928ec4289474dc | 2026-09-29T17:34:08+08:00 | Add mixed-precision RSF diagnostics and sixteen timestep convergence cases
c740aa23a0cffeb957c136a38ac93c74c24056f3 | 2026-09-29T16:57:49+08:00 | Anchor short diagnostic windows to measured peak times
acb90c6e90eeb1c8dec4ffe672c3a1ef1a9b5a2f | 2026-09-29T16:54:28+08:00 | Restore automatic friction-map color range and outline convergence checks
35cb14fd0d7cad954555164f9a787d2ad7a94b70 | 2026-09-29T12:10:39+08:00 | Allow local stress traces without a full-rupture late plateau
72cb2e659a56aed5dfdcc06ae9c8a4fe4a9ae3d2 | 2026-09-29T12:07:11+08:00 | Document extension-sweep outcomes and diagnostic limits
76d7d93c330e784518d97594b775adb107d09017 | 2026-09-29T12:03:21+08:00 | Add bounded-memory review of loading-extension sweep
ab6e3ccf9ac88e5f3a90dc07bb3dc60539bec6fb | 2026-09-26T19:08:44+08:00 | Document continuous nucleation sweep findings
f537f178a4e4dddeeaf0d0e5f8b55f493387d587 | 2026-09-26T19:08:44+08:00 | Add unloaded loading extensions and 16-case GB200 sweep
affcca360f914927cb872f595af61b3909b441a9 | 2026-09-26T19:07:19+08:00 | Resolve near-sticking RSF projection in log speed
73885fe74ad0c06305218c24e55a15224b9fbb85 | 2026-09-23T00:35:22+08:00 | Allow preflight from x86 login nodes
2f80ae6fa5935738070203d7b00659f4ee1501a4 | 2026-09-23T00:33:54+08:00 | Add continuous RSF nucleation sweep
2b788df457f88dc0721856828de11e0fe65e22b9 | 2026-09-22T21:24:44+08:00 | Use high-rate history for rupture speed
c86d7e8c5f60b55e8a1a9130853866eba638d09b | 2026-09-22T13:37:40+08:00 | Add traction-consistent RSF prestress sweep
d121b6b4268a11d2199315a8a0edd3e61e4d739b | 2026-09-20T01:04:56+08:00 | Resume failed RSF rate cases with GPU memory headroom
42417bda2ebeefcbf930fdfa34b61bfda7fec646 | 2026-09-19T12:44:52+08:00 | Add fixed-energy RSF loading-rate sweep and early-stop control
7eedc584a9a3742c59a7bdddc3aa447a3ba0517a | 2026-09-18T16:03:20+08:00 | Add fixed-Xc loading-neutral sweep
ba6d4b400e83f9bd32df06637a4b05d7195aad79 | 2026-09-18T15:33:48+08:00 | Exclude leading VS zone from rupture fit
f652162ba94e908bb7f60f138b05e173c1c79097 | 2026-09-18T15:26:24+08:00 | Use characteristic slip for friction-map rupture fit
25897e73dee34e95a6e74ae6ba5d10c035d03b1f | 2026-09-18T15:14:21+08:00 | Overlay tail rupture speed fit on friction map
989ea465d96eb932ef1e736e0366112320263d7c | 2026-09-18T14:58:06+08:00 | Fix physical wave-speed slope ruler
c66b115533488c15b04a4507a4ad3f8d81dd0385 | 2026-09-18T14:06:20+08:00 | Add normalized rupture speed guides
c0f49689a673929ef0a161638480d5f035222467 | 2026-09-18T13:45:43+08:00 | Improve friction map scale guides
3831bca3640266d88632fb4526ccdc7494e25365 | 2026-09-17T17:38:16+08:00 | Add CZM cohesive-zone sweep
87564d90ab47ecea2cdce7883c0d9240b8f9038f | 2026-09-15T12:53:53+08:00 | Add leading transition sweep
6b1e6ccb62f7ad69ca7845dd676732e8f510305c | 2026-09-11T22:16:56+08:00 | Add normal-stress sweep
062e59ed5232f23645be084fb34a14ea7e99b4dc | 2026-09-10T12:35:19+08:00 | Plot normal-loading stress profiles
c34aa26a15134bb74d7597f1ffb58f685ab1bddb | 2026-09-08T13:43:09+08:00 | Add outer normal-displacement dip sweep
50b2f8ec411114f5c925d37bbb10131d2dc9f461 | 2026-09-07T15:56:11+08:00 | Add normal-displacement dip sweep
adf9cb51ace413ec4320c31fd657f6b68f7479b1 | 2026-09-06T19:31:31+08:00 | Add TS0163 chamfer-depth sweep
057f4cb801e9d0fa51170a1bc531fd850c98d897 | 2026-09-06T01:12:46+08:00 | Add TS0163 ramp-time sweep
2e30373ba251a17957bf940b3e546cb49f431059 | 2026-09-04T20:07:29+08:00 | Make PMMA analysis failure tolerant
27f3225853a7dc8ce47c87c213db76aacf0fd17f | 2026-09-04T14:17:26+08:00 | Add leading-edge RSF parameter sweep
59de1a1a593288c7cf5efe5e10693922b3f92ef8 | 2026-09-04T13:36:57+08:00 | Handle incomplete RSF arrival fits
eb3b98b0b6fb7ef5141e87be8dd03376b3e80a2f | 2026-09-03T19:37:12+08:00 | Handle coarse stress baseline sampling
63ad12819853e299babb1853d6fdd6051fc58fb6 | 2026-09-03T19:36:02+08:00 | Add TS0144-TS0159 shear-rate sweep
3884c39d8c810ae4b9afa3d41433e56c1deb0782 | 2026-09-03T19:19:00+08:00 | Run analysis sweep within one allocation
87cd3171d0947ebd3862125c4df571859823bc35 | 2026-09-03T19:16:17+08:00 | Add non-animation analysis sweep job
7bfe1ea37e41ca29f29d42030e4b78addeb9e661 | 2026-09-03T14:22:03+08:00 | Fit GB200 sweep within work storage
3427418be186ea1d13d7d3f5a6763166722b2916 | 2026-09-03T14:19:33+08:00 | Guard sweep checkpoints from forced termination
7997ef09758b07146978709ca1caa5e0f2a50e6e | 2026-09-03T14:15:02+08:00 | Let GB200 sweep ranks finish independently
69cfb277cad84a5a22127016d6b6170b9d4d372a | 2026-09-03T10:48:40+08:00 | Stabilize serial GB200 parameter sweep
aea5c3b6e07244f14637915ca938131b5b8608ba | 2026-09-02T19:16:04+08:00 | Run GB200 sweep cases without MPI
688be4f54964bad6d066d9397905cf05b112990d | 2026-09-02T14:25:22+08:00 | Add 16-case GB200 loading-end sweep
4b2a387e0c5d5cc8b29067930b75e2148dce9f3d | 2026-09-01T18:07:44+08:00 | Allow GB200 checkpoint roundoff
d82bbc2c44e906edfeb951637819e338783ac00d | 2026-09-01T18:02:03+08:00 | Pin validated JAX for GB200
1c909dcf70ee5fbd68e5008b47a8efd34edd7c4e | 2026-09-01T17:52:42+08:00 | Build GB200 environment on ARM nodes
0887c0a9376d40fe69bb12393d36b4356018f66b | 2026-09-01T16:06:41+08:00 | Run TS0127 as a GB200 development pilot
f1fa3ea9f218c9393fbfab98b4de354e2b19b3cc | 2026-09-01T15:54:29+08:00 | Bound GB200 memory requests
98d4c9c40ac5f74a27ebb3df5fc6f1c675b7dd98 | 2026-09-01T15:34:43+08:00 | Gate GB200 production on setup validation
42c9dcbded6b9a8cd4683830c21addb02739a8c0 | 2026-09-01T15:31:13+08:00 | Add GB200 setup and TS0127 launch workflow
beba3981ad2890dabb1108d020cfa53ddfdc849d | 2026-09-01T14:17:53+08:00 | Document TS0117-TS0126 simulation campaign
86ebe925f6c4b9657d35be124874dac61130e06a | 2026-08-30T16:46:40+08:00 | Add TS0126 chamfered leading-edge case
a31d18e4bef841e7467f05799a7577b691816038 | 2026-08-30T00:40:32+08:00 | Refine doc.
8af9df72c1fba5d93e4ece5ff687d6885d1e5d67 | 2026-08-30T00:01:18+08:00 | Add TS0125 near-neutral leading-edge case
3be4c9aa186d871120f1bf2ddf6c3d146e8cfc72 | 2026-08-29T12:11:19+08:00 | Smooth the terminal RSF transition
cb03cf78c8f706cca2a1cda4f0513d8a9518be7f | 2026-08-29T02:46:41+08:00 | Standardize PMMA figures for journal output
655e4b0bcbc9c52d9fc1020c4b46ae67d5e7c9a1 | 2026-08-28T21:11:47+08:00 | Stream animation frames through FFmpeg chunks
05718ad23d5b6c95fd1672aa3e7348e622e778ae | 2026-08-28T16:07:39+08:00 | Test a uniform RSF leading edge
25e0103b476c15c6d518b4b4edda62a5b6fe2815 | 2026-08-28T14:21:33+08:00 | modify CZM calculation and example plot.
c5ceac8bd5243113fb29bda7c5402a6b2bc047a1 | 2026-08-28T14:03:54+08:00 | Restyle near-fault figures for publication
4a252519564daa03a12dabc9271c65cccb414c00 | 2026-08-27T23:25:14+08:00 | Add stable RSF leading-edge buffer
e79c34fe187cdc1265ac904ed65d73aa58cd09f3 | 2026-08-27T16:52:52+08:00 | CleanUP CZM folder.
f1914fedb17c85d5b838b11ab76d0728a037b386 | 2026-08-27T13:53:19+08:00 | Add resumable PMMA analysis suite job
0b306271c4872a30f0ef01d058aa6effa82a8e39 | 2026-08-27T13:51:35+08:00 | Cover residual windows in near-fault analysis
274aec49ea0b4ebf116cb8e50c05e2148ec1e018 | 2026-08-27T13:21:25+08:00 | Fix adaptive stress-slip subplot layout
547df07bcbc7bff2c2d5877e535b7eedd92b3078 | 2026-08-27T00:23:45+08:00 | Tune leading-edge RSF and preserve shear output rate
ac2f8f37d6ec51207b0bda3af808978073965298 | 2026-08-26T13:27:29+08:00 | Restore fully explicit PMMA normal loading
54df48c3750b88d3230ee5052edcba99531d2c23 | 2026-08-26T13:11:49+08:00 | Prevent premature PMMA rupture loading stops
42bfd49738beb955cf4beb61c87565da777a65a1 | 2026-08-26T12:44:47+08:00 | Measure RSF rupture from dynamic velocity fronts
37daa0188d004231082e93b487013ac3e28f432a | 2026-08-26T12:39:50+08:00 | Record RSF arrival fit diagnostics
64257946d55752643f353fcad3fa154ab032f143 | 2026-08-26T12:38:13+08:00 | Use causal crossings for RSF rupture speed
ea897f17b269957f2f2fd9dc6f830e9ab9626a6b | 2026-08-26T12:33:03+08:00 | Add standalone RSF figure job
b0eca916a9e59f3c6f5377d5b0440d1e5a27f103 | 2026-08-26T12:28:25+08:00 | Restyle RSF analysis figures for publication
fb761294720efb320b8028761dabba93a9646e4b | 2026-08-25T23:06:22+08:00 | Prepare TS0118 terminal-ramp production case
a06162f174d2c89232c4312a1a569acd0e576a20 | 2026-08-25T22:32:58+08:00 | Calibrate terminal TS0118 loading
7db6531c3d031869fbcd78ae5deedf11f09d09a3 | 2026-08-25T22:06:07+08:00 | Validate free TS0118 rupture during hold
3c5e7270a5c2d0c511e63146feaf72ca60822c8f | 2026-08-25T21:41:57+08:00 | Bracket TS0118 cohesive-zone energy
e8f7e913bf770792f5e5698f3799af16cc0f58b0 | 2026-08-25T21:17:20+08:00 | Pilot natural-stop TS0118 loading
70c618c04230fc61e924dc0ccf69bd015e57a3ce | 2026-08-25T20:47:33+08:00 | Bracket self-sustaining TS0118 loading
3ed6f01d5eb02e8b638be427c392c70903082ba8 | 2026-08-25T20:04:16+08:00 | Test self-sustaining TS0118 rupture
44cc650f6e63ce32ff0f1f90811abb99f486a00a | 2026-08-25T19:38:10+08:00 | Isolate neutral loading-end transients
acea0f473e871e443a9eca9921dc7b5586e30dca | 2026-08-25T19:12:42+08:00 | Validate gamma-preserving TS0118 tuning
3369438a2bb26710a95521282ea0ffa32119f34b | 2026-08-25T19:08:21+08:00 | Measure rupture fronts at local RSF Dc
c1e789d0608539080c787f3fbc9061ba8bf65441 | 2026-08-25T19:06:17+08:00 | Merge remote-tracking branch 'origin/main' into codex/ts0118-tuning
1174038192ca19d6fba3145e11bf07d3e3b2652b | 2026-08-25T19:05:39+08:00 | Separate propagation core rupture metrics
fa33969a498841ea602e616b9a82b39dede63918 | 2026-08-25T18:48:01+08:00 | Omit absent backward rupture steps
9c7a514f47e79b7fb317fc04e2a3f55806d0bce4 | 2026-08-25T18:42:05+08:00 | Scan RSF direct effect for continuous rupture
3369b9c9697930fb4d86529aa3d5ae89dd69e6fc | 2026-08-25T18:36:15+08:00 | Report rupture front stall locations
14b3f95b5eed1b89245c89905e6687b89d5798c4 | 2026-08-25T18:33:31+08:00 | Separate dynamic rupture from interface creep
e56dd53a3f91f1799538c639623562594d9200e0 | 2026-08-25T18:13:34+08:00 | Measure PMMA rupture front direction in pilots
bc09d8134639a767d4e89443d51f5c6b6fa4cd1e | 2026-08-25T18:11:04+08:00 | Add TS0118 rupture and GPU scaling pilots
12e97eb1be8b1258000ed61bf24cf01bd0834353 | 2026-08-25T18:00:37+08:00 | add CZM-LSW-RSF.
533dc0cb2cb7cc79e02423a2d79c7aabf7c15603 | 2026-08-25T12:43:06+08:00 | Delegate Slurm memory allocation to clusters
37c26520fce93322bebdca10a55596a1974c4cd4 | 2026-08-25T12:32:54+08:00 | Split memory-safe PMMA post-processing jobs
7c19fdcd2cdcd7d792dab9c4491a23b1896782c4 | 2026-08-24T17:57:08+08:00 | Align TS0117 with cohesive-zone RSF calibration
836d23e98414a191205f857c0feb3f5330bdca9c | 2026-08-24T13:02:19+08:00 | Respect NANO4 per-GPU memory limit
28157e7fceb553ca34aab3ce65e4c355d2974187 | 2026-08-24T13:00:52+08:00 | Guard PMMA runs against storage exhaustion
a3dc93c324d088fd7a59a20acd775633af85ceff | 2026-08-24T10:28:25+08:00 | Initial PMMA-RSF simulation workflow
```

## 文件結束 / Handoff End

若未來更新本文件，保留日期、來源版本與已失效結論的勘誤，勿將不同campaign結果覆寫成單一『最終正確版本』。下一位應優先完成第0、19、20、22節的接手工作，再依使用者新指示決定研究主線。
