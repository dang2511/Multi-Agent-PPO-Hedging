<div align="center">

# Multi-Agent PPO Hedging

**Hedging quyền chọn Call châu Âu bằng Học tăng cường đa tác tử (MAPPO) có chi phí giao dịch**

*Hedger + Executor hợp tác dưới reward chung mean-variance — so sánh paired với Delta Hedging trên cùng môi trường và cùng đường giá*

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-MAPPO-EE4C2C?logo=pytorch&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-SciPy-013243?logo=numpy&logoColor=white)
![Notebook](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![Status](https://img.shields.io/badge/Type-Research%20%7C%20Simulation-blueviolet)

</div>

---

## Mục lục

1. [Tóm tắt](#1-tóm-tắt)
2. [Bài toán và động lực](#2-bài-toán-và-động-lực)
3. [Mô hình môi trường](#3-mô-hình-môi-trường)
4. [Phương pháp: kiến trúc MAPPO](#4-phương-pháp-kiến-trúc-mappo)
5. [Thiết lập thực nghiệm](#5-thiết-lập-thực-nghiệm)
6. [Kiểm thử tính đúng đắn](#6-kiểm-thử-tính-đúng-đắn)
7. [Kết quả](#7-kết-quả)
8. [Thảo luận](#8-thảo-luận)
9. [Hạn chế và hướng mở rộng](#9-hạn-chế-và-hướng-mở-rộng)
10. [Cấu trúc repository](#10-cấu-trúc-repository)
11. [Cài đặt và tái lập kết quả](#11-cài-đặt-và-tái-lập-kết-quả)
12. [Tài liệu tham khảo](#12-tài-liệu-tham-khảo)
13. [Giấy phép và liên hệ](#13-giấy-phép-và-liên-hệ)

---

## 1. Tóm tắt

Dự án nghiên cứu việc dùng **Multi-Agent PPO (MAPPO)** để hedge một vị thế **bán 100 quyền chọn Call châu Âu at-the-money** bằng cổ phiếu cơ sở, trong điều kiện có **chi phí giao dịch** (spread + tác động thị trường bậc hai).

Điểm khác biệt so với các bài toán *deep hedging* một agent thường gặp: quyết định hedge được **tách thành hai agent hợp tác** với vai trò kinh tế riêng biệt:

| Agent | Vai trò | Hành động |
|---|---|---|
| **Hedger** | Quyết định *nên nắm bao nhiêu cổ phiếu* | Chọn vị thế mục tiêu (0% … 100% số option, 51 mức) |
| **Executor** | Quyết định *thực hiện lệnh nhanh hay chậm* | Chọn tỉ lệ thực thi lệnh tồn (0 / 25 / 50 / 75 / 100%) |

Vì chi phí tác động là hàm bậc hai của khối lượng, **chia nhỏ lệnh làm giảm chi phí nhưng làm tăng sai số bám delta**. Đây chính là sự đánh đổi mà Executor phải học.

**Đóng góp chính của repository**

- Môi trường hedging **vector hóa** (NumPy), kế toán PnL được kiểm chứng độc lập.
- Cài đặt **MAPPO từ đầu** bằng PyTorch (actor phân tán, critic tập trung, PPO-clip, GAE, chuẩn hóa advantage, dừng sớm theo KL).
- Quy trình đánh giá **chặt chẽ**: seed tách riêng cho train / validation / test, so sánh **paired** trên cùng đường giá, kiểm định bằng sai số chuẩn (SE) và **nhiều seed huấn luyện**.
- Benchmark mạnh: ngoài Delta Hedging chuẩn còn có **Delta Hedging thực thi một phần** với tỉ lệ f* chọn trên validation.
- Báo cáo **trung thực** cả kết quả không có lợi cho mô hình (xem [Mục 7](#7-kết-quả) và [Mục 8](#8-thảo-luận)).

---

## 2. Bài toán và động lực

Người bán quyền chọn Call phải phòng ngừa rủi ro bằng cách giữ một lượng cổ phiếu xấp xỉ $N\Delta_t$ và điều chỉnh liên tục. Trong thế giới lý tưởng (Black–Scholes, không phí) Delta Hedging triệt tiêu rủi ro. Khi có chi phí giao dịch, việc rebalance đầy đủ ở mọi bước trở nên **tốn kém**, và chiến lược tối ưu là một sự đánh đổi giữa:

- **Chi phí giao dịch** (muốn giao dịch ít, chia nhỏ lệnh), và
- **Rủi ro bám delta** (muốn vị thế luôn sát delta).

Học tăng cường cho phép học trực tiếp chính sách tối ưu của sự đánh đổi này mà không cần giải bài toán điều khiển tối ưu ở dạng đóng. Dự án đặt câu hỏi nghiên cứu:

> **RQ1.** MAPPO có vượt Delta Hedging chuẩn trên tiêu chí mean-variance khi có chi phí giao dịch không?
> **RQ2.** MAPPO có vượt benchmark mạnh *Delta Hedging thực thi một phần (f\*)* không — tức Executor có học được điều gì vượt quá một quy tắc đơn giản?
> **RQ3.** Kết quả ổn định đến mức nào theo seed huấn luyện?

---

## 3. Mô hình môi trường

### 3.1 Thông số thị trường và sản phẩm

| Tham số | Giá trị | Ghi chú |
|---|---|---|
| Giá cổ phiếu ban đầu $S_0$ | 100 | |
| Strike $K$ | 100 | At-the-money |
| Độ biến động $\sigma$ | 20% | Hằng số |
| Kỳ hạn $T$ | 1 năm | |
| Lãi suất $r$ | 0 | Giả định đơn giản hóa |
| Số bước rebalance | 50 | $\Delta t = T/50$ (≈ 5 ngày giao dịch) |
| Số option đã bán $N$ | 100 | 1 option = 1 cổ phiếu cơ sở |
| Vị thế khởi đầu | 54 cổ phiếu | $= \mathrm{round}(N\cdot\Phi(d_1))$, dùng chung cho mọi chiến lược |

Giá cổ phiếu theo **GBM**:

$$S_{t+1} = S_t \exp\!\Big(-\tfrac12\sigma^2\Delta t + \sigma\sqrt{\Delta t}\,Z_t\Big),\quad Z_t\sim\mathcal N(0,1)$$

### 3.2 Chi phí giao dịch

Với lượng giao dịch thực sự được khớp $x$ (cổ phiếu):

$$c(x) = \varepsilon\,|x| + \eta\,x^2,\qquad \varepsilon = 0.10,\ \eta = 0.05$$

Chi phí **chỉ tính trên phần được thực thi** (không có khe hở bù trừ giữa các agent — được kiểm thử ở [Mục 6](#6-kiểm-thử-tính-đúng-đắn)).

### 3.3 Quy trình trong một bước thời gian

```
 ┌──────────────┐  o_h   ┌────────┐  target   ┌──────────────┐  o_e   ┌──────────┐
 │ Trạng thái   │──────▶ │ Hedger │─────────▶ │ Trạng thái   │──────▶ │ Executor │
 │ thị trường   │        └────────┘           │ + lệnh tồn   │        └────┬─────┘
 └──────────────┘                             └──────────────┘             │ tỉ lệ thực thi
        ▲                                                                  ▼
        │            S_t → S_{t+1}  (GBM)        ┌──────────────────────────────────┐
        └────────────────────────────────────────│ Khớp lệnh tại S_t, tính phí,     │
                                                 │ cập nhật ΔW, reward chung        │
                                                 └──────────────────────────────────┘
```

1. **Hedger** quan sát $o_h$ và chọn vị thế mục tiêu.
2. **Executor** quan sát $o_e$ (gồm lệnh tồn mới) và chọn tỉ lệ thực thi.
3. Lệnh được khớp tại giá $S_t$ và **tính phí trên đúng lượng khớp**.
4. Giá chuyển $S_t \to S_{t+1}$.
5. Tính PnL bước và reward chung.

### 3.4 PnL và reward

Vì người dùng **bán** $N$ option, PnL mỗi bước trừ đi biến động giá option:

$$\Delta W_t = q_t\,(S_{t+1}-S_t) \;-\; N\,(C_{t+1}-C_t) \;-\; c(\text{trade}_t)$$

với $q_t$ là vị thế sau giao dịch, $C_t$ là giá Black–Scholes của Call. Reward **mean-variance từng bước** (theo Kolm & Ritter, 2019):

$$r_t = x_t - \tfrac12\kappa\,x_t^2,\qquad x_t = \frac{\Delta W_t}{\text{REWARD\_SCALE}},\qquad \text{REWARD\_SCALE}=N\,S_0\,\sigma\sqrt{\Delta t}$$

Hệ số ngại rủi ro $\kappa = 5$ (trên thang đã chuẩn hóa) là **lựa chọn thiết kế**, không có đáp án đúng; xem phần độ nhạy ở [Mục 9](#9-hạn-chế-và-hướng-mở-rộng).

### 3.5 Quan sát và hành động

**Quan sát Hedger** $o_h \in \mathbb R^5$:

| # | Đặc trưng | Ý nghĩa |
|---|---|---|
| 1 | $\ln(S/K)/(\sigma\sqrt T)$ | Moneyness chuẩn hóa |
| 2 | $\tau/T$ | Thời gian còn lại (chuẩn hóa) |
| 3 | $q/N$ | Vị thế hiện tại |
| 4 | $\Delta_{BS}$ | Delta Black–Scholes |
| 5 | $q/N - \Delta_{BS}$ | Hedge gap |

**Quan sát Executor** $o_e \in \mathbb R^7 = [\,o_h,\ \text{backlog},\ \text{target}/N-\Delta_{BS}\,]$, trong đó $\text{backlog} = (\text{target}-q)/N$.

**Không gian hành động**

- Hedger: 51 mức, vị thế mục tiêu $= \mathrm{round}\big(N\cdot\{0, 0.02, \dots, 1\}\big)$.
- Executor: $\{0, 0.25, 0.5, 0.75, 1.0\}\times$ lệnh tồn.

Vị thế luôn nằm trong $[0, N]$ (long-only, phù hợp với bán Call).

---

## 4. Phương pháp: kiến trúc MAPPO

### 4.1 Chính sách kết hợp (phân rã tự hồi quy)

$$\pi(a_h, a_e \mid s) \;=\; \pi_h(a_h \mid o_h)\;\cdot\;\pi_e\big(a_e \mid o_e(o_h, a_h)\big)$$

Executor quan sát **kết quả hành động của Hedger** (vị thế mục tiêu), nên hai agent phối hợp có thứ tự thay vì quyết định độc lập.

### 4.2 CTDE: actor phân tán, critic tập trung

```
 o_h ──▶ [ Actor Hedger   MLP 5→128→128→51 ] ──▶ Categorical(51)  ──┐
                                                                    ├─▶ hành động
 o_e ──▶ [ Actor Executor MLP 7→128→128→5  ] ──▶ Categorical(5)   ──┘

  s  ──▶ [ Critic dùng chung  MLP 5→128→128→1 ] ──▶ V(s)
```

- MLP 2 lớp ẩn × 128 nơ-ron, kích hoạt **tanh**.
- **Khởi tạo trực giao** (gain $\sqrt2$ cho lớp ẩn, 0.01 cho đầu ra actor, 1.0 cho critic) theo khuyến nghị của MAPPO.
- Hai actor có optimizer riêng; critic dùng chung cho cả hai agent (reward chung).

### 4.3 Thuật toán

- **GAE** ($\gamma=1$, $\lambda=0.95$). Episode kết thúc là *thật* (option đáo hạn, $\tau$ nằm trong state) nên $V(s_T)=0$.
- **PPO-clip** ($\epsilon=0.2$) áp dụng riêng cho từng actor, cùng advantage chung (chuẩn hóa theo batch).
- Hàm mất mát tổng:

$$\mathcal L = \mathcal L^{clip}_h + \mathcal L^{clip}_e - c_{ent}\big(H_h + H_e\big) + c_{vf}\,\mathcal L_{V}$$

- **Dừng sớm** vòng PPO khi KL xấp xỉ vượt $1.5\times$ `TARGET_KL`; clip gradient theo norm.

### 4.4 Siêu tham số

| Nhóm | Tham số | Giá trị |
|---|---|---|
| PPO | $\gamma$ / $\lambda$ / clip $\epsilon$ | 1.0 / 0.95 / 0.2 |
| Tối ưu | LR actor / LR critic / Adam eps | 3e-4 / 5e-4 / 1e-5 |
| Thu thập | Số env song song | 64 (= 3 200 mẫu / update) |
| Huấn luyện | Số update | 900 (≈ 2.88 triệu mẫu) |
| Cập nhật | Epoch / batch size | 10 / 256 |
| Điều chuẩn | Entropy / value-loss coef | 0.003 / 0.5 |
| Ổn định | Max grad norm / target KL | 0.5 / 0.02 |
| Rủi ro | $\kappa$ | 5.0 |

> `N_UPDATES` và `ENT_COEF` được chọn dựa trên validation (300 update chưa hội tụ; entropy 0.003 ≈ 0.01).

---

## 5. Thiết lập thực nghiệm

### 5.1 Tách dữ liệu bằng seed

| Tập | Seed | Số đường giá | Mục đích |
|---|---|---|---|
| Train | 0 (và 1, 2 cho kiểm tra độ bền) | sinh mới mỗi update | Huấn luyện |
| Validation | 1 000 | 2 000 | Theo dõi hội tụ, chọn $f^*$ |
| Test | 2 000 | 10 000 | Báo cáo kết quả cuối |

### 5.2 Các chiến lược được so sánh

Mọi chiến lược chạy qua **cùng** `VecHedgingEnv` với **cùng** cú sốc $Z$ (paired), nên chênh lệch chỉ đến từ chính sách.

| Chiến lược | Mô tả |
|---|---|
| `static` | Giữ vị thế đầu kỳ, không giao dịch |
| `delta_hedge` | Mục tiêu = delta BS gần nhất trên lưới, thực thi 100% mỗi bước |
| `delta_f=f*` | Như trên nhưng chỉ thực thi tỉ lệ cố định $f^*\in\{25,50,75\}\%$, **chọn trên validation** |
| `mappo_greedy` | Chính sách đã học, chọn hành động có xác suất cao nhất |
| `mappo_sample` | Chính sách đã học, lấy mẫu ngẫu nhiên |

### 5.3 Chỉ số đánh giá

| Chỉ số | Ý nghĩa |
|---|---|
| **MV-obj** | Mục tiêu mean-variance tích lũy theo episode, $\sum_t r_t$ (chỉ số chính, cùng thang với reward huấn luyện) |
| mean PnL / std PnL | Trung bình và độ lệch chuẩn PnL cuối kỳ (đô la) |
| CVaR 5% | Trung bình 5% kết quả tệ nhất |
| Phí TB | Tổng chi phí giao dịch trung bình mỗi episode |
| Δ paired ± SE | Chênh lệch MV-obj theo cặp đường giá so với benchmark, kèm sai số chuẩn |

---

## 6. Kiểm thử tính đúng đắn

Notebook chạy **6 kiểm thử tự động** (hàm `sanity_checks()`) trước khi huấn luyện, nhằm loại trừ lỗi môi trường — nguồn lỗi phổ biến nhất khi áp dụng RL vào tài chính:

| # | Kiểm thử | Nội dung |
|---|---|---|
| 1 | Black–Scholes | Giá chuẩn (7.9656), delta so với sai phân hữu hạn, điều kiện đáo hạn |
| 2 | Kế toán PnL | $\sum\Delta W = \sum q\,\Delta S - N(\text{payoff}-C_0) - \sum \text{phí}$, tính độc lập từ đường giá |
| 3 | Executor = 0% | Không giao dịch, phí bằng 0, vị thế giữ nguyên |
| 4 | Không có khe hở bù trừ | Phí chỉ phụ thuộc lượng khớp: $\varepsilon\,tr + \eta\,tr^2$ |
| 5 | Ràng buộc vị thế | Vị thế luôn ∈ [0, N] dưới chính sách ngẫu nhiên |
| 6 | Delta hedge không phí | Std của delta hedging < 25% std của static |

Kết quả: `OK — 6/6 kiểm thử đạt (không phí: std delta-hedge 96.8 vs static 588.9)`.

---

## 7. Kết quả

> Toàn bộ số liệu dưới đây lấy từ lần chạy trong notebook, đánh giá trên **tập test 10 000 đường giá** (seed tách riêng khỏi train/validation).

### 7.1 Đường học và phân phối PnL

![Learning curve và phân phối PnL](assets/learning_curve_and_pnl_hist.png)

Mục tiêu MV trên validation tăng từ −12.43 (ban đầu) lên khoảng −0.75 sau ~500 update rồi đi ngang. Entropy của Hedger giảm từ 3.92 (≈ ln 51, chính sách đều) xuống ≈ 2.1; entropy của Executor từ 1.60 (≈ ln 5) xuống 0.3–0.5.

### 7.2 So sánh chiến lược (seed huấn luyện 0)

Tham số $f^*$ chọn trên validation: MV-obj theo f = {0.25: −1.026, 0.50: −0.644, **0.75: −0.641**} → $f^*=0.75$.

| Chiến lược | Mean PnL | Std PnL | CVaR 5% | Phí TB | MV-obj |
|---|---:|---:|---:|---:|---:|
| `static` | 1.5 | 611.3 | −1586.1 | 0.0 | −11.457 |
| `delta_hedge` (f = 100%) | −135.9 | 142.7 | −528.4 | 134.3 | −0.859 |
| `delta_f = 0.75` | −86.2 | **122.3** | −406.0 | 85.0 | **−0.666** |
| `mappo_greedy` | **−79.5** | 134.6 | −423.6 | **78.1** | −0.773 |
| `mappo_sample` | −88.7 | 141.1 | −437.3 | 88.0 | −0.862 |

*Mean PnL âm chủ yếu phản ánh chi phí giao dịch: quyền chọn được bán ở giá lý thuyết (r = 0) nên hedge hoàn hảo không phí có kỳ vọng PnL xấp xỉ 0.*

### 7.3 Độ bền theo seed huấn luyện và kiểm định paired

| Seed | MV-obj | Std PnL | CVaR 5% | Phí TB | Δ so với `delta` | Δ so với `delta_f*` |
|---|---:|---:|---:|---:|---:|---:|
| `delta` (tham chiếu) | −0.859 | 142.7 | −528.4 | 134.3 | — | — |
| 0 | −0.773 | 134.6 | −423.6 | 78.1 | +0.086 ± 0.006 | −0.107 ± 0.004 |
| 1 | −0.773 | 137.3 | −412.3 | 72.2 | +0.086 ± 0.006 | −0.107 ± 0.004 |
| 2 | −0.730 | 137.2 | −403.6 | 60.8 | +0.129 ± 0.006 | −0.064 ± 0.004 |
| `delta_f*` (f = 0.75) | −0.666 | 122.3 | — | 85.0 | — | — |

**MAPPO qua 3 seed: MV-obj = −0.759 ± 0.025** | delta hedging = −0.859 | delta_f* = −0.666.

(Δ = trung bình chênh lệch MV-obj theo từng đường giá, ± sai số chuẩn trên 10 000 đường; Δ > 0 nghĩa là MAPPO tốt hơn.)

### 7.4 Hành vi của chính sách trên đường giá test

**Vị thế theo thời gian** — MAPPO bám sát delta nhưng giữ nguyên vị thế theo từng đoạn thay vì điều chỉnh ở mọi bước (ví dụ bước ~12–21 trên đường giá #0), đồng thời nằm thấp hơn delta một chút ở giữa kỳ khi xét trung bình 1 000 đường:

![Vị thế MAPPO vs Delta](assets/position_vs_delta.png)

**Chi phí giao dịch tích lũy:**

![Chi phí giao dịch](assets/transaction_cost.png)

| Chiến lược | Tổng phí / episode (TB ± std, 1 000 đường) |
|---|---:|
| Delta Hedging (100%) | 137.87 ± 80.48 |
| Delta Hedging (75%) | 87.34 ± 47.89 |
| **MAPPO Hedging** | **80.26 ± 40.94** |

**PnL tích lũy:**

![PnL tích lũy](assets/cumulative_pnl.png)

| Chiến lược | PnL cuối kỳ (TB ± std) | Std PnL mỗi bước |
|---|---:|---:|
| Delta Hedging (100%) | −141.3 ± 147.0 | 15.54 |
| Delta Hedging (75%) | −90.2 ± 128.0 | 15.32 |
| MAPPO Hedging | −82.0 ± 139.3 | 17.85 |

---

## 8. Thảo luận

**Trả lời RQ1 — MAPPO vs Delta Hedging chuẩn.** MAPPO thắng ổn định ở cả 3 seed trên MV-obj (Δ từ +0.086 đến +0.129, vượt xa sai số chuẩn 0.006), đồng thời giảm phí giao dịch 42–55% (từ 134.3 xuống 60.8–78.1) và cải thiện CVaR 5% (−528 → khoảng −404 đến −424).

**Trả lời RQ2 — MAPPO vs benchmark mạnh `delta_f*`.** Kết quả **không ủng hộ** việc MAPPO vượt benchmark này: ở cả 3 seed, Δ < 0 (−0.064 đến −0.107) với ý nghĩa thống kê rõ ràng theo kiểm định paired. Nói cách khác, một quy tắc đơn giản — *delta hedging nhưng chỉ thực thi 75% lệnh mỗi bước* — cho mục tiêu mean-variance tốt hơn chính sách đã học. MAPPO đạt phí thấp hơn (60.8–78.1 so với 85.0) nhưng đánh đổi bằng std PnL cao hơn (134.6–137.3 so với 122.3), tức Executor chưa tìm được điểm cân bằng tối ưu giữa phí và sai số bám delta. Do đó **chưa thể kết luận Executor học được điều gì vượt quá quy tắc thực thi cố định**.

**Trả lời RQ3 — Độ ổn định.** Giữa các seed huấn luyện, MV-obj của MAPPO có độ lệch chuẩn 0.025, nhỏ hơn khoảng cách tới `delta` (0.10) và tới `delta_f*` (0.09). Thứ hạng *`delta_f*` > MAPPO > `delta`* nhất quán trên cả 3 seed, nhưng 3 seed vẫn là cỡ mẫu nhỏ.

**Một số quan sát bổ sung**

- `mappo_greedy` tốt hơn rõ rệt so với `mappo_sample` (−0.773 vs −0.862): tính ngẫu nhiên của chính sách khi huấn luyện gây tổn hại khi triển khai; nên dùng chính sách greedy khi đánh giá.
- Đường học cho thấy MV validation dao động quanh −0.75 sau ~500 update, cho thấy chính sách đã hội tụ về một mức ổn định với cấu hình hiện tại. Nguyên nhân của khoảng cách còn lại tới `delta_f*` chưa được kiểm chứng bằng thí nghiệm (có thể do nhiễu gradient, rời rạc hóa hành động hoặc cấu hình reward); đây là hướng ablation ở Mục 9.
- Chia nhỏ lệnh có giá trị thật: `delta_f*` (75%) giảm phí 37% so với 100% mà vẫn giảm rủi ro, xác nhận cơ chế kinh tế mà Executor được thiết kế để khai thác.

---

## 9. Hạn chế và hướng mở rộng

### Hạn chế

- **Mô hình thế giới là giả định:** GBM, $r=0$, volatility hằng, phí bậc hai. Kết luận **không tự suy ra** cho dữ liệu thị trường thực.
- **$\kappa$ và phạm vi hành động là lựa chọn thiết kế.** Notebook có sẵn mục độ nhạy theo $\kappa \in \{1, 5, 10\}$ (cờ `RUN_KAPPA_SENS`) nhưng **mặc định tắt**, kết quả báo cáo ở trên chỉ dùng $\kappa=5$.
- **Critic tập trung:** do môi trường quan sát đầy đủ, đầu vào critic trùng với quan sát của Hedger. Cấu trúc CTDE được giữ nhưng lợi thế so với IPPO **chưa được kiểm tra bằng thí nghiệm riêng**.
- **Chỉ 3 seed huấn luyện:** đủ để thấy xu hướng, chưa đủ cho khoảng tin cậy chặt chẽ ở cấp độ seed.
- **Long-only:** Hedger chỉ chọn vị thế trong $[0, N]$, phù hợp cho bán Call; không áp dụng trực tiếp cho sản phẩm khác.
- **Hành động rời rạc:** lưới 51 × 5 hành động làm hạn chế độ mịn của chính sách.

### Hướng mở rộng

- [ ] Chạy độ nhạy theo $\kappa$ và theo thông số chi phí ($\varepsilon$, $\eta$).
- [ ] Ablation: IPPO vs MAPPO; một agent gộp (không tách Executor); Executor với hành động liên tục.
- [ ] Hành động liên tục (Gaussian / Beta policy) thay cho lưới rời rạc.
- [ ] Thêm đặc trưng quan sát (volatility ước lượng, vị thế trước đó) hoặc mạng hồi quy (LSTM/GRU).
- [ ] Mô hình thị trường giàu hơn: Heston, jump-diffusion, $r \neq 0$; kiểm thử trên dữ liệu thực.
- [ ] Tăng số seed huấn luyện và báo cáo khoảng tin cậy bootstrap.
- [ ] Mở rộng sang sản phẩm khác (put, basket, barrier) với vị thế cho phép bán khống.

---

## 10. Cấu trúc repository

```
Multi-Agent-PPO-Hedging/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── RL_hedging_v3_MAPPO.ipynb     # toàn bộ code: môi trường, MAPPO, benchmark, đánh giá
└── assets/
    ├── learning_curve_and_pnl_hist.png
    ├── position_vs_delta.png
    ├── transaction_cost.png
    └── cumulative_pnl.png
```

**Các thành phần chính trong notebook**

| Mục | Nội dung |
|---|---|
| 1 | Cấu hình tham số (kèm chú thích nguồn: *suy ra / quy ước / chọn*) |
| 2 | Black–Scholes vector hóa (giá, delta) |
| 3 | `VecHedgingEnv` — môi trường đa agent vector hóa |
| 4 | Mạng `Actor`, `Critic` (khởi tạo trực giao) |
| 5 | `MAPPO` — thu thập dữ liệu, GAE, cập nhật PPO-clip |
| 6 | Benchmark và hàm đánh giá paired |
| 7 | `sanity_checks()` — 6 kiểm thử tính đúng đắn |
| 8 | Huấn luyện |
| 9 | Đánh giá trên tập test |
| 10 | Kiểm định paired và độ bền theo nhiều seed |
| 11 | Độ nhạy theo $\kappa$ (tùy chọn) |
| 12 | Giới hạn báo cáo |
| 13 | Trực quan hóa kết quả |

---

## 11. Cài đặt và tái lập kết quả

### Yêu cầu

- Python ≥ 3.10 (phát triển trên 3.12)
- Chạy hoàn toàn trên **CPU** (MLP nhỏ, nhanh hơn GPU do không phải chuyển dữ liệu)

### Cài đặt

```bash
git clone https://github.com/<your-username>/Multi-Agent-PPO-Hedging.git
cd Multi-Agent-PPO-Hedging

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Chạy

```bash
jupyter lab notebooks/RL_hedging_v3_MAPPO.ipynb
```

Chạy lần lượt các cell từ trên xuống. Thứ tự khuyến nghị:

1. Cell cấu hình → môi trường → mạng → MAPPO → benchmark.
2. `sanity_checks()` — phải in `OK — 6/6 kiểm thử đạt`.
3. `agent, log = train()` — huấn luyện (≈ 21 phút trên CPU cho 900 update trong lần chạy gốc).
4. Các cell đánh giá, kiểm định paired và vẽ biểu đồ.

### Các cờ điều khiển

| Cờ | Mặc định | Tác dụng |
|---|---|---|
| `RUN_MULTI_SEED` | `True` | Huấn luyện thêm seed `EXTRA_SEEDS = [1, 2]` để kiểm tra độ bền |
| `RUN_KAPPA_SENS` | `False` | Chạy độ nhạy theo `KAPPA_GRID = [1, 5, 10]` (tốn thời gian) |

### Tính tái lập

Seed được cố định cho `numpy` và `torch` (`set_seed`), và dữ liệu validation/test được sinh từ seed riêng (`SEED_VAL = 1000`, `SEED_TEST = 2000`). Kết quả có thể lệch nhẹ giữa các phiên bản thư viện và nền tảng phần cứng.

---

## 12. Tài liệu tham khảo

1. Yu, C., Velu, A., Vinitsky, E., Gao, J., Wang, Y., Bayen, A., Wu, Y. (2022). *The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games.* NeurIPS 2022 (Datasets and Benchmarks). arXiv:2103.01955.
2. Schulman, J., Wolski, F., Dhariwal, P., Radford, A., Klimov, O. (2017). *Proximal Policy Optimization Algorithms.* arXiv:1707.06347.
3. Schulman, J., Moritz, P., Levine, S., Jordan, M., Abbeel, P. (2015). *High-Dimensional Continuous Control Using Generalized Advantage Estimation.* arXiv:1506.02438.
4. Kolm, P. N., Ritter, G. (2019). *Dynamic Replication and Hedging: A Reinforcement Learning Approach.* The Journal of Financial Data Science, 1(1), 159–171.
5. Black, F., Scholes, M. (1973). *The Pricing of Options and Corporate Liabilities.* Journal of Political Economy, 81(3), 637–654.
6. Buehler, H., Gonon, L., Teichmann, J., Wood, B. (2019). *Deep Hedging.* Quantitative Finance, 19(8), 1271–1291.

---

## 13. Giấy phép và liên hệ

- **Giấy phép:** MIT *(thay đổi nếu cần; thêm file `LICENSE` vào repository)*.
- **Tác giả:** `<Cao Quang Đăng>` — `<caodang2511@gmail.com>` — `<https://github.com/dang2511>`.

> **Tuyên bố miễn trừ:** Đây là dự án nghiên cứu và mô phỏng phục vụ học thuật. Kết quả **không phải khuyến nghị đầu tư** và không nên dùng trực tiếp để giao dịch thực.

Nếu repository hữu ích cho bạn, hãy để lại ⭐ để ủng hộ dự án.
