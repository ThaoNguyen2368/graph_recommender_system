# Khi nào tham số bộ lọc đồ thị thích nghi theo bậc có ích? Nghiên cứu thực nghiệm về đuôi dài và khả năng mở rộng trong Lọc cộng tác không huấn luyện

## Tóm tắt
Các bộ lọc đồ thị không huấn luyện giúp gợi ý phản hồi ngầm nhanh hơn nhiều so với mạng nơ-ron đồ thị, nhưng đa số vẫn dùng chung một bộ siêu tham số toàn cục cho mọi người dùng và sản phẩm bất chấp phân phối bậc lệch mạnh. Theo hiểu biết của chúng tôi, chưa có nghiên cứu nào kiểm chứng một cách hệ thống khi nào việc điều chỉnh tham số đa thức và hệ số phổ biến theo từng nhóm bậc mang lại lợi ích thực sự. Trong nghiên cứu thực nghiệm này, chúng tôi sử dụng họ bộ lọc đa thức thích nghi theo nhóm bậc (`UG`, `IG`, `UG+IG`) trên phép nhân chuỗi thưa kèm luật ràng buộc bảo toàn độ phủ đuôi dài làm công cụ khảo sát trên ba tập dữ liệu chuẩn (Gowalla, Yelp2018, Amazon-Book). Kết quả cho thấy `UG+IG` và `UG` gợi ý cải thiện có ý nghĩa thống kê so với `GlobalPoly` về độ chính xác hoặc độ phủ đuôi dài trên Gowalla và Yelp2018 (hiệu ứng không tái tạo được khi hoán vị nhóm ngẫu nhiên), nhưng không thắng được các baseline mạnh nhất là `Turbo-CF` (trên Gowalla) và `ChebyCF` (trên Yelp2018), đồng thời giảm nhẹ so với `GlobalPoly` trên tập cực thưa Amazon-Book. Những bằng chứng đối chứng này giúp xác định điều kiện biên theo mật độ tương tác để quyết định khi nào nên dùng tham số theo nhóm bậc thay cho tham số toàn cục.

---

## 1. Mở đầu
Trong bài toán gợi ý Top-$K$ từ phản hồi ngầm (implicit feedback), dữ liệu tương tác giữa người dùng và sản phẩm thường tuân theo phân phối đuôi dài (long-tail): một số ít nút phổ biến tập trung phần lớn tương tác, trong khi đa số nút có bậc rất thấp. Các bộ lọc đồ thị không huấn luyện (training-free graph filters) như **GF-CF**, **Turbo-CF** và **ChebyCF** đã chứng minh khả năng đạt độ chính xác cao mà không cần vòng lặp tối ưu gradient, nhưng hầu hết áp dụng cùng một đáp ứng tần số và mức chuẩn hóa toàn cục cho toàn bộ đồ thị.

Một giả thuyết tự nhiên là người dùng ít tương tác cần lan truyền bậc cao hơn để bù đắp tính thưa, còn sản phẩm đuôi dài cần mức phạt độ phổ biến nhẹ hơn sản phẩm phổ biến. Tuy nhiên, việc tăng số tham số theo nhóm cũng tiềm ẩn nguy cơ quá khớp (overfitting) lên tập validation, đặc biệt khi tập validation bị hụt một phần tương tác so với đồ thị đầy đủ. Do đó, thay vì đề xuất một kiến trúc phức tạp mới, nghiên cứu này đặt trọng tâm vào việc **kiểm chứng thực nghiệm khi nào tham số bộ lọc theo bậc thực sự có ích**, thông qua ba câu hỏi:
- **RQ1:** Bộ lọc theo nhóm bậc (`UG`, `IG`, `UG+IG`) có cải thiện độ chính xác và độ phủ đuôi dài so với `GlobalPoly` và các baseline training-free mạnh nhất (`GF-CF`, `Turbo-CF`, `ChebyCF`, `SGFCF`) không?
- **RQ2:** Lợi ích (nếu có) đến từ cấu trúc bậc thật hay chỉ do tăng số tham số, và phụ thuộc thế nào vào mật độ đồ thị?
- **RQ3:** Chi phí bộ nhớ và tổng thời gian đến lời giải (bao gồm tinh chỉnh) của chuỗi nhân thưa thay đổi ra sao khi quy mô dữ liệu tăng?

---

## 2. Công trình liên quan
Các phương pháp lọc cộng tác trên đồ thị chia thành hai nhánh chính:
- **Mô hình học biểu diễn GNN:** **LightGCN** (He et al., 2020) loại bỏ phép chiếu tuyến tính và hàm phi tuyến để giữ lại bước lan truyền tuyến tính đối xứng, tối ưu bằng hàm mất mát BPR. Nhược điểm là phải lan truyền toàn đồ thị qua nhiều epoch.
- **Bộ lọc đồ thị không huấn luyện:** **GF-CF** (Shen et al., 2021) kết hợp bộ lọc tuyến tính đối xứng với thành phần thông thấp lý tưởng dạng đóng $D_I^{-1/2}\bar{U}\bar{U}^T D_I^{1/2}$ qua SVD top-$k$. **PGSP** (Liu et al., 2023) dùng bộ lọc tần số hỗn hợp. **Turbo-CF** (2024) thay SVD bằng đa thức của toán tử tương đồng kèm lũy thừa Hadamard từng phần tử $\bar{P} = \tilde{P}^{\circ s}$; tuy nhiên ở bậc $\ge 2$, phép lũy thừa Hadamard đòi hỏi dựng ma trận dense $I \times I$. **ChebyCF** (2025) dùng nội suy Chebyshev với hệ số chuẩn hóa bậc toàn cục $\beta$. **MM-GF** (2025) chỉ ra vấn đề phổ không bị chặn khi dùng chuẩn hóa bất đối xứng và đề xuất co giãn phổ theo $\lambda_{\max}$ (cơ chế co giãn phổ trong bài này kế thừa trực tiếp từ MM-GF, không phải đóng góp mới). **Mem-GF** (2026) tối ưu bộ nhớ cho bộ lọc đồ thị quy mô lớn. **SGFCF / IGF** (2024) cá nhân hóa bộ lọc dựa trên *tỷ lệ đồng nhất (homophilic ratio)* của lịch sử người dùng thay vì dựa trên bậc nút.

| Phương pháp | Training-free | Cơ chế thích nghi | Chuẩn hóa / Phổ | Đánh giá đuôi dài | Đánh giá quy mô |
|---|:---:|---|---|---|---|
| **LightGCN** (2020) | Không | Toàn cục | Đối xứng ($\alpha=0.5$) | Có thể đo | Tốn chi phí epoch |
| **GF-CF** (2021) | Có | Toàn cục | Đối xứng + SVD top-$k$ | Không tách nhóm | Giới hạn bước SVD |
| **Turbo-CF** (2024) | Có | Toàn cục | Bất đối xứng + Hadamard $s$ | Không tách nhóm | Dense OOM ở bậc $\ge 2$ |
| **ChebyCF** (2025) | Có | Toàn cục | Chuẩn hóa bậc toàn cục $\beta$ | Không tách nhóm | Chuỗi Chebyshev thưa |
| **SGFCF / IGF** (2024) | Có | Homophilic ratio | Chuẩn hóa $G^2N$ + SVD | Không tách nhóm | Theo người dùng |
| **UG / IG / UG+IG** | **Có** | **Nhóm bậc User & Item** | **$\alpha_g$ + co giãn $\lambda_{\max}$ (MM-GF)** | **IG0, TailCov, Pareto** | **Chuỗi thưa $O(\text{nnz})$** |

---

## 3. Bài toán và ký hiệu
Cho ma trận tương tác nhị phân tập huấn luyện $R \in \{0, 1\}^{U \times I}$ với $U$ người dùng và $I$ sản phẩm, $\text{nnz}(R)$ là số tương tác khác không. Ký hiệu bậc người dùng là $d_u = \max((R\mathbf{1})_u, 1)$ và bậc sản phẩm là $d_i = \max((R^T\mathbf{1})_i, 1)$. Mục tiêu là xếp hạng toàn bộ sản phẩm chưa có trong $R$ để dự đoán Top-$K$ sản phẩm ($K=20$) trong tập kiểm thử.

Người dùng và sản phẩm được phân chia vào $G_u$ và $G_i$ nhóm rời nhau ($g(u) \in \{0,\dots,G_u-1\}$, $h(i) \in \{0,\dots,G_i-1\}$, mặc định $G_u=G_i=3$) dựa trên thứ hạng phân vị ổn định của bậc (`ranks * G // N`), đảm bảo kích thước giữa các nhóm chênh lệch tối đa $1$ phần tử và đơn điệu theo bậc ($0$: bậc thấp nhất / đuôi dài; $G-1$: bậc cao nhất / phổ biến).

---

## 4. Phương pháp

### 4.1 Bộ lọc đa thức thích nghi theo nhóm bậc
Với tham số chuẩn hóa bất đối xứng $\alpha \in [0, 1]$, ta định nghĩa toán tử chuẩn hóa $\tilde{R}_\alpha = D_U^{-\alpha} R D_I^{-(1-\alpha)}$ và toán tử tương đồng $P_\alpha = \tilde{R}_\alpha^T \tilde{R}_\alpha$. Để phổ nằm trong $[0, 1]$ khi $\alpha \ne 0.5$, toán tử được co giãn $\hat{P}_\alpha = P_\alpha / \lambda_{\max}(P_\alpha)$ với $\lambda_{\max}$ ước lượng qua power iteration xác định (`seed=0`, 100 vòng). Điểm gợi ý cho người dùng $u$ thuộc nhóm $g = g(u)$ và sản phẩm $i$ thuộc nhóm $h = h(i)$ là:
$$s_u = \Big( r_u \cdot \big(\hat{P}_{\alpha_g} + c_{2,g}\hat{P}_{\alpha_g}^2 + c_{3,g}\hat{P}_{\alpha_g}^3\big) \Big) \odot w, \qquad w_i = d_i^{-\gamma_{h(i)}}$$
Trong đó `GlobalPoly` dùng chung $(\alpha, c_2, c_3, \gamma)$, `UG` chỉ thích nghi $\theta_g = (\alpha_g, c_{2,g}, c_{3,g})$ theo nhóm người dùng, `IG` chỉ thích nghi $\gamma_h$ theo nhóm sản phẩm, và `UG+IG` kết hợp cả hai. Chúng tôi cũng khảo sát biến thể **UG an toàn** (`UG-safe`): chỉ sử dụng tham số nhóm $\theta_g$ khi mức tăng `NDCG@20` trên tập validation vượt quá $1$ sai số chuẩn bootstrap ($1\text{ SE}$), nếu không sẽ lùi về `GlobalPoly`.

### 4.2 Thuật toán và độ phức tạp

```text
Thuật toán 1: Tính điểm chuỗi thưa theo batch và tinh chỉnh 3 giai đoạn
Đầu vào: R_sub, R_val, nhóm g(u), h(i), lưới tham số, ngưỡng bảo toàn tail_ratio = 0.95
1. Giai đoạn 1 (GlobalPoly):
   Với mỗi alpha trong lưới:
     Dựng toán tử thưa R_tilde_alpha và ước lượng lambda_max bằng power iteration (seed=0)
     Với mỗi batch người dùng X (B x I):
       Tính x1 = X @ P_hat_alpha = (R_tilde^T (R_tilde X^T))^T / lambda_max
       Tính x2 = x1 @ P_hat_alpha, x3 = x2 @ P_hat_alpha
       Lưu điểm NDCG@20 từng người dùng vào M[theta, gamma, u]
   Chọn (theta*, gamma*) tối đa hóa NDCG@20 trung bình trên R_val.
2. Giai đoạn 2 (UG):
   Cố định gamma*; với mỗi nhóm g, chọn theta_g* = argmax_theta mean_{u in g} M[theta, gamma*, u].
3. Giai đoạn 3 (IG và UG+IG):
   Cố định theta* (cho IG) hoặc {theta_g*} (cho UG+IG);
   Dùng coordinate descent tối đa 2 vòng qua các nhóm h để cập nhật gamma_h
   tối đa hóa NDCG@20_val thỏa mãn TailCov_val >= 0.95 * TailCov_val(GlobalPoly).
```

- **Độ phức tạp thời gian:** Mỗi phép nhân chuỗi thưa cho batch $B$ người dùng tốn $O(\text{nnz}(R) \cdot B)$ phép tính; một lượt quét toàn bộ $U$ người dùng cho mỗi $\alpha$ tốn $O(\text{nnz}(R) \cdot U / B)$ với bộ nhớ GPU $O(\text{nnz}(R) + B \cdot I)$, tránh hoàn toàn chi phí $O(I^2)$ bộ nhớ khi dựng $P_\alpha$ dense.

---

## 5. Thiết lập thực nghiệm

### 5.1 Bộ dữ liệu (Bảng T1)
Chúng tôi đánh giá trên ba tập chuẩn **Gowalla**, **Yelp2018**, **Amazon-Book** (giữ nguyên split chuẩn LightGCN, không lọc lại k-core) và tập quy mô lớn **MovieLens-20M** (`rating >= 4.0`, khử trùng lặp, lặp 10-core đến hội tụ, chia 80/20 ngẫu nhiên theo người dùng). Tập validation `R_val` được tách từ `R_full` với $\max(1, \text{round}(0.1 \cdot d_u))$ tương tác cho mỗi người dùng có $d_u \ge 3$.

| Dataset | #Users | #Items | #Train | #Test | Mật độ | Mean/Med User Deg | Mean/Med Item Deg |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Gowalla** | 29,858 | 40,981 | 810,128 | 217,242 | 0.00084 | 27.1 / 16.0 | 19.8 / 12.0 |
| **Yelp2018** | 31,668 | 38,048 | 1,237,259 | 324,147 | 0.00130 | 39.1 / 25.0 | 32.5 / 17.0 |
| **Amazon-Book** | 52,643 | 91,599 | 2,380,730 | 603,378 | 0.00062 | 45.2 / 26.0 | 26.0 / 15.0 |
| **MovieLens-20M** | 129,757 | 11,508 | 7,930,056 | 1,981,823 | 0.00664 | 61.1 / 33.0 | 689.1 / 78.0 |

![Phân bố bậc log-log](figures/f1_degree_dist.png)
*Hình 1: Phân bố bậc CCDF (thang log-log) của người dùng và sản phẩm trên bốn bộ dữ liệu.*

### 5.2 Baselines và Giao thức đánh giá
- **Phần cứng:** 1 GPU NVIDIA RTX A6000 (48 GB VRAM), CPU Intel Xeon Silver 4310 (24 cores), RAM 60 GiB.
- **Baselines:** `MostPop`, `ItemKNN` (cosine chia khối, $k \in \{50, 100, 200\}$), `BPR-MF` (dim 64, 3 seeds trên Gowalla/Yelp2018), `LightGCN` (3 layers, dim 64; Gowalla/Yelp2018 chạy 3 seeds dưới trần 240s/180s chưa retrain trên `R_full`; Amazon-Book chạy 1 seed `batch=4096, lr=2e-3`, chạm trần 1800s ở epoch 40 *budget-limited* và retrain `R_full` 1807.2s), `GF-CF` (Eq. 22 với SVD top-$k$), `Turbo-CF` (lũy thừa Hadamard $s$; bậc 1–3 trên Gowalla/Yelp2018; chỉ bậc 1 chia khối cột trên Amazon-Book do bản dense bậc 2–3 đòi hỏi ~31.3 GB), `ChebyCF` (tích hợp từ `chanwoo0806/ChebyCF`), và `SGFCF` (tích hợp từ `tanatosuu/sgfcf`).
- **Đánh giá:** Toàn bộ mô hình đi qua một hàm `evaluate` thống nhất (mask item train, full ranking). Độ chính xác `fp16` so với `fp32` trên Gowalla (`UG+IG`) đạt độ trùng top-20 là **`0.99891`** (`diff_recall = -5.16e-5`, `diff_ndcg = -1.77e-5`); chênh lệch `0.1814` vs `0.1813` giữa các bảng chạy trước/sau tối ưu `fp16` bắt nguồn từ sai số dấu phẩy động này.

---

## 6. Kết quả thực nghiệm

### 6.1 Kết quả chính trên ba tập chuẩn và MovieLens-20M (Bảng T2, RQ1)

| Dataset | Method | Recall@20 | NDCG@20 | ARP@20 | TailCov@20 | ItemCov@20 |
|---|---|---:|---:|---:|---:|---:|
| Gowalla | `MostPop` | 0.0416 | 0.0317 | 859.0 | 0.0000 | 0.0009 |
| Gowalla | `ItemKNN` | 0.1263 | 0.0925 | 69.0 | **0.8858** | **0.9053** |
| Gowalla | `BPR-MF` (3 seeds) | 0.1207 ± 0.0018 | 0.0973 ± 0.0019 | 170.1 | 0.2550 | 0.5224 |
| Gowalla | `LightGCN` (3 seeds, chưa tái lập mốc) | 0.1379 ± 0.0006 | 0.1198 ± 0.0002 | 267.3 | 0.0116 | 0.0723 |
| Gowalla | `SGFCF` | 0.1659 | 0.1298 | 98.9 | 0.7648 | 0.7944 |
| Gowalla | `GF-CF` | 0.1811 | 0.1471 | 140.9 | 0.7098 | 0.7436 |
| Gowalla | `ChebyCF` | 0.1821 | 0.1490 | 138.5 | 0.7568 | 0.8103 |
| Gowalla | **`Turbo-CF`** | **0.1830** | **0.1513** | 184.2 | 0.5982 | 0.6918 |
| Gowalla | `GlobalPoly` | 0.1783 | 0.1451 | 169.2 | 0.6572 | 0.7149 |
| Gowalla | `UG` | 0.1789 | 0.1442 | 156.8 | 0.6653 | 0.7229 |
| Gowalla | `IG` (0.95) | 0.1808 | 0.1471 | 174.4 | 0.6907 | 0.6602 |
| Gowalla | `UG+IG` (0.95) | 0.1814 | 0.1463 | 162.1 | 0.7002 | 0.6617 |
| Yelp2018 | `MostPop` | 0.0124 | 0.0101 | 829.7 | 0.0000 | 0.0012 |
| Yelp2018 | `ItemKNN` | 0.0609 | 0.0506 | 193.4 | **0.6159** | **0.7050** |
| Yelp2018 | `BPR-MF` (3 seeds) | 0.0410 ± 0.0006 | 0.0328 ± 0.0004 | 234.6 | 0.0616 | 0.4133 |
| Yelp2018 | `LightGCN` (3 seeds, chưa tái lập mốc) | 0.0419 ± 0.0002 | 0.0341 ± 0.0002 | 427.0 | 0.0000 | 0.0235 |
| Yelp2018 | `SGFCF` | 0.0672 | 0.0551 | 238.9 | 0.5568 | 0.5815 |
| Yelp2018 | `GF-CF` | 0.0679 | 0.0557 | 307.2 | 0.2819 | 0.3949 |
| Yelp2018 | `Turbo-CF` | 0.0671 | 0.0556 | 305.9 | 0.2186 | 0.4213 |
| Yelp2018 | **`ChebyCF`** | **0.0704** | **0.0582** | 244.4 | 0.5246 | 0.6013 |
| Yelp2018 | `GlobalPoly` | 0.0684 | 0.0565 | 281.6 | 0.5039 | 0.5855 |
| Yelp2018 | `UG` / `UG+IG` (0.95) | 0.0687 | 0.0570 | 266.4 | 0.5217 | 0.6034 |
| Amazon-Book | `MostPop` | 0.0051 | 0.0044 | 965.3 | 0.0000 | 0.0005 |
| Amazon-Book | `ItemKNN` | 0.0667 | 0.0551 | 98.3 | 0.7686 | **0.7964** |
| Amazon-Book | `LightGCN` (1 seed, budget-limited) | 0.0332 | 0.0260 | 313.6 | 0.0292 | 0.1945 |
| Amazon-Book | `SGFCF` | 0.0615 | 0.0507 | 138.7 | **0.7922** | 0.7694 |
| Amazon-Book | `ChebyCF` | 0.0685 | 0.0556 | 187.4 | 0.6334 | 0.7049 |
| Amazon-Book | `GF-CF` | 0.0692 | 0.0566 | 194.8 | 0.6754 | 0.6940 |
| Amazon-Book | **`Turbo-CF`** (bậc 1) / **`GlobalPoly`** / `IG` | **0.0710** | **0.0584** | 154.1 | 0.7310 | 0.7467 |
| Amazon-Book | `UG` / `UG+IG` (0.95) | 0.0704 | 0.0577 | 173.3 | 0.6725 | 0.7115 |
| MovieLens-20M | Tất cả phương pháp | `[TODO: cần chạy]` | `[TODO: cần chạy]` | — | — | — |

*(Lưu ý về LightGCN: kết quả trên Gowalla `0.1379` chưa đạt mốc công bố `0.1830` do giới hạn ngân sách thời gian; do đó bài báo không dùng LightGCN để khẳng định ưu thế. Trên Amazon-Book, `Turbo-CF` tự chọn `alpha=0.5, s=1.0, c2=0, c3=0` và `GlobalPoly` chọn `alpha=0.5, c2=0, c3=0, gamma=0`, nên hai mô hình trùng nhau về mặt toán học.)*

**Kiểm định Paired Bootstrap (`n=1000`, so với `GlobalPoly`):**
- **Gowalla:** `UG+IG (0.95)` tăng cả `NDCG@20` (`+0.00115`, `95% CI [+0.00056, +0.00169]`) và `TailRecall@20` (`+0.01715`, `95% CI [+0.01549, +0.01861]`).
- **Yelp2018:** `UG` tăng có ý nghĩa cả `NDCG@20` (`+0.00051`, `95% CI [+0.00026, +0.00079]`) và `TailRecall@20` (`+0.00238`, `95% CI [+0.00187, +0.00293]`).
- **Amazon-Book:** `UG` giảm nhẹ (`Δ NDCG@20 = -0.00072` `[-0.00093, -0.00050]`, `Δ TailRecall@20 = -0.00428` `[-0.00483, -0.00374]`).

### 6.2 Phân tích nhóm, Kiểm soát ngẫu nhiên (A6), Biến phân nhóm và Mật độ (RQ2)

| Dataset | Method | UG0 Rec | UG1 Rec | UG2 Rec | IG0 (Tail) Rec | IG1 Rec | IG2 (Head) Rec |
|---|---|---:|---:|---:|---:|---:|---:|
| Gowalla | `GlobalPoly` | 0.1987 | 0.1861 | **0.1500** | 0.0588 | 0.0832 | 0.2446 |
| Gowalla | **`UG+IG`** | **0.2055** | **0.1888** | 0.1497 | **0.0759** | 0.0527 | **0.2560** |
| Yelp2018 | `GlobalPoly` | **0.0734** | 0.0729 | 0.0590 | 0.0090 | 0.0159 | **0.0989** |
| Yelp2018 | **`UG`** | 0.0728 | 0.0729 | **0.0605** | **0.0114** | **0.0184** | 0.0979 |
| Amazon-Book | **`GlobalPoly`** | **0.0916** | 0.0769 | 0.0445 | **0.0381** | **0.0521** | 0.0827 |
| Amazon-Book | `UG` | 0.0896 | 0.0769 | 0.0445 | 0.0338 | 0.0489 | **0.0851** |

![Recall theo nhóm](figures/f3_group_bars.png)
*Hình 2: Recall@20 theo nhóm người dùng (`UG0–UG2`) và nhóm sản phẩm (`IG0–IG2`).*

![Tham số học được](figures/f4_learned_params.png)
*Hình 3: Tham số chọn theo nhóm trên Gowalla, Yelp2018 và Amazon-Book.*

- **Kiểm soát nhóm ngẫu nhiên A6 (5 seeds `2026..2030`):** Trên Gowalla, A6 cho `UG+IG` đạt `0.1782 ± 0.0001 / 0.1450 ± 0.0001` (thấp hơn `0.1814 / 0.1463` của nhóm bậc thật); trên Yelp2018, A6 cho `0.0684 ± 0.0000 / 0.0565 ± 0.0000` (trùng `GlobalPoly`, không tái tạo được mức `0.0687 / 0.0570`). Điều này chứng minh hiệu ứng trên Gowalla và Yelp2018 đến từ cấu trúc bậc.
- **Ổn định 5-seed validation split và `UG-safe`:** Trên 5 lần tách validation khác nhau, Yelp2018 ổn định (`val_gain = +0.00145 ± 0.00023`, `test_gain = +0.00054 ± 0.00011`), trong khi Gowalla có độ lệch `val -> test` (`val_gain = +0.00186 ± 0.00023` nhưng `test_gain` của riêng `UG` là `-0.00080 ± 0.00025`). Với luật `UG-safe` (`val_gain > 1 SE`), cả 3 tập đều vượt ngưỡng `1 SE` trên val (`+0.00222 > 0.00028`, `+0.00124 > 0.00019`, `+0.00025 > 0.00016`), cho thấy ngưỡng `1 SE` vẫn chưa đủ chặt để chặn quá khớp trên Amazon-Book.
- **Ablation biến phân nhóm:** Trên Gowalla, phân nhóm theo `degree` đạt Recall@20 `0.1789` (cao hơn `homophilic_ratio` `0.1777` và `mainstream` `0.1762`). Trên Yelp2018, `mainstream` (`0.0690 / 0.0570`), `degree` (`0.0687 / 0.0570`) và `homophilic_ratio` (`0.0687 / 0.0568`) đều nhỉnh hơn `random` (`0.0684 / 0.0564`).
- **Thí nghiệm mật độ & can thiệp bậc:** Khi giảm mật độ cạnh trên Yelp2018 từ `50% -> 75% -> 100%`, hiệu `NDCG@20` của `UG − GlobalPoly` tăng đơn điệu từ `-0.00210 -> -0.00054 -> +0.00053` (chỉ đổi dấu dương ở mật độ `100%`). Tương tự trên Gowalla, hiệu số tăng từ `-0.00451 -> -0.00312 -> -0.00100`. Khi can thiệp làm thưa bớt cạnh của nhóm bậc cao `UG2` xuống 30%, tham số `UG` tinh chỉnh trên đồ thị gốc giảm nhẹ so với `GlobalPoly` (`-0.00656` trên Gowalla, `-0.00232` trên Yelp2018). Kết quả này phù hợp với nhận định rằng **phân nhóm theo bậc chỉ có ích khi đồ thị đủ dày và phân bố bậc ổn định giữa tập tinh chỉnh và kiểm thử**.
- **Độ nhạy $G \in \{1, 3, 5\}$ và Pareto mở rộng:**

![Độ nhạy G](figures/f5_group_sensitivity.png)
*Hình 4: Độ nhạy theo số nhóm $G \in \{1, 3, 5\}$ trên Gowalla và Yelp2018.*

![Pareto hợp nhất](figures/f7_pareto_unified.png)
*Hình 5: Đường cong Pareto `NDCG@20` vs `TailCoverage@20` cho `GlobalPoly`, `UG`, `GF-CF` và `Turbo-CF`.*

Với định nghĩa đuôi dài thứ hai (bottom-20% item ít phổ biến nhất), quét $\gamma$ từ `0.0` lên `0.6` trên `UG` làm `Bot20_TailRec@20` tăng từ `0.0613 -> 0.1765` (Gowalla) và `0.0114 -> 0.1114` (Yelp2018) nhưng `NDCG@20` giảm mạnh (`0.1442 -> 0.0596` và `0.0570 -> 0.0171`).

### 6.3 Khả năng mở rộng và Tổng thời gian đến lời giải (RQ3)

![Scalability](figures/f6_scalability.png)
*Hình 6: Thời gian dựng mô hình theo tỷ lệ người dùng trên MovieLens-20M và Amazon-Book.*

- **Dense $P$ vs Sparse Chain:** Trên `MovieLens-20M` ($I=11,508$), ma trận dense $P$ (`0.49 GB`) mất `61.74s` (`764.1 MB` GPU), trong khi chuỗi thưa mất `15.52s` (`715.6 MB` GPU, nhanh hơn `4×`). Trên `Amazon-Book` ($I=91,599$), dựng ma trận dense cần `31.26 GB` (bị loại vì vượt ngưỡng 8 GB), còn chuỗi thưa thực hiện 1 lượt truyền (`PolyFilterEngine` + 1 `prop` trên 512 user) chỉ mất **`3.78s`** với đỉnh GPU **`704.0 MB`**.
- **Tổng thời gian đến lời giải (bao gồm tinh chỉnh trên toàn bộ lưới + đánh giá test):** Gowalla tốn `583.8s` (`tune=563.1s + eval=20.7s`), Yelp2018 tốn `160.7s` (`137.6s + 23.1s`), Amazon-Book tốn `599.5s` (`482.3s + 117.2s`).

---

## 7. Thảo luận và Hạn chế
Nghiên cứu này cho thấy thích nghi theo bậc (`UG`, `UG+IG`) **không phải lúc nào cũng thắng**: nó giúp cải thiện trên Gowalla và Yelp2018 (nơi đồ thị đủ dày và A6 chứng minh hiệu ứng không do ngẫu nhiên), nhưng lại kém hơn `GlobalPoly` trên tập cực thưa Amazon-Book, và nhìn chung vẫn đứng sau các baseline mạnh nhất như `Turbo-CF` (trên Gowalla) và `ChebyCF` (trên Yelp2018).

**Các hạn chế cần lưu ý:**
1. **Tinh chỉnh trên `R_sub`:** `R_sub` thiếu 10% cạnh so với `R_full`, tạo ra độ lệch bậc nhẹ làm giảm tổng quát hóa của `UG` trên đồ thị thưa.
2. **Chia tập `MovieLens-20M` ngẫu nhiên:** Không dùng chia theo thời gian và hiện chưa hoàn tất bảng độ chính xác đầy đủ cho `MovieLens-20M`.
3. **Thời gian tinh chỉnh và `LightGCN`:** Dù suy luận chỉ mất vài chục giây, quá trình tinh chỉnh lưới vẫn tốn 2–10 phút/dataset; `LightGCN` chưa tái lập được mốc công bố trong ngân sách thời gian hạn chế.
4. **Phạm vi dữ liệu và mức tăng:** Mới đánh giá độ chính xác trên 3 tập dữ liệu chuẩn; mức cải thiện trên tập thắng (`+0.00051` đến `+0.00115` `NDCG@20`) tuy có ý nghĩa thống kê nhưng còn khiêm tốn.

---

## 8. Kết luận
Chúng tôi đã thực hiện khảo sát thực nghiệm về bộ lọc đồ thị đa thức thích nghi theo nhóm bậc (`UG`, `IG`, `UG+IG`). Kết quả gợi ý rằng tham số theo nhóm bậc chỉ mang lại lợi ích có ý nghĩa thống kê về độ chính xác hoặc độ phủ đuôi dài trên các đồ thị đủ dày (Gowalla, Yelp2018), trong khi trên đồ thị cực thưa (Amazon-Book), tham số toàn cục `GlobalPoly` ổn định hơn và hai baseline mạnh là `Turbo-CF` (Gowalla) và `ChebyCF` (Yelp2018) vẫn dẫn đầu về độ chính xác tổng thể. Phép nhân chuỗi thưa giúp mở rộng lên đồ thị gần 100 nghìn sản phẩm với dưới 1 GB GPU VRAM. *(Phần benchmark công cụ tiền xử lý `pandas`/`Polars`/`PySpark` được trình bày chi tiết trong báo cáo kỹ thuật đi kèm.)*

---

## Tài liệu tham khảo
1. He et al., *LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation*, SIGIR 2020 (arXiv:2002.02126).
2. Shen et al., *How Powerful is Graph Convolution for Recommendation?* (GF-CF), CIKM 2021 (arXiv:2108.07567).
3. Liu et al., *Personalized Graph Signal Processing for Collaborative Filtering* (PGSP), WWW 2023 (arXiv:2302.02113).
4. *Turbo-CF: Matrix Decomposition-Free Graph Filtering for Fast Recommendation*, arXiv:2404.14243.
5. *How Powerful is Graph Filtering for Recommendation* (SGFCF / IGF), KDD 2024 (arXiv:2406.08827).
6. *Graph Spectral Filtering with Chebyshev Interpolation for Recommendation* (ChebyCF), arXiv:2505.00552.
7. *Training-free Adjustable Polynomial Graph Filtering for Ultra-fast Multimodal Recommendation* (MM-GF), arXiv:2503.04406.
8. *Memory Is No Longer a Bottleneck: Memory-Efficient Graph Filtering for Scalable Collaborative Filtering* (Mem-GF), arXiv:2606.21540.
9. *Investigating Accuracy-Novelty Performance for Graph-based Collaborative Filtering*, arXiv:2204.12326.

---

## Phụ lục: Cụm từ tìm kiếm & Bảng tự kiểm Tuyên bố – Bằng chứng

### A. Các cụm từ đã tìm kiếm (cho tuyên bố "theo hiểu biết của chúng tôi")
- `"degree-aware graph filter recommendation"`, `"long-tail training-free collaborative filtering"`, `"group-wise graph filter user degree"`, và tra cứu trích dẫn ngược của `GF-CF`, `Turbo-CF`, `SGFCF/IGF`, `ChebyCF`.

### B. Bảng tự kiểm Tuyên bố – Bằng chứng – Tệp kết quả
| Tuyên bố chính trong bài | Bằng chứng số liệu | Tệp kết quả JSON |
|---|---|---|
| `fp16` khớp `fp32` (top-20 overlap `0.99891`) | `diff_recall = -5.16e-5`, `diff_ndcg = -1.77e-5` | `results/1b_fp16_vs_fp32.json` |
| Gowalla: `Turbo-CF` dẫn đầu; `UG+IG` vượt `GlobalPoly` | `Turbo-CF 0.1830/0.1513`; `UG+IG 0.1814/0.1463`, `ΔTailRec=+0.01715` | `results/gowalla_turbocf.json`, `gowalla_ug_ig.json`, `gowalla_bootstrap.json` |
| Yelp2018: `ChebyCF` dẫn đầu; `UG` vượt `GlobalPoly` | `ChebyCF 0.0704/0.0582`; `UG 0.0687/0.0570`, `ΔNDCG=+0.00051` | `results/yelp2018_chebycf.json`, `yelp2018_ug.json`, `yelp2018_bootstrap.json` |
| Amazon-Book: `GlobalPoly`/`Turbo-CF` vượt `UG` | `GlobalPoly 0.0710/0.0584` vs `UG 0.0704/0.0577` | `results/amazon-book_globalpoly.json`, `amazon-book_ug.json`, `amazon-book_bootstrap.json` |
| Nhóm ngẫu nhiên A6 không tái tạo được hiệu ứng | Gowalla A6 `0.1450`, Yelp A6 `0.0565` | `results/gowalla_a6.json`, `results/yelp2018_a6.json` |
| Mật độ tăng giúp `UG - GlobalPoly` đổi dấu dương | Yelp2018: `-0.00210 -> -0.00054 -> +0.00053` | `results/1j_density_intervention.json` |
| Chuỗi thưa tránh `31.26 GB` trên Amazon-Book | `3.78s`, `704.0 MB` GPU vs `31.26 GB` dense | `results/e7_scalability.json` |
