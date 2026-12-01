# Bộ lọc đồ thị thích nghi theo nhóm bậc cho hệ gợi ý lọc cộng tác không huấn luyện và khả năng mở rộng trên dữ liệu lớn

> **Ghi chú bản nháp:** Bản nháp tiếng Việt tách rời cấu trúc và nội dung. Các phần `Tóm tắt (Abstract)`, `Kết quả (Results)` và `Kết luận (Conclusion)` được để trống cho tới khi hoàn tất toàn bộ thực nghiệm trên Amazon-Book, A6 (5 seeds), LightGCN sửa đổi, và E6/E7/E8. Mọi số liệu sẽ được chèn trực tiếp từ `results/*.json`.

---

## Tóm tắt (Abstract)
`[TODO: Viết sau khi hoàn tất Amazon-Book, A6 và E6/E7/E8 — chỉ dùng số liệu từ results/*.json]`

---

## 1. Mở đầu (Introduction)
Hệ thống gợi ý (Recommender Systems) đóng vai trò cốt lõi trong việc xử lý bùng nổ thông tin trên các nền tảng thương mại điện tử, truyền thông và dịch vụ trực tuyến. Trong bối cảnh phản hồi ngầm (implicit feedback) chỉ ghi nhận các tương tác nhị phân (xem, nhấp, mua) giữa tập người dùng $\mathcal{U}$ và tập sản phẩm $\mathcal{I}$, đồ thị hai phía (bipartite graph) là biểu diễn tự nhiên cho cấu trúc tương tác.

Các phương pháp học biểu diễn dựa trên mạng nơ-ron đồ thị (GNN) như **LightGCN** đạt độ chính xác cao nhờ lan truyền thông điệp nhiều tầng, nhưng đòi hỏi nhiều vòng lặp huấn luyện lan truyền toàn đồ thị và cập nhật tham số qua tối ưu BPR, dẫn đến chi phí thời gian và bộ nhớ tăng nhanh khi quy mô dữ liệu lớn. Để khắc phục, các **bộ lọc đồ thị không huấn luyện (training-free graph filters)** như **GF-CF**, **Turbo-CF** và **ChebyCF** tính trực tiếp điểm gợi ý thông qua các phép biến đổi phổ hoặc đa thức trên ma trận tương tác chuẩn hóa, cho tốc độ thực thi nhanh hơn hàng bậc độ lớn trong khi vẫn đạt độ chính xác cạnh tranh.

Tuy nhiên, dữ liệu tương tác thực tế có phân phối bậc lệch mạnh (power-law / long-tail): một số ít sản phẩm rất phổ biến (head) nhận phần lớn tương tác, trong khi đa số sản phẩm nằm ở đuôi dài (long-tail); tương tự, người dùng cũng phân hóa rõ rệt giữa nhóm ít tương tác và nhóm tương tác dày đặc. Các bộ lọc training-free hiện tại thường áp dụng **một bộ siêu tham số toàn cục duy nhất** (một hệ số chuẩn hóa $\alpha$ hoặc $\beta$, một đa thức lọc chung) cho toàn bộ người dùng và sản phẩm. Phương pháp cá nhân hóa gần nhất là **IGF / SGFCF** điều chỉnh bộ lọc theo *tỷ lệ đồng nhất (homophilic ratio)* trong lịch sử người dùng thay vì dựa trực tiếp vào bậc nút.

Từ khoảng trống đó (*to the best of our knowledge* qua tra cứu các công trình GF-CF, Turbo-CF, ChebyCF, PGSP, IGF/SGFCF, MM-GF và Mem-GF), nghiên cứu này đặt ra ba câu hỏi:
- **RQ1:** Tham số bộ lọc thích nghi theo nhóm bậc (nhóm người dùng và nhóm sản phẩm) có cải thiện độ chính xác (Recall@20, NDCG@20) so với bộ lọc tham số toàn cục hay không?
- **RQ2:** Sự cải thiện (nếu có) tập trung ở nhóm nào (người dùng ít/vừa/nhiều tương tác; sản phẩm đuôi dài/trung bình/phổ biến), và tác động thế nào đến độ phủ đuôi dài (`TailCoverage@20`) và thiên lệch độ phổ biến (`ARP@20`)?
- **RQ3:** Chi phí thời gian, RAM CPU và VRAM GPU khi tăng quy mô dữ liệu (10%–100% người dùng trên MovieLens-20M và Amazon-Book) thay đổi ra sao so với các bộ lọc khác và LightGCN, cũng như hiệu năng pipeline tiền xử lý dữ liệu lớn (`pandas` vs `Polars` vs `PySpark`)?

**Đóng góp chính:**
1. Đề xuất cơ chế lọc đồ thị đa thức thích nghi theo nhóm bậc (**UG**, **IG**, **UG+IG**), kèm luật chọn tham số có ràng buộc bảo toàn độ phủ đuôi dài ($\text{TailCov}_{\text{val}} \ge 0.95 \times \text{TailCov}_{\text{val}}(\text{GlobalPoly})$).
2. Cài đặt lõi tính toán tiết kiệm bộ nhớ (`PolyFilterEngine`) bằng chuỗi nhân ma trận thưa $R_n^T (R_n X^T)$ tránh dựng tường minh ma trận $P \in \mathbb{R}^{I \times I}$, kết hợp đánh giá công bằng qua một bộ `evaluate` thống nhất và kiểm chứng cơ chế bằng điều khiển nhóm ngẫu nhiên (A6, 5 seeds) cùng paired bootstrap.
3. Thực hiện phân tích quy mô Big Data toàn diện: so sánh pipeline tiền xử lý `pandas` / `Polars` / `PySpark` trên MovieLens-20M và đo khả năng mở rộng thời gian/bộ nhớ trên các lát cắt dữ liệu lớn.

---

## 2. Công trình liên quan (Related Work)

> *Lưu ý kiểm chứng trước khi nộp:* Các mô tả chi tiết dưới đây cần đối chiếu lại lần cuối với bản gốc PDF của từng bài trước khi xuất bản.

- **Mô hình GNN cho lọc cộng tác:** **LightGCN** (He et al., SIGIR 2020) đơn giản hóa GCN bằng cách loại bỏ biến đổi tuyến tính và hàm kích hoạt phi tuyến, chỉ giữ lại bước lan truyền tuyến tính đối xứng trên đồ thị hai phía và tối ưu bằng BPR loss. Dù hiệu quả, LightGCN cần nhiều epoch huấn luyện toàn đồ thị.
- **Bộ lọc đồ thị không huấn luyện toàn cục:** **GF-CF** (Shen et al., CIKM 2021) chỉ ra mối liên hệ giữa tích chập đồ thị và bộ lọc thông thấp trên đồ thị, kết hợp bộ lọc tuyến tính $\tilde{P}$ và thành phần thông thấp lý tưởng dạng đóng qua SVD top-$k$ ($D_I^{-1/2}\bar{U}\bar{U}^T D_I^{1/2}$). **PGSP** (Liu et al., WWW 2023) kết hợp bộ lọc tần số hỗn hợp. **Turbo-CF** (2024) loại bỏ phân rã SVD, sử dụng đa thức của ma trận tương đồng chuẩn hóa kèm lũy thừa từng phần tử Hadamard $\bar{P} = \tilde{P}^{\circ s}$ (lưu ý ở bậc $\ge 2$, phép lũy thừa Hadamard đòi hỏi lưu trữ ma trận $I \times I$). **ChebyCF** (2025) dùng nội suy Chebyshev kèm hệ số chuẩn hóa theo bậc toàn cục. **MM-GF** (2025) phân tích vấn đề phổ không bị chặn của toán tử không chuẩn hóa đối xứng và đề xuất co giãn phổ. **Mem-GF** (2026) tập trung vào giảm bộ nhớ cho bộ lọc đồ thị ở quy mô lớn.
- **Bộ lọc thích nghi / cá nhân hóa:** **IGF / SGFCF** (2024) cá nhân hóa đáp ứng tần số dựa trên *homophilic ratio* của lịch sử người dùng, thay vì phân nhóm theo bậc người dùng và sản phẩm. Các nghiên cứu về cân bằng accuracy–novelty trong GCN-CF (arXiv 2204.12326) chỉ ra hệ số chuẩn hóa điều khiển mức ưu tiên nút bậc thấp, gợi mở cho việc tách tham số theo nhóm bậc.

| Phương pháp | Training-free | Thích nghi theo | Chuẩn hóa / Phổ | Đánh giá đuôi dài | Đánh giá quy mô lớn |
|---|:---:|---|---|---|---|
| **LightGCN** (SIGIR 2020) | Không | Toàn cục | Đối xứng ($\alpha=0.5$) | Có thể đo | Tốn chi phí epoch |
| **GF-CF** (CIKM 2021) | Có | Toàn cục | Đối xứng + SVD top-$k$ | Ít nhấn mạnh | Giới hạn ở bước SVD |
| **Turbo-CF** (2024) | Có | Toàn cục | Bất đối xứng + Hadamard $s$ | Không tách nhóm | Dạng dense OOM ở bậc $\ge 2$ |
| **ChebyCF** (2025) | Có | Toàn cục | Chuẩn hóa bậc toàn cục $\beta$ | Có xét phổ | Đa thức Chebyshev |
| **IGF / SGFCF** (2024) | Có | Homophilic ratio | Cá nhân hóa theo lịch sử | Không phân nhóm bậc | Theo từng user |
| **UG / IG / UG+IG (Đề xuất)** | **Có** | **Nhóm bậc User & Item** | **Bất đối xứng $\alpha_g$ + co giãn $\lambda_{\max}$** | **Trọng tâm (IG0, TailCov, ARP, Pareto)** | **Chuỗi thưa $O(\text{nnz})$, không dựng $P$** |

---

## 3. Cơ sở lý thuyết và Phương pháp (Method)

### 3.1 Ký hiệu và Phân nhóm theo bậc
Cho ma trận tương tác nhị phân tập huấn luyện $R \in \{0, 1\}^{U \times I}$ dưới dạng CSR, với bậc người dùng $d_u = (R\mathbf{1})_u$ và bậc sản phẩm $d_i = (R^T\mathbf{1})_i$ (chặn dưới $\max(\cdot, 1)$ để tránh chia $0$). Người dùng và sản phẩm được phân vào $G_u$ và $G_i$ nhóm (mặc định $G_u = G_i = 3$) dựa trên **thứ hạng phân vị ổn định của bậc** (`ranks * G // N`), đảm bảo các nhóm có kích thước gần như bằng nhau (chênh lệch tối đa 1 phần tử) và đơn điệu theo bậc (nhóm 0 là bậc thấp nhất / đuôi dài, nhóm $G-1$ là bậc cao nhất / phổ biến).

### 3.2 Bộ lọc đa thức thích nghi theo nhóm bậc
Với tham số chuẩn hóa bất đối xứng $\alpha \in [0, 1]$, toán tử chuẩn hóa hai phía và toán tử tương đồng item-item được định nghĩa là:
$$\tilde{R}_\alpha = D_U^{-\alpha} R D_I^{-(1-\alpha)}, \qquad P_\alpha = \tilde{R}_\alpha^T \tilde{R}_\alpha$$
Để đảm bảo ổn định số học khi $\alpha \ne 0.5$, phổ của $P_\alpha$ được co giãn về $[0, 1]$ bằng $\hat{P}_\alpha = P_\alpha / \lambda_{\max}(P_\alpha)$, trong đó $\lambda_{\max}$ ước lượng qua power iteration trên chuỗi nhân thưa. Bộ lọc đa thức bậc $\le 3$ là:
$$h(\hat{P}_\alpha) = \hat{P}_\alpha + c_2 \hat{P}_\alpha^2 + c_3 \hat{P}_\alpha^3$$
Điểm gợi ý cho người dùng $u$ thuộc nhóm $g = g(u)$ với sản phẩm $i$ thuộc nhóm $h = h(i)$ được tính theo:
$$s_u = \big(r_u \cdot h_{\theta_g}(\hat{P}_{\alpha_g})\big) \odot w, \qquad w_i = d_i^{-\gamma_{h(i)}}$$
trong đó $\theta_g = (\alpha_g, c_{2,g}, c_{3,g})$ là bộ tham số theo nhóm người dùng và $\gamma_h$ là hệ số điều chỉnh độ phổ biến theo nhóm sản phẩm. Bốn biến thể được khảo sát gồm: `GlobalPoly` (tham số chung), `UG` ($\theta_g$ theo nhóm user, $\gamma$ chung), `IG` ($\theta$ chung, $\gamma_h$ theo nhóm item), và `UG+IG` (kết hợp cả hai).

### 3.3 Cài đặt lõi tiết kiệm bộ nhớ (`PolyFilterEngine`)
Việc dựng tường minh $P_\alpha \in \mathbb{R}^{I \times I}$ đòi hỏi $O(I^2)$ bộ nhớ (ví dụ trên Amazon-Book với $I = 91{,}599$, ma trận dense `float32` cần khoảng $33.6\text{ GB}$). Thay vào đó, với mỗi batch người dùng $X \in \mathbb{R}^{B \times I}$, `PolyFilterEngine` tính trực tiếp $X P_\alpha$ thông qua hai phép nhân ma trận thưa–dày liên tiếp:
$$Z = \tilde{R}_\alpha X^T \in \mathbb{R}^{U \times B}, \qquad X P_\alpha = (\tilde{R}_\alpha^T Z)^T \in \mathbb{R}^{B \times I}$$
Kích thước batch $B$ được tính tự động theo ngân sách bộ nhớ (`mem_budget_gb`).

### 3.4 Quy trình tinh chỉnh 3 giai đoạn trên tập Validation (không chạm Test)
Tất cả siêu tham số được chọn trên tập `R_sub` (huấn luyện con) và `R_val` (10% tương tác giữ lại của các user có $d_u \ge 3$):
1. **Giai đoạn 1 (`GlobalPoly`):** Chọn $(\alpha, c_2, c_3, \gamma)$ tối đa hóa `NDCG@20` trên `R_val` (dùng lưới đầy đủ cho Gowalla/Yelp2018; tìm kiếm ngẫu nhiên 150 cấu hình + tinh chỉnh cục bộ $\pm 1$ bước cho Amazon-Book).
2. **Giai đoạn 2 (`UG`):** Cố định $\gamma$ tốt nhất từ giai đoạn 1, tính ma trận `M[config, user]` một lượt và chọn độc lập $\theta_g$ tốt nhất cho từng nhóm user $g$.
3. **Giai đoạn 3 (`IG` & `UG+IG`):** Dùng coordinate descent tối đa 2 vòng qua từng nhóm item $h \in \{0, \dots, G_i-1\}$ để chọn $\gamma_h$ tối đa hóa `NDCG@20` trên `R_val` với ràng buộc bảo toàn độ phủ đuôi dài:
$$\text{TailCoverage@20}_{\text{val}} \ge 0.95 \times \text{TailCoverage@20}_{\text{val}}(\text{GlobalPoly})$$
*(Ghi chú minh bạch: ngưỡng ràng buộc $0.95$ được thiết kế sau khi quan sát hiện tượng biến thể `IG` không ràng buộc trên Gowalla/Yelp2018 đặt $\gamma_0$ cao để tối đa `NDCG@20` nhưng làm giảm mạnh độ phủ đuôi dài; biến thể không ràng buộc vẫn được báo cáo như một điểm trên đường Pareto E8.)*

---

## 4. Thiết lập thực nghiệm (Experimental Setup)

### 4.1 Bộ dữ liệu và Pipeline tiền xử lý Big Data
- **Bộ dữ liệu chuẩn:** `Gowalla`, `Yelp2018`, `Amazon-Book` (dùng đúng tập `train.txt` và `test.txt` chuẩn LightGCN, không lọc lại k-core).
- **Bộ dữ liệu quy mô lớn:** `MovieLens-20M` (lọc `rating >= 4.0`, khử trùng lặp, lặp 10-core đến hội tụ, đánh lại ID $0..N-1$, chia ngẫu nhiên 80/20 theo từng user với seed cố định `2026`).
- **Pipeline Big Data:** Dữ liệu được xử lý qua chuỗi `Raw → Clean → Implicit/k-core → ID Map → Split → CSR/Parquet`, và được benchmark đối chứng trên 3 engine (`pandas`, `Polars`, `PySpark local[*]`) với các lát 1M, 5M, 10M, 20M dòng (E6).

### 4.2 Các mô hình đối chứng (Baselines)
- **MostPop:** Xếp hạng theo bậc item tập train.
- **ItemKNN:** Cosine similarity tính theo khối item (tránh dense $I \times I$), chọn $k \in \{50, 100, 200\}$ trên val.
- **BPR-MF:** PyTorch, `dim=64`, tinh chỉnh `(lr, l2)` trên val, 3 seeds.
- **LightGCN:** 3 layers, `dim=64`, `batch_size=4096`, `lr=2e-3` (nhân đôi tỷ lệ thuận với batch so với mặc định gốc `2048 / 1e-3`), `l2=1e-4`, early stopping theo `Recall@20` val mỗi 5 epoch (`patience=10`), trần thời gian `900s`/seed (Gowalla, Yelp2018, 3 seeds) và `1800s` (Amazon-Book, 1 seed), sau đó **huấn luyện lại trên `R_full`** đúng số `best_epoch` trước khi đánh giá test. Các cấu hình chạm 10% cuối ngân sách được đánh dấu `budget-limited`.
- **GF-CF:** Theo Eq. (22) bài gốc (bộ lọc tuyến tính đối xứng + thành phần thông thấp lý tưởng $D_I^{-1/2}\bar{U}\bar{U}^T D_I^{1/2}$ qua SVD top-$k$).
- **Turbo-CF:** Cài đặt đúng theo Eq. (4–5) bài gốc với lũy thừa Hadamard $\bar{P} = \tilde{P}^{\circ s}$; chạy bậc 1–3 trên Gowalla/Yelp2018 và chỉ chạy bậc 1 theo khối cột trên Amazon-Book (do bản dense bậc 2–3 vượt bộ nhớ).

### 4.3 Giao thức đánh giá và Kiểm định thống kê
Mọi phương pháp đều đi qua cùng hàm `evaluate(...)` với full ranking trên toàn bộ tập item (mask các item đã có trong train). Các chỉ số gồm: `Recall@20`, `NDCG@20` (chính; `@10`, `@50` ở phụ lục), `Recall` theo từng nhóm user/item, `ARP@20`, `TailCoverage@20` (tỷ lệ item nhóm `IG0` xuất hiện trong top-20), và `ItemCoverage@20`. Kiểm định ý nghĩa thống kê sử dụng **paired bootstrap** (`n = 1000`, khoảng tin cậy 95%) cho cả `NDCG@20` và `TailRecall@20` (`IG0`), cùng điều khiển **A6** (hoán vị nhãn nhóm ngẫu nhiên, 5 seeds `mean ± std`).

---

## 5. Kết quả thực nghiệm (Results)
`[TODO: Chèn bảng T1–T7 và hình F1–F7 sau khi hoàn tất Amazon-Book, A6, LightGCN sửa đổi và E6/E7/E8]`

---

## 6. Thảo luận và Hạn chế (Discussion & Limitations)
`[TODO: Hoàn thiện sau khi chốt khung theo bảng quyết định]`

---

## 7. Kết luận (Conclusion)
`[TODO: Viết sau khi hoàn tất toàn bộ kết quả]`

