# Báo cáo Cuối môn Big Data: Bộ lọc đồ thị thích nghi theo nhóm bậc cho Hệ gợi ý Lọc cộng tác không huấn luyện

- **Môn học:** Big Data
- **Đề tài:** *Graph-based Deep Recommender Systems*
- **Hình thức:** Cá nhân
- **Bài báo khoa học đi kèm:** [paper_vi.md](file:///home/fit03/big/graph-filter-recsys/paper/paper_vi.md)

---

## 1. Tổng quan đề tài và Kiến trúc hệ thống Big Data

Dự án giải quyết bài toán gợi ý Top-$K$ trên dữ liệu tương tác ngầm quy mô lớn (lên tới gần **10 triệu tương tác sau lọc** trên `MovieLens-20M` và **2.98 triệu tương tác** trên `Amazon-Book` với 91,599 sản phẩm). Trọng tâm kỹ thuật Big Data gồm hai trụ cột:
1. **Pipeline tiền xử lý hiệu năng cao:** Đọc lazy (`Polars scan_csv`), lọc `rating >= 4.0`, khử trùng lặp, lọc lặp $k$-core ($k=10$) đến hội tụ, đánh lại ID liên tục, chia tập và xuất đồng thời `Parquet` + ma trận thưa `.npz`, kèm benchmark đối chứng `pandas` vs `Polars` vs `PySpark` (E6).
2. **Tính toán đồ thị không dựng ma trận $I \times I$:** Thay vì cấp phát ma trận tương đồng $P \in \mathbb{R}^{I \times I}$ (cần `31.26 GB` trên Amazon-Book), `PolyFilterEngine` sử dụng chuỗi nhân ma trận thưa `fp16` $R_n^T(R_n X^T)$ trên GPU kết hợp đánh giá streaming theo batch người dùng.

```mermaid
flowchart LR
    A["Raw Data (CSV / LightGCN txt)"] --> B["Clean & Implicit (Polars Lazy)"]
    B --> C["Iterative 10-core (ML-20M)"]
    C --> D["Re-index IDs 0..N-1 & Split (Train/Val/Test)"]
    D --> E["Sparse CSR (.npz) + Parquet + stats.json"]
    E --> F["PolyFilterEngine (Sparse Chain fp16)"]
    F --> G["3-Stage Tuning on R_sub/R_val (0.95 TailCov)"]
    G --> H["Unified Evaluator (metrics.py) + Bootstrap"]
    H --> I["Tables T1-T7 & Figures F1-F7"]
```
*Hình F2: Kiến trúc pipeline xử lý dữ liệu lớn và đánh giá thống nhất của hệ thống.*

---

## 2. Tóm tắt nội dung nghiên cứu & Kết quả chính
*(Chi tiết đầy đủ phương pháp, bảng số liệu T1–T7, phân tích nhóm T3, kiểm định bootstrap, A6 5 seeds, độ nhạy G (T5), Pareto E8 và Thảo luận/Hạn chế được trình bày đầy đủ trong bài báo [paper_vi.md](file:///home/fit03/big/graph-filter-recsys/paper/paper_vi.md).)*

**Kết luận rút ra từ thực nghiệm 3 tập chuẩn (`Gowalla`, `Yelp2018`, `Amazon-Book`):**
- **Gowalla & Yelp2018:** Bộ lọc thích nghi theo nhóm bậc người dùng (`UG` / `UG+IG` với ràng buộc `TailCov >= 0.95 × GlobalPoly`) cải thiện có ý nghĩa thống kê cả `NDCG@20` lẫn `TailRecall@20`, và điều khiển hoán vị nhóm ngẫu nhiên 5 seed (A6) không tái tạo được hiệu ứng này.
- **Amazon-Book:** Trên đồ thị cực thưa (`density = 0.00062`), tham số toàn cục `GlobalPoly` (`0.0710 / 0.0584`) tổng quát hóa tốt hơn `UG` (`0.0704 / 0.0577`). Do đó bài báo chọn khung *"Khi nào bộ lọc đồ thị thích nghi theo bậc có ích?"* một cách trung thực theo đúng dữ liệu đo được.

---

## 3. Chi tiết kỹ thuật Big Data: Tiền xử lý (E6) và Mở rộng quy mô (E7)

### 3.1 Benchmark tiền xử lý `pandas` vs `Polars` vs `PySpark` (E6)
Thử nghiệm chạy pipeline làm sạch + `rating >= 4.0` + khử trùng + lặp 10-core trên `MovieLens-20M` qua tiến trình con độc lập (3 lần lặp, lấy trung vị thời gian và đo đỉnh RSS bằng `psutil`):
- **1M dòng:** `Polars` (`0.35s`, `0.25 GB` RSS) nhanh hơn `pandas` (`0.95s`, `0.16 GB` RSS) **`2.7×`**.
- **5M dòng:** `Polars` (`0.84s`, `0.60 GB` RSS) nhanh hơn `pandas` (`19.79s`, `0.41 GB` RSS) **`23.6×`**.
- **10M dòng:** `Polars` (`1.42s`, `0.91 GB` RSS) nhanh hơn `pandas` (`42.31s`, `0.70 GB` RSS) **`29.8×`**.
- **PySpark 4.2.1 (`local[*]`):** Gặp lỗi `[JAVA_GATEWAY_EXITED]` trên máy do hệ thống cài OpenJDK 11 (PySpark 4.2 yêu cầu Java 17+). Đây là hạn chế hạ tầng thực tế được ghi nhận trung thực trong báo cáo.

### 3.2 Benchmark Scalability & Dense $P$ vs Sparse Chain (E7)
- Trên `ml-20m` (`10% -> 50%` users, tối đa `64,878` users / `3,933,987` cạnh): `GlobalPoly` dựng engine trong `0.00–0.01s`, đỉnh GPU chỉ `165.9–251.1 MB`. So sánh trực tiếp trên `ml-20m` toàn phần (`11,508` items): dựng ma trận dense $P$ (`0.49 GB`) mất `61.74s` (`764.1 MB` GPU), trong khi chuỗi thưa chỉ mất **`15.52s`** (`715.6 MB` GPU, nhanh hơn `4×`).
- Trên `amazon-book` (`91,599` items): ma trận dense $P$ ước tính cần **`31.26 GB`** (vượt ngưỡng an toàn 8 GB), trong khi chuỗi thưa chạy hoàn chỉnh trong **`3.78s`** với đỉnh GPU chỉ **`704.0 MB`**.

---

## 4. Phụ lục Siêu tham số & Hướng dẫn Tái lập (Reproducibility)

### 4.1 Siêu tham số đã chọn (`results/tuned_*_default.json`)
- **Gowalla:** `GlobalPoly` `(alpha=0.6, c2=0.0, c3=0.1, gamma=0.0)` | `UG+IG`: `UG0 (0.6, 0.5, 0.1)`, `UG1 (0.6, 0.1, 0.0)`, `UG2 (0.5, 0.0, 0.0)`, `gamma={0:0.0, 1:0.1, 2:0.0}`.
- **Yelp2018:** `GlobalPoly` `(alpha=0.5, c2=0.0, c3=0.0, gamma=0.0)` | `UG+IG`: `UG0 (0.5, 0.1, 0.1)`, `UG1 (0.5, 0.0, 0.0)`, `UG2 (0.4, 0.0, 0.1)`, `gamma={0:0.0, 1:0.0, 2:0.0}`.
- **Amazon-Book:** `GlobalPoly` `(alpha=0.5, c2=0.0, c3=0.0, gamma=0.0)` | `UG+IG`: `UG0 (0.6, 0.0, 0.0)`, `UG1 (0.5, 0.0, 0.0)`, `UG2 (0.5, 0.0, 0.0)`, `gamma={0:0.0, 1:0.0, 2:0.0}`.

### 4.2 Hướng dẫn chạy lại toàn bộ hệ thống
```bash
conda activate /home/fit03/big/venv
cd /home/fit03/big/graph-filter-recsys
export PYTHONPATH=.

# 1. Kiểm thử đơn vị (9/9 PASS) & self-test (8/8 PASS)
python scripts/selftest.py
pytest -v tests/

# 2. Chạy toàn bộ pipeline (tải dữ liệu, tiền xử lý, tuning, đánh giá, E5-E8, bảng/hình)
bash scripts/run_all.sh
```

---

## 5. Đóng góp cá nhân và Bài học rút ra
- **Đóng góp cá nhân:** Thiết kế và cài đặt toàn bộ pipeline dữ liệu lớn (`Polars`/`PyArrow`), lõi bộ lọc đa thức chuỗi thưa `fp16`, bản `Turbo-CF` chia khối cột có lũy thừa Hadamard $s$, giao thức đánh giá thống nhất, kiểm định paired bootstrap và bộ kịch bản tái lập tự động.
- **Bài học rút ra:**
  1. Trong bài toán ma trận thưa quy mô lớn, việc tránh chuyển đổi `.toarray()` bên trong vòng lặp (thay bằng `torch.sparse.mm` trên GPU và mask trực tiếp từ CSR) giúp tăng tốc hàng trăm lần và giảm mạnh RAM.
  2. Tối ưu thuần túy một chỉ số (`NDCG@20`) trên tập validation có thể làm suy giảm nghiêm trọng độ phủ đuôi dài (`IG` không ràng buộc), cần ràng buộc bảo toàn và đường cong Pareto để đánh giá toàn diện.
  3. Kiểm soát giả thuyết bằng nhóm ngẫu nhiên (A6) và đối chứng nhiều tập dữ liệu giúp tránh kết luận quá mức khi kết quả chỉ mạnh trên một phần bộ dữ liệu.

