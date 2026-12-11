# Dựng dashboard Power BI – Hiệu suất giao hàng

## 0. Mở dashboard có sẵn

1. Tạo dữ liệu nguồn nếu chưa có (mục 1): `data/powerbi/don_hang.csv`, `data/powerbi/kich_ban_cam_ket.csv`.
2. Mở `delivery_performance.pbip` bằng Power BI Desktop.
3. Repo clone về thư mục khác `e:\phân tích hiệu suất giao hàng`: **Transform data → Data source settings →
   Change Source**, trỏ 2 nguồn tới `data/powerbi/` của repo.
4. **Home → Refresh** để nạp dữ liệu (lần đầu bắt buộc), rồi đối chiếu số liệu với mục 5.

Dashboard có 3 trang: **Tổng quan**, **Nguyên nhân**, **Dự báo & kịch bản** (bố cục như mục 4).
Các mục 2–4 chỉ cần khi dựng lại từ đầu.

## 1. Tạo lại dữ liệu (khi dữ liệu gốc thay đổi)

```
pip install -r requirements.txt
python src/01_eda.py
python src/02_models.py
python src/04_export_powerbi.py
```

Sau khi chạy lại, mở file Power BI → **Home → Refresh** để nạp số liệu mới.
Nếu chuyển thư mục dự án: **Transform data → Data source settings → Change Source** trỏ lại 2 file CSV.

## 2. Nạp dữ liệu

1. Power BI Desktop → **Get data → Text/CSV** → chọn `data/powerbi/don_hang.csv` → **Load**.
2. Làm lại với `data/powerbi/kich_ban_cam_ket.csv`.
3. Kiểm tra kiểu dữ liệu (Table view):
   - `Ngày đặt`: Date/Time. `Tháng đặt`: Date.
   - `Xác suất trễ`, `Tỷ lệ trễ kịch bản`: Decimal, Format → Percentage.
   - `Mã đơn`: bỏ tổng (Summarization → Don't summarize). Làm tương tự với `Giờ đặt`, `Thứ (số)`, `Thứ tự…`.
   - Hai bảng không cần nối quan hệ (relationship): bảng kịch bản đứng riêng.
4. Sắp xếp đúng thứ tự (chọn cột → **Sort by column**):
   - `Thứ` sort theo `Thứ (số)`.
   - `Phương thức giao` sort theo `Thứ tự phương thức`.
   - `Kịch bản` sort theo `Thứ tự`.

## 3. Measures (Modeling → New measure, dán từng dòng)

```DAX
Tổng đơn = COUNTROWS(don_hang)
Đơn không hủy = CALCULATE([Tổng đơn], don_hang[Hủy] = 0)
Đơn trễ = CALCULATE([Tổng đơn], don_hang[Trễ] = 1)
Tỷ lệ trễ = DIVIDE([Đơn trễ], [Đơn không hủy])
Tỷ lệ đúng hẹn (OTD) = DIVIDE(CALCULATE([Tổng đơn], don_hang[Đúng hẹn] = 1), [Đơn không hủy])
Tỷ lệ hủy = DIVIDE(CALCULATE([Tổng đơn], don_hang[Hủy] = 1), [Tổng đơn])
Ngày cam kết TB = CALCULATE(AVERAGE(don_hang[Ngày cam kết]), don_hang[Hủy] = 0)
Ngày thực tế TB = CALCULATE(AVERAGE(don_hang[Ngày thực tế]), don_hang[Hủy] = 0)
Độ trễ TB khi trễ = CALCULATE(AVERAGE(don_hang[Độ trễ (ngày)]), don_hang[Trễ] = 1)
Rủi ro trễ dự báo = AVERAGE(don_hang[Xác suất trễ])

Đơn test = CALCULATE([Tổng đơn], don_hang[Tập dữ liệu] = "test")
Độ chính xác dự báo = DIVIDE(CALCULATE([Đơn test], don_hang[Kết quả dự báo] = "Đúng"), [Đơn test])
Bỏ sót (test) = CALCULATE([Đơn test], don_hang[Kết quả dự báo] = "Bỏ sót")
Báo nhầm (test) = CALCULATE([Đơn test], don_hang[Kết quả dự báo] = "Báo nhầm")
```

Format: các measure `Tỷ lệ…` và `Độ chính xác…` → Percentage; `Ngày… TB`, `Độ trễ…` → 1 chữ số thập phân.

## 4. Gợi ý bố cục

**Trang 1 – Tổng quan**
- 4 thẻ (Card): `Tổng đơn`, `Tỷ lệ đúng hẹn (OTD)`, `Tỷ lệ trễ`, `Tỷ lệ hủy`.
- Bar chart: `Tình trạng giao` × `Tổng đơn`.
- Bar chart: `Phương thức giao` × `Tỷ lệ trễ`.
- Line chart: `Tháng đặt` × `Tỷ lệ trễ`, Legend = `Phương thức giao`.
- Slicer: `Thị trường`, `Phương thức giao`, `Ngày đặt` (dạng Between).

**Trang 2 – Nguyên nhân**
- Clustered bar: `Phương thức giao` × `Ngày cam kết TB` và `Ngày thực tế TB`.
- Stacked column: `Giờ đặt` × `Tổng đơn`, Legend = `Tình trạng giao`, filter `Phương thức giao` = Same Day (thấy mốc 12h).
- Matrix: hàng `Phương thức giao`, cột `Độ trễ (ngày)`, giá trị `Tổng đơn` (Show value as → Percent of row total).
- Bar chart: `Khu vực` × `Tỷ lệ trễ` (để thấy khu vực không khác nhau).

**Trang 3 – Dự báo & kịch bản**
- Thẻ: `Độ chính xác dự báo`, `Bỏ sót (test)`, `Báo nhầm (test)`.
- Stacked bar: `Phương thức giao` × `Đơn test`, Legend = `Kết quả dự báo`.
- Column chart từ bảng `kich_ban_cam_ket`: `Kịch bản` × `Tỷ lệ trễ kịch bản` (Sum).
- Table: đơn đang mở xếp theo `Xác suất trễ` giảm dần (dùng để ưu tiên theo dõi).

## 5. Kiểm tra số liệu sau khi dựng

Bỏ hết bộ lọc, các thẻ phải ra đúng:

| Measure | Giá trị |
|---|---|
| Tổng đơn | 65.752 |
| Đơn không hủy | 62.897 |
| Tỷ lệ trễ | 57,3% |
| Tỷ lệ đúng hẹn (OTD) | 42,7% |
| Tỷ lệ hủy | 4,3% |
| Độ chính xác dự báo | 60,1% (ngưỡng tiêu chí F1) |
| Bỏ sót (test) / Báo nhầm (test) | 1 / 3.766 |

Lệch số → kiểm tra kiểu dữ liệu cột `Trễ`, `Hủy`, `Đúng hẹn` (phải là Whole number).

## Lưu ý

- `Tỷ lệ trễ`, `OTD` tính trên đơn **không hủy**; `Tỷ lệ hủy` tính trên **tổng đơn**.
- Đơn hủy không có dự báo (các cột dự báo để trống).
- Chỉ đánh giá độ chính xác trên `Tập dữ liệu = test`: dòng train/val là dữ liệu mô hình đã học.
- `Xác suất trễ` của First Class luôn 1, của Same Day là 0 hoặc 1 (quy tắc cố định trong mô hình hybrid).
