# Phân tích hiệu suất giao hàng – DataCo Supply Chain

Dữ liệu: 180.519 dòng sản phẩm = 65.752 đơn hàng, 01/2015–01/2018, 5 thị trường, 164 quốc gia.
Đơn vị phân tích: **đơn hàng** (thông tin giao hàng giống nhau cho mọi sản phẩm trong 1 đơn).

## Cấu trúc

| Đường dẫn | Nội dung |
|---|---|
| `DataCoSupplyChainDataset.csv/DataCoSupplyChainDataset.csv` | Dữ liệu gốc (encoding latin-1) |
| `eda.py` | Làm sạch, gom về cấp đơn, phân tích KPI → `data/processed/orders.parquet`, biểu đồ nháp `eda_out/` |
| `models.py` | Mô hình dự báo đơn trễ (hybrid: quy tắc + HGB) → `data/processed/predictions.csv` |
| `test_models.py` | Kiểm thử mô hình (24 kiểm tra) |
| `charts/` | 12 biểu đồ cho báo cáo + script `ve_bieu_do.py` |
| `powerbi/` | Dữ liệu cho Power BI (`don_hang.csv`, `kich_ban_cam_ket.csv`), `HUONG_DAN.md`, file Power BI |

## Chạy lại từ đầu

Cần Python 3 với `pandas`, `pyarrow`, `scikit-learn`, `matplotlib`. Chạy đúng thứ tự:

```
python eda.py                    # 1. làm sạch + EDA
python models.py                 # 2. huấn luyện, dự báo
python test_models.py            # 3. kiểm thử (phải 24/24 pass)
python charts/ve_bieu_do.py      # 4. biểu đồ
python powerbi/xuat_powerbi.py   # 5. dữ liệu Power BI, rồi Refresh trong Power BI
```

Đường dẫn thư mục được ghi cứng trong các script (`ROOT = ...`): đổi nếu chuyển thư mục.

## KPI

- **Tỷ lệ đúng hẹn (OTD)** = (giao đúng hạn + giao sớm) / đơn không hủy
- **Tỷ lệ trễ** = đơn giao trễ / đơn không hủy
- **Độ trễ** = số ngày thực tế − số ngày cam kết
- **Tỷ lệ hủy** = đơn hủy / tổng đơn (gồm cả đơn nghi gian lận)

## Kết quả chính

1. **OTD chỉ 42,7%, trễ 57,3%, hủy 4,3%.** Ổn định suốt 3 năm.
2. **Trễ do cam kết của phương thức giao đặt sai:**

   | Phương thức | Cam kết | Thực tế | Tỷ lệ trễ |
   |---|---|---|---|
   | First Class | 1 ngày | luôn 2 ngày | 100% |
   | Second Class | 2 ngày | 2–6 ngày (TB 4) | 80% |
   | Same Day | 0 ngày | trước 12h: 0 ngày, từ 12h: 1 ngày | 48% |
   | Standard Class | 4 ngày | 2–6 ngày (TB 4) | 40% |

3. **Không ảnh hưởng:** khu vực, quốc gia, tháng, thứ, cuối tuần, nhóm khách, hình thức thanh toán,
   ngành hàng, số lượng hàng (chênh < 1–2 điểm % sau khi tính đến phương thức giao).
4. **Mô hình dự báo:** AUC 0,778, accuracy 72,4% trên test (baseline theo phương thức giao: 0,744 / 69,5%).
   Đã chạm mức trần: phần sai còn lại (Second/Standard Class) là ngẫu nhiên với dữ liệu hiện có.
   Muốn tốt hơn cần dữ liệu vận hành (kho, hãng vận chuyển, tồn kho, thời điểm lấy hàng).
5. **Khuyến nghị – sửa cam kết:** First Class 2 ngày + Same Day đặt sau 12h cam kết 1 ngày → trễ còn 39,4%;
   thêm Second Class 4 ngày → 31,6%; thêm Standard Class 5 ngày → 19,8%.

## Giới hạn

- Dữ liệu có dấu hiệu mô phỏng (số ngày giao phân bố đều, quy tắc cứng): kết luận cần kiểm chứng với dữ liệu vận hành thật.
- Không có khoảng cách vận chuyển; `Latitude`/`Longitude` không rõ là tọa độ điểm nào.
- Dữ liệu gốc chứa tên và địa chỉ khách hàng: không chia sẻ file gốc ra ngoài. Các file trong `data/`, `charts/`, `powerbi/` không chứa thông tin cá nhân.
