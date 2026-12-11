# Phân tích hiệu suất giao hàng – DataCo Supply Chain

Phân tích 65.752 đơn hàng (01/2015–01/2018, 5 thị trường, 164 quốc gia) để trả lời: giao đúng hẹn tới đâu, trễ ở đâu, vì sao, và dự báo được đơn trễ không.

![Dashboard tổng quan](powerbi/dashboard_overview.png)

## 3 insight chính

1. **57,3% đơn giao trễ vì quy trình hiện tại không đạt cam kết của các dịch vụ nhanh.**
   First Class cam kết 1 ngày nhưng quy trình luôn mất 2 ngày (trễ 100%, đơn nào cũng trễ đúng 1 ngày). Trễ cố định cho thấy lỗi nằm ở thiết kế quy trình hoặc cam kết, không phải sự cố ngẫu nhiên.
   Second Class trễ nặng nhất: cam kết 2 ngày, thực tế 2–6 ngày (trung bình 4, giống hệt Standard), 80% đơn trễ, trễ trung bình 2,5 ngày, 60% đơn trễ từ 2 ngày trở lên. Dịch vụ ưu tiên không được ưu tiên thật.
2. **Same Day có giờ chốt đơn 12h nhưng cam kết không nêu.**
   Đặt trước 12h: 0% trễ. Đặt từ 12h: 100% trễ.
   Khu vực, thời gian, nhóm khách, thanh toán, số lượng hàng đều không ảnh hưởng (chênh < 1–2 điểm %).
3. **Sửa cam kết hiệu quả hơn mọi mô hình dự báo.**
   Mô hình tốt nhất đạt accuracy 72,4% (AUC 0,778), đã chạm mức trần của dữ liệu. Phần sai còn lại ở Second/Standard Class là ngẫu nhiên.
   Chỉ cần First Class cam kết 2 ngày và Same Day đặt sau 12h cam kết 1 ngày: tỷ lệ trễ giảm từ 57,3% xuống 39,4%. Thêm Second Class 4 ngày, Standard Class 5 ngày: còn 19,8%.

Chi tiết: 12 biểu đồ trong [reports/figures/](reports/figures/), dashboard Power BI trong [powerbi/](powerbi/).

## Dữ liệu

[DataCo Smart Supply Chain for Big Data Analysis](https://www.kaggle.com/datasets/shashwatwork/dataco-smart-supply-chain-for-big-data-analysis) (Kaggle).
Tải `DataCoSupplyChainDataset.csv` về `data/raw/`. Thư mục `data/` không được đẩy lên repo (dữ liệu gốc có tên, địa chỉ khách hàng).

## Cấu trúc

```
├── src/
│   ├── 01_eda.py              làm sạch, gom về cấp đơn, phân tích KPI, cây quyết định -> data/processed/orders.parquet
│   ├── 02_models.py           mô hình dự báo đơn trễ -> data/processed/predictions.csv
│   ├── 03_charts.py           12 biểu đồ -> reports/figures/
│   └── 04_export_powerbi.py   bảng cho Power BI -> data/powerbi/
├── tests/test_models.py       24 kiểm thử cho mô hình
├── reports/figures/           biểu đồ cho báo cáo
└── powerbi/                   delivery_performance.pbip (Power BI Project), HUONG_DAN.md
```

## Chạy lại

```
pip install -r requirements.txt
python src/01_eda.py
python src/02_models.py
python tests/test_models.py        # phải 24/24 pass
python src/03_charts.py
python src/04_export_powerbi.py    # rồi mở powerbi/delivery_performance.pbip -> Refresh
```

Mở Power BI lần đầu: xem [powerbi/HUONG_DAN.md](powerbi/HUONG_DAN.md).

## Phương pháp

- **Đơn vị phân tích là đơn hàng**: thông tin giao hàng giống nhau cho mọi sản phẩm trong đơn.
- **KPI:** OTD = (đúng hạn + sớm) / đơn không hủy. Tỷ lệ trễ = trễ / đơn không hủy. Tỷ lệ hủy = hủy / tổng đơn.
- **So sánh công bằng:** tỷ lệ trễ của mỗi khu vực, nhóm khách... được so với mức kỳ vọng theo mix phương thức giao.
- **Xác nhận nguyên nhân bằng cây quyết định** (`DecisionTreeClassifier`, độ sâu 3, lá ≥ 200 đơn, chỉ để giải thích, không dự báo).
  Cây tự tìm lại đúng kết luận phân tích tay: tách theo phương thức giao, Same Day tách ở mốc `hour <= 11.5`.
  Trong Standard Class cây không tìm được luật nào: mọi nhánh cùng kết quả.
  Không dùng Random Forest: không đọc được luật, và importance mặc định thổi phồng cột nhiều giá trị (sales, hour).
- **Số ngày giao không dự báo được từng đơn:** Second và Standard Class giao 2, 3, 4, 5, 6 ngày, mỗi mức khoảng 20%, không phụ thuộc yếu tố nào.
  Chỉ ước lượng được theo xác suất: giao trong ≤ 4 ngày khoảng 60%, ≤ 5 ngày khoảng 80%.
- **Mô hình hybrid:** quy tắc cố định cho First Class và Same Day; `HistGradientBoostingClassifier` cho Second và Standard Class.
  Chỉ dùng thông tin có lúc đặt hàng. Chia train/val/test theo thời gian.

| Mô hình (tập test) | AUC | Accuracy |
|---|---|---|
| Baseline theo phương thức giao | 0,744 | 69,5% |
| Hybrid | 0,778 | 72,4% |

## Giới hạn

- Dữ liệu có dấu hiệu mô phỏng: số ngày giao phân bố đều, quy tắc cứng. Kết luận cần kiểm chứng với dữ liệu vận hành thật.
- Không có khoảng cách, kho, hãng vận chuyển, tồn kho: muốn dự báo tốt hơn cần các dữ liệu này.
