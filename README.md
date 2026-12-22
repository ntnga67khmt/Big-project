# Phân tích rủi ro trễ deadline khi nhiều việc chồng nhau

Dự án sử dụng Python và học máy để hỗ trợ sinh viên sắp xếp lịch nộp bài và nhóm phát triển phần mềm ưu tiên công việc. Ứng dụng Streamlit có hai chế độ dùng chung ma trận rủi ro 3 × 3.

- **Sinh viên (OULAD)** — Ước lượng xác suất nộp đúng hạn, nộp trễ và không nộp. Tác động được tính bằng điểm phần trăm mất kỳ vọng trong môn học.
- **Dự án phần mềm (TAWOS)** — Ước lượng khả năng thời gian xử lý công việc vượt phân vị 75% của nhóm tham chiếu trong tập huấn luyện. Hạn dự kiến trên giao diện chỉ dùng để lập kế hoạch.

## 12 nhiệm vụ theo đặc tả v6

| Nhiệm vụ | Công việc và kết quả | Mã nguồn chính |
|---|---|---|
| NV0 · Môi trường và dữ liệu | Tạo môi trường Python 3.11, cài thư viện, tải OULAD và kiểm tra khả năng đọc 7 bảng trước khi ghép dữ liệu. | [requirements.txt](requirements.txt), `scripts/check_env.py` |
| NV1 · Kiểm tra dữ liệu | Đọc 7 bảng OULAD, kiểm tra kiểu dữ liệu, giá trị thiếu, bản ghi trùng và tính nhất quán giữa các bảng. | [load_audit.py](src/load_audit.py) |
| NV2 · Tạo nhãn | Ghép thông tin sinh viên và bài tập để phân loại từng trường hợp thành đúng hạn, trễ hoặc không nộp. | [build_labels.py](src/build_labels.py) |
| NV3 · Tạo đặc trưng | Tính số deadline gần nhau trong khoảng ±7 và ±14 ngày, lịch sử nộp bài và hoạt động học tập từ thông tin đã biết tại mốc dự báo. | [features.py](src/features.py) |
| NV4 · Khám phá dữ liệu | Tạo 12 biểu đồ, so sánh các nhóm sinh viên và kiểm định mối liên hệ giữa lịch nộp bài và tình trạng nộp trễ. | [eda.py](src/eda.py) |
| NV5 · Huấn luyện mô hình | So sánh mô hình cơ sở, hồi quy logistic, Random Forest và HistGradientBoosting. Tinh chỉnh tham số và hiệu chỉnh xác suất cho mô hình đầy đủ và rút gọn. | [models.py](src/models.py) |
| NV6 · Chấm điểm rủi ro | Kết hợp xác suất trễ hoặc không nộp với điểm mất kỳ vọng, phân thành 4 mức rủi ro và đối chiếu với tỷ lệ thực tế. | [risk.py](src/risk.py), [risk_core.py](src/risk_core.py) |
| NV7 · Diễn giải và mô phỏng | Phân tích ảnh hưởng của các đặc trưng, mô phỏng giảm chồng hạn và kiểm tra khả năng dự báo ở năm học hoặc môn học mới. | [explain_shift.py](src/explain_shift.py) |
| NV8 · Giao diện sinh viên | Nhập hồ sơ và deadline, xem bảng dự báo, dòng thời gian, tuần có nhiều hạn gần nhau và gợi ý ưu tiên. | [streamlit_app.py](app/streamlit_app.py) |
| NV9 · Phân tích TAWOS | Trích xuất dữ liệu dự án phần mềm, tạo nhãn trễ tương đối, đánh giá theo thời gian và trên các dự án chưa xuất hiện trong tập huấn luyện. | [domain_software.py](src/domain_software.py), [tawos_analysis.py](src/tawos_analysis.py) |
| NV10 · Giao diện dự án phần mềm | Tích hợp hai chế độ, hiển thị ma trận rủi ro, xếp hạng tối đa 5 công việc và mô phỏng thay đổi số việc mở, story point hoặc mức ưu tiên. | [streamlit_app.py](app/streamlit_app.py) |
| NV11 · Báo cáo và đóng gói | Hoàn thiện README, chạy lại notebook từ đầu, viết báo cáo 8 chương, chuẩn bị slide và demo 3 phút. Theo dõi tiến độ ở cuối trang. | `README.md`, `notebooks/main.ipynb`, `report/` |

## Kết quả và giới hạn

| Thực nghiệm | Kết quả | Nhận xét |
|---|---|---|
| OULAD · NV5 | Macro-F1 trên tập kiểm thử đạt 0,7827 với mô hình đầy đủ đã hiệu chỉnh và 0,6568 với mô hình rút gọn đã hiệu chỉnh. | Giao diện sinh viên dùng mô hình rút gọn để giảm thông tin cần nhập. |
| OULAD · NV6 | Tỷ lệ rủi ro thực tế ở nhóm trung bình là 77,34%, nhóm cao là 61,69%. | Tỷ lệ thực tế chưa tăng đều theo 4 mức. Khi đọc ma trận cần xem cả xác suất và tác động. |
| OULAD · NV7 | Macro-F1 giảm từ 0,7839 khi chia theo nhóm xuống 0,6375 khi huấn luyện trên năm 2013 và kiểm thử trên năm 2014. | Khả năng dự báo thay đổi theo thời gian. Mô phỏng thay đổi lịch chưa chứng minh quan hệ nhân quả. |
| TAWOS · NV9 | Hồi quy logistic được chọn theo Macro-F1 trên tập xác thực. Trên tập kiểm thử theo thời gian, Macro-F1 đạt 0,5127 và ROC-AUC đạt 0,5294. | Khả năng phân biệt hai lớp còn hạn chế. Dữ liệu dự án mã nguồn mở chưa đại diện cho mọi doanh nghiệp. |

## Cài đặt trên Windows

Mở thư mục gốc của dự án trong GitHub Desktop bằng **Repository → Show in Explorer**. Gõ `cmd` vào thanh địa chỉ của File Explorer rồi nhấn Enter. Cài Python 3.11 và chạy các lệnh sau khi thiết lập lần đầu.

```cmd
py -3.11 -m venv venv
venv\Scripts\activate.bat
python -m pip install -r requirements.txt
```

Khi mở lại CMD tại thư mục dự án, chỉ cần kích hoạt môi trường bằng `venv\Scripts\activate.bat`.

## Nguồn và cách chuẩn bị dữ liệu

### OULAD · Dữ liệu học tập

Tải [OULAD từ Open University](https://analyse.kmi.open.ac.uk/open_dataset) và giải nén 7 tệp CSV trực tiếp vào `data/raw/`. Giữ nguyên tên tệp và chữ hoa, chữ thường.

```text
data/raw/
├── assessments.csv
├── courses.csv
├── studentAssessment.csv
├── studentInfo.csv
├── studentRegistration.csv
├── studentVle.csv
└── vle.csv
```

Nguồn trích dẫn — Kuzilek, J., Hlosta, M. & Zdrahal, Z. (2017). [Open University Learning Analytics dataset](https://doi.org/10.1038/sdata.2017.171). *Scientific Data*, 4, 170171. Giấy phép CC BY 4.0.

### TAWOS · Dữ liệu dự án phần mềm

Đọc [điều khoản sử dụng](https://github.com/SOLAR-group/TAWOS), tải [TAWOS 1.1](https://doi.org/10.5522/04/21308124) và giải nén tệp SQL vào `data/raw/tawos/TAWOS.sql`. Bản trích xuất của dự án có 458.232 issue thuộc 39 dự án. Dùng dữ liệu trong phạm vi nghiên cứu và tôn trọng quyền riêng tư của người tham gia.

Nguồn trích dẫn — Tawosi, V., Al-Subaihin, A., Moussa, R. & Sarro, F. (2022). [A Versatile Dataset of Agile Open Source Software Projects](https://ieeexplore.ieee.org/document/9796320). *MSR 2022*. Bộ dữ liệu được công bố theo Apache 2.0.

## Thứ tự chạy lại thí nghiệm

Nếu đã có đủ mô hình và tệp cấu hình trong `artifacts/`, có thể chuyển thẳng đến phần mở giao diện. Để tạo lại kết quả từ dữ liệu gốc, chạy lần lượt các bước dưới đây.

### NV0–NV7 · OULAD

```cmd
python -m scripts.check_env
python -m src.load_audit
python -m src.build_labels
python -m src.features
python -m src.eda
python -m src.models
python -m src.risk
python -m src.explain_shift
```

Đối chiếu dữ liệu đã xử lý trong `data/processed/`, 12 biểu đồ NV4 trong `figures/` và bảng so sánh `report/model_comparison.csv`. NV8 sử dụng `reduced.joblib`, `model_metadata.json` và `impact.json` từ `artifacts/`.

### NV9 · TAWOS

Nếu chưa có dữ liệu trích xuất trong `data/processed/tawos/`, tìm chương trình đọc SQL của dự án bằng lệnh sau.

```cmd
findstr /s /i /m /c:"TAWOS.sql" /c:"tawos_extract_audit.csv" src\*.py scripts\*.py
```

Chạy tệp trích xuất bằng Python sau khi kiểm tra đường dẫn đầu vào. Đối chiếu số dòng trong `report/tawos_extract_audit.csv`. Khi đã có các bảng trích xuất, chạy phân tích.

```cmd
python src/tawos_analysis.py
```

Kiểm tra `report/tawos_model_comparison.csv`, `artifacts/software_model.joblib` và `artifacts/software_model_metadata.json`. Chỉ nạp các mô hình có nguồn gốc đáng tin cậy và dùng cùng phiên bản scikit-learn với môi trường huấn luyện.

## NV8 và NV10 · Kiểm thử và mở giao diện trên Windows

Sau khi cài thư viện và tạo các tệp mô hình của NV5, NV6 và NV9, mở CMD tại thư mục gốc của dự án và chạy lần lượt các lệnh sau.

```cmd
venv\Scripts\activate.bat
python app/streamlit_app.py --self-test
python -m streamlit run app/streamlit_app.py
```

Lần kiểm thử logic trên máy phát triển đạt **12/12 ca**, gồm 5 ca sinh viên và 7 ca phần mềm. Để xem giao diện, mở địa chỉ Local URL do Streamlit hiển thị và giữ cửa sổ CMD đang chạy.


### Kiểm tra giao diện thủ công

1. Chọn **Sinh viên**, giữ bảng mẫu, nhấn **Phân tích rủi ro** rồi mở **Kết quả**. Kiểm tra dòng thời gian và cảnh báo các hạn gần nhau.
2. Chọn **Dự án phần mềm (Doanh nghiệp)**, chạy bảng mẫu. Tổng số công việc trong 9 ô ma trận phải bằng số dòng hợp lệ.
3. Lần lượt thử thiếu story point, tất cả công việc cùng ưu tiên và chỉ một công việc. Trường hợp thiếu phải báo đúng dòng. Hai trường hợp còn lại phải cho kết quả.
4. Thử giảm số việc đang mở, giảm story point và đổi ưu tiên. Ghi lại cả trường hợp dự báo không đổi hoặc tăng. Chuyển về chế độ sinh viên và kiểm tra lại.
5. Lưu ảnh minh họa và kết quả kiểm thử thực tế vào `report/`. Đối chiếu hướng dẫn thêm lĩnh vực tại `docs/add_domain.md`.

## Cách đọc kết quả

- **Mốc dự báo OULAD** — 7 ngày trước hạn. Chỉ dùng lịch sử có trước mốc dự báo. Khi tính số hạn trong khoảng ±7 hoặc ±14 ngày, loại chính bài đang xét. Dữ liệu sinh viên học từ xa tại Anh cần được kiểm chứng thêm khi áp dụng cho sinh viên Việt Nam.
- **Rủi ro sinh viên** — Cộng xác suất nộp trễ và xác suất không nộp. Tác động tính theo điểm phần trăm mất kỳ vọng. Ước lượng mức phạt từ tập huấn luyện.
- **Rủi ro phần mềm** — Điểm rủi ro bằng xác suất trễ tương đối nhân với story point. Điểm này phản ánh độ phức tạp tương đối. Muốn quy đổi thành chi phí cần thêm dữ liệu về nhân lực, thời gian và hợp đồng.
- **Mô phỏng** — So sánh dự báo trước và sau khi thay đổi đầu vào trên cùng tập công việc. Giảm story point mô phỏng giảm quy mô từng việc và chưa tính toàn bộ việc con mới phát sinh.

## NV11 · Báo cáo, slide và đóng gói

### Thời gian dự kiến

Đặc tả v6 ước tính tổng công sức khoảng **150 giờ cho cả nhóm**. NV0–NV7 và NV11 chiếm 112 giờ, NV8 chiếm 12 giờ, NV9 chiếm 18 giờ và NV10 chiếm 8 giờ. Thời gian máy chạy từng chương trình còn phụ thuộc CPU, RAM và dữ liệu. Chưa có nhật ký đo đầy đủ cho từng lệnh.

### Danh sách kiểm tra trước khi nộp

Dấu tích thể hiện phần đã có kết quả đối chiếu. Các ô trống cần được xác nhận trong bản nộp.

- [x] Viết hướng dẫn cài đặt, nguồn dữ liệu và mô tả 12 nhiệm vụ.
- [x] Chạy kiểm thử logic ứng dụng và ghi nhận 5/5 ca OULAD, 7/7 ca TAWOS.
- [ ] Xác nhận tên tệp trích xuất SQL và bổ sung lệnh chạy chính xác cho NV9.
- [ ] Mở `notebooks/main.ipynb` bằng `python -m jupyter notebook`, chọn **Restart Kernel and Run All Cells** và kiểm tra kết quả từ đầu đến cuối.
- [ ] Đối chiếu nhãn, đặc trưng, kiểm định và độ lớn hiệu ứng với các bảng kết quả. Kiểm tra nguy cơ rò rỉ dữ liệu.
- [ ] Hoàn thiện báo cáo 8 chương, tài liệu tham khảo và phụ lục trong `report/`.
- [ ] Hoàn thiện slide, ảnh kiểm thử thủ công, hướng dẫn thêm lĩnh vực và kịch bản demo.
- [ ] Kiểm tra các liên kết mã nguồn, tệp mô hình và phiên bản thư viện trên GitHub. Loại dữ liệu thô, tệp SQL, môi trường ảo và thông tin cá nhân khỏi commit.
- [ ] Nhờ người khác chạy lại trên máy mới và ghi nhận thời gian thực tế.

### Bố cục báo cáo

| Chương | Nội dung cần trình bày |
|---|---|
| 1. Giới thiệu | Câu hỏi nghiên cứu, tình trạng trì hoãn học tập và bối cảnh sinh viên Việt Nam. |
| 2. Cơ sở lý thuyết | Đối chiếu Imhof và cộng sự (2022), các nghiên cứu trong nước, mô hình và kiểm định. |
| 3. Dữ liệu | Nguồn, chất lượng, quy tắc tạo nhãn, mốc dự báo và phòng tránh rò rỉ. |
| 4. Khám phá dữ liệu | Phân tích biểu đồ, so sánh nhóm, kiểm định và độ lớn hiệu ứng. |
| 5. Dự báo và rủi ro | So sánh mô hình, hiệu chỉnh xác suất, tác động và ma trận rủi ro. |
| 6. Diễn giải và ứng dụng | Đặc trưng quan trọng, mô phỏng, thay đổi phân phối và giao diện sinh viên. |
| 7. Mở rộng | TAWOS, đánh giá trên dự án mới, chế độ phần mềm và cách thêm lĩnh vực. |
| 8. Kết luận | Phát hiện chính, hạn chế và hướng kiểm chứng bằng dữ liệu Việt Nam. |

### Kịch bản demo 3 phút

| Thời gian | Thao tác |
|---|---|
| 0:00–0:30 | Giới thiệu câu hỏi nghiên cứu và phân biệt hai loại rủi ro. |
| 0:30–1:20 | Nhập lịch sinh viên, phân tích và chỉ ra tuần có nhiều hạn gần nhau. |
| 1:20–2:10 | Chuyển sang dự án phần mềm, đọc ma trận và chọn một việc cần ưu tiên. |
| 2:10–2:45 | Thay đổi một yếu tố trong phần mô phỏng rồi so sánh xác suất và điểm rủi ro. |
| 2:45–3:00 | Nêu giới hạn của dự báo và hướng đánh giá tiếp theo. |
