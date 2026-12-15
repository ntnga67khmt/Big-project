# OULAD — Phân tích rủi ro trễ deadline
Mã tham khảo học tập theo đặc tả BTL v6. Bao gồm quy trình NV0–NV8 và notebook khởi đầu NV11; NV9–10 (TAWOS) chưa được hiện thực. Không có số liệu kết quả giả định thay cho OULAD. Chưa chạy toàn bộ trên dữ liệu thật. Nhóm phải đọc, kiểm chứng, sửa code và tự nhận xét trước khi nộp.

## 1. Môi trường Windows
Dùng Python 3.11 (đã chọn phiên bản thư viện cố định trong requirements.txt). Trong CMD ở thư mục gốc:
```bat
py -3.11 -m venv venv
venv\Scripts\activate.bat
python -m pip install -r requirements.txt
```
Xem `scripts/download_data.md` để tải 7 file OULAD. Không đẩy CSV và Parquet lên GitHub. Các thư mục data được tạo khi cần; tự tạo `data/raw/` nếu chưa có.

## 2. Chạy từng nhiệm vụ theo thứ tự
| NV | Lệnh (tại thư mục gốc) | Kiểm tra sản phẩm |
|---|---|---|
| 0 | `python -m scripts.check_env` | 7 bảng được đọc thử |
| 1 | `python -m src.load_audit` | `report/audit_columns.csv`, `audit_checks.csv` |
| 2 | `python -m src.build_labels` | `data/processed/student_assessment.parquet`, `report/status_by_module.csv` |
| 3 | `python -m src.features` | `data/processed/features.parquet`, `report/feature_check_5.csv` |
| 4 | `python -m src.eda` | 12 PNG, `report/statistical_tests.csv`, `crowding_odds.csv` |
| 5 | `python -m src.models` | bảng so sánh mô hình, calibration, full/reduced/rf.joblib, impact.json |
| 6 | `python -m src.risk` | ma trận, bảng rủi ro, top 10, kiểm chứng |
| 7 | `python -m src.explain_shift` | importance, PDP, what-if, shift |
| 8 | `python -m streamlit run app/streamlit_app.py` | giao diện 4 tab |
| 11 | `python -m jupyter notebook` | mở notebooks/main.ipynb; Restart & Run All |

Kiểm thử nhỏ (không cần dữ liệu thật): `python -m pytest -q`.
NV1 và NV3 cần nhiều RAM vì nhật ký hơn 10 triệu dòng; nếu thiếu bộ nhớ cần chỉnh thành đọc theo chunk. NV5 và NV7 có thể chạy lâu do CV/Random Forest, tùy máy. Không có thời gian chạy thực nghiệm được đo trên OULAD ở bản này. Thử từng bước rồi chạy notebook. Notebook gọi các module này, không cần chép lại mã.

## 3. GitHub và website
Clone repository bằng GitHub Desktop. Copy/tạo từng file trong đúng thư mục; mỗi NV kiểm tra rồi commit và Push origin. Các file `.gitignore`, `requirements.txt`, README phải có ở gốc. Kiểm tra không có raw CSV, Parquet, venv hay dữ liệu nhạy cảm trong Changes.
Sau khi NV5 hoàn tất, commit `artifacts/reduced.joblib`, `artifacts/impact.json`, các hình EDA và code. Kiểm tra kích thước model trước khi push (GitHub chặn file trên 100 MiB; nếu vượt thì giảm độ phức tạp của mô hình rút gọn và đánh giá lại, hoặc dùng Git LFS). Full và RF chỉ lưu local để tái lập qua notebook. Đăng nhập https://share.streamlit.io/ bằng GitHub, Create app, chọn repo, branch main, entrypoint `app/streamlit_app.py`, chọn Python 3.11 trong Advanced settings, Deploy. Cloud chỉ suy luận với mô hình rút gọn đã học, không chạy huấn luyện lại. Không có mô hình thì app báo chưa có file.

## 4. Quyết định và giới hạn cần nêu trong báo cáo
- T = hạn − 7. Click và lịch sử chỉ dùng ngày < T; điểm lịch sử prior_mean_score được tính để kiểm tra mô tả nhưng mặc định loại khỏi X vì OULAD không có ngày chấm/trả điểm. Chỉ bật nếu nhóm có cơ sở xác nhận điểm đã có trước T; đây là lựa chọn thận trọng so với đặc tả.
- Chỉ phân tích TMA/CMA có hạn. Loại cặp hủy đăng ký trước/đúng hạn; loại cả cặp banked để không biến chuyển điểm thành NOT_SUBMITTED (làm rõ khác với thao tác chỉ loại bản ghi banked trong đề). NV3 lọc thêm đăng ký trước T. Cách chọn người còn học đến hạn là điều kiện hồi cứu theo đề, không dự báo hủy đăng ký.
- Crowding loại chính bài đang xét, ±7/14 ngày; cùng module và khác module tính riêng. Lịch môn khác chỉ dùng đăng ký đã biết tại T; giả định các presentation cùng mã có mốc ngày tương đối so sánh được. App thêm cột môn học để khớp cách tính.
- EDA định nghĩa LATE là nộp trễ, NOT_SUBMITTED tách riêng; rủi ro mô hình là LATE hoặc NOT_SUBMITTED. CI/kiểm định đơn giản coi các dòng độc lập, trong khi một sinh viên có nhiều dòng; cần nêu hạn chế, có thể bổ sung bootstrap theo sinh viên. Không suy ra nhân quả.
- Chọn model theo CV theo nhóm id_student; seed 42; giảm RF còn 80 cây ở mốc cơ bản để tiết kiệm tài nguyên (so với yêu cầu mặc định); nhóm có thể đổi về mặc định và chạy lại. Hiệu chỉnh sigmoid dùng các fold theo nhóm, test chỉ mở khi chốt lựa chọn.
- Tác động chỉ ước lượng từ train; late_penalty âm được chặn 0, fallback theo thống kê toàn bộ khi thiếu điểm. App không có id_assessment nên dùng loại bài. Ngưỡng cố định p_risk 0.2/0.5; E 1/3 điểm phần trăm, ngưỡng minh họa dễ giải thích, cần kiểm chứng. Không chỉnh dựa vào tập test; nếu chưa đạt, dùng validation hoặc thu thập thêm dữ liệu.
- What-if giảm crowding cùng module là kịch bản mô hình, chưa phải thay lịch thật hay tác động nhân quả. Shift theo năm/module loại bỏ sinh viên trùng giữa train/test. Dùng mô hình chưa hiệu chỉnh cùng họ để so sánh các thí nghiệm shift.
- OULAD là sinh viên học từ xa ở Anh; TMA do giảng viên chấm, CMA máy chấm. Tín chỉ, độ tuổi, trình độ học vấn cần quy đổi. Không khẳng định phù hợp sinh viên Việt Nam. App giả định lịch ở thời điểm 7 ngày trước từng hạn; không khẳng định mô hình đúng cho thời điểm khác.
- Các kiểm thử nhỏ dùng dữ liệu giả lập để kiểm tra logic, không phải dữ liệu huấn luyện hay kết quả nghiên cứu. Toàn bộ kết quả OULAD, ảnh demo, nhận xét khoa học, đối chiếu Imhof 2022, báo cáo/slide, kiểm tra 5 dòng, test thủ công app, và phần TAWOS vẫn phải làm/xác nhận.

## Nguồn dữ liệu
Kuzilek, J., Hlosta, M., & Zdrahal, Z. (2017). Open University Learning Analytics dataset. Scientific Data 4, 170171. https://doi.org/10.1038/sdata.2017.171. CC BY 4.0.
