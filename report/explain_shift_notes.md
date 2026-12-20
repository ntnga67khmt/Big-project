# NV7 - Giải thích mô hình, mô phỏng và kiểm tra phân phối

## Đặc trưng quan trọng
RF (tổng độ quan trọng impurity của one-hot và chỉ báo thiếu): active_days_14d, clicks_14d, assessment_type, weight_due_7d, prior_mean_lateness, weight, clicks_total, prior_late, deadline_day, crowding_14d.
Permutation trên mô hình đầy đủ đã hiệu chỉnh: assessment_type, deadline_day, clicks_14d, weight_due_7d, prior_late, weight, prior_mean_lateness, order_in_module, has_history, clicks_total.
Mẫu test cố định: 4000 dòng, 10 lần hoán vị mỗi biến, seed=42.
Hai phương pháp dùng hai mô hình khác nhau; độ quan trọng không đồng nghĩa tác động nhân quả. Biến tương quan, nhiều giá trị hoặc phép hoán vị tạo tổ hợp không thực tế có thể ảnh hưởng thứ hạng.
PDP P(LATE): crowding_7d, prior_late, clicks_14d, deadline_day. PDP dùng mẫu tối đa 1000 dòng, loại giá trị thiếu của biến đang vẽ; không suy diễn hướng nhân quả.

## Đối chiếu Imhof và cộng sự (2022)
Christof Imhof et al., Prediction of Dilatory Behavior in eLearning: A Comparison of Multiple Machine Learning Models. https://arxiv.org/abs/2206.15079
Các yếu tố theo đặc tả: thời điểm click đầu tiên so với deadline, số click và loại deadline. OULAD không tái tạo đúng biến click đầu tiên theo từng bài và loại deadline. Bảng imhof_comparison.csv chỉ đối chiếu các biến tương tự, không so sánh trực tiếp thứ hạng giữa hai nghiên cứu.

## What-if
Giả định những bài cùng môn trong ±7 ngày được dịch ra ngoài ±14 ngày quanh bài đang xét; giữ deadline, lịch sử và hoạt động của bài đang xét, chỉ sửa crowding_7d, crowding_14d, weight_due_7d. Không tái tính toàn bộ lịch và các ràng buộc khác. Đây là kiểm tra độ nhạy của dự đoán, không phải bằng chứng đổi lịch sẽ làm giảm rủi ro thật.
Mẫu: 3000 dòng có crowding_7d ≥ 2.
P(LATE): 0.0429 → 0.0775; P(risk): 0.3122 → 0.4168; expected loss: 0.0000 → 0.0000 điểm phần trăm. Delta dương nghĩa là dự báo giảm, delta âm nghĩa là tăng.

## Distribution shift
So sánh HGB mặc định chưa hiệu chỉnh, cùng 26 biến và tiền xử lý, fit riêng trong train ở từng thí nghiệm. Baseline là group split NV5; 2013→2014 và từng môn giữ lại toàn bộ miền đích, loại sinh viên trùng khỏi train. Không tinh chỉnh tham số trên test. Lựa chọn họ mô hình HGB xuất phát từ NV5; đây không phải kiểm thử ngoại bộ độc lập hoàn toàn với quá trình lựa chọn kiến trúc.

| Thí nghiệm | Macro-F1 | Chênh so với baseline |
|---|---:|---:|
| Same distribution (group split) | 0.7839 | +0.0000 |
| 2013 -> 2014 | 0.6375 | -0.1464 |
| AAA | 0.4845 | -0.2994 |
| BBB | 0.7318 | -0.0521 |
| CCC | 0.5050 | -0.2789 |
| DDD | 0.7430 | -0.0409 |
| EEE | 0.5976 | -0.1863 |
| FFF | 0.5774 | -0.2065 |
| GGG | 0.5180 | -0.2659 |

Chênh lệch âm là giảm hiệu năng; có thể do khác môn, năm, phân bố nhãn và quy mô tập train sau khi loại trùng sinh viên. Không khẳng định nguyên nhân chỉ từ bảng này.

## Hạn chế và áp dụng ở Việt Nam
OULAD là dữ liệu đại học trực tuyến tại Anh (2013–2014). Tương quan và lịch học không nhất thiết đại diện cho sinh viên Việt Nam. Cần dữ liệu địa phương, xác thực temporal/group split, kiểm tra hiệu chỉnh và công bằng trước khi áp dụng. Dự báo để hỗ trợ, không dùng để trừng phạt.
