# NV4 - Nhan xet bieu do va kiem dinh

So cap sinh vien - bai tap: 215,371.

Ty le LATE = so bai LATE / tong so cap hop le (gom ca NOT_SUBMITTED). Risk = LATE + NOT_SUBMITTED.

Các khoảng tin cậy và p-value tính theo dòng, chưa điều chỉnh phụ thuộc giữa nhiều bài của cùng sinh viên hoặc cùng bài đánh giá; có thể quá hẹp/lạc quan. Đây là phân tích khám phá, không khẳng định nhân quả.

## Bieu do 01
Tỷ lệ LATE cao nhất ở nhóm CCC: 46.72% (n=23707); thấp nhất ở nhóm GGG: 7.48% (n=20477). Nhóm có tỷ lệ không nộp cao nhất: CCC.

## Bieu do 02
Trong 49,033 bài nộp trễ có ngày nộp hợp lệ, trung vị độ trễ là 3.00 ngày. Giá trị âm trên biểu đồ biểu thị nộp sớm.

## Bieu do 03
Tỷ lệ LATE cao nhất ở nhóm ('CMA', '<=10'): 35.94% (n=91214); thấp nhất ở nhóm ('TMA', '<=10'): 11.24% (n=28288). Cần so sánh các nhóm có kích thước mẫu tương đương.

## Bieu do 04
Tỷ lệ LATE cao nhất ở nhóm 1: 44.07% (n=59745); thấp nhất ở nhóm >=2: 4.45% (n=50948). Khoảng tin cậy Wilson 95% theo dòng chỉ mang tính mô tả; xem Odds Ratio để so sánh nhóm >=2 với nhóm 0.

## Bieu do 05
Tỷ lệ LATE cao nhất ở nhóm 13: 57.24% (n=905); thấp nhất ở nhóm 10: 6.58% (n=10384). Khác biệt theo thứ tự chưa chứng minh sinh viên mệt mỏi về cuối kỳ.

## Bieu do 06
age_band: Tỷ lệ LATE cao nhất ở nhóm 35-55: 24.26% (n=63914); thấp nhất ở nhóm 0-35: 22.14% (n=150146). highest_education: Tỷ lệ LATE cao nhất ở nhóm Post Graduate Qualification: 29.91% (n=2096); thấp nhất ở nhóm No Formal quals: 18.45% (n=2103). imd_band: Tỷ lệ LATE cao nhất ở nhóm 70-80%: 23.39% (n=19508); thấp nhất ở nhóm 10-20: 21.72% (n=22573).

## Bieu do 07
Tỷ lệ LATE cao nhất ở nhóm ('CCC', 'CMA'): 79.58% (n=12064); thấp nhất ở nhóm ('GGG', 'CMA'): 3.86% (n=13461). Ô trống là tổ hợp không có dữ liệu, không phải tỷ lệ 0%.

## Bieu do 08
Tỷ lệ LATE cao nhất ở nhóm (0.999, 22.0]: 33.40% (n=41792); thấp nhất ở nhóm 0: 13.76% (n=53201). Nhóm lượt nhấp được chia theo phân vị, có nhóm 0 riêng; khoảng tin cậy Wilson 95% theo dòng.

## Bieu do 09
Tỷ lệ LATE cao nhất ở nhóm >=2: 41.54% (n=53985); thấp nhất ở nhóm 0: 11.86% (n=80897). Nhóm không có lịch sử được tách riêng khỏi nhóm có lịch sử nhưng chưa từng trễ.

## Bieu do 10
Tỷ lệ LATE cao nhất ở nhóm 2013B: 31.00% (n=43832); thấp nhất ở nhóm 2014J: 18.97% (n=60055). Khác biệt có thể liên quan đến thành phần module và sinh viên ở từng đợt.

## Bieu do 11
Cặp có |r| lớn nhất là crowding_7d và crowding_14d (r=0.995). Tương quan không chứng minh nhân quả; các cột không có phương sai có thể hiện ô trống.

## Bieu do 12
Biểu đồ mô tả kết quả cuối kỳ theo từng trạng thái nộp bài. final_result chỉ dùng để phân tích khám phá, không dùng làm đặc trưng dự đoán. Tỷ lệ Pass ở các nhóm: ON_TIME: 64.1%, LATE: 55.9%, NOT_SUBMITTED: 9.6%.

## Kiem dinh thong ke
Xem statistical_tests.csv va odds_ratios.csv. Mann-Whitney duoc hieu chinh Bonferroni.
- late: OR = 0.192, CI 95% [0.184, 0.201]; nhom >=2: 4.45%, nhom 0: 19.52%.
- risk: OR = 0.639, CI 95% [0.624, 0.653]; nhom >=2: 29.38%, nhom 0: 39.45%.

OR do ty so odds, khong phai ty so xac suat. Can doc cac nhom loai bai/trong so/module de xem ket qua co dong nhat hay khong.

Nhóm cần kiểm tra lại hình và nhận xét trước khi nộp báo cáo; không diễn giải mối liên hệ thành nguyên nhân.
