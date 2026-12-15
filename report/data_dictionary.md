# Mô tả dữ liệu OULAD

| Bảng | Khóa | Nội dung |
|---|---|---|
| courses | code_module, code_presentation | Thông tin môn học |
| assessments | id_assessment | Hạn nộp, loại bài và trọng số |
| vle | id_site | Tài nguyên học trực tuyến |
| studentInfo | code_module, code_presentation, id_student | Thông tin sinh viên |
| studentRegistration | code_module, code_presentation, id_student | Đăng ký và hủy đăng ký |
| studentAssessment | id_student, id_assessment | Ngày nộp bài và điểm |
| studentVle | code_module, code_presentation, id_student, id_site, date | Hoạt động học trực tuyến |

## Các cột quan trọng

- `id_student`: Mã sinh viên.
- `id_assessment`: Mã bài đánh giá.
- `code_module`: Mã môn học.
- `code_presentation`: Mã đợt học.
- `date`: Ngày hạn nộp trong bảng assessments.
- `date_submitted`: Ngày nộp bài.
- `weight`: Trọng số bài đánh giá.
- `score`: Điểm bài đánh giá.
- `is_banked`: Kết quả được chuyển từ đợt học trước.
- `sum_click`: Số lượt tương tác.
- `final_result`: Kết quả cuối kỳ.
- `date_registration`: Ngày đăng ký.
- `date_unregistration`: Ngày hủy đăng ký.

## Lưu ý

Thời gian được tính theo số ngày tương đối kể từ khi bắt đầu đợt học. Ký hiệu ? được xử lý thành giá trị thiếu NaN khi đọc dữ liệu.

Các khóa dự kiến cần được kiểm tra tính duy nhất trong nhiệm vụ NV1.