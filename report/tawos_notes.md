# NV9 – TAWOS: rủi ro trễ xử lý issue

Nguồn: Tawosi, Al-Subaihin, Moussa & Sarro (MSR 2022), https://doi.org/10.1145/3524842.3528029.
TAWOS v1.1: https://doi.org/10.5522/04/21308124; chỉ dùng nghiên cứu, không truy tìm danh tính.
Dữ liệu dự án mã nguồn mở, không đại diện doanh nghiệp; không có deadline chính thức hoặc chi phí nhân sự.

- Mẫu: 27,621 issue đóng hợp lệ, story point trước bắt đầu >0 và ≤100, thời gian xử lý >0 và ≤365 ngày. Ngưỡng lọc được chọn trước để hạn chế ngoại lệ.
- Mốc dự báo: ngay trước lần chuyển sang trạng thái In Progress đầu tiên được ghi nhận; bỏ issue không có mốc. Có thể bỏ các workflow dùng tên trạng thái khác.
- Khôi phục từ giá trị cũ ở changelog sau mốc hoặc giá trị đã ghi trước mốc; loại SP không có bằng chứng ghi trước mốc; giá trị không khôi phục được giữ thiếu. Reporter ID đã ẩn danh, bỏ ID khi reporter bị đổi về sau và không thể khôi phục. Lịch sử không đầy đủ và việc chọn mẫu hồi cứu có thể gây sai lệch.
- workload_open: số issue khác có ngày tạo trước T và ngày xử lý cuối chưa trước T; xấp xỉ tải công việc, không phục dựng các lần reopen/đóng trung gian. Tháng/thứ lấy từ ngày tạo.
- Nhãn LATE_RESOLUTION = thời gian xử lý > Q75 nhóm dự án/loại; nhóm <20 dòng hoặc không có nhóm train dùng Q75 loại rồi toàn train. Không đặt nhãn bằng phân vị test.
- Chia thời gian tại 2019-05-21 22:39:04; bỏ 278 issue train chưa có kết quả ở thời điểm chia. Chọn mô hình theo validation trước test: logistic.
- Dùng preprocessing fit trên train: impute, scale, one-hot giới hạn số category; mô hình Dummy, Logistic, HGB.
- Kiểm tra dự án mới bằng HGB cố định, nhóm dự án không trùng. Với dự án mới, nhãn dùng ngưỡng type/global đã học từ dự án nguồn, nên không hoàn toàn cùng chuẩn nhóm như dự án cũ; cần đọc chênh lệch có điều kiện.
- Xác suất chưa hiệu chỉnh; điểm rủi ro = P(trễ tương đối) × story point (đơn vị điểm nỗ lực giả định, không phải tiền hay số điểm thực tế bị mất). Mốc xác suất 0.2/0.5 và điểm 1/3 dùng minh họa, không tuning theo test.
- Tỷ lệ trễ theo mức rủi ro tổng hợp tăng dần: True. Không điều chỉnh ngưỡng theo test nếu không đơn điệu; đọc thêm nhóm xác suất.
- Kruskal–Wallis chỉ là kiểm định mô tả; các issue trong dự án có thể phụ thuộc, không kết luận nhân quả.
- So sánh OULAD (trễ/không nộp, cửa sổ ±7 ngày) với TAWOS (trễ tương đối, tải issue đang mở) chỉ mang tính khái niệm; mẫu và nhãn khác nhau.

## Kết quả kiểm chứng

model,validation_macro_f1,selected,macro_f1,roc_auc,brier,actual_late_rate
dummy,0.4125723515951003,False,0.4312332715668108,0.5,0.24180995475113123,0.24180995475113123
logistic,0.5469020062906526,True,0.5127044360324806,0.5293916523601162,0.2412325931775936,0.24180995475113123
hist,0.4339355518628992,False,0.44115361877402604,0.5570649105227121,0.18950497892624557,0.24180995475113123


experiment,train_n,test_n,project_overlap,macro_f1,roc_auc,heldout_projects,brier,actual_late_rate
Temporal (HGB),21818,5525,possible,0.44115361877402604,0.5570649105227121,,,
Unseen projects (HGB),14103,13518,0,0.4044867423665076,0.5734407530923284,"ALOY, APIKIT, BAM, CXX, DM, EVG, STL, USERGRID",0.2563706752258257,0.34428169847610596


domain,group,n,actual_risk_rate,definition
TAWOS,above_train_median,3655,0.2290013679890561,Workload open split at train median=1217.0; temporal test
TAWOS,at_or_below_train_median,1870,0.26684491978609626,Workload open split at train median=1217.0; temporal test
OULAD,crowding_no,101731,0.3899499660870335,Other deadline +/-7d; historical descriptive rows (not test only)
OULAD,crowding_yes,113640,0.521744104188666,Other deadline +/-7d; historical descriptive rows (not test only)


## Giới hạn sử dụng giao diện
Các biến người dùng không biết (reporter, độ dài mô tả, ngày tạo) sẽ được impute; cần cảnh báo ngoài miền. Không dùng để đánh giá cá nhân. Giảm workload, chia nhỏ việc và đổi ưu tiên chỉ nên được mô phỏng như độ nhạy mô hình, không phải kết luận nhân quả.
