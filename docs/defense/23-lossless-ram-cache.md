# 23. Lưu đặc trưng I3D trong RAM

## Câu trả lời ngắn khi bảo vệ

Em nạp từng mẫu sau tiền xử lý vào RAM CPU. Với mỗi tensor FP32, em chuyển sang FP16 rồi khôi phục FP32 và so sánh toàn bộ giá trị bằng np.array_equal. Nếu có sai khác, em giữ tensor FP32. Khi đọc, dữ liệu trả về cho collator luôn là FP32.

| Tập | Số mẫu | Bộ nhớ tensor ban đầu (GiB) | Sau tối ưu (GiB) |
|---|---:|---:|---:|
| Train | 30.320 | 19,151 | 9,578 |
| Validation | 1.713 | 1,118 | 0,559 |

Tổng bộ nhớ tensor giảm 49,98%. Toàn bộ 32.033 mẫu vượt qua phép kiểm tra khôi phục giá trị. Thời gian xây dựng cache là 120,87 giây. Token vẫn dùng Int64. Padding được thêm theo batch.

## Cách kiểm chứng

- Khi tạo cache, đối chiếu thứ tự ID, kích thước, giá trị hữu hạn và BOS/EOS. Kiểm tra vòng chuyển đổi trên từng mẫu.
- Đọc lại độc lập 128 mẫu train và 32 mẫu validation. Sai số tuyệt đối lớn nhất bằng 0.
- So sánh thêm hai batch 32 mẫu về đặc trưng, token, văn bản, chiều dài và mask. Các mẫu ngẫu nhiên có thể trùng với nhóm đã kiểm tra riêng.

## Câu hỏi phản biện

**FP16 có luôn bảo toàn dữ liệu không?** Không. Kết luận chỉ áp dụng cho giá trị của các tensor đã kiểm tra. AMP trong huấn luyện vẫn có thể gây sai số làm tròn.

**Vì sao lần đầu dừng ở 62%?** Cache FP32 đã đạt khoảng 12 GiB. Khi container còn trống trực tiếp 3,99 GiB, mã bảo vệ dừng ở ngưỡng 4 GiB. Giới hạn tensor 18 GiB cũng thấp hơn nhu cầu FP32 của cả hai tập. Sau tối ưu, Python RSS khoảng 12,28 GiB. Phần bộ nhớ đệm tệp có thể thu hồi chỉ là ước lượng.

**Tại sao nạp bằng 8 luồng nhưng DataLoader dùng 0 worker?** Đa luồng hỗ trợ đọc nhiều tệp ban đầu. Khi đã có cache, tiến trình chính có thể trực tiếp lấy mẫu, tránh chi phí quản lý thêm tiến trình.

Nguồn kiểm tra gồm cache_summary.json và cache_integrity.csv trong analysis/cache của lần chạy V2-A.
