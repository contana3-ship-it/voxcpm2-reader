# Chất giọng đã clone

Đặt một file ZIP gói giọng từ Voice Clone Studio V1.3/V2.x vào đây (ví dụ `narrator.zip`), hoặc tạo `narrator/` chứa `profile.json` và `voice_cache.safetensors`. Không cần audio gốc. Nếu ZIP lớn vì kèm model gốc, dùng `python tools/register_voice.py /path/to/voice.zip --name narrator` từ thư mục dự án để chỉ lấy hai file nhỏ; model gốc được tải tự động đúng revision. Có thể dùng `--include-base` nếu thật sự cần lưu cả model và nền tảng lưu trữ cho phép kích thước file.

Không có giọng mẫu giả trong source. Chỉ lưu giọng được phép sử dụng; repository private được khuyến nghị.
