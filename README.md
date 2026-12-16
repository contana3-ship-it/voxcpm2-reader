# VoxCPM2 Reader Studio V3.0 — GitHub Models Edition

Ứng dụng đọc văn bản tiếng Việt bằng gói giọng đã clone. Không cần mount Google Drive, không cần tải lại audio hoặc clone lại giọng. Dùng VoxCPM 2.0.3 và gói Voice Cache schema 1 từ Clone Studio V1.3/V2.x. Model gốc được tải theo commit ghi trong profile nếu gói không có base_model.

## Chuẩn bị repo một lần
1. Giải nén source. Từ thư mục gốc, chạy `python tools/register_voice.py "duong-dan-goi-giong.zip" --name narrator` (Python thường, không cần GPU). Hoặc đặt ZIP nhỏ nguyên bản vào `models/narrator.zip`. Không đưa cả thư mục ZIP gốc có model nhiều GB lên GitHub Free/Pro.
2. Kiểm tra `models/narrator/profile.json` và `models/narrator/voice_cache.safetensors` tồn tại nếu dùng công cụ nhập giọng. Không thay đổi checksum hoặc revision.
3. Tạo repository, ưu tiên private nếu giọng là dữ liệu cá nhân; upload các file source ở đúng thư mục gốc. Với file nhỏ có thể upload web (giới hạn upload web của GitHub); dùng Git CLI cho file lớn. `.gitattributes` chỉ áp dụng LFS cho trọng số base. Dùng `git lfs track` nếu file cache quá lớn cho Git thường. GitHub Free/Pro giới hạn mỗi file LFS 2 GB; không thể push một trọng số nguyên khối vượt mức đó. Không yêu cầu tải base lên GitHub.

## Colab: một cell, hai lệnh (repo public)
Bật GPU T4, L4 hoặc A100 trong Runtime. Thay URL bằng repo đã tạo:
```python
!GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 https://github.com/USERNAME/voxcpm2-reader.git /content/voxcpm2-reader
%run -i /content/voxcpm2-reader/install.py
```
Chạy trong notebook, không dùng `!python install.py` để mở UI vì widget phải chạy trong kernel. `install.sh` chỉ cài môi trường. `install.py` tự cài môi trường, nạp model và hiển thị UI. Nếu chạy lại trong cùng phiên với repo đã có, chạy riêng lệnh `%run -i` hoặc dùng notebook đi kèm để clone vào thư mục mới. Notebook có tuỳ chọn private repo qua Colab Secrets `GH_TOKEN` (token chỉ đọc repository). Không đưa token vào URL hoặc mã nguồn.

Nếu có nhiều gói, ưu tiên thư mục `models/narrator`; nếu không có thì tự chọn khi chỉ có một gói. Có thể chỉ định trước khi chạy installer: `import os; os.environ['VOX_VOICE']='voice.zip'` (đường dẫn tương đối trong `models/`). Notebook có sẵn trường tùy chọn này.

## Sử dụng
- Nhập/dán văn bản, tick điều phối để hiện ô nhập chỉ đạo. Bỏ tick để đọc không chỉ đạo. Đây là chỉ đạo trực tiếp cho TTS, không phải LLM tự động.
- Nhấn Tạo audio. Tiến trình tính theo số ký tự đã tạo thành công từng phân đoạn, không phải dự báo thời gian của từng lượt inference. Không giới hạn tổng ký tự ở tầng ứng dụng; vẫn có giới hạn tài nguyên phiên Colab/WAV.
- Nghe thử (file <=25 MiB) hoặc tải WAV; file đầu ra nằm trong `/content/voxcpm_reader_cache/outputs/`. Tải trước khi Colab bị reset. Cache model cục bộ cũng mất khi phiên bị xóa, nhưng chất giọng trên repo vẫn còn.
- Python 3.13 của notebook giữ nguyên; worker dùng Python 3.12 riêng, Torch 2.8/cu128; T4 dùng FP16. Phiên bản cài đặt là cấu hình dự kiến, chưa xác minh trực tiếp trên GPU Colab.

## Kiểm thử
`python -m unittest discover -s tests -v` — kiểm thử gói, checksum, phân đoạn, chọn giọng, mô phỏng sửa trọng số thiếu. Không cần GPU. Chưa bao gồm inference thật.
