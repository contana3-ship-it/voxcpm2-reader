# VoxCPM2 Reader Studio V3.1 — Segmented Audiobook Engine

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
- Nhấn Tạo audio. Tiến trình tính theo số ký tự đã tạo thành công hoặc khôi phục từng phân đoạn, không phải dự báo thời gian của từng lượt inference. Không giới hạn tổng ký tự ở tầng ứng dụng; vẫn có giới hạn tài nguyên phiên Colab/WAV.
- Nghe thử (file <=25 MiB) hoặc tải WAV; file đầu ra nằm trong `outputs/chapters/<tên_chương>_<hash>/` của thư mục lưu. Tải trước khi Colab bị reset. Cache model cục bộ cũng mất khi phiên bị xóa, nhưng chất giọng trên repo vẫn còn.
- Python 3.13 của notebook giữ nguyên; worker dùng Python 3.12 riêng, Torch 2.8/cu128; T4 dùng FP16. Phiên bản cài đặt là cấu hình dự kiến, chưa xác minh trực tiếp trên GPU Colab.

## Kiểm thử
`python -m unittest discover -s tests -v` — kiểm thử gói, checksum, phân đoạn, chọn giọng, mô phỏng sửa trọng số thiếu. Không cần GPU. Chưa bao gồm inference thật.

## V3.0.2 — chạy tác vụ thật trong cell và khôi phục

Colab có thể thu hồi runtime dù đang chạy; bản này không dùng vòng lặp idle giả. Notebook vẫn giữ giao diện tương tác. Để lưu bền vững, đặt `SAVE_TO_DRIVE=True` hoặc mount Drive rồi đặt `os.environ['VOX_PERSIST_DIR']='/content/drive/MyDrive/VoxCPM2-Reader'` trước khi `%run -i install.py`.

- Mỗi đoạn WAV được ghi và đổi tên sau khi hoàn thành; đoạn hợp lệ được tái sử dụng nếu toàn bộ văn bản, tham số và giọng giống nhau.
- Tệp `jobs/last_job.json` lưu văn bản và chỉ đạo gần nhất, có thể chứa nội dung riêng tư. V3.0.2 lưu WAV trong `jobs/<hash>/`; V3.1 sẽ tận dụng các WAV cũ nếu hợp lệ và lưu sang thư mục chương. Không chạy đồng thời nhiều phiên trên cùng thư mục lưu.
- Sau khi mất phiên, khởi động lại, chọn cùng giọng, bấm **Khôi phục nội dung gần nhất**, rồi **Tạo audio**.
- Muốn cell giữ trạng thái Running trong khi thực sự tổng hợp: nhập văn bản vào form (không bấm Tạo audio), chạy cell `VOX_UI['run_from_cell']()`. Hoặc truyền trực tiếp `VOX_UI['run_from_cell']('Xin chào', 'Warm, natural narration')`. Dừng cell sẽ dừng worker; khởi động lại để khôi phục.
- Không có tùy chọn nào bảo đảm giữ GPU mãi; checkpoint ở /content sẽ mất nếu VM bị xóa. Có thể xóa thư mục `jobs/` sau khi hoàn thành để giải phóng dung lượng, không xóa nếu cần tiếp tục.
- Đã bao gồm bản sửa V3.0.1 cho profile khai báo base_model nhưng không đóng gói.

## V3.1 — thư mục chương, phân đoạn, xuất bản

- Đặt tên chương trước khi tạo. Mỗi chương có thư mục riêng với hậu tố hash của nội dung, giọng và tham số để tránh ghi đè các bản khác. Mặc định notebook đi kèm bật lưu Drive tại `/content/drive/MyDrive/VoxCPM2-Reader/`.
- `outputs/chapters/<tên>_<hash>/segments/000001.wav`... được lưu ngay khi hoàn tất. `transcripts/000001.txt`... chứa văn bản tương ứng. `manifest.json`, `progress.json`, `original_text.txt` và `instruction.txt` hỗ trợ truy vết/khôi phục. `chapter.wav` và `playlist.m3u` chỉ tạo khi mọi đoạn hợp lệ.
- Chọn chương đã lưu, bấm Nạp chương. Chọn phân đoạn trong danh sách để nghe, tải WAV hoặc tạo lại. Tạo lại dùng cùng văn bản/chỉ đạo đã lưu với seed ngẫu nhiên khác; không chỉnh văn bản trực tiếp từng đoạn. Không thay đổi audio còn lại; nếu đủ đoạn, WAV tổng được ghép lại. Nếu chưa đủ, nhấn Tạo audio để tiếp tục. MP3/ZIP cũ được vô hiệu hóa khi âm thanh thay đổi.
- Xuất MP3 bằng FFmpeg, ZIP chứa các đoạn và văn bản, manifest cùng các bản ghép đã có. M3U dùng đường dẫn tương đối, cần giữ thư mục segments bên cạnh playlist; khoảng nghỉ chèn thêm chỉ có trong WAV/MP3 ghép, không phải playlist.
- Tùy chọn khoảng nghỉ theo dấu câu chỉ điều chỉnh khoảng lặng ghép, không can thiệp âm tiết. Chưa có LLM phân tích ngữ nghĩa, kiểm định ASR, sửa ngữ điệu liên đoạn, crossfade hoặc tự cân âm lượng. Bộ chia vẫn theo câu/mệnh đề. Không có cam kết giữ phiên Colab vô hạn.
- Không chạy đồng thời nhiều phiên ghi cùng chương. Nếu chuyển giọng, chọn đúng giọng trước khi mở chương đã lưu. Thư mục lưu cục bộ mất khi VM bị xóa; dùng Drive để khôi phục.
- Cập nhật từ V3.0.2: ghi đè `worker.py`, `colab_ui.py`, `install.py`, `README.md`; thêm `audiobook.py`. Không thay thế `models/`. Bản full chứa toàn bộ các bản vá cũ. Kiểm thử bằng `python -m unittest discover -s tests -v`. Test inference dùng audio giả lập, không phải GPU thật.
