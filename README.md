# Báo cáo thực tập kỹ sư

**Đề tài:** Nghiên cứu thiết kế hệ thống tách chất lỏng từ thiết bị nhiệt phân 300 kg sinh khối/ngày đêm.

Bản PDF: [`Bao_cao_thuc_tap.pdf`](Bao_cao_thuc_tap.pdf)

- `main.tex`, `Chuong/`: nội dung báo cáo (LaTeX)
- `Tinh_toan/`: chương trình tính bằng Python, sinh ra `So_lieu_*.tex` và `Du_lieu/`
- `Hinhve/`: ảnh dùng trong Chương 1

## Build

```bash
latexmk -pdf main.tex        # pdfLaTeX + biber, TeX Live đầy đủ
```

## Tính lại

```bash
cd Tinh_toan
pip install -r requirements.txt
python tinh_lo.py            # tự chạy cả tinh_toan.py
```

Đổi thông số đầu vào ở đầu hai tệp Python, chạy lại rồi build.
