# Bàn giao đồ án G06-B.1 (cập nhật 28/12/2026)

> **Cập nhật 01/01/2027:** bản nộp là `Final_v4.docx` và `Slides-v4.pptx` trong `archive/reports/` (slide 1–14 trình bày, 15–19 dự phòng; giới hạn 8 phút). RQ2 giờ là phát hiện tin sai và so tín hiệu (Bảng 6). Bảng 6–12 cũ thành 7–13. Đừng chạy `build_report_v3.py` để tạo bản nộp. Các mục bên dưới mô tả bản v3.

**Đề tài:** Detecting the Spread of Misinformation in Social Networks. **Hạn:** khoảng 30/12/2026.

## 1. Tóm tắt

Trên sự kiện mới, để mô hình tự đoán tin đúng hay sai thì gần như đoán bừa. Vì vậy quy trình của đồ án là:

1. **Tầng 1** chấm bài nào giống tin đồn để biết nên kiểm bài nào trước. UC-TTT trả lời RQ1, còn CF là mô hình chọn bài tốt hơn.
2. **Người** kiểm chứng xác minh một tin một lần.
3. **Tầng 2** tìm các bài khác liên quan đến tin đó (TF-IDF + MiniLM).
4. **Phân tích mạng** xem tin lan thế nào.

## 2. File cần dùng

| File trong `archive/reports/` | Dùng để |
|---|---|
| `SNA-Group06-B.1-MisinformationDetection-Final_v3.docx` | **Bản nộp**, theo đúng khung Technical Report của giảng viên |
| `KichBan_ThuyetTrinh_v3.docx` | Lời nói từng phần (12–13 phút), câu hỏi thường gặp, giải thích từ khó (giữ riêng, không đưa lên GitHub) |
| `MauBaoCao_UNKN_Lab.docx` | Khung của giảng viên, hai script dựng file đều cần |
| `...-Final.docx`, `...-Final_v2.docx` | Bản cũ, giữ để đối chiếu, không ghi đè |

**Slide (18 trang)** nằm trên claude.ai, trong tài khoản đã dùng để làm đồ án, không nằm trong repo. Số slide khớp với cột “Cho xem” trong kịch bản, lời nói có sẵn trong ghi chú của từng slide. Lấy file PowerPoint hoặc PDF bằng Share › Export.

**Quy định của khung:** từ Abstract đến hết Conclusion không quá **14 trang** (v3 đang **đúng 14 trang**), Abstract dưới **200 từ** (v3: 190). Thêm chữ là dễ vượt, nên sửa xong hãy đếm lại hai con số này.

## 3. Kết quả chính

| Câu hỏi | Kết quả |
|---|---|
| RQ1. Uy tín người dùng có giúp lọc tin đồn? | UC-TTT 69.65% macro-F1, hơn bản TTT tự cài 2.25 điểm (p = 0.15, chưa có ý nghĩa thống kê). Bài báo TTT công bố 71.98%, cao hơn cả hai |
| RQ2. Máy tự phán đúng/sai trên sự kiện mới? | Không: 8 mô hình đạt AUROC 0.48–0.60 |
| RQ3. Kiểm chứng một lần, tìm bài liên quan? | AP 0.42 (CF tự phán: 0.12). 100 bài nghi nhất có 66 bài thuộc tin sai (CF: 17). Chậm 1 giờ còn 0.20, chậm 6 giờ còn 0.09. **Chỉ kiểm 5% số bài thì tìm được 59% số bài thuộc tin sai** nếu CF chọn bài; UC-TTT chọn hoặc chọn ngẫu nhiên: 36% |
| RQ4. Tin sai lan khác tin đúng? | Chưa thấy khác ở cả 8 chỉ số. Hệ thống còn cảnh báo kịp 40% / 31% / 9% số phản hồi nếu có kết luận sau 30 phút / 1 giờ / 6 giờ |
| 424 bài bị gắn cờ nói gì? (**nhãn do 5 thành viên gán, mỗi bài một người**) | Lan tin 45%, đính chính 9%, không nêu điều sai 46%. Hai AI đối chiếu cho lan tin 31–32%; nhóm khớp Claude 78%, Gemini 79% |
| Bản so khớp cải tiến (chỉ là một dòng thêm, không thay kết quả chính) | Cờ khớp đúng câu chuyện tăng từ 32% lên 45% |

## 4. Chạy lại

```bash
pip install -r requirements.txt
python experiments/preprocess_pheme.py        # tạo dữ liệu, chỉ cần một lần (README mục 2)
python experiments/run_claim_matching.py      # RQ3
python experiments/run_pipeline_extensions.py # nối hai tầng, bản cải tiến, phần cảnh báo kịp
python experiments/verify_report_numbers.py   # RQ1, RQ2, cây trả lời của RQ4 và các số phụ
python experiments/analyze_diffusion.py       # RQ4: đồ thị follow + retweet
python experiments/eval_stance.py             # nhãn nội dung của 424 bài
python experiments/plot_claim_matching.py     # hình Tầng 2
python scripts/build_report_v3.py             # dựng lại Final_v3.docx (GHI ĐÈ chỉnh sửa tay)
python scripts/build_script_v3.py             # dựng lại kịch bản (GHI ĐÈ chỉnh sửa tay; script không có trên GitHub)
streamlit run demo/app.py
pytest
```

Hai thứ **không có trên git**:
- `data/processed/pheme_processed.pkl`: tạo theo mục 2 trong README, khoảng 20 giây. **Đừng xoá bản đang có** nếu chưa tải lại PHEME.
- `data/raw/pheme_rumour_scheme/scheme.tar.bz2`: tải [PHEME rumour scheme dataset](https://figshare.com/articles/dataset/PHEME_rumour_scheme_dataset_journalism_use_case/2068650). Chỉ cần cho đồ thị follow.

Không phải huấn luyện mô hình lớn. Lần đầu chạy sẽ tải MiniLM và DeBERTa-NLI từ Hugging Face.

## 5. Việc còn lại

- [ ] Đọc hết v3. Kiểm email và thời gian thực hiện ở trang 1, bảng phân công (Phụ lục B) và câu về công cụ AI (Phụ lục A.7).
- [ ] Hỏi giảng viên về cách làm Tầng 2.
- [ ] Chia người nói trong kịch bản, tập với slide và bấm giờ.
- [ ] Xem hết 18 slide, rồi xuất ra PowerPoint hoặc PDF để dự phòng. Slide trong `archive/reports/Old/` là bản cũ.
- [ ] Chạy thử demo trên máy sẽ dùng hôm báo cáo.
- [ ] (Tùy chọn) Người thứ hai gán lại một phần 424 bài để đo mức khớp giữa người với người. Nhãn của nhóm ở `results/claim_matching/stance_labels_group.csv`; sửa xong thì chạy `eval_stance.py` rồi dựng lại báo cáo.

## 6. Lưu ý cho người làm tiếp

- Câu hỏi thường gặp và cách trả lời nằm trong kịch bản v3.
- “40.6% cờ đúng” tính cả bài thuộc một tin sai *khác*. Khớp đúng câu chuyện là 32%.
- “Còn cảnh báo kịp 80% / 64% / 20%” là mức tối đa khi tìm ra mọi bài. Hệ thống thật đạt 40% / 31% / 9%.
- Demo ẩn hai trang của cách làm cũ. Muốn mở lại thì đổi `SHOW_OLD_PAGES` trong `demo/app.py`.
- Gọi bài bị gắn cờ là **"bài liên quan"**, không gọi là "bài lan tin".
- Ba bộ nhãn 424 bài: `stance_labels_group.csv` (nhóm), `stance_labels.csv` (Claude), `gan_nhan_424_done.xlsx` (Gemini).
- Quan hệ follow được thu thập sau sự kiện, nên đường lan chỉ là khả năng tiếp xúc.
