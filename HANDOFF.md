# Bàn giao đồ án G06-B.1 (cập nhật 25/12/2026)

**Đề tài:** Detecting the Spread of Misinformation in Social Networks. **Hạn:** khoảng 30/12/2026.

## 1. Tóm tắt

Tầng 2 đã **đổi cách làm**. Trước đây để mô hình tự đoán tin đúng hay sai, nhưng trên sự kiện mới nó gần như đoán bừa. Bây giờ:

1. **Tầng 1 (UC-TTT)** lọc tin đồn.
2. **Người** kiểm chứng xác minh một tin một lần.
3. **Tầng 2** tìm các bài khác liên quan đến tin đó (TF-IDF + MiniLM).
4. **Phân tích mạng** xem tin lan thế nào.

## 2. Nộp file nào

Nộp **`archive/reports/SNA-Group06-B.1-MisinformationDetection-Final_v2.docx`** (14 trang).
File `...-Final.docx` là bản cũ, còn vài số sai, giữ lại để đối chiếu.

## 3. Đã làm gì

| Việc | Kết quả chính |
|---|---|
| Rà soát số liệu báo cáo cũ | Sửa số và kết luận nói quá trong v2 |
| Tầng 2 mới: so khớp với tin đã kiểm chứng | AP 0.42, mô hình CF cũ 0.12. Trong 100 bài nghi nhất: 66 bài thuộc tin sai (CF: 17) |
| Đo ảnh hưởng của kiểm chứng chậm | Chậm 1 giờ: AP 0.20 (chưa chắc hơn CF). Chậm 6 giờ: 0.09 (thua CF) |
| Phân loại 424 bài bị gắn cờ (**nhãn AI, chưa kiểm**) | 31% lan tin, 7% đính chính, 62% không nhắc điều sai |
| Đồ thị follow + retweet (261 luồng) | Người đăng lại tin sai: 43% follow người gốc, 28% qua người đã đăng lại, 29% không rõ. Tin đúng gần y như vậy |
| Demo | Chế độ "Truy vết tin đã kiểm chứng" |
| File để người gán nhãn | `results/claim_matching/gan_nhan_424.xlsx` (bản dịch máy, không có nhãn AI) |

Tầng 1 giữ nguyên: UC-TTT đạt 75.18% accuracy (LOEO).

## 4. Chạy lại

```bash
pip install -r requirements.txt
python experiments/run_claim_matching.py      # đánh giá Tầng 2
python experiments/verify_report_numbers.py   # các số phụ trong báo cáo
python experiments/plot_claim_matching.py     # hình Tầng 2
python experiments/eval_stance.py             # lan tin / đính chính / khác
python experiments/analyze_diffusion.py       # đồ thị follow + retweet
python scripts/build_report_v2.py             # dựng lại Final_v2.docx (GHI ĐÈ chỉnh sửa tay)
streamlit run demo/app.py
pytest
```

Hai thứ **không có trên git**:
- `data/processed/pheme_processed.pkl`: tạo theo mục 2.2 trong README.
- `data/raw/pheme_rumour_scheme/scheme.tar.bz2`: tải [PHEME rumour scheme dataset](https://figshare.com/articles/dataset/PHEME_rumour_scheme_dataset_journalism_use_case/2068650). Chỉ cần cho đồ thị follow.

Không phải huấn luyện mô hình lớn. Lần đầu chạy sẽ tải MiniLM và DeBERTa-NLI từ Hugging Face.

## 5. Việc còn lại

- [ ] Đọc lại v2, nhất là Abstract, mục 4.4 và 4.5.
- [ ] Hỏi giảng viên về việc đổi cách làm Tầng 2.
- [ ] Kiểm bảng phân công (Appendix C của báo cáo).
- [ ] Làm slide cho cách làm mới. Slide trong `archive/reports/Old/` là bản cũ.
- [ ] (Tùy chọn) Gán nhãn trong `gan_nhan_424.xlsx`, làm từ trên xuống. Xong chạy `eval_stance.py`, xem mục `human_check`, rồi **sửa câu "chưa được người kiểm chứng" và số liệu** trong `scripts/build_report_v2.py` trước khi dựng lại.
- [ ] (Tùy chọn) Điền cột phân tích lỗi trong `error_analysis.xlsx`.
- [ ] README còn link tới `Plan.md`, `TODO.md`, `PROGRESS_LOG.md` không tồn tại.

## 6. Giảng viên có thể hỏi

| Câu hỏi | Trả lời |
|---|---|
| Sao không để máy tự đoán đúng/sai? | Trên sự kiện mới, 8 mô hình đều gần đoán bừa (AUROC 0.48–0.60). |
| Sao trước đây đạt 86.92%? | CV5 cho mô hình gặp lại câu chuyện đã học. |
| So với CF có công bằng không? | Không. Cách mới được biết trước kết luận của người kiểm chứng. |
| Phát hiện được tin hoàn toàn mới không? | Không. |
| Bài bị gắn cờ đều đang lan tin sai? | Không, khoảng 31% (theo nhãn AI). |
| Tin sai lan có khác tin đúng không? | Chưa thấy khác, cả tốc độ lẫn đường lan. |

## 7. Lưu ý cho người làm tiếp

- Không ghi đè `...-Final.docx`.
- Gọi bài bị gắn cờ là **"bài liên quan"**, không gọi là "bài lan tin".
- Chỉ ghi "nhãn do người gán" khi người đã thật sự gán.
- Quan hệ follow được thu thập sau sự kiện, nên đường lan chỉ là khả năng tiếp xúc.
