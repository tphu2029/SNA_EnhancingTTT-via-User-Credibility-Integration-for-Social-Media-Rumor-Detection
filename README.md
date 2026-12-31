# Detecting the Spread of Misinformation in Social Networks

Đồ án môn **Mạng Xã Hội**, GVHD: TS. Trần Hưng Nghiệp.
**Nhóm 6 (G06-B.1):** Trần Thiên Phú, Mạc Nguyễn Gia Huy, Võ Tấn Đạt, Nguyễn Thị Thanh Mai, Bùi Phạm Bích Phương.

**Ý tưởng: kiểm chứng một lần, truy vết cả đợt lan truyền.** Một tin sai thường được nhiều người đăng lại bằng nhiều cách viết. Khi sự kiện mới nổ ra, các mô hình nhóm thử gần như đoán bừa tin nào đúng, tin nào sai. Vì vậy người kiểm chứng xác minh một tin một lần, còn hệ thống tìm các bài khác liên quan đến tin đó và cho biết tin đã lan đến đâu.

![Quy trình hai tầng](results/figures/claim_matching_pipeline.png)

## 1. Kết quả chính

Đo trên PHEME: 5 sự kiện, 5,447 luồng, trong đó 360 bài thuộc tin sai.

| Câu hỏi | Kết quả trên sự kiện mô hình chưa gặp |
|---|---|
| Uy tín người dùng có giúp lọc tin đồn? | UC-TTT đạt 69.65% macro-F1, hơn bản TTT nhóm cài lại (67.40%) 2.25 điểm nhưng chưa có ý nghĩa thống kê (p = 0.15). Bài báo TTT công bố 71.98%, cao hơn cả hai. |
| Phát hiện tin sai trên sự kiện mới đến đâu, tín hiệu nào giúp nhất? | Chữ của bài gốc (TF-IDF) giúp nhất: AUROC 0.68. Người đăng 0.55, hình dạng cây 0.48, thời gian phản hồi 0.50; gộp chữ với mạng xã hội 0.59. LLM Qwen3-4B chấm không huấn luyện 0.64. CF 0.71, chưa khác rõ TF-IDF. |
| Máy có tự phân biệt được tin sai với tin đúng? | Không. Tám mô hình đạt AUROC 0.48–0.60, trong khi đoán bừa là 0.50. |
| Kiểm chứng một lần rồi tìm các bài khác có hiệu quả? | Có, nếu kết luận đến sớm. AP đạt 0.42, so với 0.12 khi máy tự phán. Trong 100 bài nghi nhất có 66 bài thuộc tin sai (máy tự phán: 17). Chỉ kiểm 5% số bài thì tìm được 59% số bài thuộc tin sai (khi CF chọn bài). Bản so khớp cải tiến nâng tỷ lệ cờ khớp đúng câu chuyện từ 32% lên 45%. |
| Tin sai có lan khác tin đúng? | Chưa thấy khác ở cả 8 chỉ số đã đo (cả tốc độ phản hồi lẫn đồ thị follow–retweet). Có kết luận sau 30 phút / 1 giờ / 6 giờ thì hệ thống còn cảnh báo kịp 40% / 31% / 9% số phản hồi. |
| 424 bài bị gắn cờ thực sự nói gì? | Theo nhãn của 5 thành viên nhóm: 45% lan tin (192), 9% đính chính (39), 46% không nêu điều sai (193). Đối chiếu hai AI (Claude, Gemini) cho độ khớp 78% và 79%. |

**Giới hạn:** hệ thống không tự biết tin nào sai, phải có người xác minh trước. Bài tìm được là bài *liên quan*, gồm cả bài đính chính và bài chỉ cùng sự kiện, nên người vẫn phải xem lại.

Chi tiết xem tại [báo cáo cuối kỳ (Final_v4)](archive/reports/SNA-Group06-B.1-MisinformationDetection-Final_v4.docx) và [slide thuyết trình](archive/reports/SNA-Group06-B.1-Slides-v4.pptx).

## 2. Cài đặt và dữ liệu

```bash
pip install -r requirements.txt
```

1. Tải [PHEME_veracity.tar.bz2](https://figshare.com/articles/dataset/PHEME_dataset_for_Rumour_Detection_and_Veracity_Classification/6392078) (46.5 MB) và đặt vào `data/raw/`. Không cần giải nén.
2. Tạo dữ liệu đã xử lý (khoảng 20 giây):

```bash
python experiments/preprocess_pheme.py
```

Kết quả là `data/processed/pheme_processed.pkl` gồm 6,425 luồng của 9 sự kiện. Đồ án dùng 5 sự kiện lớn và chỉ giữ luồng có ít nhất một phản hồi, còn 5,447 luồng.

Hai bước này đủ để mở demo và chạy lại mọi kết quả ở mục 3, trừ đồ thị follow.

## 3. Demo và chạy lại kết quả

```bash
streamlit run demo/app.py
```

Chọn một tin đã kiểm chứng, hoặc nhập tin mới bằng tiếng Anh. Trang hiện các bài liên quan, số tài khoản đăng, đường lan theo giờ và phần phản hồi còn cảnh báo kịp. Lần đầu chạy sẽ tải MiniLM từ Hugging Face.

| Lệnh | Kết quả |
|---|---|
| `python experiments/signal_analysis.py` | Phát hiện tin sai và so các tín hiệu: `results/signal_analysis/` |
| `python experiments/signal_cf_ci.py` | Khoảng tin cậy của CF trên cùng bài toán, chạy sau lệnh trên: `results/signal_analysis/cf_ci.json` |
| `python experiments/signal_words.py` | Các từ đẩy mô hình TF-IDF về phía tin sai: `results/signal_analysis/top_words.csv` |
| `python experiments/llm_credibility.py` | LLM chấm độ đáng tin (cần GPU và `pip install bitsandbytes accelerate`, tải khoảng 8 GB): `results/llm_credibility/` |
| `python experiments/run_claim_matching.py` | So khớp tin đã kiểm chứng: `results/claim_matching/metrics.json` |
| `python experiments/run_pipeline_extensions.py` | Nối hai tầng, bản so khớp cải tiến, phần cảnh báo kịp: `extensions.json` |
| `python experiments/verify_report_numbers.py` | Tính lại các số của hai câu hỏi đầu và cây trả lời: `report_checks.json` |
| `python experiments/eval_stance.py` | Đánh giá nội dung 424 bài bị gắn cờ (nhãn nhóm + đối chiếu Claude, Gemini): `stance_eval.json` |
| `python experiments/analyze_diffusion.py` | Đồ thị follow và retweet: `results/diffusion/` |
| `python experiments/plot_claim_matching.py` | Vẽ lại hình: `results/figures/` |
| `python scripts/build_report_v3.py` | Dựng lại bản cũ `Final_v3.docx` (không dùng cho bản nộp v4) |
| `pytest` | Kiểm thử |

`analyze_diffusion.py` cần thêm [PHEME rumour scheme dataset](https://figshare.com/articles/dataset/PHEME_rumour_scheme_dataset_journalism_use_case/2068650) (68 MB). Tải file `.tar.bz2` rồi đặt tại `data/raw/pheme_rumour_scheme/scheme.tar.bz2`.

## 4. Huấn luyện lại các mô hình (không bắt buộc)

Kết quả huấn luyện đã có sẵn trong `results/`, và mục 3 không cần huấn luyện. Phần này cần GPU: UC-TTT mất khoảng 38 phút trên một Tesla T4. **Các lệnh dưới đây ghi đè file kết quả mà báo cáo đang dùng**, nên hãy chạy trên một bản sao.

```bash
python experiments/extract_text_embeddings.py        # vector BERT 768 chiều cho mọi bài đăng
python experiments/run_baselines.py                  # TF-IDF, Random Forest, XGBoost
python experiments/train_ttt_baseline.py --embeddings_path data/processed/text_embeddings_bert.pt
python experiments/train_ucttt.py --embeddings_path data/processed/text_embeddings_bert.pt
python experiments/run_ablation.py                   # các biến thể của UC-TTT
python experiments/extract_nli_stance.py             # điểm NLI cho từng phản hồi
python experiments/train_cf_evidence.py --eval_protocol loeo   # CF: chọn bài cần kiểm, và làm đối chứng khi máy tự phán
```

Trang "Khám phá PHEME v5" của demo cần vector BERT và trọng số trong `results/checkpoints/` do các lệnh trên tạo ra. Hai thứ này quá nặng nên không có trên GitHub.

## 5. Cấu trúc thư mục

```
data/              raw/: dữ liệu gốc (tự tải), processed/: dữ liệu đã xử lý
src/data/          đọc PHEME, dựng cây trả lời, nhãn đúng/sai, đồ thị follow
src/models/        ucttt_classifier.py và cf_evidence_transformer.py (Tầng 1), claim_matcher.py (Tầng 2)
src/baselines/     TF-IDF, Random Forest, XGBoost
experiments/       script chạy thí nghiệm
demo/              dashboard Streamlit
notebooks/         huấn luyện UC-TTT trên Google Colab
results/           kết quả đã lưu (JSON, CSV, nhãn 424 bài, hình)
scripts/           build_report_v3.py & report_docx.py dựng file Word của báo cáo
archive/reports/   báo cáo cuối kỳ (Final_v4.docx), slide thuyết trình và các bản cũ
tests/             kiểm thử
```

## 6. Nguồn nhãn

- **Đúng / sai / chưa rõ của từng tin:** có sẵn trong PHEME, do nhà báo gán.
- **Nội dung 424 bài bị gắn cờ** (lan tin / đính chính / khác):
  - Nhãn chính do 5 thành viên nhóm gán (mỗi bài một người): `results/claim_matching/stance_labels_group.csv` (192 lan tin, 39 đính chính, 193 khác).
  - Hai bộ nhãn đối chiếu độc lập từ Claude (`stance_labels.csv`) và Gemini (`gan_nhan_424_done.xlsx`); nhóm khớp Claude 77.5% (κ = 0.61) và Gemini 79.0% (κ = 0.64).

## 7. Tài liệu khác

- [HANDOFF.md](HANDOFF.md): ghi chú bàn giao và việc còn lại.
- [CONTRIBUTING.md](CONTRIBUTING.md): quy trình làm việc nhóm trên GitHub.
