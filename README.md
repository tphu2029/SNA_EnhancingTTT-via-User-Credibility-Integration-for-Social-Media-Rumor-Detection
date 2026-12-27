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
| Máy có tự phân biệt được tin sai với tin đúng? | Không. Tám mô hình đạt AUROC 0.48–0.60, trong khi đoán bừa là 0.50. |
| Kiểm chứng một lần rồi tìm các bài khác có hiệu quả? | Có, nếu kết luận đến sớm. AP đạt 0.42, so với 0.12 khi máy tự phán. Trong 100 bài nghi nhất có 66 bài thuộc tin sai (máy tự phán: 17). Chỉ kiểm 5% số bài thì tìm được 59% số bài thuộc tin sai. |
| Tin sai có lan khác tin đúng? | Chưa thấy khác ở cả 8 chỉ số đã đo. Có kết luận sau 1 giờ thì hệ thống còn cảnh báo kịp 31% số phản hồi, sau 6 giờ chỉ còn 9%. |

**Giới hạn:** hệ thống không tự biết tin nào sai, phải có người xác minh trước. Bài tìm được là bài *liên quan*, gồm cả bài đính chính và bài chỉ cùng sự kiện, nên người vẫn phải xem lại.

Chi tiết nằm trong [báo cáo](archive/reports/SNA-Group06-B.1-MisinformationDetection-Final_v3.docx).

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
| `python experiments/run_claim_matching.py` | So khớp tin đã kiểm chứng: `results/claim_matching/metrics.json` |
| `python experiments/run_pipeline_extensions.py` | Nối hai tầng, bản so khớp cải tiến, phần cảnh báo kịp: `extensions.json` |
| `python experiments/verify_report_numbers.py` | Tính lại các số của hai câu hỏi đầu và cây trả lời: `report_checks.json` |
| `python experiments/eval_stance.py` | Nội dung 424 bài bị gắn cờ: `stance_eval.json` |
| `python experiments/analyze_diffusion.py` | Đồ thị follow và retweet: `results/diffusion/` |
| `python experiments/plot_claim_matching.py` | Vẽ lại hình: `results/figures/` |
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
results/           kết quả đã lưu (JSON, CSV, hình)
scripts/           dựng file Word của báo cáo
archive/reports/   báo cáo các phiên bản
tests/             kiểm thử
```

## 6. Nguồn nhãn

- **Đúng / sai / chưa rõ của từng tin:** có sẵn trong PHEME, do nhà báo gán.
- **Nội dung 424 bài bị gắn cờ** (lan tin / đính chính / khác): do hai trợ lý AI, Claude và Gemini, gán riêng rẽ và khớp nhau 90%. **Chưa có người kiểm chứng.**

## 7. Tài liệu khác

- [HANDOFF.md](HANDOFF.md): ghi chú bàn giao và việc còn lại.
- [CONTRIBUTING.md](CONTRIBUTING.md): quy trình làm việc nhóm trên GitHub.
