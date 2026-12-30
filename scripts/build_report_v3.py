"""
Dựng archive/reports/...-Final_v3.docx đúng khung "Technical Report" của giảng viên, số lấy từ results/.

    python scripts/build_report_v3.py

CHÚ Ý: chạy lại sẽ GHI ĐÈ mọi chỉnh sửa tay trong Final_v3.docx.
"""
import json
import re

import numpy as np
import pandas as pd
from report_docx import ROOT, Report, frac, high, low, sym, total, under

OUT = ROOT / "archive/reports/SNA-Group06-B.1-MisinformationDetection-Final_v3.docx"


def load(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


M = load("results/claim_matching/metrics.json")
C = load("results/claim_matching/report_checks.json")
ST = load("results/claim_matching/stance_eval.json")
DF = load("results/diffusion/summary.json")
X = load("results/claim_matching/extensions.json")
UC, TTT = load("results/ucttt_results.json"), load("results/ttt_baseline_results.json")

D0, D1, D6 = (M["delays"][k] for k in ("0", "1", "6"))
PROTOCOL, SPREAD = M["protocol"], M["spread"]
AP0, AP_CF = D0["combined"]["ap"], D0["cf_model"]["ap"]
AT = D0["combined"]["at_threshold"]
HITS = D0["top100_hits"]
CF4, CF_R = C["cf_false_vs_true_4events"], C["cf_rumour_screening"]
OVERLAP, TESTS, LINK, FVT = C["cv5_story_overlap"], C["stage1_paired_tests"], C["stage1_link"], C["false_vs_true_spread"]
TRIAGE = LINK["triage_by_p_rumour"]["top_10pct"]
GEMINI, GROUP, BANKSY = ST["second_ai"], ST["group"], C["banksy_example"]
AGAINST = GROUP["against_both_ai"]
MATCH, CI = X["matching"]["0"], X["ci95"]
BASE, BETTER, GAIN = MATCH["current"], MATCH["improved"], CI["improved"]["gain"]
WARN = X["warnable"]["current"]["by_delay_hours"]
TWO = X["two_stage"]["by_share"]["0.05"]
RANDOM, BY_UC, BY_CF = (TWO[k] for k in ("random", "uc_ttt", "cf_rumour"))
SEEN, UNSEEN = X["cf_seen_story"]["seen_story"], X["cf_seen_story"]["new_event"]
KINDS = (("Lan tin", "lan"), ("Đính chính", "dinh_chinh"), ("Khác", "khac"))
EVENTS = [("charliehebdo", "Charlie Hebdo"), ("sydneysiege", "Sydney Siege"), ("ferguson", "Ferguson"),
          ("ottawashooting", "Ottawa Shooting"), ("germanwings-crash", "Germanwings Crash")]


# Macro-F1 từng sự kiện của TTT-G (Top-down), chép từ Table 3 của bài báo TTT, theo thứ tự EVENTS
PAPER = [78.25, 74.33, 65.33, 69.54, 72.45]


def pct(x, n=0):
    return f"{x * 100:.{n}f}%"


def between(interval, scale=1.0, digits=2, sign=True):
    a, b = (v * scale for v in interval)
    return f"{a:{'+' if sign else ''}.{digits}f} đến {b:{'+' if sign else ''}.{digits}f}".replace("-", "−")


# ---------- tài liệu tham khảo: đánh số theo thứ tự được nhắc ----------
SOURCES = {
    "pheme": 'A. Zubiaga, M. Liakata, R. Procter, G. Wong Sak Hoi, and P. Tolmie, "Analysing how people orient to and spread '
             'rumours in social media by looking at conversational threads," __PLOS ONE__, vol. 11, no. 3, p. e0150989, 2016.',
    "pheme_data": 'E. Kochkina, M. Liakata, and A. Zubiaga, "PHEME dataset for rumour detection and veracity classification," '
                  "figshare, 2018, doi: 10.6084/m9.figshare.6392078.v1. [Dataset]",
    "pheme_scheme": 'A. Zubiaga, M. Liakata, R. Procter, G. Wong Sak Hoi, and P. Tolmie, "PHEME rumour scheme dataset: '
                    'journalism use case," figshare, 2016, doi: 10.6084/m9.figshare.2068650.v2. [Dataset]',
    "ttt": 'S. Wu, Y. Deng, J. Liu, X. Luo, and G. Sun, "Rumor detection on social networks based on Temporal Tree '
           'Transformer," __PLOS ONE__, vol. 20, no. 4, p. e0320333, 2025.',
    "kochkina": 'E. Kochkina, M. Liakata, and A. Zubiaga, "All-in-one: Multi-task learning for rumour verification," in '
                "__Proc. COLING__, 2018, pp. 3402–3413.",
    "shaar": 'S. Shaar, N. Babulkov, G. Da San Martino, and P. Nakov, "That is a known lie: Detecting previously '
             'fact-checked claims," in __Proc. ACL__, 2020, pp. 3607–3618.',
    "vosoughi": 'S. Vosoughi, D. Roy, and S. Aral, "The spread of true and false news online," __Science__, vol. 359, '
                "no. 6380, pp. 1146–1151, 2018.",
    "goel": 'S. Goel, A. Anderson, J. Hofman, and D. J. Watts, "The structural virality of online diffusion," '
            "__Management Science__, vol. 62, no. 1, pp. 180–196, 2016.",
    "bigcn": 'T. Bian et al., "Rumor detection on social media with bi-directional graph convolutional networks," in '
             "__Proc. AAAI__, vol. 34, no. 01, 2020, pp. 549–556.",
    "dear": 'X. Pu, H. Wu, X. Bi, Y. Wu, and X. Gao, "DEAR: Disentangled event-agnostic representation learning for early '
            'fake news detection," __Trans. Assoc. Comput. Linguist.__, vol. 13, pp. 343–356, 2025.',
    "bert": 'J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, "BERT: Pre-training of deep bidirectional transformers for '
            'language understanding," in __Proc. NAACL-HLT__, 2019, pp. 4171–4186.',
    "minilm": 'W. Wang, F. Wei, L. Dong, H. Bao, N. Yang, and M. Zhou, "MiniLM: Deep self-attention distillation for '
              'task-agnostic compression of pre-trained transformers," in __Proc. NeurIPS__, 2020.',
    "sbert": 'N. Reimers and I. Gurevych, "Sentence-BERT: Sentence embeddings using Siamese BERT-networks," in '
             "__Proc. EMNLP-IJCNLP__, 2019, pp. 3982–3992.",
    "deberta": 'P. He, J. Gao, and W. Chen, "DeBERTaV3: Improving DeBERTa using ELECTRA-style pre-training with '
               'gradient-disentangled embedding sharing," in __Proc. ICLR__, 2023.',
    "nli": 'M. Laurer, W. van Atteveldt, A. Casas, and K. Welbers, "Less annotating, more classifying: Addressing the data '
           'scarcity issue of supervised machine learning with deep transfer learning and BERT-NLI," __Political Analysis__, '
           "vol. 32, no. 1, pp. 84–100, 2024.",
    "tweeteval": 'F. Barbieri, J. Camacho-Collados, L. Espinosa Anke, and L. Neves, "TweetEval: Unified benchmark and '
                 'comparative evaluation for tweet classification," in __Findings of EMNLP__, 2020, pp. 1644–1650.',
    "kappa": 'J. Cohen, "A coefficient of agreement for nominal scales," __Educ. Psychol. Meas.__, vol. 20, no. 1, '
             "pp. 37–46, 1960.",
    "dann": 'Y. Ganin et al., "Domain-adversarial training of neural networks," __J. Mach. Learn. Res.__, vol. 17, no. 59, '
            "pp. 1–35, 2016.",
    "shap": 'S. M. Lundberg et al., "From local explanations to global understanding with explainable AI for trees," '
            "__Nature Machine Intelligence__, vol. 2, no. 1, pp. 56–67, 2020.",
    "patel": 'J. Patel, C. Bhatt, H. Trivedi, and T. T. Nguyen, "Misinformation detection using large language models with '
             'explainability," arXiv:2510.18918, 2025.',
    "pytorch": 'A. Paszke et al., "PyTorch: An imperative style, high-performance deep learning library," in '
               "__Proc. NeurIPS__, 2019.",
    "transformers": 'T. Wolf et al., "Transformers: State-of-the-art natural language processing," in __Proc. EMNLP: System '
                    "Demonstrations__, 2020.",
    "sklearn": 'F. Pedregosa et al., "Scikit-learn: Machine learning in Python," __J. Mach. Learn. Res.__, vol. 12, '
               "pp. 2825–2830, 2011.",
    "lightgbm": 'G. Ke et al., "LightGBM: A highly efficient gradient boosting decision tree," in __Proc. NeurIPS__, 2017.',
    "xgboost": 'T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," in __Proc. ACM SIGKDD__, 2016, '
               "pp. 785–794.",
    "numpy": 'C. R. Harris et al., "Array programming with NumPy," __Nature__, vol. 585, pp. 357–362, 2020.',
    "pandas": 'W. McKinney, "Data structures for statistical computing in Python," in __Proc. Python in Science Conf.__, '
              "2010, pp. 56–61.",
    "scipy": 'P. Virtanen et al., "SciPy 1.0: Fundamental algorithms for scientific computing in Python," '
             "__Nature Methods__, vol. 17, no. 3, pp. 261–272, 2020.",
    "matplotlib": 'J. D. Hunter, "Matplotlib: A 2D graphics environment," __Comput. Sci. Eng.__, vol. 9, no. 3, pp. 90–95, 2007.',
    "streamlit": "Streamlit. [Online]. Available: https://streamlit.io. Accessed: Dec. 2026",
    "claude": "Anthropic, Claude. [Online]. Available: https://claude.ai. Accessed: Dec. 2026",
    "gemini": "Google, Gemini. [Online]. Available: https://gemini.google.com. Accessed: Dec. 2026",
    "nllb": 'NLLB Team, "No language left behind: Scaling human-centered machine translation," arXiv:2207.04672, 2022.',
}
cited = []


def cite(*keys):
    for key in keys:
        if key not in cited:
            cited.append(key)
    return "[" + ", ".join(str(n) for n in sorted(cited.index(k) + 1 for k in keys)) + "]"


r = Report(
    tables=("prior", "data", "protocol", "config", "rq1", "rq2", "rq3", "delay", "twostage", "rq4", "cases", "labels", "cost"),
    figures=("pipeline", "curve", "timeline", "follow", "dashboard"),
)
T = lambda key: r.ref("Bảng", key)
F = lambda key: r.ref("Hình", key)

# ================= A. Information =================
r.title("Technical Report")
r.heading("A. Information", 1)
r.item("**Project / Mã và Tên đề tài:** G06-B.1 – Detecting the Spread of Misinformation in Social Networks: Verify Once, "
       "Trace the Spread (Phát hiện sự lan truyền tin sai trên mạng xã hội: kiểm chứng một lần, truy vết cả đợt lan truyền)",
       "info", after=8)
r.item("**Course / Môn học:** Mạng xã hội (Social Network Analysis)", "info", after=8)
r.item("**Duration / Thời gian thực hiện:** 09/2026 – 12/2026", "info", after=8)
r.item("**Group / Nhóm:** Nhóm 6", "info", after=8)
r.item("**Members / Thành viên:**", "info", after=4)
for name, code in (("Trần Thiên Phú", 23521188), ("Mạc Nguyễn Gia Huy", 23520620), ("Võ Tấn Đạt", 23520278),
                   ("Nguyễn Thị Thanh Mai", 23520910), ("Bùi Phạm Bích Phương", 23521239)):
    r.item(f"{name}, {code}, {code}@gm.uit.edu.vn", "member")
r.item("**Supervisor / Giảng viên hướng dẫn:** TS. Trần Hưng Nghiệp", "info", after=8)
r.item("**Repository / Mã nguồn:** https://github.com/tphu2029/SNA_EnhancingTTT-via-User-Credibility-Integration-for-"
       "Social-Media-Rumor-Detection", "info")

# ================= B. Content =================
r.heading("B. Content", 1, new_page=True)
r.heading("Abstract", 2)
r.para(
    "Trong khủng hoảng, cùng một tin sai thường được đăng lại bằng nhiều cách viết. Nhiều mô hình tự phán đúng/sai đạt điểm cao, "
    "nhưng chưa chắc còn đúng với sự kiện mới. Trên 5,447 luồng PHEME, nhóm đo khả năng đó của 8 mô hình và đề xuất quy trình hai "
    "tầng: mô hình sàng lọc tin đồn gợi ý bài cần kiểm, người kiểm chứng kết luận mỗi tin một lần, rồi hệ thống so khớp nội dung "
    "để tìm các bài liên quan. Trên sự kiện mới, 8 mô hình chỉ đạt AUROC 0.48–0.60 khi tách tin sai khỏi tin đúng. Khi đã có kết "
    f"luận, so khớp đạt Average Precision {AP0:.2f}, so với {AP_CF:.2f} của mô hình tự phán vốn không biết kết luận, nhưng còn "
    f"{D1['combined']['ap']:.2f} nếu chậm một giờ. Nối hai tầng, chỉ kiểm 5% số bài đã tìm được {pct(BY_CF['found_with_matching'])} số bài "
    f"thuộc tin sai; không so khớp thì chỉ {pct(BY_CF['found_by_checking_only'])}. Nhóm chưa thấy tin sai lan khác tin đúng. Vì vậy, hướng khả "
    "thi là hỗ trợ người kiểm chứng: máy thu hẹp số bài cần xem, còn con người kết luận.")

# ---------- 1 ----------
r.heading("1. Introduction", 2)
r.heading("1.1 Motivation", 3)
r.para(
    "Khi khủng hoảng xảy ra, tin chưa kiểm chứng thường lan trên mạng xã hội trước khi có thông tin chính thức. Trên bộ dữ liệu "
    f"PHEME {cite('pheme', 'pheme_data')}, {SPREAD['false_posts']} luồng hội thoại thuộc tin sai chỉ xoay quanh "
    f"{SPREAD['false_stories']} câu chuyện, do {SPREAD['false_source_accounts']} tài khoản khởi đăng; có câu chuyện xuất hiện tới "
    f"{SPREAD['max_posts_per_false_story']} lần. Nói cách khác, cùng một tin sai được đăng đi đăng lại bằng nhiều cách viết. Phản "
    f"hồi cũng đến rất sớm: {pct(FVT['replies_within_3h']['false'])} số phản hồi của tin sai đã có trong ba giờ đầu, tính từ bài đầu tiên của "
    "câu chuyện.")
r.para(
    "Người kiểm chứng vì vậy gặp hai khó khăn: không biết nên xem bài nào trước, và sau khi kết luận một tin là sai thì vẫn phải "
    "tự tìm từng bài nói về nó. Đồ án nhắm vào cả hai. “Phát hiện sự lan truyền tin sai” ở đây được hiểu là tìm các bài liên quan "
    "đến cùng một tin sai, đo xem tin đó đã lan đến đâu và còn kịp cảnh báo bao nhiêu phản hồi.")
r.heading("1.2 Problem Statement & Research Gap", 3)
r.para(
    "**Bài toán.** Đầu vào là các bài đăng gốc kèm cây phản hồi, và một kho tin đã được người kiểm chứng kết luận. Đầu ra là danh "
    "sách bài liên quan đến các tin sai trong kho, xếp theo mức nghi ngờ, kèm mô tả đợt lan truyền của từng tin. Các cách tiếp "
    "cận hiện có để lại ba khoảng trống:", after=3)
r.item(f"**Sàng lọc tin đồn chưa phải là phát hiện tin sai.** TTT {cite('ttt')} tách tin đồn khỏi tin thường, nhưng tin đồn chỉ "
       "là tin chưa được xác minh: 51.7% tin đồn trong PHEME về sau là đúng. TTT cũng coi mọi người dùng trong cây hội thoại như nhau.")
r.item("**Điểm cao chưa chắc là khả năng phán tin mới.** Nhãn đúng/sai của PHEME gán theo câu chuyện. Nếu chia dữ liệu ngẫu nhiên "
       "theo luồng, mô hình có thể chỉ nhận ra câu chuyện đã học. Khi chia theo sự kiện, Kochkina và cộng sự "
       f"{cite('kochkina')} chỉ đạt macro-F1 0.396 cho ba lớp đúng/sai/chưa xác minh.")
r.item(f"**Kết luận kiểm chứng chưa được dùng lại để theo dõi lan truyền.** Shaar và cộng sự {cite('shaar')} tìm tin đã kiểm chứng "
       "khớp với một phát ngôn, nhưng không xét kết luận có vào lúc nào và tin đã lan đến đâu.", after=6)
r.heading("1.3 Research Questions & Hypotheses", 3)
r.item("**RQ1.** Thêm uy tín người dùng vào cây hội thoại có giúp sàng lọc tin đồn trên sự kiện mới tốt hơn TTT không? "
       "\n**H1:** UC-TTT cao và ổn định hơn TTT.")
r.item("**RQ2.** Mô hình có tự tách được tin sai khỏi tin đúng trên sự kiện chưa từng thấy không?\n**H2:** Có, nhờ nội dung, đặc "
       "trưng mạng xã hội và lời bác bỏ trong phản hồi.")
r.item("**RQ3.** Khi một tin đã được kiểm chứng, so khớp nội dung tìm lại được bao nhiêu bài liên quan, và kết quả phụ thuộc thế "
       "nào vào thời điểm có kết luận?\n**H3:** Tốt hơn hẳn việc tự phán, nhất là khi kết luận có sớm.")
r.item(f"**RQ4.** Tin sai có lan khác tin đúng không?\n**H4:** Tin sai lan nhanh và sâu hơn, như Vosoughi và cộng sự "
       f"{cite('vosoughi')} quan sát trên Twitter.", after=6)
r.heading("1.4 Objectives & Scope", 3)
r.para(
    "**Mục tiêu chung** là xây dựng và đánh giá một quy trình giúp người kiểm chứng phát hiện và theo dõi sự lan truyền của tin "
    "sai trong sự kiện nóng. **Các tác vụ:** (1) sàng lọc tin đồn bằng UC-TTT; (2) đo khả năng tự phán đúng/sai trên sự kiện mới; "
    "(3) so khớp bài đăng với tin đã kiểm chứng và đo trọn quy trình hai tầng; (4) phân tích đợt lan truyền theo thời gian, cây phản hồi và đồ thị follow; "
    "(5) xây dashboard truy vết.", after=3)
r.item("**Giả định:** kết luận của người kiểm chứng là đúng; trong thực nghiệm, kết luận này được mô phỏng bằng nhãn PHEME.")
r.item(f"**Ràng buộc:** tweet tiếng Anh quanh 5 sự kiện năm 2014–2015; chỉ có {SPREAD['false_stories']} câu chuyện sai; retweet và "
       f"quan hệ follow chỉ có cho {DF['threads_with_data']} luồng.")
r.item("**Phạm vi:** phần chữ của bài đăng, cây phản hồi và hồ sơ người dùng.")
r.item("**Ngoài phạm vi:** tự động kết luận một tin mới là đúng hay sai; ảnh và video; xử lý dữ liệu thời gian thực; đo tác động "
       "của cảnh báo.", after=6)
r.heading("1.5 Contributions", 3)
r.para("**Cách tiếp cận:** người kiểm chứng kết luận một lần, máy tìm và theo dõi các bài liên quan. **Đóng góp chính:**", after=3)
r.item("**Bằng chứng về giới hạn của việc tự phán đúng/sai.** Trên sự kiện mới, 8 mô hình chỉ đạt AUROC 0.48–0.60. Accuracy 86.92% "
       f"trên 5-fold CV đi kèm việc {pct(OVERLAP['share'], 1)} luồng tin đồn kiểm tra có câu chuyện đã xuất hiện trong tập huấn luyện.")
r.item(f"**Quy trình kiểm chứng một lần, truy vết cả đợt.** So khớp đạt Average Precision (AP) {AP0:.2f} so với {AP_CF:.2f} của mô "
       f"hình tự phán; nối hai tầng, chỉ kiểm 5% số bài đã tìm được {pct(BY_CF['found_with_matching'])} số bài thuộc tin sai. Đồ án cũng "
       f"chỉ ra giới hạn: AP còn {D1['combined']['ap']:.2f} khi kết luận chậm một giờ, và phần lớn cờ vẫn cần người lọc lại.")
r.item("**Phân tích mạng cho thấy cách lan không đủ để nhận ra tin sai.** Trên PHEME, chưa thấy tin sai khác tin đúng về tốc độ, "
       "số phản hồi, độ sâu hay đường lan trên đồ thị follow.", after=6)
r.para("**Sản phẩm:** mã nguồn, mô hình UC-TTT, bộ nhãn nội dung cho 424 bài bị gắn cờ và dashboard truy vết.")

# ---------- 2 ----------
r.heading("2. Related Work", 2)
r.heading("2.1 Background Knowledge", 3)
r.item("**Tin đồn (rumour)** là tin chưa được xác minh tại thời điểm đăng; về sau nó có thể đúng, sai hoặc vẫn chưa rõ "
       f"{cite('pheme')}. **Tin sai (misinformation)** trong đồ án là tin đồn được xác minh là sai.")
r.item("**Câu chuyện (story)** là nhóm luồng nói về cùng một tin, do nhóm xây dựng PHEME gom sẵn. Nhãn đúng/sai gán cho cả câu chuyện.")
r.item("**Luồng hội thoại** là cây V(r) = {r, x~1~, …, x~n~} gồm bài gốc r và các phản hồi x~i~ kèm thời điểm và hồ sơ người đăng.")
r.item("**LOEO (Leave-One-Event-Out)**: học trên các sự kiện khác, kiểm tra trên một sự kiện chưa thấy. **AUROC** bằng 0.5 nghĩa là "
       f"đoán bừa. **AP** của việc chọn ngẫu nhiên bằng tỷ lệ bài tin sai, ở đây là {PROTOCOL['base_rate']:.2f}.")
r.item("**NLI (Natural Language Inference)**: mô hình cho biết câu này khẳng định, mâu thuẫn hay không liên quan đến câu kia.")
r.item(f"**Structural virality** {cite('goel')} là khoảng cách trung bình giữa mọi cặp nút trong cây lan truyền gồm N nút, với "
       "s~u~ là số nút của cây con gốc u. Giá trị gần 2 nghĩa là một người phát, nhiều người trả lời; càng lớn thì tin càng đi qua "
       "nhiều tầng:")
r.equation(sym("v") + sym("(T)", True) + sym(" = ", True) + frac(sym("2", True), sym("N(N − 1)")) +
           total(sym("u ≠ r"), low(sym("s"), sym("u")) + sym("(N − ") + low(sym("s"), sym("u")) + sym(")", True)), 1)
r.heading("2.2 Prior Work Comparison & Limitations", 3)
r.caption("Bảng", "prior", "Các công trình liên quan và khoảng trống còn lại")
r.table(["Công trình", "Bài toán và dữ liệu", "Điểm mạnh", "Hạn chế so với mục tiêu của đồ án"], [
    [f"TTT, Wu et al. 2025 {cite('ttt')}", "Tin đồn hay tin thường; PHEME, LOEO", "Kết hợp nội dung, cây hội thoại và thời gian",
     "Không dùng thông tin người đăng; không phân biệt đúng/sai"],
    [f"Kochkina et al. 2018 {cite('kochkina')}", "Học đa nhiệm: tin đồn, thái độ, đúng/sai; PHEME, LOEO",
     "Đánh giá trên sự kiện mới", "Điểm đúng/sai còn thấp (macro-F1 0.396)"],
    [f"Bi-GCN, Bian et al. 2020 {cite('bigcn')}", "Phân loại tin đồn; Twitter15/16, Weibo", "Học cả chiều lan xuống và chiều phân tán",
     "5-fold CV chia ngẫu nhiên, không tách sự kiện"],
    [f"DEAR, Pu et al. 2025 {cite('dear')}", "Phát hiện sớm tin giả ở sự kiện mới", "Tách phần thật/giả khỏi phần riêng của sự kiện",
     "Vẫn để mô hình tự phán; không dùng lại kết luận kiểm chứng"],
    [f"Shaar et al. 2020 {cite('shaar')}", "Tìm tin đã kiểm chứng khớp với một phát ngôn", "Dùng lại kết luận của người kiểm chứng",
     "Không xét thời điểm có kết luận và đợt lan truyền"],
    [f"Vosoughi et al. 2018 {cite('vosoughi')}", "So sánh lan truyền của khoảng 126,000 câu chuyện trên Twitter",
     "Quy mô lớn; tin sai lan xa, nhanh, sâu và rộng hơn", "Mô tả lan truyền, không tìm các bài cùng tin"],
], [2100, 2400, 2200, 2400], align="llll")
r.heading("2.3 Positioning of This Work", 3)
r.para(
    f"Đồ án nối ba nhánh trên: dùng sàng lọc tin đồn {cite('ttt')} để chọn bài đáng kiểm chứng, dùng so khớp với tin đã kiểm chứng "
    f"{cite('shaar')} để tìm các bài khác, và dùng phân tích lan truyền {cite('vosoughi', 'goel')} để mô tả đợt lan. Ý tưởng so khớp "
    "không mới. Phần thêm vào là đánh giá nó theo thời gian: mỗi bài chỉ được so với những tin đã có kết luận lúc nó được đăng, và "
    "độ trễ kiểm chứng thay đổi từ 0 đến 6 giờ.")

# ---------- 3 ----------
r.heading("3. Methodology", 2)
r.heading("3.1 Overview of Approach", 3)
r.para(
    f"Quy trình gồm hai tầng, con người ở giữa ({F('pipeline')}). **Tầng 1** xếp hạng các bài theo khả năng là tin đồn để người kiểm "
    "chứng biết nên xem bài nào trước; nhóm thử UC-TTT và CF cho việc này (mục 3.4). **Người kiểm chứng** kết luận tin đúng hay sai, "
    "một lần cho mỗi câu chuyện. "
    "**Tầng 2** so khớp các bài khác với kho tin đã kết luận, gắn cờ bài gần với một tin sai, rồi đo đợt lan truyền. Để trả lời "
    "RQ2, nhóm dùng 8 mô hình tự phán đúng/sai làm đối chứng.")
r.figure("claim_matching_pipeline.png", 14.2)
r.caption("Hình", "pipeline", "Quy trình kiểm chứng một lần, truy vết cả đợt. Trong thực nghiệm, kết luận của người kiểm chứng được "
                              "mô phỏng bằng nhãn PHEME.")

r.heading("3.2 Data & Data Pipeline", 3)
r.para(
    f"**Nguồn.** Nhóm dùng 5 sự kiện chính của bộ PHEME có nhãn đúng/sai {cite('pheme_data')}. Sau khi bỏ 355 luồng không có phản "
    f"hồi, còn 5,447 luồng (đúng số luồng của Wu et al. {cite('ttt')}) với 97,410 phản hồi ({T('data')}). Để phân tích đường lan, "
    f"nhóm dùng thêm PHEME rumour scheme {cite('pheme_scheme')}, có danh sách retweet và quan hệ follow cho "
    f"{DF['threads_with_data']} luồng trong số này.")
claims = pd.read_csv(ROOT / "results/claim_matching/predictions.csv")
false_stories = claims[claims.is_claim & (claims.veracity == 0)].groupby("event").size()
r.caption("Bảng", "data", "Phân bố 5,447 luồng theo sự kiện và nhãn")
COUNTS = {"charliehebdo": (2002, 1555, 186, 147, 114), "sydneysiege": (1173, 673, 364, 52, 84),
          "ferguson": (1010, 753, 10, 241, 6), "ottawashooting": (857, 400, 318, 69, 70),
          "germanwings-crash": (405, 203, 85, 31, 86)}
totals = [sum(v[i] for v in COUNTS.values()) for i in range(5)]
assert totals == [5447, 3584, 963, 540, 360] and false_stories.sum() == SPREAD["false_stories"]
r.table(["Sự kiện", "Tổng", "Tin thường", "Đúng", "Chưa xác minh", "Sai", "Số câu chuyện sai"], [
    [name, *(f"{v:,}" for v in COUNTS[key]), str(false_stories[key])] for key, name in EVENTS
] + [["**Tổng**", *(f"**{v:,}**" for v in totals), f"**{false_stories.sum()}**"]], [2300, 1000, 1200, 1000, 1400, 900, 1400])
r.para("**Đặc tính và nhiễu:**", after=2, keep_next=True)
r.item("Mất cân bằng: tin sai chỉ chiếm 6.6% số luồng. Ferguson chỉ có một câu chuyện sai, nên phép so sai với đúng ở RQ2 dùng 4 sự "
       "kiện còn lại.")
r.item("Nhãn theo câu chuyện: 1,863 luồng tin đồn thuộc 227 câu chuyện. Bài đính chính nằm trong một câu chuyện sai cũng mang nhãn Sai.")
r.item(f"Dữ liệu retweet không đủ: ở {DF['threads_used']} luồng có từ {DF['min_retweeters']} người retweet, số người thu được có trung vị bằng "
       f"{pct(DF['collected_share_median'])} số retweet Twitter ghi nhận, và trung bình {pct(DF['no_follow_data_mean'])} trong số họ không có dữ liệu "
       "follow.", after=6)
r.para(
    "**Xử lý:** (1) dựng cây từ quan hệ trả lời, nút mất cha được nối vào bài gốc; (2) lấy log(1 + x) cho các đặc trưng đếm; (3) khi "
    "so khớp, bỏ URL và @mention; (4) chia dữ liệu theo sự kiện hoặc theo thời gian, không chia ngẫu nhiên, trừ phép đối chiếu "
    "5-fold CV ở RQ2.")

r.heading("3.3 Evaluation Protocol", 3)
r.caption("Bảng", "protocol", "Cách đánh giá từng câu hỏi nghiên cứu")
r.table(["", "Cách chia dữ liệu", "Thước đo", "So với"], [
    ["**RQ1**", "LOEO, 5 sự kiện", "Macro-F1 trung bình 5 sự kiện và độ lệch chuẩn; accuracy, macro-F1 gộp",
     "TTT, TF-IDF + LR, Random Forest, XGBoost"],
    ["**RQ2**", f"LOEO, 4 sự kiện, {CF4['threads']:,} luồng Đúng/Sai; đối chiếu 5-fold CV", "AUROC, macro-F1",
     "Đoán bừa; chép nhãn của câu chuyện đã học"],
    ["**RQ3**", "Theo thời gian; độ trễ kiểm chứng 0, 1, 6 giờ. Nối hai tầng: kiểm 5% số bài", "AP, Precision@k, precision và recall "
     "tại ngưỡng; phần bài thuộc tin sai tìm được", "CF-Twitter-RoBERTa, chọn ngẫu nhiên"],
    ["**RQ4**", f"{FVT['false_posts']} luồng sai với {FVT['true_posts']} luồng đúng; trên đồ thị follow: "
                f"{DF['groups']['Tin sai']['threads']} với {DF['groups']['Tin đúng']['threads']} luồng",
     "Tốc độ phản hồi, số phản hồi, độ sâu, structural virality, đường lan", "Tin đúng"],
], [700, 3000, 3100, 2400], align="llll")
r.para(
    f"**Cách đo RQ3.** Kho tin gồm bài đầu tiên của mỗi câu chuyện đã có kết luận: {PROTOCOL['claims_in_database']} tin, trong đó "
    f"{PROTOCOL['false_claims']} tin sai. Trong {PROTOCOL['scored_posts']:,} bài còn lại có {PROTOCOL['false_posts_scored']} bài thuộc "
    f"tin sai ({pct(PROTOCOL['base_rate'], 2)}). Bài đăng trước khi có kết luận bị tính là bỏ sót. “Bài thuộc tin sai” là bài PHEME xếp "
    "vào một câu chuyện sai, chưa chắc tự nó nêu điều sai; mục 4.4 đo riêng việc này. Cách tính chặt hơn là khớp __đúng câu chuyện__: "
    "bài phải thuộc chính câu chuyện của tin mà nó khớp.")
r.para(
    f"**Cách đo trọn quy trình.** Trong mỗi sự kiện, 5% số bài đứng đầu Tầng 1 (tổng cộng {BY_CF['posts_checked']} bài) được coi là đã có "
    "người kiểm; mọi bài còn lại được so khớp với các bài này, cùng ngưỡng τ. Phép đo làm một lần trên toàn bộ bài của sự kiện, không xét "
    "thứ tự thời gian.")
r.para("**Độ tin cậy.** Khoảng tin cậy (CI) 95% dùng bootstrap lấy mẫu lại theo câu chuyện, vì các bài cùng câu chuyện không độc lập. "
       "RQ1 dùng paired t-test trên 5 sự kiện.")

r.heading("3.4 System Design / Model Design", 3)
r.para(
    f"**Tầng 1: UC-TTT.** Nhóm chọn TTT {cite('ttt')} làm nền vì nó dùng được cả nội dung, cây hội thoại và thời gian trên đúng bộ dữ "
    f"liệu này. Mỗi bài trong cây có vector nội dung h~i~ từ BERT {cite('bert')} và vector uy tín u~i~ mã hoá từ 12 đặc trưng của người "
    "đăng: 4 về hồ sơ (như tick xanh, tuổi tài khoản), 5 về số lượng (như follower, số bài) và 3 tỷ lệ hành vi. Một cổng học được "
    "quyết định mỗi bên được tính bao nhiêu:", after=3)
gate = low(sym("g"), sym("i"))
text_vec, user_vec = low(sym("h"), sym("i")), low(sym("u"), sym("i"))
r.equation(gate + sym(" = σ(", True) + low(sym("W"), sym("g")) + sym("[", True) + text_vec + sym(" ; ", True) + user_vec +
           sym("] + ", True) + low(sym("b"), sym("g")) + sym("),     ", True) + low(sym("z"), sym("i")) + sym(" = ", True) + gate +
           sym(" ⊙ ", True) + text_vec + sym(" + (1 − ", True) + gate + sym(") ⊙ ", True) + user_vec, 2)
r.para("Sau đó, Tree Transformer đọc cây theo quan hệ trả lời, Bi-GRU đọc cây lớn dần theo thời gian, và lớp cuối trả về P(tin đồn). "
       "Sơ đồ chi tiết ở Phụ lục A.4.")
r.para(
    f"**Tầng 2: so khớp.** Độ giống giữa bài p và tin c là trung bình của hai cách đo: TF-IDF bắt từ khoá trùng nhau, MiniLM "
    f"{cite('minilm', 'sbert')} bắt câu cùng nghĩa nhưng khác lời. Mỗi bài được gán với tin giống nhất trong số các tin đã có kết "
    "luận, với t là thời điểm đăng và d là độ trễ kiểm chứng:", after=3)
similarity = sym("s") + sym("(p, c)", True)
r.equation(similarity + sym(" = ", True) + frac(sym("1", True), sym("2", True)) + sym("[", True) + low(sym("cos", True), sym("TF-IDF", True)) +
           sym("(p, c) + ", True) + low(sym("cos", True), sym("MiniLM", True)) + sym("(p, c)],     ", True) + high(sym("c"), sym("*", True)) + sym(" = ", True) +
           under(sym("argmax", True), sym("c: t(c) + d ≤ t(p)", True)) + sym(" ", True) + similarity, 3)
r.para(
    "Bài bị gắn cờ khi tin giống nhất c* là tin sai và độ giống đạt ngưỡng τ. Cách này không cần huấn luyện mô hình lớn, và người dùng "
    f"thấy ngay bài khớp với tin nào. Một bản mở rộng thêm điểm NLI của DeBERTa {cite('deberta', 'nli')} vào hai độ giống trên bằng hồi "
    "quy logistic. **Bản cải tiến** nhắm vào lỗi hay gặp nhất, là nhầm bài cùng sự kiện nhưng khác tin: trừ khỏi vector MiniLM phần trung "
    "bình của các bài cùng sự kiện đã đăng, và so thêm với một câu tóm tắt tin. Câu này đáng lẽ do người kiểm chứng viết; thực nghiệm dùng "
    "tên câu chuyện của PHEME.")
r.para(
    "**Phân tích lan truyền** gồm ba phép đo: tỷ lệ phản hồi đã đăng theo giờ kể từ bài đầu tiên của câu chuyện; số phản hồi, độ sâu "
    "và structural virality của cây trả lời; đường lan trên đồ thị follow. Ở phép đo thứ ba, mỗi người retweet thuộc một trong ba "
    "nhóm: follow người đăng gốc; không follow người đăng gốc nhưng follow một người đã retweet trước đó; hoặc không rõ đường.")
r.para(
    f"**Đối chứng tự phán đúng/sai** gồm 7 baseline và CF-Twitter-RoBERTa, gọi tắt là CF. CF chọn 5 phản hồi đáng chú ý nhất theo uy "
    f"tín người viết và điểm NLI, đưa cùng bài gốc vào Twitter-RoBERTa {cite('tweeteval')}, rồi trộn với 48 đặc trưng mạng xã hội "
    "(Phụ lục A.4).")

r.heading("3.5 Training & Implementation Details", 3)
r.caption("Bảng", "config", "Cấu hình huấn luyện và chạy")
r.table(["Thành phần", "Cấu hình"], [
    ["TTT, UC-TTT", "BERT-base đóng băng (768 chiều); Tree Transformer 6 lớp, 12 đầu; cửa sổ 8 bài; Bi-GRU 128; dropout 0.2. AdamW, "
                    "learning rate 4.2 × 10⁻⁵, weight decay 10⁻⁴, cosine annealing; batch 32; tối đa 35 epoch, dừng sớm sau 8 epoch"],
    ["CF-Twitter-RoBERTa", "Tinh chỉnh toàn bộ, tối đa 256 token. AdamW, learning rate 2 × 10⁻⁵ (phần đọc) và 2 × 10⁻⁴ (đầu ra), "
                           "weight decay 0.01, warm-up rồi cosine; batch 16, tích luỹ 2 bước; tối đa 8 epoch, dừng sớm sau 3 epoch"],
    ["So khớp", "TF-IDF 1–2 từ, tính trên toàn bộ bài gốc (không dùng nhãn); all-MiniLM-L6-v2 giữ nguyên. Ngưỡng τ chọn theo F1 trên 4 "
                f"sự kiện còn lại, trung bình {D0['combined']['mean_threshold']:.2f}"],
    ["Phần cứng", "GPU Tesla T4 (đám mây) cho UC-TTT, CF và NLI trên phản hồi; RTX 3050 4 GB cho so khớp và phân tích lan truyền"],
], [1700, 7300], align="ll")
r.para(
    f"Siêu tham số chính của UC-TTT lấy theo TTT {cite('ttt')}, không tinh chỉnh riêng; checkpoint chọn trên 30% dữ liệu của các sự kiện "
    f"huấn luyện. Công cụ: Python, PyTorch {cite('pytorch')}, Transformers {cite('transformers')}, scikit-learn {cite('sklearn')}, "
    f"LightGBM {cite('lightgbm')}, XGBoost {cite('xgboost')}, NumPy {cite('numpy')}, pandas {cite('pandas')}, SciPy {cite('scipy')}, "
    f"Matplotlib {cite('matplotlib')} và Streamlit {cite('streamlit')}.")

# ---------- 4 ----------
r.heading("4. Experiments and Results", 2)
r.heading("4.1 Experimental Settings", 3)
r.para(
    f"Mọi mô hình được kiểm tra trên các luồng ở {T('data')}; mỗi kết quả lấy từ một lần chạy, seed 42. 7 baseline đúng/sai được học thêm dữ liệu PHEME ngoài 5 sự kiện; "
    "CF thì không. Bootstrap lấy mẫu 1,000 lần cho so khớp và 2,000 lần cho phép đo hai tầng; ở RQ4 là 2,000 lần cho cây trả lời và "
    "5,000 lần cho đồ thị follow. Các kết quả chính tính lại được từ dữ liệu PHEME và dự đoán đã lưu trong repo (Phụ lục A.1).")

r.heading("4.2 Main Quantitative Results", 3)
r.para("**RQ1. Sàng lọc tin đồn trên sự kiện mới**", after=2, keep_next=True, color="1F3A5F")
r.caption("Bảng", "rq1", "Tin đồn hay tin thường (LOEO, 5,447 luồng)")
r.table(["Mô hình", "Đầu vào", "Macro-F1 trung bình (±\u00a0độ\u00a0lệch chuẩn)", "Accuracy gộp", "Macro-F1 gộp"], [
    ["XGBoost", "36 đặc trưng dạng bảng", "50.74% (± 5.10)", "62.11%", "53.89%"],
    ["Random Forest", "8 đặc trưng cây và thời gian", "53.46% (± 4.61)", "59.32%", "56.40%"],
    ["TF-IDF + LR", "Chỉ chữ của bài gốc", "67.60% (± 5.55)", "75.53%", "70.87%"],
    ["TTT, nhóm tái hiện", "Nội dung + cây + thời gian", "67.40% (± 4.78)", "73.21%", "69.78%"],
    ["CF, đầu ra tin đồn", "Bài gốc, 5 phản hồi, 48 đặc trưng",
     f"{pct(CF_R['macro_f1_mean'], 2)} (± {CF_R['macro_f1_std'] * 100:.2f})", pct(CF_R["accuracy_pooled"], 2), pct(CF_R["macro_f1_pooled"], 2)],
    ["**UC-TTT**", "TTT + 12 đặc trưng uy tín", "**69.65% (± 4.00)**", "75.18%", "71.95%"],
    [f"TTT, số công bố {cite('ttt')}", "Nội dung + cây + thời gian", f"{np.mean(PAPER):.2f}% (± {np.std(PAPER):.2f})", "—", "—"],
], [1800, 3100, 2200, 1050, 1050], align="llccc", highlight=(5,), gap=5)
r.note("Bài báo TTT không kèm mã nguồn nên nhóm tự cài lại, dùng BERT đóng băng thay cho lớp mã hoá chữ tự huấn luyện. Cả bản tái hiện và "
       "UC-TTT đều thấp hơn số công bố. So sánh có ý nghĩa là UC-TTT với bản tái hiện, vì hai mô hình chỉ khác phần uy tín người dùng.")
r.box([
    ("Observation", f"UC-TTT cao hơn TTT tái hiện {TESTS['ttt']['mean_f1_difference'] * 100:.2f} điểm, thắng {TESTS['ttt']['events_won']}/5 "
     f"sự kiện (p = {TESTS['ttt']['p_value']:.2f}), và có độ lệch chuẩn nhỏ nhất. TF-IDF chỉ đọc bài gốc đã đạt 67.60%. CF nhỉnh hơn khi gộp "
     f"mọi luồng nhưng rớt còn {pct(CF_R['macro_f1_per_event']['ferguson'], 2)} ở Ferguson."),
    ("Insight", "Phần lớn tín hiệu nằm ở nội dung bài gốc. Uy tín người dùng giúp thêm một ít, chưa đủ để có ý nghĩa thống kê."),
    ("Implication", f"Xem 10% bài có điểm UC-TTT cao nhất ({TRIAGE['posts_checked']} bài) đã chạm tới {TRIAGE['false_stories_reached']}/"
     f"{TRIAGE['false_stories_total']} câu chuyện sai, chọn ngẫu nhiên thì trung bình khoảng {TRIAGE['false_stories_reached_at_random']:.0f}. "
     "Nhưng sàng lọc tốt hơn chưa chắc giúp được người kiểm chứng nhiều hơn; phép đo trọn quy trình ở cuối RQ3 kiểm tra điều này."),
])

r.para("**RQ2. Tự phán đúng/sai trên sự kiện mới**", after=2, keep_next=True, color="1F3A5F")
r.caption("Bảng", "rq2", f"Tin sai hay tin đúng (LOEO, 4 sự kiện, {CF4['threads']:,} luồng)")
r.table(["Mô hình", "Macro-F1 trung bình", "Macro-F1 gộp", "AUROC gộp"], [
    ["TF-IDF + LR (nội dung)", "47.12%", "48.61%", "0.479"],
    ["BERT đóng băng + LR (nội dung)", "53.97%", "53.66%", "0.604"],
    ["LightGBM (đặc trưng mạng xã hội)", "50.00%", "51.13%", "0.511"],
    ["LightGBM + NLI", "50.97%", "52.17%", "0.527"],
    ["XGBoost + NLI", "50.46%", "51.41%", "0.530"],
    ["UC-TTT + NLI", "53.67%", "53.51%", "0.553"],
    ["Kết hợp BERT + LightGBM + NLI", "56.59%", "56.40%", "0.590"],
    ["CF-Twitter-RoBERTa", pct(CF4["macro_f1_event_mean"], 2), pct(CF4["macro_f1_pooled"], 2), f"{CF4['auroc']:.3f}"],
    ["Đoán bừa", "—", "—", "0.500"],
], [3900, 1900, 1700, 1500])
r.box([
    ("Observation", f"AUROC cao nhất chỉ là 0.604. Cũng mô hình CF đó đạt 86.92% accuracy trên 5-fold CV, nơi "
     f"{pct(OVERLAP['share'], 1)} luồng tin đồn kiểm tra có câu chuyện đã nằm trong tập huấn luyện. Không cần mô hình, chỉ chép nhãn của "
     f"luồng cùng câu chuyện đã đạt {pct(OVERLAP['false_vs_true_accuracy_story_lookup_only'], 2)}."),
    ("Insight", "Điểm 5-fold CV không cho biết khả năng phán câu chuyện mới, vì mô hình gần như luôn gặp lại câu chuyện cũ. Ví dụ, CF cho bài "
     f"“…all airspace in the #Sydney city has been shut down” {pct(SEEN['example'], 1)} là tin sai khi đã học câu chuyện này, nhưng chỉ "
     f"{pct(UNSEEN['example'], 1)} khi sự kiện còn mới. Trung vị trên {SPREAD['false_posts']} bài thuộc tin sai là "
     f"{pct(SEEN['median_score_of_false_posts'])} và {pct(UNSEEN['median_score_of_false_posts'])}."),
    ("Implication", "Không nên để mô hình tự gắn nhãn “tin sai” cho sự kiện mới. Ngược lại, nhận ra câu chuyện cũ lại có ích nếu đã có "
     "người kết luận câu chuyện đó. RQ3 đo đúng điều này."),
])

r.para("**RQ3. Truy vết tin đã kiểm chứng**", after=2, keep_next=True, color="1F3A5F")
r.para(
    "So khớp và CF không cùng điều kiện: so khớp được biết trước kết luận của các tin trong kho, còn CF phải tự phán. CF ở đây cho biết "
    "nếu không có người kiểm chứng thì máy làm được đến đâu.", keep_next=True)
r.caption("Bảng", "rq3", "Tìm bài thuộc tin sai khi có kết luận ngay (độ trễ 0 giờ)")
RIGHT = {"tfidf": MATCH["tfidf"], "minilm": MATCH["minilm"], "combined": BASE, "combined_nli": X["matching_nli_delay_0"]}
right_story = lambda m: f"{pct(m['right_story']['precision'])} / {pct(m['right_story']['recall'])}"
rows = []
for key, name in (("tfidf", "TF-IDF"), ("minilm", "MiniLM"), ("combined", "**TF-IDF + MiniLM**"), ("combined_nli", "TF-IDF + MiniLM + NLI"),
                  ("cf_model", "CF (không có kho tin)")):
    m = D0[key]
    rows.append([name, f"{m['ap']:.3f} ({between(D0['bootstrap']['ap_ci95'][key], sign=False)})", pct(m["top_k"]["50"]["precision"]),
                 pct(m["top_k"]["100"]["precision"]), pct(m["at_threshold"]["precision"], 1), pct(m["at_threshold"]["recall"], 1),
                 right_story(RIGHT[key]) if key in RIGHT else "—"])
rows.insert(4, ["Bản cải tiến (mục 3.4)", f"{BETTER['ap']:.3f} ({between(CI['improved']['value']['ap'], sign=False)})", pct(BETTER["p_at_50"]),
                pct(BETTER["p_at_100"]), pct(BETTER["any_story"]["precision"], 1), pct(BETTER["any_story"]["recall"], 1), right_story(BETTER)])
base = PROTOCOL["base_rate"]
rows.append(["Chọn ngẫu nhiên", f"{base:.3f}", pct(base), pct(base), pct(base, 1), "—", "—"])
r.table(["Phương pháp", "AP (CI 95%)", "P@50", "P@100", "Precision tại τ", "Recall tại τ", "Đúng câu chuyện (P\u00a0/\u00a0R)"], rows,
        [2250, 2100, 750, 800, 1000, 900, 1300], highlight=(2,), gap=5)
r.note("P@k: trong k bài nghi ngờ nhất, bao nhiêu phần trăm đúng là bài thuộc tin sai. Cột cuối: precision và recall tại τ khi chỉ tính bài "
       "khớp đúng câu chuyện. Đường P@k đầy đủ ở Hình A1.")
r.caption("Bảng", "delay", "Ảnh hưởng của độ trễ kiểm chứng")
r.table(["Độ trễ", "AP so khớp", "AP của CF", "CI 95% của chênh lệch AP", "P@100 so khớp"], [
    [label, f"{b['combined']['ap']:.3f}", f"{b['cf_model']['ap']:.3f}", between(b["bootstrap"]["diff_combined_minus_cf_ci95"]),
     pct(b["combined"]["top_k"]["100"]["precision"])] for label, b in (("0 giờ", D0), ("1 giờ", D1), ("6 giờ", D6))
], [1300, 1600, 1600, 2800, 1700])
r.box([
    ("Observation", f"Khi có kết luận ngay, trong 100 bài nghi ngờ nhất có {HITS['count']} bài thuộc tin sai, so với "
     f"{D0['cf_model']['top_k']['100']['precision'] * 100:.0f} của CF. Tại ngưỡng, hệ thống gắn cờ {AT['flagged']} bài, tìm lại "
     f"{pct(AT['recall'])} số bài tin sai, nhưng {pct(1 - AT['precision'])} số cờ là nhầm. Tính chặt hơn, chỉ "
     f"{pct(BASE['right_story']['precision'])} số cờ khớp đúng câu chuyện; bản cải tiến nâng lên {pct(BETTER['right_story']['precision'])} "
     f"(CI của mức tăng: {between(GAIN['right_story_precision'], 100, 0)} điểm)."),
    ("Insight", f"{HITS['count']} bài đúng đó trải trên {HITS['distinct_stories']} câu chuyện và chỉ {pct(HITS['near_copy_share'])} gần như "
     "chép nguyên văn, nên so khớp nhận ra cả cách viết khác. Lợi thế này cần kết luận sớm: chậm 1 giờ thì chưa chắc hơn CF, chậm 6 giờ "
     "thì không còn hơn."),
    ("Implication", "Nên dùng để đưa người kiểm chứng đến đúng bài cần xem, không dùng để tự động gỡ bài."),
])
r.para(
    "**Nối hai tầng.** Phép đo trên giả định mọi câu chuyện đều được kiểm chứng. Thực tế chỉ kiểm được một phần, nên câu hỏi là: nếu chỉ kiểm "
    f"5% số bài, nên chọn bài nào, và so khớp giúp thêm được bao nhiêu ({T('twostage')})?", after=4, keep_next=True)
r.caption("Bảng", "twostage", f"Kiểm {BY_CF['posts_checked']} bài (5% mỗi sự kiện) thì tìm được bao nhiêu trong {SPREAD['false_posts']} bài thuộc tin sai")
r.table(["Cách chọn bài để kiểm", "Câu chuyện sai chạm tới", "Chỉ kiểm", "Kiểm + so khớp", "Đúng câu chuyện", "Số bài phải đọc"], [
    [name, f"{m['false_stories_checked']:.0f}/{SPREAD['false_stories']}", pct(m["found_by_checking_only"]), bold.format(pct(m["found_with_matching"])),
     pct(m["found_with_matching_right_story"]), f"{m['posts_to_read']:.0f}"]
    for name, m, bold in ((f"Ngẫu nhiên (trung bình {X['two_stage']['random_repeats']} lần)", RANDOM, "{}"), ("UC-TTT", BY_UC, "{}"),
                          ("**CF, đầu ra tin đồn**", BY_CF, "**{}**"))
], [2900, 1450, 1000, 1300, 1300, 1150], highlight=(2,), gap=5)
r.note("Số bài phải đọc gồm bài đem kiểm và bài bị gắn cờ. Hai cột “Kiểm + so khớp” và “Đúng câu chuyện” khác nhau ở cách tính cờ đúng (mục 3.3).")
MORE = [m["found_with_matching"] / m["found_by_checking_only"] for m in (RANDOM, BY_UC, BY_CF)]
assert 4 <= min(MORE) and max(MORE) < 7.5
r.box([
    ("Observation", f"So khớp nhân số bài tìm được lên khoảng 4 đến 7 lần. Chọn bài bằng CF hơn chọn ngẫu nhiên (CI "
     f"{between(BY_CF['minus_random_ci95'], 100, 0)} điểm) và hơn UC-TTT ({between(TWO['cf_rumour_minus_uc_ttt']['ci95'], 100, 0)}); UC-TTT không "
     f"hơn ngẫu nhiên ({between(BY_UC['minus_random_ci95'], 100, 0)}). Cũng đọc {BY_CF['posts_to_read']} bài theo thứ tự của CF nhưng không so khớp "
     f"thì chỉ tìm được {pct(BY_CF['found_same_effort_without_matching'])}. Nếu chỉ tính đúng câu chuyện, CF vẫn hơn ngẫu nhiên "
     f"({between(BY_CF['minus_random_right_story_ci95'], 100, 0)}), còn so với UC-TTT thì chưa chắc "
     f"({between(TWO['cf_rumour_minus_uc_ttt']['right_story_ci95'], 100, 0)})."),
    ("Insight", f"UC-TTT chạm nhiều câu chuyện sai hơn ngẫu nhiên, nhưng phần lớn là câu chuyện nhỏ: tất cả chỉ có {BY_UC['posts_in_those_stories']} bài, "
     f"so với khoảng {RANDOM['posts_in_those_stories']:.0f} khi chọn ngẫu nhiên và {BY_CF['posts_in_those_stories']} của CF. Sàng lọc tin đồn tốt hơn "
     "vì vậy không đồng nghĩa với chọn bài tốt hơn."),
    ("Implication", "Nên dùng CF để chọn bài, rồi so khớp để tìm nốt. Lựa chọn này dựa trên chính 5 sự kiện đang xét nên cần kiểm lại trên dữ "
     "liệu khác."),
])

r.para("**RQ4. Tin sai có lan khác tin đúng không?**", after=2, keep_next=True, color="1F3A5F")
GROUPS, GAP = DF["groups"], DF["false_minus_true"]
r.caption("Bảng", "rq4", "Cách lan của tin sai và tin đúng")


def spread_row(label, key, fmt, scale=1.0, digits=1):
    v = FVT[key]
    return [label, fmt(v["false"]), fmt(v["true"]), between(v["diff_ci95"], scale, digits) + (" điểm" if scale == 100 else "")]


def follow_row(label, key, fmt, scale=100.0, digits=0):
    return [label, fmt(GROUPS["Tin sai"][key]), fmt(GROUPS["Tin đúng"][key]),
            between(GAP[key]["ci95"], scale, digits) + (" điểm" if scale == 100 else "")]


rq4 = [
    spread_row("Phản hồi đã có sau 1 giờ", "replies_within_1h", pct, 100, 0),
    spread_row("Phản hồi đã có sau 6 giờ", "replies_within_6h", pct, 100, 0),
    spread_row("Số phản hồi mỗi bài", "replies_per_post", lambda v: f"{v:.1f}"),
    spread_row("Độ sâu cây trả lời", "max_depth", lambda v: f"{v:.1f}"),
    spread_row("Structural virality", "structural_virality", lambda v: f"{v:.2f}", digits=2),
    follow_row("Người retweet follow thẳng người đăng gốc", "direct", pct),
    follow_row("Người retweet thấy qua người đăng lại", "relayed", pct),
    follow_row("Độ sâu trên đồ thị follow", "max_depth", lambda v: f"{v:.1f}", 1, 1),
]
assert all(row[3].startswith("−") and "đến +" in row[3] for row in rq4)     # mọi khoảng tin cậy đều chứa 0
r.table(["Chỉ số", "Tin sai", "Tin đúng", "Chênh lệch sai − đúng (CI 95%)"], rq4, [3700, 1100, 1100, 3100], gap=5)
r.note(f"5 dòng đầu: {FVT['false_posts']} luồng sai, {FVT['true_posts']} luồng đúng. 3 dòng cuối: {GROUPS['Tin sai']['threads']} và "
       f"{GROUPS['Tin đúng']['threads']} luồng có từ {DF['min_retweeters']} người retweet.")
r.figure("claim_spread_curve.png", 9.6)
r.caption("Hình", "curve", "Tỷ lệ phản hồi đã đăng theo thời gian kể từ bài đầu tiên của câu chuyện.")
r.box([
    ("Observation", f"Cả {len(rq4)} khoảng tin cậy đều chứa 0: chưa thấy tin sai lan khác tin đúng."),
    ("Insight", "Chỉ nhìn cách lan thì khó nhận ra tin sai, phù hợp với kết quả của RQ2. Các khoảng còn rộng nên chưa thể loại trừ khác "
     "biệt nhỏ."),
    ("Implication", "Điều thay đổi được là tốc độ kiểm chứng. Nếu kết luận có sau 30 phút, hệ thống cảnh báo kịp "
     f"{pct(WARN['0.5']['system'])} số phản hồi của tin sai; sau 1 giờ còn {pct(WARN['1']['system'])}, sau 6 giờ còn {pct(WARN['6']['system'])}. "
     f"Mức tối đa, khi tìm ra mọi bài, là {pct(WARN['0.5']['if_every_post_were_found'])}, {pct(WARN['1']['if_every_post_were_found'])} và "
     f"{pct(WARN['6']['if_every_post_were_found'])}."),
])

r.heading("4.3 Main Qualitative Results", 3)
r.caption("Bảng", "cases", "Bốn trường hợp điển hình (trích rút gọn)")
r.table(["Loại", "Tin đã kiểm chứng là sai", "Bài đăng được xét", "Độ giống"], [
    ["Bắt đúng dù khác lời", "“The co-pilot of the Germanwings Airbus was a convert to Islam…”",
     "“…Co-Pilot of Germanwings Airbus Was MUSLIM CONVERT…”", "0.59"],
    ["Bài đính chính cũng bị gắn cờ", "“SYDNEY AIRSPACE CLOSED”",
     "“Sydney airspace wasn't closed… Myths around #sydneysiege debunked.”", "0.53"],
    ["Nhầm vì khác con số", "“148 passengers were on board #GermanWings Airbus A320…”",
     "“…A320 has crashed in the French Alps with 142 passengers on board”", "0.70"],
    ["Bỏ sót", "“Most compelling image… courtesy of Banksy.”", "“Great picture by Banksy. So simple, yet so powerful.”", "0.35"],
], [1900, 3100, 3200, 900], align="lllc")
r.para(
    f"{F('timeline')} đặt từng bài lên trục thời gian. Tin “cơ phó đã cải đạo” bùng lên sau khoảng 2–4 giờ, nên kiểm chứng trong giờ đầu "
    f"vẫn kịp. Tin về bức tranh Banksy chỉ bắt được {BANKSY['flagged']}/{BANKSY['posts']} bài: bài đầu tiên chỉ viết “most compelling image”, không nói tranh vẽ "
    f"gì, và ít nhất {BANKSY['denials']} bài sau đó là đính chính (“isn't by Banksy”).", keep_next=True)
r.figure("claim_story_timelines.png", 14.0)
r.caption("Hình", "timeline", "Sáu câu chuyện sai có nhiều bài nhất. Mỗi dấu là một bài đăng: chấm tròn là bắt được, dấu chéo là bỏ sót.")
example = DF["example"]
r.para(
    f"{F('follow')} vẽ một luồng tin sai điển hình với {example['retweeters']} người retweet: {pct(example['direct'])} follow thẳng người "
    f"đăng gốc, {pct(example['relayed'])} không follow người đăng gốc nhưng follow một người đã đăng lại, phần còn lại không rõ đường. Tính "
    f"trung bình trên {GROUPS['Tin sai']['threads']} luồng sai, chỉ ba tài khoản chuyển tiếp nhiều nhất đã chạm tới "
    f"{pct(GROUPS['Tin sai']['bridge3'])} nhóm thứ hai. Khi cần đính chính, đây là những tài khoản nên liên hệ trước; đồ án chưa đo hiệu quả "
    "của việc này.", keep_next=True)
r.figure("diffusion_example.png", 7.6)
r.caption("Hình", "follow", "Đường lan có thể của một luồng tin sai. Cạnh nối hai người có quan hệ follow và đăng lại theo đúng thứ tự; "
                            "chấm ở vòng ngoài không nối được về người đăng gốc.")
r.para(
    f"**Dashboard truy vết ({F('dashboard')}).** __Người dùng:__ người kiểm chứng hoặc kiểm duyệt nội dung. __Đầu vào:__ một tin sai chọn "
    "trong kho hoặc một câu tự nhập, cùng ngưỡng độ giống và thời điểm có kết luận. __Đầu ra:__ danh sách bài liên quan xếp theo độ giống, "
    "số tài khoản, số phản hồi, phần phản hồi còn kịp cảnh báo và đường lan theo thời gian. Dashboard thuộc Level 3 (input → prediction) vì "
    "nhận tin mới và chấm trực tiếp trên 5,447 bài.", keep_next=True)
r.figure("demo_tracing_screenshot.png", 12.0, crop=(0, 0.205, 1, 0.94))
r.caption("Hình", "dashboard", "Dashboard truy vết với một tin sai trong vụ Sydney Siege.")

r.heading("4.4 Empirical Analyses", 3)
r.para(
    "**Ablation Study.** __Tầng 1:__ bỏ nhóm số lượng (follower, số bài…) làm macro-F1 giảm mạnh nhất (−4.51 điểm); chỉ dùng thông tin người "
    "đăng gốc giảm 3.20; bỏ Bi-GRU giảm 3.32, bỏ Tree Transformer giảm 1.64; bỏ nhóm hồ sơ gần như không đổi (+0.09) (Phụ lục A.3). __Tầng 2:__ ghép TF-IDF với "
    f"MiniLM cho AP {D0['combined']['ap']:.3f}, cao hơn từng thành phần ({D0['tfidf']['ap']:.3f} và {D0['minilm']['ap']:.3f}); thêm NLI không "
    f"tăng AP ({D0['combined_nli']['ap']:.3f}). Bớt phần chung của sự kiện nâng AP lên {MATCH['event_mean_removed']['ap']:.3f}; thêm cả câu tóm tắt "
    f"thì recall đúng câu chuyện tăng từ {pct(BASE['right_story']['recall'])} lên {pct(BETTER['right_story']['recall'])}, còn mức tăng AP chưa chắc chắn "
    f"(CI {between(GAIN['ap'])}) (Bảng A7). Nhân thêm P(tin đồn) của UC-TTT vào điểm so khớp làm AP giảm còn "
    f"{LINK['ap_matching_times_p_rumour']:.2f}, nên Tầng 1 chỉ dùng để chọn bài cần kiểm.")
r.para(
    "**Error Analysis.** Nhãn PHEME cho biết bài thuộc câu chuyện nào, không cho biết bài nói gì về điều sai. Vì vậy "
    f"{ST['flagged']} bài bị gắn cờ được gán thêm nhãn nội dung: __lan tin__ (nêu điều sai như một thông tin), __đính chính__ (bác bỏ hoặc đưa "
    "thông tin thay thế) và __khác__ (không nêu điều đó). **Nhãn chính do 5 thành viên nhóm gán**, mỗi bài một người, đọc qua bản dịch máy. Để đối "
    f"chiếu, hai trợ lý AI Claude {cite('claude')} và Gemini {cite('gemini')} gán riêng theo cùng hướng dẫn (Phụ lục A.6). Nhóm khớp Claude "
    f"{pct(GROUP['vs_claude']['agreement'])} (Cohen’s κ = {GROUP['vs_claude']['cohen_kappa']:.2f} {cite('kappa')}) và Gemini "
    f"{pct(GROUP['vs_gemini']['agreement'])} (κ = {GROUP['vs_gemini']['cohen_kappa']:.2f}); hai AI khớp nhau {pct(GEMINI['agreement'])}.", keep_next=True)
r.caption("Bảng", "labels", "Nội dung các bài bị gắn cờ, theo nhãn của nhóm và của hai trợ lý AI")
r.table(["Loại bài", "Nhóm", "Claude", "Gemini", "Trong 100 bài điểm cao nhất (Nhóm / Claude / Gemini)"], [
    [name, *(f"{side['labels_all'][k]} ({pct(side['labels_all'][k] / ST['flagged'])})" for side in (GROUP, ST, GEMINI)),
     " / ".join(str(side["labels_top100"][k]) for side in (GROUP, ST, GEMINI))] for name, k in KINDS
], [1500, 1500, 1500, 1500, 3000])
r.para(
    f"Theo nhãn của nhóm, {pct(GROUP['labels_all']['lan'] / ST['flagged'])} số cờ là bài lan tin; hai AI chỉ cho 31–32%. Cả ba bộ nhãn đều cho thấy "
    "chưa đến một nửa số cờ là bài lan tin, và tỷ lệ này cao hơn hẳn ở 100 bài đầu danh sách. "
    f"Trong {AGAINST['posts']} bài mà nhóm chọn khác cả hai AI, {AGAINST['group_lan_ai_khac']} bài nhóm chọn “lan tin” còn hai AI chọn “khác”, thường là "
    "bài cùng sự kiện nhưng không nhắc điều sai. Vì vậy con số của nhóm có thể hơi cao.")
FIX = GROUP["detect_correction"]["keyword_or_nli_both"]
r.para("**Failure Analysis.** Bốn kiểu sai lặp lại:", after=3, keep_next=True)
r.item("**Bài đính chính bị gắn cờ như bài lan tin**, vì dùng cùng từ ngữ. Quy tắc tốt nhất nhóm thử (từ phủ định hoặc NLI hai chiều) bắt được "
       f"{FIX['correct']}/{GROUP['labels_all']['dinh_chinh']} bài đính chính theo nhãn của nhóm, nhưng báo tới {FIX['predicted']} bài. Quy tắc được "
       "chọn trên chính tập này nên con số còn lạc quan.")
r.item("**Cùng sự kiện, khác tin.** Với tin “Michael Brown bị bắn 10 phát”, cả 25 bài bị gắn cờ đều không nhắc con số đó. Precision ở Ferguson vì vậy "
       "bằng 0.")
r.item("**Khác con số.** “148 hành khách” và “142 hành khách” có độ giống 0.70.")
r.item(f"**Bỏ sót.** {PROTOCOL['false_posts_scored'] - round(AT['recall'] * PROTOCOL['false_posts_scored'])}/{PROTOCOL['false_posts_scored']} bài "
       "thuộc tin sai không bị gắn cờ, trong đó có gần hết các bài về bức tranh Banksy.", after=6)
lo, hi = D0["bootstrap"]["ap_ci95"]["combined"]
r.para(
    f"**Statistical Analysis.** RQ1: UC-TTT hơn Random Forest và XGBoost rõ rệt (p ≤ 0.003), nhưng chưa có ý nghĩa thống kê so với TTT "
    f"(p = {TESTS['ttt']['p_value']:.2f}) và TF-IDF (p = {TESTS['tfidf_source']['p_value']:.2f}). Kết quả này đến từ một lần chạy; ở ba lần chạy "
    f"trước của nhóm, với cấu hình hoặc tập luồng khác, mức chênh giữa UC-TTT và TTT dao động từ −0.7 đến +3.1 điểm. RQ3: chênh lệch AP với CF chắc chắn dương khi "
    f"độ trễ bằng 0 (CI {between(D0['bootstrap']['diff_combined_minus_cf_ci95'])}), không còn chắc chắn từ 1 giờ. Chỉ có "
    f"{SPREAD['false_stories']} câu chuyện sai nên khoảng tin cậy rộng: AP {AP0:.2f} có CI từ {lo:.2f} đến {hi:.2f}.")
r.para("**Complexity Analysis.** So khớp không cần huấn luyện lại khi có tin mới: chỉ mã hoá tin đó rồi so với các bài.", after=3, keep_next=True)
r.caption("Bảng", "cost", "Chi phí tính toán")
r.table(["Thành phần", "Thời gian", "Phần cứng, bộ nhớ GPU"], [
    ["UC-TTT, 5 lần huấn luyện", "38.2 phút", "Tesla T4, khoảng 2.1 GB"],
    ["CF-Twitter-RoBERTa, 5 lần huấn luyện", "31.9 phút", "Tesla T4, khoảng 5.8 GB"],
    ["NLI cho 98,929 phản hồi của cả 9 sự kiện PHEME", "khoảng 6 phút", "Tesla T4, khoảng 4.5 GB"],
    ["So khớp và đánh giá toàn bộ RQ3", "vài phút", "RTX 3050 Laptop 4 GB"],
], [4200, 1900, 2900], align="lcl", gap=5)
r.note("Thời gian của UC-TTT và CF lấy từ nhật ký huấn luyện. Bộ nhớ GPU và thời gian chạy NLI là số nhóm ghi nhận, không có trong nhật ký đã lưu.")

# ---------- 5 ----------
r.heading("5. Discussion", 2)
r.para("**So với giả thuyết.**", after=3, keep_next=True)
r.item("**H1 được ủng hộ một phần.** UC-TTT cao và ổn định hơn bản không có uy tín người dùng, nhưng mức chênh chưa đủ chắc chắn. Uy tín là tín "
       "hiệu phụ, không thay được nội dung; và năm sự kiện là quá ít để khẳng định mạnh hơn. Phép đo trọn quy trình còn cho thấy một điểm F1 cao hơn "
       "ở bước đầu có thể không mang lại lợi ích gì cho người dùng cuối.")
r.item("**H2 không được ủng hộ.** Cách hiểu hợp lý nhất là sự thật của một tin nằm ngoài văn bản. Bài đăng và phản hồi cho biết mọi người nói gì và phản "
       "ứng ra sao, không cho biết điều gì đã thực sự xảy ra. Vì vậy, thêm đặc trưng mạng xã hội hay lời bác bỏ vẫn không đủ.")
r.item("**H3 được ủng hộ khi kiểm chứng nhanh.** Con người làm phần khó một lần, máy làm phần lặp lại. Tốc độ kiểm chứng ảnh hưởng đến kết quả "
       "nhiều hơn hẳn việc thêm một mô hình phức tạp như NLI.")
r.item(f"**H4 chưa được ủng hộ.** Kết quả này khác Vosoughi và cộng sự {cite('vosoughi')} nhưng không bác bỏ họ: dữ liệu ở đây nhỏ hơn nhiều, chỉ "
       "gồm tin trong khủng hoảng, và phần lớn phép đo dựa trên cây trả lời thay vì chuỗi retweet. Chính nghiên cứu đó cũng ghi nhận khác "
       "biệt ở tin về khủng bố và thiên tai nhỏ hơn ở tin chính trị.", after=6)
r.para(
    "**Bài học.** (1) Khi nhãn gán theo câu chuyện, phải chia dữ liệu theo câu chuyện hoặc sự kiện; nếu không, điểm cao chỉ cho thấy mô hình gặp "
    "lại điều đã học. (2) “Bài thuộc tin sai” khác với “bài đang lan tin sai”. Nếu chỉ báo cáo AP theo nhãn có sẵn, nhóm đã nói quá mức hữu ích "
    "của hệ thống.")
r.para("**So với mục tiêu.** Cả năm tác vụ đều hoàn thành ở mức nguyên mẫu. Điểm làm tốt là đánh giá trên sự kiện mới và theo đúng trình tự thời "
       "gian, và các kết quả chính đều tính lại được. Các hạn chế chính:", after=3)
r.item("Hệ thống không phát hiện được tin chưa ai kiểm chứng, và cần người duyệt vì hơn một nửa số cờ là nhầm.")
r.item("Kho tin và kết luận được mô phỏng từ nhãn PHEME. Phép đo theo thời gian giả định mọi câu chuyện đều được kiểm chứng; phép đo hai tầng bỏ giả "
       "định đó nhưng không xét thứ tự thời gian.")
r.item("CF được chọn cho Tầng 1, và bản so khớp cải tiến được chọn trong 7 cách kết hợp, sau khi xem kết quả trên chính 5 sự kiện này, nên mức tăng "
       "có thể lạc quan.")
r.item("TF-IDF tính trọng số từ trên toàn bộ bài gốc, kể cả bài đăng sau. MiniLM không có điểm này và vẫn đạt AP "
       f"{D0['minilm']['ap']:.3f}.")
r.item("Nhãn nội dung ở mục 4.4 chỉ có một người gán mỗi bài, đọc qua bản dịch máy, nên chưa đo được mức khớp giữa người với người.")
r.item("Quan hệ follow được thu thập sau sự kiện, nên chỉ cho biết ai có thể đã thấy tin từ ai.", after=6)

# ---------- 6 ----------
r.heading("6. Conclusion and Future Work", 2)
r.heading("6.1 Conclusion", 3)
r.para(
    "Đồ án xây dựng và đánh giá quy trình kiểm chứng một lần, truy vết cả đợt lan truyền của tin sai trên mạng xã hội. Ba kết quả chính: "
    "(1) trên sự kiện mới, cả 8 mô hình đều chưa tách được tin sai khỏi tin đúng ở mức dùng được; (2) khi có kết luận sớm, so khớp nội dung tìm "
    f"các bài liên quan tốt hơn hẳn để máy tự phán (AP {AP0:.2f} so với {AP_CF:.2f}), và chỉ cần kiểm 5% số bài để tìm được "
    f"{pct(BY_CF['found_with_matching'])} số bài thuộc tin sai, nhưng lợi thế này mất dần khi kết luận đến muộn; (3) chưa thấy tin sai lan khác tin "
    "đúng. Mục tiêu chung đạt được ở mức nguyên mẫu: hệ thống thu hẹp danh sách bài cần xem, còn quyết định cuối cùng "
    "thuộc về con người.")
r.heading("6.2 Future Work", 3)
r.item("**Tách bài lan tin với bài đính chính:** cần thêm nhãn, mỗi bài nhiều người gán, để huấn luyện và đánh giá một bộ phân loại thái độ.")
r.item("**So khớp chính xác hơn:** xét riêng con số và tên riêng để tránh nhầm kiểu 142 và 148 hành khách.")
r.item("**Đánh giá với người dùng thật:** đưa quy trình hai tầng cho người kiểm chứng dùng trên dòng dữ liệu thời gian thực, đo thời gian tiết kiệm "
       "được.")
r.item("**Tiếng Việt:** xây kho tin đã kiểm chứng tiếng Việt và dùng mô hình so khớp đa ngôn ngữ.", after=6)

# ================= Phụ lục (dựng trước để gom trích dẫn, References đặt lên trên sau) =================
before_appendix = len(r.doc.element.body)
r.heading("Appendices", 2, new_page=True)
r.heading("A. Technical Details", 3)
r.heading("A.1 Mã nguồn và cách chạy lại", 4)
r.para("Repository ghi ở trang đầu. Dữ liệu PHEME phải tải riêng theo README. Các lệnh dưới đây tính lại các kết quả chính từ dữ liệu đó và dự "
       "đoán đã lưu, không huấn luyện lại mô hình lớn:", after=3)
r.table(["Lệnh", "Kết quả"], [
    ["python experiments/run_claim_matching.py", "RQ3: results/claim_matching/metrics.json, predictions.csv"],
    ["python experiments/run_pipeline_extensions.py", "RQ3 nối hai tầng, bản cải tiến, phần cảnh báo kịp ở RQ4, Bảng A7: "
     "results/claim_matching/extensions.json"],
    ["python experiments/analyze_diffusion.py", "RQ4, đồ thị follow: results/diffusion/summary.json"],
    ["python experiments/verify_report_numbers.py", "RQ1, RQ2 và cây trả lời của RQ4: results/claim_matching/report_checks.json"],
    ["python experiments/eval_stance.py", "Mục 4.4, nhãn nội dung: results/claim_matching/stance_eval.json"],
    ["streamlit run demo/app.py", "Dashboard"],
    ["pytest tests", "Kiểm thử tự động"],
], [4200, 4800], align="ll")
r.para("Phần cốt lõi của so khớp theo thời gian (src/models/claim_matcher.py): mỗi bài chỉ được so với tin đã có kết luận.", after=3, keep_next=True)
r.code('''
available = (claim_times[None, :] + delay) <= post_times[:, None]
for column, post_index in enumerate(claim_ids):
    available[post_index, column] = False      # bài không tự khớp với chính nó
masked = np.where(available, similarity, -np.inf)
best = masked.argmax(axis=1)
best[~available.any(axis=1)] = -1
''')
r.heading("A.2 Siêu tham số và nhật ký huấn luyện", 4)
r.para(
    f"Siêu tham số chính ở {T('config')}. Bổ sung: UC-TTT dùng lớp ẩn 600, cắt gradient ở 1.0 và hàm mất mát cross-entropy không trọng số; CF dùng "
    "label smoothing 0.05 và trọng số 1.2 cho đầu ra đúng/sai; bản so khớp thêm NLI dùng hồi quy logistic với C = 0.5. Nhật ký huấn luyện của "
    "UC-TTT, CF và hai biến thể GRL nằm ở results/log/.")
r.heading("A.3 Bảng và hình bổ sung", 4)
r.caption("Bảng", "", "Macro-F1 của UC-TTT và TTT theo sự kiện (LOEO)", prefix="A1")
fold_f1 = {name: {f["test_event"]: f["test_macro_f1"] for f in run["folds"]} for name, run in (("uc", UC), ("ttt", TTT))}
r.table(["Mô hình", *(name for _, name in EVENTS)], [
    ["TTT, nhóm tái hiện", *(pct(fold_f1["ttt"][e], 2) for e, _ in EVENTS)],
    ["UC-TTT", *(pct(fold_f1["uc"][e], 2) for e, _ in EVENTS)],
    ["Chênh lệch (điểm)", *(f"{(fold_f1['uc'][e] - fold_f1['ttt'][e]) * 100:+.2f}".replace("-", "−") for e, _ in EVENTS)],
    [f"TTT, số công bố {cite('ttt')}", *(f"{v:.2f}%" for v in PAPER)],
], [2000, 1400, 1400, 1300, 1500, 1500])
r.caption("Bảng", "", "Ablation của UC-TTT: bản đầy đủ và 12 biến thể (LOEO, 5,447 luồng)", prefix="A2")
ABLATION = load("results/ablation/ablation_summary.json")["variants"]
CONTEXT, STANCE = "results/ctx_combined_outputs/ucttt_gated_ctx", "results/stance_outputs/ucttt_gated_stance"


def ablation_row(name, features, run):
    scores = [f.get("macro_f1", f.get("test_macro_f1")) for f in run["folds"]]
    change = f"{(np.mean(scores) - ABLATION['full']['mean_loeo']['macro_f1']) * 100:+.2f}".replace("-", "−")
    return [name, features, f"{pct(np.mean(scores), 2)} (± {np.std(scores) * 100:.2f})", pct(run["pooled"]["macro_f1"], 2),
            "—" if run is ABLATION["full"] else change]


r.table(["Cấu hình", "Số đặc trưng", "Macro-F1 trung bình", "Macro-F1 gộp", "Thay đổi"], [
    *(ablation_row(name, str(ABLATION[key]["user_input_dim"]), ABLATION[key]) for name, key in (
        ("**UC-TTT đầy đủ**", "full"), ("Bỏ nhóm hồ sơ", "without_profile"), ("Bỏ nhóm tỷ lệ", "without_ratios"),
        ("Bỏ nhóm số lượng", "without_counts"), ("Chỉ nhóm hồ sơ", "profile_only"), ("Chỉ nhóm tỷ lệ", "ratios_only"),
        ("Chỉ nhóm số lượng", "counts_only"), ("Chỉ dùng người đăng gốc", "source_only"),
        ("Bỏ Tree Transformer", "without_tree_transformer"), ("Bỏ Bi-GRU", "without_temporal_gru"))),
    ablation_row("Thêm ngữ cảnh phản hồi", "15", load(CONTEXT + "_events5_results.json")),
    ablation_row("Thêm thái độ phản hồi", "12 + 5", load(STANCE + "_events5_results.json")),
    ablation_row("Thêm ngữ cảnh và thái độ phản hồi", "15 + 5", load(CONTEXT + "_stance_events5_results.json")),
], [3200, 1300, 2000, 1400, 1100], highlight=(0,))
r.caption("Bảng", "", "So khớp theo từng sự kiện (độ trễ 0 giờ, tại ngưỡng τ)", prefix="A3")
PER = D0["combined"]["per_event"]
r.table(["Sự kiện", "Bài thuộc tin sai", "Số cờ", "Precision", "Recall", "AP"], [
    [name, str(PER[e]["false_posts"]), str(PER[e]["flagged"]), pct(PER[e]["precision"]), pct(PER[e]["recall"]), f"{PER[e]['ap']:.2f}"]
    for e, name in EVENTS
], [2700, 1700, 1100, 1200, 1200, 1100])
r.caption("Bảng", "", "Lan truyền và tín hiệu bác bỏ theo 4 nhóm nhãn", prefix="A4")
r.table(["Nhóm", "Số luồng", "Phản hồi trung vị (phút)", "Structural virality", "Điểm mâu thuẫn NLI trung bình", "Luồng có bác bỏ mạnh"], [
    ["Tin thường", "3,584", "29.3", "2.82", "19.45%", "59.5%"],
    ["Sai", "360", "15.5", "2.47", "16.84%", "58.1%"],
    ["Đúng", "963", "13.8", "2.45", "14.63%", "52.5%"],
    ["Chưa xác minh", "540", "16.0", "2.71", "18.07%", "58.9%"],
], [1600, 1000, 1700, 1400, 1800, 1600], gap=5)
r.note("Phản hồi trung vị: trung vị theo luồng của thời gian từ bài gốc đến phản hồi. Bác bỏ mạnh: có ít nhất một phản hồi trong 24 giờ đầu với P(mâu thuẫn) > 0.6. "
       "Phản hồi đến nhanh là đặc điểm chung của tin đồn, không riêng tin sai.")
r.caption("Bảng", "", "Mô hình tự phán trên 5-fold CV (chịu ảnh hưởng của việc gặp lại câu chuyện cũ)", prefix="A5")
r.table(["Mô hình", "Sai hay đúng (Acc / F1)", "4 lớp (Acc / F1)", "Có phải tin sai (Acc / AUROC / Lift top 5%)"], [
    ["MT-TTT", "82.24% / 76.81%", "75.84% / 59.81%", "92.53% / 0.852 / 8.01×"],
    ["MT-UC-TTT + NLI", "81.86% / 76.69%", "76.26% / 60.82%", "93.46% / 0.857 / 8.18×"],
    ["CF-Twitter-RoBERTa", "86.92% / 82.99%", "81.46% / 70.16%", "95.32% / 0.918 / 10.74×"],
], [2200, 2100, 2100, 2800], gap=5)
r.note(f"Đoán “không phải tin sai” cho mọi luồng đã đạt {pct(C['always_not_false_accuracy'], 2)} accuracy ở cột cuối. MT: bản học đa nhiệm, hai đầu ra "
       "tin đồn và đúng/sai.")
r.caption("Bảng", "", "Xác suất tin sai trên toàn bộ 5,447 luồng ở sự kiện mới (LOEO)", prefix="A6")
r.table(["Mô hình", "Sai hay đúng, macro-F1 trung bình", "AUROC / F1 lớp sai", "Lift top 5% / Recall top 10%"], [
    ["MT-TTT", "50.27%", "0.550 / 4.64%", "1.67× / 15.3%"],
    ["P(tin đồn) của UC-TTT × mô hình kết hợp", "52.83%", "0.667 / 16.70%", "2.00× / 18.6%"],
    ["CF-Twitter-RoBERTa", "49.73%", "0.731 / 8.88%", "2.23× / 21.4%"],
    ["CF + GRL (λ = 0.15)", "50.20%", "0.734 / 11.17%", "2.73× / 27.5%"],
    ["CF + GRL (λ = 0.30)", "46.32%", "0.724 / 8.40%", "1.95× / 22.2%"],
], [3400, 2000, 1900, 1900], gap=5)
v3, v4 = C["loeo_ranking"]["cf_no_dear"]["p_misinfo_joint"], C["loeo_ranking"]["dear_lam015"]["p_misinfo_joint"]
assert all(v4["auroc_per_event"][e] < v3["auroc_per_event"][e] for e, _ in EVENTS)
r.note(f"GRL (Gradient Reversal Layer {cite('dann')}, trong code là DEAR-GRL) nhằm giảm phụ thuộc vào sự kiện, gợi ý từ {cite('dear')}. Nó chưa cho thấy cải "
       f"thiện: AUROC gộp chỉ tăng {v4['auroc_pooled'] - v3['auroc_pooled']:.3f}, còn AUROC giảm ở cả 5 sự kiện. Chỉ dùng P(tin đồn) của CF đã đạt "
       f"AUROC {C['loeo_ranking']['cf_no_dear']['p_rumour']['auroc_pooled']:.3f}.")
r.caption("Bảng", "", "Các cách so khớp đã thử (tại ngưỡng τ; P / R là precision / recall)", prefix="A7")
TRIED = (("**TF-IDF + MiniLM (kết quả chính)**", "current"), ("TF-IDF tính riêng từng sự kiện", "tfidf_per_event"),
         ("Bớt phần chung của sự kiện", "event_mean_removed"), ("Hai cách trên cùng lúc", "tfidf_per_event_and_mean_removed"),
         ("Chỉ so với câu tóm tắt tin", "summary_only"), ("Thêm câu tóm tắt tin", "with_summary"),
         ("**Bớt phần chung + câu tóm tắt (bản cải tiến)**", "improved"))
r.table(["Cách so khớp", "AP", "P@100", "Bài thuộc tin sai (P / R)", "Đúng câu chuyện (P / R)", "AP khi chậm 1 giờ"], [
    [name, f"{m['ap']:.3f}", pct(m["p_at_100"]), f"{pct(m['any_story']['precision'], 1)} / {pct(m['any_story']['recall'], 1)}",
     f"{pct(m['right_story']['precision'], 1)} / {pct(m['right_story']['recall'], 1)}", f"{X['matching']['1'][key]['ap']:.3f}"]
    for name, key in TRIED for m in (MATCH[key],)
], [3300, 750, 800, 1650, 1650, 1050], highlight=(0,), gap=5)
r.note(f"Bản cải tiến so với kết quả chính, CI 95% của mức tăng: AP {between(GAIN['ap'])}; đúng câu chuyện: precision "
       f"{between(GAIN['right_story_precision'], 100, 0)} điểm, recall {between(GAIN['right_story_recall'], 100, 0)} điểm. “TF-IDF tính riêng từng sự kiện” "
       "dùng cả bài đăng sau. Các con số ở mục 4.4 về 424 cờ và nhãn nội dung thuộc về kết quả chính.")
r.figure("claim_matching_ranking.png", 10.2)
r.caption("Hình", "", "Tỷ lệ đúng là bài thuộc tin sai theo số bài nghi ngờ nhất được đem kiểm tra (độ trễ 0 giờ).", prefix="A1")
r.para(
    f"**Giải thích TreeSHAP** {cite('shap')}, theo hướng của {cite('patel')}. Hình A2 và A3 giải thích một mô hình LightGBM phụ chỉ dùng 48 đặc trưng mạng xã "
    "hội và NLI (AUROC 0.597 trên 5-fold CV, 0.523 trên LOEO), không phải CF hay phương pháp so khớp. Vì mô hình này yếu, hình chỉ mô tả cách nó ra "
    "quyết định, không cho biết điều gì khiến một tin là sai.", keep_next=True)
r.figure("shap_global_resolved_vs_true.png", 15.6, crop=(0, 0.09, 1, 0.94))
r.caption("Hình", "", "TreeSHAP toàn cục của mô hình LightGBM phụ (1,307 luồng Đúng/Sai).", prefix="A2")
r.figure("shap_local_cases_stage2.png", 15.6, crop=(0, 0.13, 1, 1))
r.caption("Hình", "", "TreeSHAP cục bộ trên ba luồng tin sai.", prefix="A3")

r.heading("A.4 Kiến trúc chi tiết", 4)
r.figure("ucttt_architecture.png", 15.6, crop=(0.01, 0.14, 1, 0.9))
r.caption("Hình", "", "Kiến trúc UC-TTT.", prefix="A4")
r.para(
    "**CF-Twitter-RoBERTa.** Mỗi phản hồi x~i~ của người viết u được chấm theo công thức (4) và (5). Năm phản hồi điểm cao nhất, kèm nhãn bác bỏ hoặc xác nhận "
    "và thời điểm, được ghép sau bài gốc để Twitter-RoBERTa đọc. Kết quả được trộn qua một cổng với 48 đặc trưng: uy tín tác giả và đám đông (16), cấu "
    "trúc cây (12), NLI của cộng đồng (10) và NLI có trọng số uy tín (10). Mô hình có hai đầu ra: tin đồn hay không, và đúng/sai/chưa xác minh.", after=3)
weight = low(sym("w"), sym("u"))
r.equation(weight + sym(" = 1 + ln(1 + followers) + 3 · verified", True), 4)
r.equation(sym("score(", True) + low(sym("x"), sym("i")) + sym(") = ", True) + weight +
           sym(" × (0.25 + P(mâu thuẫn) + 0.75 · P(khẳng định))", True), 5)

r.heading("A.5 Mẫu dữ liệu", 4)
r.para("Ba bài gốc của cùng câu chuyện sai “Không phận Sydney bị đóng cửa”. Cả ba đều mang nhãn Sai của PHEME, dù hai bài sau là bài đính chính. Ở bài cuối, nhãn của nhóm khác hai AI:", after=3,
       keep_next=True)
r.table(["Mã luồng", "Thời điểm (UTC)", "Nội dung", "Nhãn PHEME", "Nhãn của nhóm", "Nhãn của hai AI"], [
    ["544279776765431809", "14/12/2014 23:56", "Update: Airspace over Sydney has been shut down. Live coverage: … #sydneysiege", "Sai", "Lan tin", "Lan tin"],
    ["544284823041212416", "15/12/2014 00:16", "#sydneysiege: No confirmation airspace has been shut down yet in Sydney but planes are avoiding the area. …",
     "Sai", "Đính chính", "Đính chính"],
    ["544462330105712640", "15/12/2014 12:01", "Sydney airspace wasn't closed. A second terror suspect wasn't arrested. Myths around #sydneysiege debunked. …",
     "Sai", "Lan tin", "Đính chính"],
], [2050, 1150, 3100, 800, 950, 950], align="lclccc", size=8.5)

r.heading("A.6 Nhãn nội dung cho 424 bài bị gắn cờ", 4)
r.para(
    "**Hướng dẫn gán nhãn.** Mỗi dòng gồm điều bị coi là sai (lấy theo tên câu chuyện của PHEME) và bài đăng. __Lan tin:__ bài nêu đúng điều sai như một "
    "thông tin, kể cả “nghe nói” hay “theo báo X”. __Đính chính:__ bài bác bỏ điều đó hoặc đưa thông tin thay thế. __Khác:__ bài không nêu điều đó.")
r.para(
    "**Cách làm.** Bảng tính đã xáo thứ tự, không kèm điểm so khớp và nhãn của AI, có bản dịch tiếng Việt của bài đăng do NLLB-200 "
    f"{cite('nllb')} tạo. Năm thành viên chia nhau 424 bài, mỗi người 80–100 bài. 15 bài đầu dùng để làm quen, một thành viên đã được Claude gợi ý đáp án ở vài bài, nên "
    f"mức khớp chỉ tính trên {GROUP['vs_claude']['posts']} bài còn lại. Mức khớp với từng AI khác nhau nhiều giữa các thành viên, từ "
    f"{pct(min(min(v.values()) for v in GROUP['by_annotator'].values()))} đến {pct(max(max(v.values()) for v in GROUP['by_annotator'].values()))}. Các bộ nhãn nằm ở "
    "results/claim_matching/ (stance_labels_group.csv, stance_labels.csv của Claude, gan_nhan_424_done.xlsx của Gemini). Nhãn chỉ dùng để phân tích lỗi, "
    "không dùng để huấn luyện hay chọn ngưỡng.")
r.heading("A.7 Công cụ AI đã dùng", 4)
r.para(
    f"Nhóm dùng Claude {cite('claude')} để hỗ trợ viết mã phân tích Tầng 2, vẽ hình, soạn bản thảo báo cáo; dùng Claude và Gemini {cite('gemini')} "
    "để gán hai bộ nhãn nội dung đối chiếu. Nhóm chịu trách nhiệm về toàn bộ nội dung.")

r.heading("B. Project Planning", 3)
r.heading("7.1 Timeline", 4)
r.table(["Giai đoạn", "Nội dung công việc", "Thành viên phụ trách"], [
    ["Tuần 1–3", "Khảo sát TTT, Bi-GCN, Kochkina et al. và PHEME; dựng pipeline tiền xử lý 5,447 luồng", "Tất cả thành viên"],
    ["Tuần 4–6", "Trích 12 đặc trưng uy tín người dùng; cài đặt baseline và tái hiện TTT (LOEO)",
     "Mạc Nguyễn Gia Huy, Võ Tấn Đạt, Bùi Phạm Bích Phương"],
    ["Tuần 7–9", "Thiết kế và huấn luyện UC-TTT; ablation", "Trần Thiên Phú, Nguyễn Thị Thanh Mai, Võ Tấn Đạt"],
    ["Tuần 10–12", "Mô hình tự phán đúng/sai: NLI cho 98,929 phản hồi, 48 đặc trưng mạng xã hội, 7 baseline",
     "Trần Thiên Phú, Bùi Phạm Bích Phương, Mạc Nguyễn Gia Huy"],
    ["Tuần 13–14", "CF-Twitter-RoBERTa và GRL; truy vết tin đã kiểm chứng; phân tích lan truyền; dashboard; báo cáo",
     "Trần Thiên Phú và tất cả thành viên"],
], [1300, 4700, 3000], align="lll")
r.heading("7.2 Team Responsibilities", 4)
r.table(["Thành viên", "Phần phụ trách"], [
    ["Trần Thiên Phú", "UC-TTT và ablation; mô hình tự phán đúng/sai; phụ trách giai đoạn cuối (CF, truy vết, lan truyền, dashboard, báo cáo)"],
    ["Mạc Nguyễn Gia Huy", "Đặc trưng uy tín, baseline, tái hiện TTT; mô hình tự phán đúng/sai"],
    ["Võ Tấn Đạt", "Đặc trưng uy tín, baseline, tái hiện TTT; UC-TTT và ablation"],
    ["Nguyễn Thị Thanh Mai", "UC-TTT và ablation"],
    ["Bùi Phạm Bích Phương", "Đặc trưng uy tín, baseline, tái hiện TTT; mô hình tự phán đúng/sai"],
    ["Cả nhóm", "Khảo sát tài liệu, pipeline dữ liệu; hoàn thiện dashboard và báo cáo"],
], [2500, 6500], align="ll")

# ================= References: đặt trước phụ lục =================
body = r.doc.element.body
appendix = list(body)[before_appendix - 1:-1]
r.heading("References", 2, new_page=True)
for i, key in enumerate(cited, start=1):
    r.para(f"[{i}] " + re.sub(r'"([^"]+)"', r"“\1”", SOURCES[key]), after=3, align="l", size=10)
for element in appendix:
    body[-1].addprevious(element)
assert set(cited) == set(SOURCES), set(SOURCES) - set(cited)

r.save(OUT, "Detecting the Spread of Misinformation in Social Networks: Verify Once, Trace the Spread", "Nhóm 6 (G06-B.1)")
