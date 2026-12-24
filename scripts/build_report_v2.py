"""
Dựng archive/reports/...-Final_v2.docx từ file Final gốc và các file kết quả trong results/.

    python scripts/build_report_v2.py

CHÚ Ý: chạy lại sẽ GHI ĐÈ mọi chỉnh sửa tay trong Final_v2.docx.
"""
import copy
import json
from pathlib import Path

import docx
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches
from docx.text.paragraph import Paragraph

ROOT = Path(__file__).resolve().parents[1].as_posix()
SRC = ROOT + "/archive/reports/SNA-Group06-B.1-MisinformationDetection-Final.docx"
OUT = ROOT + "/archive/reports/SNA-Group06-B.1-MisinformationDetection-Final_v2.docx"
FIG = ROOT + "/results/figures/"

M = json.load(open(ROOT + "/results/claim_matching/metrics.json", encoding="utf-8"))
C = json.load(open(ROOT + "/results/claim_matching/report_checks.json", encoding="utf-8"))
D0, D1, D6 = (M["delays"][k] for k in ("0", "1", "6"))
ST = json.load(open(ROOT + "/results/claim_matching/stance_eval.json", encoding="utf-8"))
SPREAD = M["spread"]

d = docx.Document(SRC)
body = d.element.body
ORIG = list(body.iterchildren())
sectPr = ORIG[-1]
for e in ORIG[:-1]:
    body.remove(e)


def add(el):
    sectPr.addprevious(el)
    return el


def keep(i):
    return add(copy.deepcopy(ORIG[i]))


# ---------- runs và đoạn văn ----------
def mk_run(text, rpr, bold=None, italic=None, sub=False):
    r = OxmlElement("w:r")
    pr = copy.deepcopy(rpr) if rpr is not None else OxmlElement("w:rPr")
    for tag, value in (("w:b", bold), ("w:i", italic)):
        if value is None:
            continue
        node = pr.find(qn(tag))
        if node is None:
            node = OxmlElement(tag)
            pr.insert(0, node)
        if value:
            node.attrib.pop(qn("w:val"), None)
        else:
            node.set(qn("w:val"), "0")
    if sub:
        va = OxmlElement("w:vertAlign")
        va.set(qn("w:val"), "subscript")
        pr.append(va)
    r.append(pr)
    for k, line in enumerate(text.split("\n")):
        if k:
            r.append(OxmlElement("w:br"))
        t = OxmlElement("w:t")
        t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        t.text = line
        r.append(t)
    return r


def clear_runs(p):
    for r in p.findall(qn("w:r")):
        p.remove(r)


def rich(tpl, text, run=0):
    """Đoạn văn theo mẫu; **...** là chữ đậm."""
    p = copy.deepcopy(ORIG[tpl])
    rpr = p.findall(qn("w:r"))[run].find(qn("w:rPr"))
    clear_runs(p)
    for k, seg in enumerate(text.split("**")):
        if seg:
            p.append(mk_run(seg, rpr, bold=True if k % 2 else None))
    return add(p)


def H1(t):
    return rich(4, t)


def H2(t):
    return rich(7, t)


def P(t):
    return rich(48, t)


def bullet(lead, text):
    p = copy.deepcopy(ORIG[9])
    runs = p.findall(qn("w:r"))
    lead_rpr, text_rpr = runs[0].find(qn("w:rPr")), runs[1].find(qn("w:rPr"))
    clear_runs(p)
    if lead:
        p.append(mk_run(lead + " ", lead_rpr))
    p.append(mk_run(text, text_rpr))
    return add(p)


def caption(t):
    return rich(31, t)


def figcap(t):
    return rich(65, t)


def spacer():
    return keep(57)


def figure(name, width):
    p = copy.deepcopy(ORIG[64])
    clear_runs(p)
    add(p)
    Paragraph(p, d._body).add_run().add_picture(FIG + name, width=Inches(width))


def equation(parts):
    """parts: chuỗi thường, hoặc (chuỗi, 'i') chữ nghiêng, (chuỗi, 's') chỉ số dưới."""
    p = copy.deepcopy(ORIG[43])
    rpr = p.findall(qn("w:r"))[2].find(qn("w:rPr"))
    clear_runs(p)
    for part in parts:
        text, kind = (part, "") if isinstance(part, str) else part
        p.append(mk_run(text, rpr, italic=True if kind else False, sub=kind == "s"))
    return add(p)


# ---------- bảng ----------
def set_cell(tc, text, bold=None):
    p = tc.findall(qn("w:p"))[0]
    for extra in tc.findall(qn("w:p"))[1:]:
        tc.remove(extra)
    rpr = p.findall(qn("w:r"))[0].find(qn("w:rPr"))
    clear_runs(p)
    p.append(mk_run(text, rpr, bold=bold))


def keep_together(t):
    """Giữ cả bảng trên một trang: mọi hàng trừ hàng cuối dính với hàng sau."""
    trs = t.findall(qn("w:tr"))
    for i, tr in enumerate(trs):
        for p_ in tr.iter(qn("w:p")):
            pPr = p_.find(qn("w:pPr"))
            node = pPr.find(qn("w:keepNext"))
            if node is None and i < len(trs) - 1:
                node = OxmlElement("w:keepNext")
                pPr.insert(0, node)
            elif node is not None and i == len(trs) - 1:
                pPr.remove(node)


def table(header, rows, widths, highlight=()):
    t = copy.deepcopy(ORIG[56])
    trs = t.findall(qn("w:tr"))
    head_tpl, odd_tpl, even_tpl, hi_tpl = trs[0], trs[1], trs[2], trs[4]
    for tr in trs:
        t.remove(tr)
    grid = t.find(qn("w:tblGrid"))
    for col in list(grid):
        grid.remove(col)
    for w in widths:
        col = OxmlElement("w:gridCol")
        col.set(qn("w:w"), str(w))
        grid.append(col)

    def row(tpl, values):
        tr = copy.deepcopy(tpl)
        cells = tr.findall(qn("w:tc"))
        for tc in cells:
            tr.remove(tc)
        for j, value in enumerate(values):
            tc = copy.deepcopy(cells[0 if j == 0 else 1])
            tc.find(qn("w:tcPr")).find(qn("w:tcW")).set(qn("w:w"), str(widths[j]))
            set_cell(tc, value)
            tr.append(tc)
        t.append(tr)

    row(head_tpl, header)
    for k, values in enumerate(rows):
        row(hi_tpl if k in highlight else (odd_tpl if k % 2 == 0 else even_tpl), values)
    keep_together(t)
    return add(t)


def box(items):
    t = copy.deepcopy(ORIG[66])
    tc = t.find(qn("w:tr")).find(qn("w:tc"))
    ps = tc.findall(qn("w:p"))
    tpl = ps[0]
    runs = tpl.findall(qn("w:r"))
    lead_rpr, text_rpr = runs[0].find(qn("w:rPr")), runs[1].find(qn("w:rPr"))
    for p in ps:
        tc.remove(p)
    for label, text in items:
        p = copy.deepcopy(tpl)
        clear_runs(p)
        p.append(mk_run("• " + label + ": ", lead_rpr))
        p.append(mk_run(text, text_rpr))
        tc.append(p)
    return add(t)


def edit_table(i, edits, drop_rows=()):
    t = copy.deepcopy(ORIG[i])
    trs = t.findall(qn("w:tr"))
    for (r, c), text in edits.items():
        set_cell(trs[r].findall(qn("w:tc"))[c], text)
    for r in drop_rows:
        t.remove(trs[r])
    return add(t)


def pct(x, n=1):
    return f"{x * 100:.{n}f}%"


def f2(x):
    return f"{x:.2f}"


def f3(x):
    return f"{x:.3f}"


def ci(block, name):
    lo, hi = block["bootstrap"]["ap_ci95"][name]
    return f"{lo:.2f}–{hi:.2f}"


ap0, apcf = D0["combined"]["ap"], D0["cf_model"]["ap"]
base = M["protocol"]["base_rate"]
overlap = C["cv5_story_overlap"]
cf4 = C["cf_false_vs_true_4events"]
link = C["stage1_link"]
triage10 = link["triage_by_p_rumour"]["top_10pct"]
loeo = C["loeo_ranking"]

# ================= Trang đầu =================
keep(0)
rich(1, "Detecting the Spread of Misinformation in Social Networks:\nVerify Once, Trace the Spread")
rich(2, "Phát hiện sự lan truyền thông tin sai lệch trên mạng xã hội: kiểm chứng một lần, truy vết cả đợt lan truyền")
keep(3)

H1("Abstract")
P("**Bối cảnh:** trong khủng hoảng, một tin sai thường được nhiều tài khoản đăng lại bằng nhiều cách viết. Trên PHEME v5 "
  "(5,447 luồng), hơn nửa số tin đồn là tin đúng (51.7%); chỉ 360 luồng (6.6%) thuộc tin sai. **Mục tiêu:** tìm các bài "
  "đang lan một tin sai và mô tả đợt lan truyền đó. **Phương pháp:** Tầng 1 (UC-TTT: cây thời gian kèm 12 đặc trưng uy tín) "
  "sàng lọc tin đồn. Ở Tầng 2, nhóm nhận thấy để mô hình tự phán đúng/sai không dùng được trên sự kiện mới, nên đổi "
  "bài toán: người kiểm chứng xác minh một tin một lần, hệ thống so khớp nội dung (TF-IDF + MiniLM) để tìm các bài khác "
  "liên quan đến tin đó rồi phân tích đợt lan truyền.")
P(f"**Kết quả:** UC-TTT đạt 75.18% accuracy (pooled, LOEO). Trên sự kiện mới, 7 baseline phân biệt đúng/sai chỉ đạt AUROC "
  f"0.48–0.60 và CF-Twitter-RoBERTa đạt {f2(cf4['auroc'])} (đoán bừa: 0.50); điểm 86.92% trên 5-Fold CV không phản ánh khả năng "
  f"này vì {pct(overlap['share'])} luồng tin đồn kiểm tra đã có cùng câu chuyện trong tập huấn luyện. Với kho "
  f"{M['protocol']['claims_in_database']} câu chuyện đã kiểm chứng, so khớp đạt Average Precision (AP) {f2(ap0)} (CF: {f2(apcf)}; "
  f"ngẫu nhiên: {f2(base)}); trong 100 bài nghi ngờ nhất có {D0['top100_hits']['count']} bài thuộc tin sai (CF: "
  f"{D0['cf_model']['top_k']['100']['precision'] * 100:.0f}). Hai phương pháp không cùng điều kiện vì so khớp được biết trước "
  f"kết luận của các câu chuyện. Nếu kết luận đến chậm 1 giờ, AP còn {f2(D1['combined']['ap'])} và không còn chắc chắn hơn CF. "
  "Trên các luồng có dữ liệu follow và retweet, chưa thấy đường lan của tin sai khác tin đúng. "
  "**Kết luận:** hướng khả thi là hỗ trợ người kiểm chứng chứ không thay thế: hệ thống không phát hiện được tin chưa ai "
  "kiểm chứng, còn nhiều báo động giả, và mọi cờ cần người xem lại. Theo nhãn do AI gán (chưa được người kiểm chứng), chỉ "
  f"{pct(ST['labels_all']['lan'] / ST['flagged'], 0)} số bài bị gắn cờ thực sự nêu điều sai như một thông tin.")

# ================= 1. Introduction =================
keep(6)
keep(7)
P(f"Tin sai trong khủng hoảng hiếm khi chỉ xuất hiện một lần: trên PHEME v5, {SPREAD['false_posts']} luồng thuộc tin sai chỉ "
  f"đến từ {SPREAD['false_stories']} câu chuyện (trung vị {SPREAD['median_posts_per_false_story']:.0f} bài, nhiều nhất "
  f"{SPREAD['max_posts_per_false_story']} bài), do {SPREAD['false_source_accounts']} tài khoản đăng. Phát hiện **sự lan truyền** "
  "vì thế là hỏi: bài nào đang nói về cùng một tin sai, lan nhanh đến đâu, và còn kịp cảnh báo bao nhiêu người. Ba khoảng trống:")
bullet("Khoảng trống 1 — Sàng lọc tin đồn chưa phải phát hiện tin sai:",
       "TTT [1] phân loại tin đồn nhị phân, trong khi 51.7% tin đồn trên PHEME v5 [2] là tin đúng. TTT cũng coi mọi người dùng "
       "trên cây hội thoại như nhau.")
bullet("Khoảng trống 2 — Tự phán đúng/sai kém trên sự kiện mới:",
       "tin sai và tin đúng lan theo cách rất giống nhau; mô hình đạt điểm cao trong cùng sự kiện nhưng mất khả năng đó ở "
       "sự kiện chưa từng thấy.")
bullet("Khoảng trống 3 — Kết luận kiểm chứng chưa được tái sử dụng:",
       "người kiểm chứng đã xác minh một tin, nhưng các bài đăng lại bằng lời khác vẫn tiếp tục lan.")
rich(12, "1.2 Research Questions, Hypotheses & Contributions")
bullet("RQ1 (Tầng 1):", "Đặc trưng uy tín người dùng có giúp sàng lọc tin đồn trên sự kiện mới tốt hơn TTT không? → H1: UC-TTT "
       "cao và ổn định hơn TTT.")
bullet("RQ2 (Tầng 2):", "Mô hình có tự phán được đúng/sai trên sự kiện chưa thấy không? → H2: được, nhờ bằng chứng bác bỏ "
       "(NLI × uy tín) kết hợp đặc trưng mạng xã hội.")
bullet("RQ3 (Tầng 2):", "Nếu đã có kho tin được kiểm chứng, so khớp nội dung tìm lại được bao nhiêu bài thuộc tin sai, và thời "
       "điểm có kết luận ảnh hưởng ra sao? → H3: tốt hơn hẳn việc tự phán, nhất là khi kiểm chứng nhanh.")
rich(16, "Đóng góp chính:", run=0)
bullet("", f"1. Nền tảng Tầng 1 UC-TTT trên đúng 5,447 luồng: 69.65% mean macro-F1 (LOEO), hơn TTT tái hiện "
       f"{C['stage1_paired_tests']['ttt']['mean_f1_difference'] * 100:.2f} điểm (chưa đạt ý nghĩa thống kê).")
bullet("", "2. Chỉ ra bằng thực nghiệm giới hạn của việc tự phán đúng/sai: 8 mô hình đều gần đoán bừa trên sự kiện mới, và điểm "
       "CV5 cao đi kèm rò rỉ câu chuyện giữa tập huấn luyện và kiểm tra.")
bullet("", f"3. Quy trình kiểm chứng một lần, truy vết cả đợt lan truyền: AP {f2(ap0)}, phân tích lan truyền theo câu chuyện và trên đồ thị follow, "
       "Dashboard Level 3 (nhập tin đã kiểm chứng → danh sách bài liên quan).")

# ================= 2. Related work =================
keep(20)
keep(21)
rich(22, "Mỗi luồng hội thoại là cây V(r) = {r, x1, …, xn} (n ≥ 1) gồm bài gốc r và các phản hồi xi kèm thời điểm và hồ sơ người "
     "đăng. Theo Zubiaga et al. [2] và Kochkina et al. [3], Tầng 1 dự đoán tin đồn yR ∈ {0, 1}. Cho Tầng 2, cách phát biểu "
     "thường gặp là dự đoán mức xác thực yV ∈ {False, True, Unverified} (Mục 4.2); cách nhóm dùng làm chính là so khớp với tin "
     "đã được kiểm chứng [10] (Mục 3.3). Để đo hình thái lan toả (phát sóng hình sao hay lan sâu nhiều tầng), nhóm tính "
     "Structural Virality (Wiener Index) trong O(N):")
keep(23)
keep(24)
caption("Bảng 1: Các công trình nền tảng được kế thừa hoặc tái hiện trong đồ án")
edit_table(26, {
    (5, 2): "Tách biểu diễn bất biến sự kiện với biểu diễn đặc thù sự kiện.",
    (5, 3): "Gợi ý cho thử nghiệm DEAR-GRL; mô-đun của nhóm dùng Gradient Reversal Layer kiểu DANN [11] (Appendix B).",
    (7, 0): "Đề xuất Nhóm 6",
    (7, 1): "GĐ1: UC-TTT | GĐ2: truy vết tin đã kiểm chứng",
    (7, 2): "UC-TTT 12-d; so khớp TF-IDF + MiniLM [12, 13]; DeBERTa-NLI [7] tuỳ chọn; phân tích lan truyền.",
    (7, 3): "Phương pháp chính của đồ án.",
    (6, 0): "Shaar et al. (ACL 2020) [10]",
    (6, 1): "Tìm tin đã được kiểm chứng",
    (6, 2): "Xếp hạng các tin đã kiểm chứng khớp với một phát ngôn đầu vào.",
    (6, 3): "Cơ sở của Tầng 2: tái sử dụng kết luận kiểm chứng.",
})
spacer()

# ================= 3. Methodology =================
keep(28)
keep(29)
keep(30)
keep(31)
keep(32)
spacer()
rich(34, "*Ferguson có 93.8% tin đồn là Unverified nên các phép đo False vs True chỉ lấy 4 sự kiện còn lại. Ba giao thức: "
     "(1) 5-Fold Stratified CV [4] (trong sự kiện); (2) 5-Fold Leave-One-Event-Out, LOEO [1, 3] (sự kiện mới); (3) truy vết theo "
     "thời gian cho Tầng 2 (Mục 3.3). Lưu ý: nhãn xác thực của PHEME gán theo câu chuyện (227 câu chuyện tin đồn, mỗi câu chuyện "
     "một nhãn), nên chia ngẫu nhiên theo luồng làm câu chuyện của luồng kiểm tra xuất hiện sẵn trong tập huấn luyện.")
rich(35, "3.2 Tầng 1: sàng lọc tin đồn (UC-TTT)")
keep(36)
equation([("α", "i"), ("i", "s"), " = σ(", ("W", "i"), ("g", "s"), " [", ("h", "i"), ("i", "s"), " ; ", ("u′", "i"), ("i", "s"),
          "] + ", ("b", "i"), ("g", "s"), ")    ;    ", ("f", "i"), ("i", "s"), " = ", ("α", "i"), ("i", "s"), " ⊙ ",
          ("h", "i"), ("i", "s"), " + (1 − ", ("α", "i"), ("i", "s"), ") ⊙ ", ("u′", "i"), ("i", "s"), "      (2)"])
keep(38)
keep(39)

H2("3.3 Tầng 2: Kiểm chứng một lần, truy vết cả đợt lan truyền")
P("Hệ thống không tự quyết định tin mới là đúng hay sai. Người kiểm chứng làm việc đó một lần; máy tìm những bài khác có "
  "nội dung gần với tin đó và đo xem nó đã lan đến đâu (Hình 2).")
figure("claim_matching_pipeline.png", 6.6)
figcap("Hình 2: Quy trình Tầng 2. Trong thực nghiệm, kết luận của người kiểm chứng được mô phỏng bằng nhãn PHEME.")
bullet("1. Kho tin đã kiểm chứng:",
       f"bài đầu tiên của mỗi câu chuyện có kết luận True/False, gồm {M['protocol']['claims_in_database']} tin "
       f"({M['protocol']['false_claims']} False), dùng chung cho cả 5 sự kiện.")
bullet("2. So khớp:",
       "bỏ URL và @mention; độ giống là trung bình của cosine TF-IDF (1–2 gram) và cosine câu MiniLM (all-MiniLM-L6-v2 [12, 13]). "
       "Mỗi bài được so với các tin đã có kết luận tại thời điểm bài đăng, và bị gắn cờ nếu tin giống nhất là False với độ giống "
       "đạt ngưỡng τ (công thức 3).")
equation([("s", "i"), "(", ("p", "i"), ", ", ("c", "i"), ") = ½ [cos", ("TF-IDF", "s"), " + cos", ("MiniLM", "s"), "]    ;    ",
          ("c*", "i"), " = argmax", ("c: t(c) + d ≤ t(p)", "s"), " ", ("s", "i"), "(", ("p", "i"), ", ", ("c", "i"), ")    ;    cờ(",
          ("p", "i"), ") ⇔ ", ("c*", "i"), " là False và ", ("s", "i"), "(", ("p", "i"), ", ", ("c*", "i"), ") ≥ ", ("τ", "i"),
          "      (3)"])
bullet("3. NLI (tuỳ chọn):",
       "DeBERTa-v3-NLI [7] chấm entailment và contradiction hai chiều giữa bài và tin; hồi quy logistic ghép bốn điểm này với hai "
       "độ giống, huấn luyện leave-one-event-out.")
bullet("4. Phân tích lan truyền:",
       "gộp bài theo câu chuyện, đo dòng thời gian, tài khoản đăng và phần phản hồi còn kịp cảnh báo khi kết luận đã có.")
P(f"**Cách đánh giá:** {M['protocol']['scored_posts']:,} bài (bỏ {M['protocol']['claims_in_database']} bài làm gốc), trong đó "
  f"{M['protocol']['false_posts_scored']} bài thuộc tin sai ({pct(base, 2)}). Độ trễ kiểm chứng d = 0, 1, 6 giờ; bài đăng trước "
  "khi có kết luận tính là bỏ sót. Ngưỡng τ chọn theo F1 trên 4 sự kiện còn lại. Thước đo: AP, Precision@k, Precision/Recall tại "
  "ngưỡng; khoảng tin cậy 95% bằng bootstrap 1,000 lần theo câu chuyện. “Bài thuộc tin sai” là bài được PHEME xếp vào một câu chuyện sai, chưa chắc tự nêu điều sai. Tầng 1 chưa được nối vào phép đo này (xem cuối Mục 4.3).")
H2("3.4 Mô hình đối chứng: CF-Twitter-RoBERTa")
P("Đây là mô hình tự phán đúng/sai mà nhóm xây trước, giữ lại làm đối chứng cho trường hợp chưa ai kiểm chứng. DeBERTa-NLI [7] "
  "chấm 97,410 phản hồi so với bài gốc; 5 phản hồi điểm cao nhất theo công thức (4) được ghép với bài gốc đưa vào "
  "Twitter-RoBERTa [6] tinh chỉnh đầu cuối, trộn với 48 đặc trưng mạng xã hội qua một cổng, với hai đầu ra Rumour và Veracity. "
  "Biến thể DEAR-GRL thêm Gradient Reversal Layer [11] để giảm phụ thuộc vào sự kiện.")
equation([("w", "i"), ("u", "s"), " = 1 + ln(1 + followers) + 3 · ", ("I", "i"), "(verified)    ;    Score(", ("x", "i"),
          ("i", "s"), ") = ", ("w", "i"), ("u", "s"), " × (0.25 + P(Contradict) + 0.75 · P(Entail))      (4)"])

# ================= 4. Experiments =================
keep(46)
keep(47)
keep(48)
keep(49)
keep(50)
spacer()
tests = C["stage1_paired_tests"]
P(f"**Nhận xét Tầng 1:** UC-TTT thắng TTT ở {tests['ttt']['events_won']}/5 sự kiện "
  f"(+{tests['ttt']['mean_f1_difference'] * 100:.2f} điểm F1, t-test cặp p = {tests['ttt']['p_value']:.2f}) và hơn TF-IDF bài gốc "
  f"+{tests['tfidf_source']['mean_f1_difference'] * 100:.2f} điểm (p = {tests['tfidf_source']['p_value']:.2f}): cả hai chưa đạt ý "
  f"nghĩa thống kê với 5 sự kiện. So với Random Forest và XGBoost, chênh lệch rõ (p ≤ 0.003). Độ lệch chuẩn ±4.00% là nhỏ nhất "
  "trong các mô hình ở Bảng 3. Thêm tín hiệu phản biện vào Tầng 1 làm giảm điểm ở Sydney Siege (72.8% tin đồn ở đây là tin thật).")

H2("4.2 Máy có tự phán được đúng/sai trên sự kiện mới?")
caption("Bảng 4: False vs True trên sự kiện mới (LOEO, 4 sự kiện, 1,307 luồng)")
table(["Mô hình", "Macro-F1 (TB 4 sự kiện)", "Macro-F1 (gộp)", "AUROC (gộp)"], [
    ["TF-IDF + LR (chỉ nội dung)", "47.12%", "48.61%", "0.479"],
    ["Frozen BERT + LR (chỉ nội dung)", "53.97%", "53.66%", "0.604"],
    ["SNA-LightGBM (không NLI)", "50.00%", "51.13%", "0.511"],
    ["SNA-LightGBM + NLI", "50.97%", "52.17%", "0.528"],
    ["SNA-XGBoost + NLI", "50.46%", "51.41%", "0.530"],
    ["UC-TTT + DeBERTa-NLI", "53.67%", "53.51%", "0.554"],
    ["Hybrid (BERT + SNA-LGBM + NLI)", "56.59%", "56.40%", "0.590"],
    ["CF-Twitter-RoBERTa + SNA + NLI", pct(cf4["macro_f1_event_mean"], 2), pct(cf4["macro_f1_pooled"], 2), f3(cf4["auroc"])],
    ["Đoán bừa", "—", "—", "0.500"],
], [4300, 2200, 1700, 1700])
spacer()
P("7 baseline đầu được huấn luyện thêm dữ liệu PHEME ngoài 5 sự kiện; CF-Twitter-RoBERTa thì không.")
P("Trên CV5, chính CF-Twitter-RoBERTa lại đạt 86.92% accuracy. Bảng 5 cho thấy con số này không đo khả năng phán một câu chuyện mới.")
caption("Bảng 5: Điểm CV5 đến từ đâu (False vs True)")
table(["Cách dự đoán", "Accuracy", "Macro-F1"], [
    ["CF-Twitter-RoBERTa, CV5", "86.92%", "82.99%"],
    ["Không dùng mô hình: chép nhãn của luồng cùng câu chuyện trong tập huấn luyện",
     pct(overlap["false_vs_true_accuracy_story_lookup_only"], 2), pct(overlap["false_vs_true_macro_f1_story_lookup_only"], 2)],
], [6300, 1800, 1800])
spacer()
box([
    ("Observation", f"Trên sự kiện mới, cả 8 mô hình nằm quanh mức đoán bừa. Ở CV5, {overlap['story_already_in_train']:,}/"
     f"{overlap['rumour_test_threads']:,} luồng tin đồn kiểm tra ({pct(overlap['share'])}) đã có cùng câu chuyện trong tập huấn luyện."),
    ("Insight", "Nhận ra một câu chuyện đã được kết luận là việc khả thi; phán đúng/sai một câu chuyện mới từ nội dung và cách lan "
     "thì chưa. Vì vậy Tầng 2 được đổi thành bài toán truy vết."),
    ("Implication", "Không nên để mô hình tự gắn nhãn “tin sai” cho sự kiện mới; công cụ nên hỗ trợ người kiểm chứng."),
])
spacer()

H2("4.3 Truy vết tin đã kiểm chứng")
NAMES = [("tfidf", "TF-IDF"), ("minilm", "MiniLM"), ("combined", "So khớp (TF-IDF + MiniLM)"),
         ("combined_nli", "So khớp + NLI"), ("cf_model", "CF-RoBERTa (không có kho)")]
caption("Bảng 6: Tìm bài thuộc tin sai khi có kết luận ngay (d = 0)")
rows = []
for key, name in NAMES:
    m = D0[key]
    rows.append([name, f"{m['ap']:.3f} ({ci(D0, key)})", pct(m["top_k"]["50"]["precision"], 0),
                 pct(m["top_k"]["100"]["precision"], 0), pct(m["at_threshold"]["precision"]), pct(m["at_threshold"]["recall"])])
rows.append(["Chọn ngẫu nhiên", f3(base), pct(base, 0), pct(base, 0), pct(base), "—"])
table(["Phương pháp", "AP (CI 95%)", "P@50", "P@100", "Precision tại τ", "Recall tại τ"], rows,
      [3000, 2200, 950, 950, 1400, 1400], highlight=(2,))
spacer()
figure("claim_matching_ranking.png", 5.6)
figcap("Hình 3: Tỷ lệ đúng là tin sai theo số bài nghi ngờ nhất được đem kiểm tra.")
lo, hi = D0["bootstrap"]["diff_combined_minus_cf_ci95"]
nlo, nhi = D0["bootstrap"]["diff_nli_minus_combined_ci95"]
P(f"So khớp hơn CF {ap0 - apcf:.2f} điểm AP (CI 95% của chênh lệch: {lo:.2f} đến {hi:.2f}). NLI tăng nhẹ độ chính xác ở 50–100 "
  f"bài đầu nhưng không tăng AP (chênh lệch CI {nlo:.3f} đến {nhi:.3f}). Trong {D0['top100_hits']['count']} bài tìm đúng ở top 100 "
  f"có {D0['top100_hits']['distinct_stories']} câu chuyện khác nhau, {pct(D0['top100_hits']['same_story_as_matched_claim'], 0)} "
  f"khớp đúng câu chuyện, chỉ {pct(D0['top100_hits']['near_copy_share'], 0)} là gần như chép nguyên văn (TF-IDF > 0.8).")
caption("Bảng 7: Ảnh hưởng của độ trễ kiểm chứng (bài đăng trước khi có kết luận tính là bỏ sót)")
rows = []
for label, block in (("0 giờ", D0), ("1 giờ", D1), ("6 giờ", D6)):
    lo, hi = block["bootstrap"]["diff_combined_minus_cf_ci95"]
    rows.append([label, f3(block["combined"]["ap"]), f3(block["cf_model"]["ap"]), f"{lo:.2f} đến {hi:.2f}",
                 pct(block["combined"]["top_k"]["100"]["precision"], 0)])
table(["Độ trễ d", "AP so khớp", "AP CF", "CI 95% chênh lệch AP", "P@100 so khớp"], rows, [1700, 1900, 1900, 2600, 1800])
spacer()
caption("Bảng 8: Kết quả so khớp theo từng sự kiện (d = 0, tại ngưỡng τ)")
EV = [("charliehebdo", "Charlie Hebdo"), ("sydneysiege", "Sydney Siege"), ("ferguson", "Ferguson"),
      ("ottawashooting", "Ottawa Shooting"), ("germanwings-crash", "Germanwings Crash")]
rows = []
for key, name in EV:
    m = D0["combined"]["per_event"][key]
    rows.append([name, str(m["false_posts"]), str(m["flagged"]), pct(m["precision"], 0), pct(m["recall"], 0), f2(m["ap"])])
table(["Sự kiện", "Bài tin sai", "Số cờ", "Precision", "Recall", "AP"], rows, [2900, 1500, 1300, 1400, 1400, 1400])
spacer()
P(f"**Liên hệ với Tầng 1:** nếu người kiểm chứng chỉ xem 10% bài có P(tin đồn) cao nhất của UC-TTT "
  f"({triage10['posts_checked']} bài, LOEO), họ đã chạm tới {triage10['false_stories_reached']}/{triage10['false_stories_total']} "
  f"câu chuyện sai. Ngược lại, nhân P(tin đồn) vào điểm so khớp làm AP giảm từ {f2(link['ap_matching_only'])} xuống "
  f"{f2(link['ap_matching_times_p_rumour'])}, nên Tầng 1 chỉ dùng để chọn bài cần kiểm chứng.")

H2("4.4 Phân tích lan truyền (SNA)")
caption("Bảng 9: Động lực lan truyền và tín hiệu bác bỏ trên 4 nhóm (5,447 luồng)")
edit_table(70, {(0, 4): "NLI Contradict / Luồng có bác bỏ mạnh*"})
spacer()
P("* Luồng có bác bỏ mạnh: ít nhất một phản hồi có P(Contradict) > 0.6. Med Δt: trung vị (theo luồng) của thời gian phản hồi.")
s_false, s_true = SPREAD["replies_posted_by_hour"]["False"], SPREAD["replies_posted_by_hour"]["True"]
i1, i3, i6 = (SPREAD["hours"].index(h) for h in (1, 3, 6))
figure("claim_spread_curve.png", 5.4)
figcap("Hình 4: Tỷ lệ phản hồi đã đăng theo thời gian kể từ bài đầu tiên của câu chuyện.")
figure("claim_warnable_replies.png", 4.8)
figcap("Hình 5: Phần phản hồi của tin sai còn chưa đăng tại thời điểm kiểm chứng xong.")
figure("claim_story_timelines.png", 6.6)
figcap("Hình 6: Sáu câu chuyện sai nhiều bài nhất: mỗi dấu là một bài đăng; hệ thống bắt được (tròn) hay bỏ sót (chéo).")
w = SPREAD["still_to_come_after_check"]
box([
    ("Observation", f"Tin sai không lan nhanh hơn tin đúng: sau 1 giờ đã có {pct(s_false[i1], 0)} phản hồi (tin đúng "
     f"{pct(s_true[i1], 0)}), sau 3 giờ {pct(s_false[i3], 0)} ({pct(s_true[i3], 0)}), sau 6 giờ {pct(s_false[i6], 0)} "
     f"({pct(s_true[i6], 0)}). Phản hồi đến nhanh hơn là đặc điểm của tin đồn nói chung, không riêng tin sai."),
    ("Insight", f"Giá trị của truy vết phụ thuộc tốc độ kiểm chứng: xong sau 30 phút còn kịp cảnh báo {pct(w['0.5'], 0)} phản "
     f"hồi, sau 1 giờ {pct(w['1'], 0)}, sau 6 giờ chỉ {pct(w['6'], 0)}. 10 tài khoản đăng nhiều nhất chiếm "
     f"{pct(SPREAD['top10_accounts_share'], 0)} số bài tin sai; {pct(SPREAD['false_posts_from_verified_share'], 0)} bài đến từ "
     "tài khoản có tick xanh."),
    ("Implication", "Nên kiểm chứng sớm những câu chuyện đang có nhiều bài đăng lại, vì phần lớn phản hồi đến trong vài giờ đầu."),
])
spacer()

DF = json.load(open(ROOT + "/results/diffusion/summary.json", encoding="utf-8"))
G, GAP = DF["groups"], DF["false_minus_true"]
FG, EX = G["Tin sai"], DF["example"]
P(f"**Ai có thể lấy tin từ ai?** Bản PHEME rumour scheme [2] có thêm danh sách retweet và quan hệ follow cho "
  f"{DF['threads_with_data']} luồng tin đồn của đồ án; nhóm phân tích {DF['threads_used']} luồng có từ {DF['min_retweeters']} người "
  "retweet. Mỗi người retweet được xếp vào một trong ba nhóm: follow người đăng gốc; không follow người đăng gốc nhưng follow một "
  "người đã retweet trước đó; hoặc không rõ đường (trước đó không ai họ follow đã đăng lại) (Bảng 10, Hình 7). Cột “3 cầu nối tiếp cận” là phần của nhóm thứ hai mà ba tài khoản chuyển tiếp nhiều nhất phủ tới.")
caption("Bảng 10: Đường lan trên đồ thị follow (trung bình theo luồng)")


def span(key, scale=100, digits=0):
    low, high = (v * scale for v in GAP[key]["ci95"])
    return f"{low:+.{digits}f} đến {high:+.{digits}f}"


table(["Nhóm: luồng (câu chuyện)", "Follow người gốc", "Qua người đăng lại", "Không rõ đường", "Độ sâu tối đa",
       "3 cầu nối tiếp cận"], [
    [f"{name}: {g['threads']} ({g['stories']})", pct(g["direct"], 0), pct(g["relayed"], 0), pct(g["outside"], 0),
     f"{g['max_depth']:.1f}", pct(g["bridge3"], 0)] for name, g in G.items()
] + [["Sai − đúng, CI 95% (điểm %)", span("direct"), span("relayed"), span("outside"), span("max_depth", 1, 1), span("bridge3")]],
      [2700, 1450, 1450, 1450, 1400, 1450])
spacer()
figure("diffusion_example.png", 3.5)
figcap(f"Hình 7: Một luồng tin sai có thành phần gần trung bình nhất ({EX['retweeters']} người retweet). Cạnh nối hai người có "
       "quan hệ follow và đăng lại theo đúng thứ tự; chấm ở vòng ngoài không nối được về người đăng gốc.")
box([
    ("Observation", "Trên đồ thị follow, chưa thấy tin sai lan khác tin đúng: khoảng tin cậy 95% của cả năm chỉ số đều chứa 0."),
    ("Insight", f"Với tin sai, trung bình {pct(FG['direct'], 0)} người đăng lại follow thẳng người đăng gốc và "
     f"{pct(FG['relayed'], 0)} đi qua người đã đăng lại; trong nhóm sau, ba tài khoản cầu nối tiếp cận được {pct(FG['bridge3'], 0)}."),
    ("Implication", "Khi một tin bị xác định là sai, có thể ưu tiên gửi đính chính tới người follow tài khoản gốc và vài tài "
     "khoản cầu nối. Đây là đề xuất, đồ án chưa đo hiệu quả."),
])
spacer()
P(f"**Giới hạn của phần này:** quan hệ follow được thu thập sau sự kiện nên chỉ cho biết khả năng tiếp xúc; số người retweet thu "
  f"được có trung vị bằng {pct(DF['collected_share_median'], 0)} retweet_count; {pct(DF['no_follow_data_mean'], 0)} người retweet "
  "không có dòng follow nào, nên phần “không rõ đường” chủ yếu là thiếu dữ liệu; người đăng gốc phần lớn là tài khoản lớn (trung vị "
  f"{FG['median_source_followers'] / 1000:.0f} nghìn follower ở tin sai).")

H2("4.5 Phân tích lỗi, Dashboard Level 3 và chi phí")
caption("Bảng 11: Bốn trường hợp điển hình (trích rút gọn; ngưỡng τ trung bình "
        f"{D0['combined']['mean_threshold']:.2f})")
table(["Loại", "Tin đã kiểm chứng (False)", "Bài đăng được xét", "Độ giống"], [
    ["Đúng: cùng tin, khác lời", "“The co-pilot of the Germanwings Airbus was a convert to Islam…”",
     "“…Co-Pilot of Germanwings Airbus Was MUSLIM CONVERT…”", "0.59"],
    ["Bài đính chính cũng bị gắn cờ", "“SYDNEY AIRSPACE CLOSED”",
     "“Sydney airspace wasn't closed… Myths around #sydneysiege debunked.”", "0.53"],
    ["Nhầm vì số liệu (nhãn bài: True)", "“148 passengers were on board #GermanWings Airbus A320…”",
     "“…A320 has crashed in the French Alps with 142 passengers on board”", "0.70"],
    ["Bỏ sót", "“Most compelling image… courtesy of Banksy.”", "“Great picture by Banksy. So simple, yet so powerful.”", "0.35"],
], [2100, 3400, 3500, 900])
spacer()
P(f"Nhãn PHEME gán theo câu chuyện nên bài đính chính trong một câu chuyện sai cũng mang nhãn False. Trong "
  f"{link['flagged_false_story_posts']} bài gắn cờ đúng, NLI đánh giá "
  f"{link['flagged_false_story_posts_contradicting_claim']} bài là mâu thuẫn với tin gốc; đọc lướt thấy có cả bài đính chính lẫn "
  "lỗi của NLI. Ngoài ra, nhiều bài gắn cờ chỉ cùng sự kiện mà không nêu điều bị coi là sai: ví dụ với tin “Michael Brown bị "
  "bắn 10 phát”, cả 25 bài bị gắn cờ nói về vụ việc nhưng không bài nào nhắc đến 10 phát.")
A, IN, OUTSIDE, TOP = (ST[k] for k in ("labels_all", "labels_in_false_story", "labels_outside_false_story", "labels_top100"))
FIX = ST["detect_correction"]["keyword_or_nli_both"]
P(f"Để đo mức độ này, {ST['flagged']} bài bị gắn cờ được chia ba loại: **lan tin** (nêu điều bị coi là sai như một thông tin), "
  "**đính chính** (bác bỏ hoặc đưa thông tin thay thế) và **khác** (không nêu điều đó). Điều bị coi là sai được xác định theo "
  "tên câu chuyện của PHEME. **Toàn bộ nhãn do một trợ lý AI (Claude) gán, chưa được người kiểm chứng**, nên Bảng 12 chỉ có "
  "giá trị tham khảo.")
caption("Bảng 12: Nội dung các bài bị gắn cờ (nhãn do AI gán, chưa kiểm chứng)")
table(["Loại bài", "Tất cả bài gắn cờ", "Thuộc tin sai", "Ngoài tin sai", "100 bài điểm cao nhất"], [
    [name, f"{A[k]} ({pct(A[k] / ST['flagged'], 0)})", str(IN[k]), str(OUTSIDE[k]), str(TOP[k])]
    for name, k in (("Lan tin", "lan"), ("Đính chính", "dinh_chinh"), ("Khác", "khac"))
], [2300, 2300, 1700, 1700, 1900])
spacer()
P(f"Như vậy phần lớn cờ chỉ cùng sự kiện, dù tỷ lệ lan tin cao hơn hẳn ở đầu danh sách ({TOP['lan']}/100). Thử tự nhận ra "
  f"bài đính chính bằng từ phủ định hoặc NLI hai chiều: bắt được {FIX['correct']}/{A['dinh_chinh']} bài, nhưng trong "
  f"{FIX['predicted']} bài bị báo chỉ {FIX['correct']} bài đúng; quy tắc này lại được chọn trên chính tập nhãn trên nên là "
  "con số lạc quan. Vì vậy hệ thống trả về danh sách bài **liên quan** để người duyệt lọc tiếp.")
P("**Dashboard Level 3** (demo/app.py, Hình 8): chọn một tin đã kiểm chứng hoặc nhập tin mới (input), hệ thống trả về các bài "
  "liên quan, số tài khoản, số phản hồi, phần còn kịp cảnh báo và đường lan truyền (output). Người dùng chỉnh được ngưỡng và "
  "thời điểm kiểm chứng; có thể bật NLI cho 30 bài giống nhất. Các chế độ UC-TTT và CF trước đó vẫn được giữ.")
figure("demo_tracing_screenshot.png", 5.6)
figcap("Hình 8: Chế độ “Truy vết tin đã kiểm chứng” trên Dashboard.")
caption("Bảng 13: Chi phí tài nguyên")
table(["Mô hình / Giai đoạn", "Thời gian", "Phần cứng / Peak VRAM", "Ghi chú"], [
    ["UC-TTT Full 12-d (Tầng 1), 5 folds", "38.2 phút", "Tesla T4 / ~2.1 GB", "75.18% accuracy LOEO"],
    ["DeBERTa-v3-NLI cho phản hồi (chạy 1 lần)", "~6 phút", "Tesla T4 / ~4.5 GB", "Cache dùng lại cho CF"],
    ["CF-Twitter-RoBERTa (đối chứng), 5 folds", "~33 phút (FP16)", "Tesla T4 / ~5.8 GB", "Phải huấn luyện lại khi đổi dữ liệu"],
    ["Truy vết (MiniLM + TF-IDF + NLI)", "vài phút cho toàn bộ đánh giá", "RTX 3050 Laptop 4 GB",
     "Không huấn luyện mô hình lớn"],
], [3700, 1900, 2000, 2300])
spacer()

# ================= 5. Discussion =================
keep(93)
rich(94, "5.1 Kiểm chứng giả thuyết (H1–H3)")
bullet("H1 (ủng hộ một phần):",
       f"UC-TTT cao và ổn định hơn TTT ({tests['ttt']['events_won']}/5 sự kiện), nhưng chênh lệch chưa đạt ý nghĩa thống kê "
       f"(p = {tests['ttt']['p_value']:.2f}).")
bullet("H2 (bác bỏ):",
       "lọc bằng chứng NLI × uy tín, 48 đặc trưng SNA và huấn luyện đầu cuối đều không đưa việc tự phán đúng/sai trên sự kiện mới "
       "ra khỏi vùng đoán bừa.")
bullet("H3 (ủng hộ khi kiểm chứng nhanh):",
       f"so khớp hơn hẳn CF khi kết luận có ngay; với độ trễ 1 giờ vẫn cao hơn nhưng chưa chắc chắn; với độ trễ 6 giờ không còn "
       f"hơn (AP {f3(D6['combined']['ap'])} so với {f3(D6['cf_model']['ap'])}). Quét ngược các bài đã đăng có thể bù phần này nhưng "
       "chưa được đo bằng AP.")
rich(98, "5.2 Bài học và hạn chế")
bullet("Bài học 1 — Chia dữ liệu theo câu chuyện:",
       "với nhãn gán theo câu chuyện, chia ngẫu nhiên theo luồng cho điểm rất cao mà không nói lên khả năng với tin mới.")
bullet("Bài học 2 — Con người giữ phần khó:",
       "để người kiểm chứng kết luận một lần và máy lo phần lặp lại cho kết quả dùng được hơn là để máy tự phán.")
bullet("Hạn chế:",
       "(1) so sánh với CF không cùng điều kiện; (2) không phát hiện được tin chưa ai kiểm chứng; (3) tại ngưỡng, khoảng 6/10 cờ "
       "là báo động giả, và cờ gồm cả bài đính chính lẫn bài chỉ cùng sự kiện (theo nhãn AI, "
       "chỉ khoảng 3/10 cờ là bài lan tin, Bảng 12); (4) chỉ 37 câu chuyện sai nên khoảng tin cậy rộng, Ferguson gần như không đo "
       "được; (5) kho kiểm chứng được mô phỏng từ nhãn và cách gom câu chuyện của PHEME; (6) tiếng Anh, Twitter 2014–2015, retweet và quan "
       "hệ follow chỉ có cho một phần nhỏ số luồng và được thu thập sau sự kiện.")

# ================= 6. Conclusion =================
keep(102)
P(f"**Kết luận:** đồ án sàng lọc tin đồn bằng UC-TTT (75.18% accuracy, LOEO) và chỉ ra rằng việc tự phán đúng/sai trên sự kiện "
  f"mới chưa khả thi với dữ liệu này. Chuyển sang truy vết tin đã kiểm chứng cho AP {f2(ap0)} so với {f2(apcf)} của mô hình tự "
  "phán, kèm mô tả đợt lan truyền và dashboard cho người kiểm duyệt. Lợi ích chỉ có khi đã có người xác minh tin và giảm nhanh "
  "khi việc xác minh đến muộn.")
P("**Hướng phát triển:** (1) thêm bước phân loại thái độ (stance) để tách bài lan tin với bài đính chính và bài chỉ cùng sự kiện; (2) so khớp có xét con "
  "số và tên riêng để giảm nhầm lẫn kiểu 142 và 148; (3) dùng Tầng 1 để xếp hàng ưu tiên cho người kiểm chứng và đo trên luồng "
  "thời gian thực; (4) mở rộng sang dữ liệu tiếng Việt và mô hình so khớp đa ngôn ngữ.")

# ================= References =================
keep(105)
for i in range(106, 115):
    keep(i)
for ref in (
    "[10] S. Shaar, N. Babulkov, G. Da San Martino, and P. Nakov, \"That is a Known Lie: Detecting Previously Fact-Checked "
    "Claims,\" in Proc. ACL, 2020, pp. 3607–3618.",
    "[11] Y. Ganin, E. Ustinova, H. Ajakan, P. Germain, H. Larochelle, F. Laviolette, M. Marchand, and V. Lempitsky, "
    "\"Domain-Adversarial Training of Neural Networks,\" Journal of Machine Learning Research, vol. 17, no. 59, pp. 1–35, 2016.",
    "[12] W. Wang, F. Wei, L. Dong, H. Bao, N. Yang, and M. Zhou, \"MiniLM: Deep Self-Attention Distillation for Task-Agnostic "
    "Compression of Pre-Trained Transformers,\" in Proc. NeurIPS, 2020.",
    "[13] N. Reimers and I. Gurevych, \"Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks,\" in Proc. EMNLP-IJCNLP, "
    "2019, pp. 3982–3992.",
):
    rich(114, ref)

# ================= Appendices =================
keep(115)
keep(116)
keep(117)
edit_table(118, {(1, 4): "Cấu hình chính"})
spacer()

H2("Appendix B: Các thử nghiệm Tầng 2 theo hướng phân loại")
caption("Bảng B1: Giám sát trong sự kiện (5-Fold CV). Chịu ảnh hưởng rò rỉ câu chuyện (Mục 4.2)")
edit_table(56, {}, drop_rows=(3,))
spacer()
caption("Bảng B2: Sự kiện mới (5-Fold LOEO), xác suất tin sai trên toàn bộ 5,447 luồng")
edit_table(59, {
    (1, 2): "0.5504 / 4.64%",
    (2, 0): "v2a: Nối cứng P(R) UC-TTT × Hybrid (BERT + SNA-LGBM + NLI)",
    (5, 0): "v4a: + DEAR-GRL (λ=0.15)",
    (6, 0): "v4b: + DEAR-GRL (λ=0.30)",
})
spacer()
v3, v4 = loeo["cf_no_dear"], loeo["dear_lam015"]
P(f"DEAR-GRL chưa cho bằng chứng cải thiện: AUROC gộp chỉ tăng "
  f"{v4['p_misinfo_joint']['auroc_pooled'] - v3['p_misinfo_joint']['auroc_pooled']:.3f}, trong khi AUROC từng sự kiện giảm ở cả "
  f"5 sự kiện (trung bình {v3['p_misinfo_joint']['auroc_event_mean']:.3f} → {v4['p_misinfo_joint']['auroc_event_mean']:.3f}); λ "
  f"được chọn theo kết quả kiểm tra. Ngoài ra, chỉ dùng P(tin đồn) để xếp hạng đã đạt AUROC "
  f"{v4['p_rumour']['auroc_pooled']:.3f}, cao hơn điểm đầy đủ. Đoán “không phải tin sai” cho mọi luồng đã đạt "
  f"{pct(C['always_not_false_accuracy'], 2)} accuracy, nên accuracy đầu cuối 95.32% ở Bảng B1 cần đọc kèm mốc này.")
P("**Giải thích TreeSHAP [9].** Hình B1 và B2 giải thích một mô hình LightGBM phụ chỉ dùng 48 đặc trưng SNA + NLI (AUROC 0.597 "
  "và 0.523 khi LOEO), không phải CF-Twitter-RoBERTa hay phương pháp truy vết. Do mô hình này yếu, tỷ trọng đặc trưng chỉ mô tả "
  "cách nó ra quyết định, không cho biết nguyên nhân khiến một tin là sai.")
keep(78)
figcap("Hình B1: TreeSHAP toàn cục trên mô hình LightGBM phụ (1,307 luồng False vs True).")
keep(80)
figcap("Hình B2: TreeSHAP cục bộ (Top-8 yếu tố log-odds) trên 3 ca tin sai.")

rich(120, "Appendix C: Kế hoạch thực hiện và phân công nhóm")
caption("Bảng C1: Lộ trình thực hiện và phân công công việc Nhóm 6 (Tuần 1 – Tuần 14)")
edit_table(122, {
    (4, 1): "Xây dựng Tầng 2 phân loại: DeBERTa-v3-NLI (97,410 phản hồi), 48-d SNA, 7 baselines & Early Detection.",
    (5, 1): "CF-Twitter-RoBERTa + DEAR-GRL; đổi Tầng 2 sang truy vết tin đã kiểm chứng; Demo Level 3 & báo cáo.",
})

# Bỏ ảnh cũ không còn dùng và đánh số lại id hình.
used = {b.get(qn("r:embed")) for b in body.iter(qn("a:blip"))}
for rid, rel in list(d.part.rels.items()):
    if rel.reltype.endswith("/image") and rid not in used:
        d.part.drop_rel(rid)
for n, pr in enumerate(body.iter(qn("wp:docPr")), start=1):
    pr.set("id", str(n))

d.save(OUT)
print("saved", OUT)
