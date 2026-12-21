"""
Danh sách Ca Thực Nghiệm Chứng Thực khớp 100% với Báo cáo Final (Nhóm 6 — G06-B.1).

Gồm 2 bộ ca đối chứng bổ trợ:
  1. MISINFO_PRESET_CASES (Trọng tâm Báo cáo — Tầng 2 Misinformation, Bảng 6, Hình 5 & DEAR-GRL LOEO):
     - Ca 1 (Sydney Siege — FALSE): @newscomauHQ (544277852968210432) — MT-TTT 0.3% → CF-TwRoBERTa 97.1%
     - Ca 2 (Charlie Hebdo — FALSE): @Renzo_Soprano (552978476605923328) — MT-TTT 4.7% → CF-TwRoBERTa 97.1%
     - Ca 3 (Germanwings — FALSE): @slone (581300992194572288) — MT-TTT 0.3% → CF-TwRoBERTa 95.2%
     - Ca 4 (Ottawa Shooting — FALSE, LOEO DEAR-GRL): @PzFeed (524950264303075328) — LOEO MT-TTT 1.7% → DEAR-GRL 94.9%
     - Ca 5 (Sydney Siege — TRUE Rumour Đối chứng): @RT_com (544285296565948416) — MT-TTT báo nhầm 99.8% → CF đúng TRUE (Misinfo 2.9%)

  2. STAGE1_PRESET_CASES (Nền tảng GĐ1 — 5 Ca UC-TTT vs TTT Baseline trên 5 sự kiện LOEO):
     Khớp 100% 10 checkpoint thật (results/checkpoints/ttt_baseline & results/checkpoints/ucttt).
"""

MISINFO_PRESET_CASES = [
    {
        "id": "misinfo_sydney_airspace",
        "btn_label": "1. Sydney Siege [FALSE]\n@newscomauHQ (0.3% → 97.1%)",
        "title": "Bảng 6 & Hình 5 — Sydney Siege (FALSE): @newscomauHQ — Báo lớn tick xanh vẫn bị cộng đồng bác bỏ lật ngược",
        "category": "Misinformation Bắt Đúng (CV5: MT-TTT 0.3% Bỏ sót → CF-TwRoBERTa 97.1%)",
        "thread_id": "544277852968210432",
        "event": "sydneysiege",
        "fold": 4,
        "default_protocol": "cv5",
        "summary": (
            "Kênh tin tức có tick xanh @newscomauHQ (169k followers) đăng tin sai lệch rằng toàn bộ không phận Sydney đã đóng cửa. "
            "Multi-Task TTT bỏ sót hoàn toàn (0.3%), nhưng CF-Twitter-RoBERTa + SNA + NLI phát hiện chính xác 97.1% nhờ Top-1 bình luận "
            "bác bỏ @Petchary (NLI 100%): 'BBC reporting airspace not shut down'. Biểu đồ Local TreeSHAP (Hình 5) chứng minh dù tick xanh kéo giảm (−0.09), "
            "tín hiệu NLI Max Contradict (+0.50) cùng uy tín đám đông (+0.22) đã hoàn toàn lật ngược dự đoán (31.5% → 63.0%)."
        ),
    },
    {
        "id": "misinfo_charlie_banksy",
        "btn_label": "2. Charlie Hebdo [FALSE]\n@Renzo_Soprano (4.7% → 97.1%)",
        "title": "Bảng 6 & Hình 5 — Charlie Hebdo (FALSE): @Renzo_Soprano — Bức tranh #JeSuisCharlie gán nhầm cho Banksy",
        "category": "Misinformation Bắt Đúng (CV5: MT-TTT 4.7% Bỏ sót → CF-TwRoBERTa 97.1%)",
        "thread_id": "552978476605923328",
        "event": "charliehebdo",
        "fold": 0,
        "default_protocol": "cv5",
        "summary": (
            "Tài khoản @Renzo_Soprano (141k followers, chưa xác minh) lan truyền bức tranh tưởng niệm Charlie Hebdo nhưng gán nhầm tác giả là Banksy. "
            "Multi-Task TTT bỏ sót (4.7%), còn CF-Twitter-RoBERTa + SNA + NLI bắt chuẩn 97.1% nhờ Top-1 bằng chứng @AnnieBruton (NLI 99.8%): "
            "'Not Banksy. By @LucilleClerc'. Local TreeSHAP xác nhận lực đẩy phối hợp từ uy tín nguồn đăng (+0.23, +0.15), NLI Max Contradict (+0.13) và Debunk Escalation (+0.11)."
        ),
    },
    {
        "id": "misinfo_germanwings_convert",
        "btn_label": "3. Germanwings [FALSE]\n@slone (0.3% → 95.2%)",
        "title": "Bảng 6 & Hình 5 — Germanwings Crash (FALSE): @slone — Tin giả 'phi công cải đạo Hồi giáo'",
        "category": "Misinformation Bắt Đúng (CV5: MT-TTT 0.3% Bỏ sót → CF-TwRoBERTa 95.2%)",
        "thread_id": "581300992194572288",
        "event": "germanwings-crash",
        "fold": 2,
        "default_protocol": "cv5",
        "summary": (
            "Tài khoản chưa xác minh @slone (33k followers) dẫn tin đồn sai lệch cho rằng cơ phó Andreas Lubitz đã cải đạo Hồi giáo. "
            "Multi-Task TTT bỏ sót hoàn toàn (0.3%), trong khi CF-Twitter-RoBERTa + SNA + NLI bắt chính xác 95.2% nhờ lời phản bác trực diện của @rivo_land122 (NLI 97.5%). "
            "Đặc biệt trên Local TreeSHAP (Hình 5), cả 8/8 đặc trưng hàng đầu cùng đồng thuận đẩy ĐỎ lên 78.7% (Reply Velocity +0.61, Activity +0.32, Không tick xanh +0.29, NLI +0.12)."
        ),
    },
    {
        "id": "misinfo_ottawa_dear_loeo",
        "btn_label": "4. Ottawa [FALSE • LOEO]\n@PzFeed (1.7% → 94.9%)",
        "title": "Kịch bản Sự kiện Mới (5-Fold LOEO DEAR-GRL) — Ottawa Shooting (FALSE): @PzFeed — 'Nhiều tay súng tại 3 địa điểm'",
        "category": "Bắt Đúng Trên Sự Kiện Mới (LOEO: MT-TTT 1.7% → DEAR-GRL λ=0.15: 94.9%)",
        "thread_id": "524950264303075328",
        "event": "ottawashooting",
        "fold": 3,
        "default_protocol": "loeo",
        "summary": (
            "Minh họa năng lực tổng quát hóa trên SỰ KIỆN HOÀN TOÀN MỚI (5-Fold LOEO — mô hình chưa từng thấy bất kỳ bài đăng nào của Ottawa Shooting lúc train): "
            "@PzFeed lan truyền tin sai lệch rằng có nhiều tay súng hoạt động tại 3 địa điểm quanh Quốc hội Canada. "
            "Multi-Task TTT LOEO bỏ sót hoàn toàn (1.7%), nhưng mô hình v4a CF-Twitter-RoBERTa + SNA + NLI + DEAR-GRL (λ=0.15) vẫn bắt trúng 94.9% (và 96.3% trên CV5)!"
        ),
    },
    {
        "id": "contrast_sydney_true_rumour",
        "btn_label": "5. Đối chứng [TRUE Rumour]\n@RT_com (99.8% → 2.9%)",
        "title": "Đối chứng Tin đồn ĐÚNG vs Tin sai lệch — Sydney Siege (TRUE Rumour): @RT_com — Chặn báo động giả của MT-TTT",
        "category": "Phân Tách Đúng/Sai (CV5: MT-TTT báo nhầm 99.8% → CF đúng TRUE, Misinfo 2.9%)",
        "thread_id": "544285296565948416",
        "event": "sydneysiege",
        "fold": 4,
        "default_protocol": "cv5",
        "summary": (
            "Minh họa ranh giới cốt lõi giữa Rumour và Misinformation (Khoảng trống 2 trong Báo cáo): @RT_com đưa tin nóng vụ bắt cóc con tin tại quán café Lindt Sydney "
            "với cờ đen đặt trước cửa sổ — đây là TIN ĐỒN ĐÚNG (TRUE Rumour). Multi-Task TTT báo động giả 99.8% là Misinformation, trong khi CF-Twitter-RoBERTa + SNA + NLI "
            "nhận diện chính xác là True Rumour (P(True|R) = 95.3%, xác suất Misinformation chỉ 2.9% trên CV5 và 1.7% trên LOEO DEAR-GRL)."
        ),
    },
]

STAGE1_PRESET_CASES = [
    {
        "id": "case_charlie_hebdo",
        "btn_label": "1. Charlie Hebdo (CH)\n@aellick (71.3% → 10.3%)",
        "title": "Tầng 1 (LOEO Fold 0 — CH): @aellick — UC-TTT hiệu chỉnh báo động giả",
        "category": "False Positive Mitigated (TTT: 71.3% → UC-TTT: 10.3%)",
        "thread_id": "552808785329549313",
        "event": "charliehebdo",
        "fold": 0,
        "default_protocol": "loeo",
        "summary": "Tài khoản xác minh @aellick (5,761 followers, tick xanh) dẫn lại thông tin từ truyền thông Pháp về vụ tấn công Charlie Hebdo. Do chứa các từ khóa nhạy cảm về bạo lực, TTT Baseline dự đoán nhầm thành Rumour (71.3%). UC-TTT phân bổ trọng số cổng Gate cho uy tín người dùng cùng 9 phản hồi, hạ xác suất xuống 10.3% và phân loại đúng Non-rumour.",
    },
    {
        "id": "case_sydney_siege",
        "btn_label": "2. Sydney Siege (SS)\n@BBCBreaking (2.1% → 77.2%)",
        "title": "Tầng 1 (LOEO Fold 4 — SS): @BBCBreaking — UC-TTT phục hồi tin đồn bị bỏ sót",
        "category": "False Negative Recovered (TTT: 2.1% → UC-TTT: 77.2%)",
        "thread_id": "544357563534680064",
        "event": "sydneysiege",
        "fold": 4,
        "default_protocol": "loeo",
        "summary": "Hãng tin @BBCBreaking (12.5M followers, tick xanh) đăng tin nóng chưa kiểm chứng về việc con tin thoát khỏi quán cà phê Lindt ở Sydney. TTT Baseline bỏ sót hoàn toàn (2.1% P(Rumour)). UC-TTT kết hợp cấu trúc cây 10 phản hồi và Gated Attention đã nâng xác suất lên 77.2%, nhận diện đúng nhãn Rumour.",
    },
    {
        "id": "case_ferguson",
        "btn_label": "3. Ferguson (FG)\n@AntonioFrench (75.1% → 16.9%)",
        "title": "Tầng 1 (LOEO Fold 1 — FG): @AntonioFrench — UC-TTT giữ vững sự kiện trái miền Ferguson",
        "category": "False Positive Mitigated (TTT: 75.1% → UC-TTT: 16.9%)",
        "thread_id": "498585089828478977",
        "event": "ferguson",
        "fold": 1,
        "default_protocol": "loeo",
        "summary": "Nghị sĩ địa phương @AntonioFrench (103.9k followers, tick xanh) cập nhật tình hình biểu tình #Ferguson kèm 19 phản hồi. TTT Baseline phân loại nhầm thành Rumour (75.1%). UC-TTT tận dụng uy tín tác giả xác thực và cây hội thoại, đưa xác suất về 16.9% (Non-rumour) — góp phần giúp UC-TTT đạt 65.78% F1 ở Ferguson.",
    },
    {
        "id": "case_ottawa_shooting",
        "btn_label": "4. Ottawa Shoot. (OS)\n@OttawaPolice (70.6% → 26.9%)",
        "title": "Tầng 1 (LOEO Fold 3 — OS): @OttawaPolice — Xác minh thông báo công quyền",
        "category": "False Positive Mitigated (TTT: 70.6% → UC-TTT: 26.9%)",
        "thread_id": "524983395026497536",
        "event": "ottawashooting",
        "fold": 3,
        "default_protocol": "loeo",
        "summary": "Tài khoản chính thức Sở Cảnh sát Ottawa @OttawaPolice (33.7k followers, tick xanh) phát khuyến cáo phong tỏa khu vực trung tâm. TTT Baseline bị bối cảnh xả súng chi phối nên dự đoán sai (70.6%). UC-TTT tích hợp độ uy tín tài khoản công quyền và 18 phản hồi, hiệu chỉnh đúng về Non-rumour (26.9%).",
    },
    {
        "id": "case_germanwings",
        "btn_label": "5. Germanwings (GC)\n@itvnews (41.0% → 83.8%)",
        "title": "Tầng 1 (LOEO Fold 2 — GC): @itvnews — UC-TTT giải cứu tin đồn thảm kịch",
        "category": "False Negative Recovered (TTT: 41.0% → UC-TTT: 83.8%)",
        "thread_id": "580882674413375488",
        "event": "germanwings-crash",
        "fold": 2,
        "default_protocol": "loeo",
        "summary": "Kênh @itvnews (618k followers, tick xanh) dẫn thông tin sơ bộ chưa kiểm chứng về việc phi công bị khóa ngoài buồng lái. Văn phong báo chí chuẩn mực khiến TTT Baseline bỏ sót (41.0%). Nhờ tổng hợp 14 phản hồi tranh luận dưới cây cùng Gated Fusion, UC-TTT nâng xác suất lên 83.8% (Rumour).",
    },
]

# Alias mặc định trỏ tới trọng tâm Báo cáo Final (Tầng 2 Misinformation)
PRESET_CASES = MISINFO_PRESET_CASES
