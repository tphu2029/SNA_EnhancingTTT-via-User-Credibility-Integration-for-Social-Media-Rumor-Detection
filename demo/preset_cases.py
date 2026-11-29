"""
Danh sách 5 Ca Thực Nghiệm Đối Chứng Tiêu Biểu (PHEME v5 Benchmark — 5,447 luồng)
Khớp 100% kết quả thực tế từ 10 checkpoint đã xác thực:
  - TTT Baseline: results/checkpoints/ttt_baseline/ttt_baseline_fold_0..4.pt
  - UC-TTT Full (Gated): results/checkpoints/ucttt/ucttt_fold_0..4.pt

Mỗi ca đại diện chính xác cho 1 trong 5 sự kiện Leave-One-Event-Out:
  1. Charlie Hebdo (CH) - Fold 0
  2. Sydney Siege (SS) - Fold 4
  3. Ferguson (FG) - Fold 1
  4. Ottawa Shooting (OS) - Fold 3
  5. Germanwings Crash (GC) - Fold 2
"""

PRESET_CASES = [
    {
        "id": "case_charlie_hebdo",
        "title": "Charlie Hebdo (CH): @aellick — Hiệu chỉnh báo động giả",
        "category": "False Positive Mitigated (TTT: 71.3% → UC-TTT: 10.3%)",
        "thread_id": "552808785329549313",
        "event": "charliehebdo",
        "fold": 0,
        "badge": "Fold 0 (CH): TTT 71.3% → UC-TTT 10.3%",
        "summary": "Tài khoản xác minh @aellick (5,761 followers, tick xanh) dẫn lại thông tin từ truyền thông Pháp về vụ tấn công Charlie Hebdo. Do chứa các từ khóa nhạy cảm về bạo lực, TTT Baseline dự đoán nhầm thành Rumour (71.3%). UC-TTT phân bổ 43.4% trọng số cổng Gate cho uy tín người dùng cùng 9 phản hồi, hạ xác suất xuống 10.3% và phân loại đúng Non-rumour.",
    },
    {
        "id": "case_sydney_siege",
        "title": "Sydney Siege (SS): @BBCBreaking — Phục hồi tin đồn bị bỏ sót",
        "category": "False Negative Recovered (TTT: 2.1% → UC-TTT: 77.2%)",
        "thread_id": "544357563534680064",
        "event": "sydneysiege",
        "fold": 4,
        "badge": "Fold 4 (SS): TTT 2.1% → UC-TTT 77.2%",
        "summary": "Hãng tin @BBCBreaking (12.5M followers, tick xanh) đăng tin nóng chưa kiểm chứng về việc con tin thoát khỏi quán cà phê Lindt ở Sydney. TTT Baseline bỏ sót hoàn toàn (2.1% P(Rumour)). UC-TTT kết hợp cấu trúc cây 10 phản hồi và trọng số Gate 38.6% User đã điều chỉnh xác suất lên 77.2%, nhận diện đúng nhãn Rumour.",
    },
    {
        "id": "case_ferguson",
        "title": "Ferguson (FG): @AntonioFrench — Hiệu chỉnh báo động giả",
        "category": "False Positive Mitigated (TTT: 75.1% → UC-TTT: 16.9%)",
        "thread_id": "498585089828478977",
        "event": "ferguson",
        "fold": 1,
        "badge": "Fold 1 (FG): TTT 75.1% → UC-TTT 16.9%",
        "summary": "Nghị sĩ địa phương @AntonioFrench (103.9k followers, tick xanh) cập nhật tình hình biểu tình #Ferguson kèm 19 phản hồi. TTT Baseline phân loại nhầm thành Rumour (75.1%) do văn bản ngắn và chứa từ khóa bạo loạn. UC-TTT sử dụng 40.6% trọng số từ thông tin tác giả xác thực và cây hội thoại, đưa xác suất về 16.9% (Non-rumour).",
    },
    {
        "id": "case_ottawa_shooting",
        "title": "Ottawa Shooting (OS): @OttawaPolice — Xác minh thông báo công quyền",
        "category": "False Positive Mitigated (TTT: 70.6% → UC-TTT: 26.9%)",
        "thread_id": "524983395026497536",
        "event": "ottawashooting",
        "fold": 3,
        "badge": "Fold 3 (OS): TTT 70.6% → UC-TTT 26.9%",
        "summary": "Tài khoản chính thức Sở Cảnh sát Ottawa @OttawaPolice (33.7k followers, tick xanh) phát khuyến cáo phong tỏa khu vực trung tâm. TTT Baseline bị bối cảnh xả súng chi phối nên dự đoán sai (70.6%). UC-TTT tích hợp độ uy tín tài khoản công quyền (36.9% User Weight) và 18 phản hồi, hiệu chỉnh đúng về Non-rumour (26.9%).",
    },
    {
        "id": "case_germanwings",
        "title": "Germanwings (GC): @itvnews — Phục hồi tin đồn thảm kịch",
        "category": "False Negative Recovered (TTT: 41.0% → UC-TTT: 83.8%)",
        "thread_id": "580882674413375488",
        "event": "germanwings-crash",
        "fold": 2,
        "badge": "Fold 2 (GC): TTT 41.0% → UC-TTT 83.8%",
        "summary": "Kênh @itvnews (618k followers, tick xanh) dẫn thông tin sơ bộ chưa kiểm chứng về việc phi công bị khóa ngoài buồng lái. Văn phong báo chí chuẩn mực khiến TTT Baseline bỏ sót (41.0%). Nhờ tổng hợp 14 phản hồi tranh luận dưới cây cùng Gated Fusion (35.7% User / 64.3% Text), UC-TTT nâng xác suất lên 83.8% (Rumour).",
    },
]
