import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from demo.inference_engine import RumorDetectionDemoEngine
from demo.preset_cases import PRESET_CASES
from demo.utils import UserCredibilityExtractor as DemoUserExtractor
from src.data.user_feature_builder import UserCredibilityExtractor as TrainUserExtractor


def main():
    print("=" * 80)
    print("KIỂM THỬ TOÀN DIỆN ĐỘNG CƠ SUY LUẬN DEMO (10 CHECKPOINTS + 11 BENCHMARK MODELS)")
    print("=" * 80)

    engine = RumorDetectionDemoEngine()
    engine.load_data()
    print(f"-> Đã tải {len(engine.threads)} threads và embeddings thành công.\n")

    # 1. Kiểm thử 5 Preset Cases với 10 checkpoints thật
    for i, p in enumerate(PRESET_CASES, 1):
        print(f"[{i}/5] Ca: {p['title']}")
        th = engine.threads_by_id.get(p["thread_id"])
        assert th is not None, f"Không tìm thấy thread {p['thread_id']}"

        res = engine.predict_thread(th, fold_idx=p["fold"])
        src = res["source_tweet"]
        ttt = res["ttt_prediction"]
        uc = res["ucttt_prediction"]
        interp = res["interpretability"]

        print(f"  • Tác giả: @{src['screen_name']} (Verified: {src['verified']}, Followers: {src['followers_count']:,})")
        print(f"  • Nhãn gốc: {res['ground_truth_name']}")
        print(f"  • TTT Baseline:  {ttt['label_name']} (P_rumour: {ttt['prob_rumour']*100:.1f}%) [Đúng: {ttt['is_correct']}]")
        print(f"  • UC-TTT Đề xuất:{uc['label_name']} (P_rumour: {uc['prob_rumour']*100:.1f}%) [Đúng: {uc['is_correct']}]")
        print(f"  • Cổng Gate:     Root User {interp['user_weight_pct']}% | Tree User {interp['user_weight_tree_pct']}%")
        print(f"  • Lát cắt timeline: {len(res['timeline']['ucttt'])} mốc thời gian")
        print(f"  • Đánh giá:      {res['impact']['title']}\n")

        assert uc["is_correct"] is True, f"UC-TTT phải dự đoán đúng preset {p['id']}"
        assert ttt["is_correct"] is False and res["impact"]["status"] == "CORRECTED_BY_UC", (
            f"Preset {p['id']} phải là CORRECTED_BY_UC"
        )

    # 2. Kiểm thử đồng bộ get_ablation_benchmark_data (11 cấu hình 5,447 luồng GATED)
    abl = engine.get_ablation_benchmark_data()
    models = {m["id"]: m for m in abl["models"]}
    assert len(models) == 11, f"Kỳ vọng 11 mô hình benchmark, thực tế {len(models)}"
    assert math.isclose(models["full"]["mean_f1"], 69.6487567, abs_tol=0.05)
    assert math.isclose(models["full"]["accuracy"], 72.5379185, abs_tol=0.05)
    assert math.isclose(models["ttt_baseline"]["mean_f1"], 67.3979899, abs_tol=0.05)
    assert math.isclose(models["without_profile"]["mean_f1"], 69.7432897, abs_tol=0.05)
    assert math.isclose(models["without_counts"]["mean_f1"], 65.1414504, abs_tol=0.05)
    print("-> [OK] Benchmark Mục 5 đồng bộ 100% 11 cấu hình Gated trên 5,447 luồng.")

    # 2b. Kiểm thử nạp & suy luận checkpoint thật cho tất cả 11 mô hình (trên ca Germanwings @itvnews)
    gc_th = engine.threads_by_id["580882674413375488"]
    all_11_gc = engine.predict_all_models_for_thread(gc_th)
    assert len(all_11_gc) == 11, f"Kỳ vọng 11 mô hình thật, thực tế {len(all_11_gc)}"
    assert all(x["using_real_checkpoint"] for x in all_11_gc), f"Có biến thể chưa dùng checkpoint thật: {all_11_gc}"
    print("-> [OK] Đã nạp & suy luận thành công từ checkpoint thật của cả 11 mô hình trên ca Germanwings:")
    for item in all_11_gc:
        print(f"     - {item['variant_key']:26s} | P(R)={item['prob_rumour']*100:5.1f}% | OK={str(item['is_correct']):5s} | {item['checkpoint_path']}")

    # 3. Kiểm thử thứ tự 12 đặc trưng Demo == Training Pipeline
    sample_tweet = {
        "id": "999",
        "created_at": "Wed Jan 07 11:00:00 +0000 2015",
        "text": "Breaking test",
        "user": {
            "verified": True,
            "default_profile_image": False,
            "description": "Official news",
            "created_at": "Mon Jan 07 11:00:00 +0000 2013",
            "followers_count": 125000,
            "friends_count": 320,
            "statuses_count": 15400,
            "favourites_count": 800,
            "listed_count": 950,
        },
    }
    v_demo = DemoUserExtractor.extract_from_raw_user(sample_tweet["user"], sample_tweet["created_at"])
    v_train = TrainUserExtractor().extract_from_tweet(sample_tweet)
    assert (abs(v_demo - v_train) < 1e-5).all(), f"Lệch vector user feature: {v_demo} vs {v_train}"
    print("-> [OK] Vector 12 đặc trưng User Credibility khớp 100% pipeline huấn luyện.")

    print("=" * 80)
    print("HOÀN TẤT KIỂM THỬ TOÀN DIỆN DEMO!")
    print("=" * 80)


if __name__ == "__main__":
    main()
