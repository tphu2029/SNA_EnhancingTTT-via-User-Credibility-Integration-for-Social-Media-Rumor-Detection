import json
import math
import os
import pickle
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.dataset import build_tree, paper_time_windows, _parse_time
from src.data.interaction_features import extract_interaction_features, INTERACTION_DIM
from src.data.misinfo_features import (
    SNA_WITH_NLI_NAMES,
    compute_structural_virality,
    extract_misinfo_thread_features,
    get_top_debunking_replies,
    load_nli_scores,
)
from src.data.stance_signals import stance_vector, STANCE_DIM
from src.data.user_feature_builder import UserCredibilityExtractor as TrainUserExtractor
from src.data.veracity_labels import (
    IGNORE_VERACITY_INDEX,
    VERACITY_3CLASS_NAMES,
    VERACITY_4CLASS_NAMES,
    extract_four_class_label,
    extract_misinformation_binary_label,
    extract_veracity_label,
)
from src.models.multitask_ucttt import MultiTaskUCTTT
from src.models.ucttt_classifier import UserCredibilityTemporalTreeTransformer
from demo.utils import UserCredibilityExtractor, TextEmbeddingExtractor, parse_twitter_datetime

EVENT_FOLD_MAP = {
    "charliehebdo": 0,
    "ferguson": 1,
    "germanwings-crash": 2,
    "ottawashooting": 3,
    "sydneysiege": 4,
}
FOLD_EVENT_MAP = {v: k for k, v in EVENT_FOLD_MAP.items()}

ABLATION_SPECS = {
    "without_profile": {
        "display_name": "w/o Profile (8-d: Counts + Ratios)",
        "feature_group": "no_profile",
        "use_tree": True,
        "use_gru": True,
    },
    "without_ratios": {
        "display_name": "w/o Derived Ratios (9-d: Profile + Counts)",
        "feature_group": "no_ratios",
        "use_tree": True,
        "use_gru": True,
    },
    "without_tree_transformer": {
        "display_name": "w/o Tree Transformer (12-d)",
        "feature_group": "all",
        "use_tree": False,
        "use_gru": True,
    },
    "profile_only": {
        "display_name": "Profile Only (4-d)",
        "feature_group": "profile_only",
        "use_tree": True,
        "use_gru": True,
    },
    "ratios_only": {
        "display_name": "Ratios Only (3-d)",
        "feature_group": "ratios_only",
        "use_tree": True,
        "use_gru": True,
    },
    "source_only": {
        "display_name": "Source User Only (12-d root)",
        "feature_group": "source_only",
        "use_tree": True,
        "use_gru": True,
    },
    "counts_only": {
        "display_name": "Counts Only (5-d)",
        "feature_group": "counts_only",
        "use_tree": True,
        "use_gru": True,
    },
    "without_temporal_gru": {
        "display_name": "w/o Temporal GRU (12-d)",
        "feature_group": "all",
        "use_tree": True,
        "use_gru": False,
    },
    "without_counts": {
        "display_name": "w/o Raw Counts (7-d: Profile + Ratios)",
        "feature_group": "no_counts",
        "use_tree": True,
        "use_gru": True,
    },
}

LABEL_NAMES = {
    0: "Non-rumour (Tin xác thực)",
    1: "Rumour (Tin đồn)",
}

class RumorDetectionDemoEngine:
    def __init__(self, device: Optional[str] = None):
        self.root_dir = ROOT
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.user_extractor = UserCredibilityExtractor()
        self.train_user_extractor = TrainUserExtractor()

        self.threads: List[Dict[str, Any]] = []
        self.threads_by_id: Dict[str, Dict[str, Any]] = {}
        self.text_embeddings: Optional[Dict[str, torch.Tensor]] = None

        # Model cache: fold_idx -> (model_ttt, model_uc)
        self.model_cache: Dict[int, Tuple[UserCredibilityTemporalTreeTransformer, UserCredibilityTemporalTreeTransformer]] = {}
        # Ablation checkpoint cache: (variant_key, event_name) -> (model, checkpoint_rel_path)
        self.ablation_cache: Dict[Tuple[str, str], Tuple[UserCredibilityTemporalTreeTransformer, str]] = {}
        # Stage-2 Misinformation / Veracity caches (tự động nạp khi có file từ Kaggle)
        self.misinfo_oof_preds: Dict[str, Dict[str, Dict[str, Any]]] = {}
        self.misinfo_summary_meta: Dict[str, Dict[str, Any]] = {}
        self.misinfo_ckpt_cache: Dict[Tuple[str, int], Tuple[MultiTaskUCTTT, str, Dict[str, Any]]] = {}
        self.misinfo_spread_data: Optional[Dict[str, Any]] = None
        self.nli_scores: Optional[Dict[str, np.ndarray]] = None
        self.shap_summary: Optional[Dict[str, Any]] = None
        self._shap_lgbm_models: Dict[str, Any] = {}
        self._shap_resolved_cache: Optional[Tuple[List[Dict[str, Any]], np.ndarray, np.ndarray]] = None
        self._misinfo_scanned: bool = False

    def load_data(self):
        """Tải dữ liệu PHEME đã tiền xử lý và precomputed BERT embeddings."""
        pkl_path = self.root_dir / "data" / "processed" / "pheme_processed.pkl"
        emb_path = self.root_dir / "data" / "processed" / "text_embeddings_bert.pt"
        
        if not pkl_path.exists():
            raise FileNotFoundError(f"Không tìm thấy file dữ liệu: {pkl_path}")
        if not emb_path.exists():
            raise FileNotFoundError(f"Không tìm thấy file embeddings: {emb_path}")
            
        with open(pkl_path, "rb") as f:
            self.threads = pickle.load(f)
            
        self.threads_by_id = {str(th["thread_id"]): th for th in self.threads}
        self.text_embeddings = torch.load(emb_path, map_location="cpu", weights_only=False)

    def load_models_for_fold(self, fold_idx: int = 3) -> Tuple[UserCredibilityTemporalTreeTransformer, UserCredibilityTemporalTreeTransformer]:
        """Tải cặp checkpoint: TTT Baseline và UC-TTT Proposed cho fold chỉ định."""
        if fold_idx in self.model_cache:
            return self.model_cache[fold_idx]
            
        ttt_ckpt_path = self.root_dir / "results" / "checkpoints" / "ttt_baseline" / f"ttt_baseline_fold_{fold_idx}.pt"
        uc_dir = self.root_dir / "results" / "checkpoints" / "ucttt"
        uc_ckpt_path = uc_dir / f"ucttt_fold_{fold_idx}.pt"
        if not uc_ckpt_path.exists():
            uc_ckpt_path = uc_dir / f"ucttt_gated_mode5_fold_{fold_idx}.pt"
        
        if not ttt_ckpt_path.exists():
            raise FileNotFoundError(f"Không tìm thấy checkpoint TTT Baseline: {ttt_ckpt_path}")
        if not uc_ckpt_path.exists():
            raise FileNotFoundError(f"Không tìm thấy checkpoint UC-TTT Proposed: {uc_ckpt_path}")
            
        # 1. Khởi tạo & nạp trọng số TTT Baseline (use_user_credibility=False)
        model_ttt = UserCredibilityTemporalTreeTransformer(
            text_input_dim=768,
            d_model=768,
            nhead=12,
            num_tree_layers=6,
            fc_hidden_dim=600,
            use_user_credibility=False,
            window_aggregation="cumulative",
        ).to(self.device)
        
        ckpt_ttt = torch.load(ttt_ckpt_path, map_location=self.device, weights_only=False)
        state_ttt = ckpt_ttt["model_state_dict"] if "model_state_dict" in ckpt_ttt else ckpt_ttt
        model_ttt.load_state_dict(state_ttt)
        model_ttt.eval()
        
        # 2. Khởi tạo & nạp trọng số UC-TTT Proposed (use_user_credibility=True, gated)
        model_uc = UserCredibilityTemporalTreeTransformer(
            text_input_dim=768,
            d_model=768,
            nhead=12,
            num_tree_layers=6,
            fc_hidden_dim=600,
            use_user_credibility=True,
            fusion_type="gated",
            window_aggregation="cumulative",
        ).to(self.device)
        
        ckpt_uc = torch.load(uc_ckpt_path, map_location=self.device, weights_only=False)
        state_uc = ckpt_uc["model_state_dict"] if "model_state_dict" in ckpt_uc else ckpt_uc
        model_uc.load_state_dict(state_uc)
        model_uc.eval()
        
        self.model_cache[fold_idx] = (model_ttt, model_uc)
        return model_ttt, model_uc

    def get_events(self) -> List[str]:
        return list(EVENT_FOLD_MAP.keys())

    def get_threads_for_event(self, event_name: str, min_replies: int = 1) -> List[Dict[str, Any]]:
        return [
            th for th in self.threads
            if th["event"] == event_name and len(th.get("reactions", [])) >= min_replies
        ]

    def _prepare_thread_tensors(self, thread: Dict[str, Any]) -> Dict[str, Any]:
        """Chuẩn hóa dữ liệu đầu vào của luồng hội thoại theo đúng quy cách bài báo Wu et al. 2025."""
        nodes = [thread["source_tweet"]] + list(thread.get("reactions", []))
        n = len(nodes)
        
        # 1. Text Embeddings (d = 768)
        text_tensors = []
        for x in nodes:
            x_id = str(x.get("id"))
            if self.text_embeddings and x_id in self.text_embeddings:
                emb = self.text_embeddings[x_id]
            else:
                emb = TextEmbeddingExtractor.get_embedding(x.get("text", ""), device=self.device)
            text_tensors.append(emb)
        text = torch.stack(text_tensors).float() # [N, 768]
        
        # 2. User Features (12 đặc trưng)
        user_feats = []
        for x in nodes:
            if "credibility_features" in x:
                feat = np.asarray(x["credibility_features"], dtype=np.float32)
            elif "raw_user" in x:
                feat = self.user_extractor.extract_from_raw_user(x["raw_user"], x.get("created_at"))
            elif "user" in x:
                feat = self.user_extractor.extract_from_raw_user(x["user"], x.get("created_at"))
            else:
                feat = np.zeros(12, dtype=np.float32)
            user_feats.append(feat)
        user = torch.from_numpy(np.stack(user_feats)).float() # [N, 12]
        
        # 3. Cấu trúc cây & Lát cắt thời gian tích lũy
        parent, depth, reach = build_tree(nodes, thread.get("edges", []))
        times = np.array([_parse_time(x.get("created_at")) for x in nodes])
        win = paper_time_windows(times, window_size=8)
        num_win = int(win.max()) + 1 if len(win) > 0 else 1
        
        related = reach | reach.T
        same_win = win[:, None] == win[None, :]
        adj = related | same_win
        
        return {
            "text_features": text.unsqueeze(0).to(self.device),               # [1, N, 768]
            "user_features": user.unsqueeze(0).to(self.device),               # [1, N, 12]
            "depths": torch.from_numpy(depth).unsqueeze(0).to(self.device),   # [1, N]
            "time_window_assignments": torch.from_numpy(win).unsqueeze(0).to(self.device), # [1, N]
            "num_windows": torch.tensor([num_win], dtype=torch.long, device=self.device),
            "adj_mask": torch.from_numpy(adj).unsqueeze(0).to(self.device).bool(), # [1, N, N]
            "node_padding_mask": torch.zeros((1, n), dtype=torch.bool, device=self.device),
            "timestamps": times,
            "nodes": nodes,
            "window_assignments_raw": win,
            "total_windows": num_win,
        }

    def _compute_timeline_progression(
        self,
        model: UserCredibilityTemporalTreeTransformer,
        h_tree: torch.Tensor,
        tw: torch.Tensor,
        num_windows: torch.Tensor,
        timestamps: np.ndarray,
        use_uc: bool = False,
        root_user_emb: Optional[torch.Tensor] = None,
    ) -> List[Dict[str, Any]]:
        """
        Tính toán xác suất phán đoán qua từng lát cắt thời gian tích lũy w = 0, 1, ..., W-1.
        Phản ánh năng lực Phát hiện sớm (Early Rumor Detection) của mô hình.
        """
        total_w = int(num_windows[0].item())
        root_repr = h_tree[:, 0, :]
        root_time = timestamps[0] if len(timestamps) > 0 and timestamps[0] > 0 else 0
        
        timeline_points = []
        all_window_embeddings = []
        
        for w in range(total_w):
            mask_w = (tw <= w).unsqueeze(-1).float()
            denom = mask_w.sum(dim=1).clamp(min=1e-6)
            pooled_w = (h_tree * mask_w).sum(dim=1) / denom
            all_window_embeddings.append(pooled_w)
            
        seq_full = torch.stack(all_window_embeddings, dim=1) # [1, total_w, d_model]
        
        for w in range(total_w):
            current_seq = seq_full[:, :w+1, :]
            cur_len = torch.tensor([w + 1], device=self.device, dtype=torch.long)
            h_temporal = model.temporal_gru(current_seq, lengths=cur_len)
            
            feats = [root_repr, h_temporal]
            if use_uc and model.use_root_user_shortcut and root_user_emb is not None:
                feats.append(root_user_emb)
                
            logits = model.classifier(torch.cat(feats, dim=-1))
            probs = torch.softmax(logits, dim=-1)[0].detach().cpu().numpy()
            
            nodes_in_w = np.where(tw[0].cpu().numpy() <= w)[0]
            if len(nodes_in_w) > 0 and root_time > 0:
                max_t = np.max(timestamps[nodes_in_w])
                elapsed_minutes = max(0.0, (max_t - root_time) / 60.0)
            else:
                elapsed_minutes = w * 15.0
                
            timeline_points.append({
                "window_idx": w,
                "elapsed_minutes": float(elapsed_minutes),
                "elapsed_label": f"{int(elapsed_minutes)}m" if elapsed_minutes < 60 else f"{elapsed_minutes/60:.1f}h",
                "cum_posts": len(nodes_in_w),
                "prob_non_rumour": float(probs[0]),
                "prob_rumour": float(probs[1]),
                "pred_label": int(np.argmax(probs)),
            })
            
        return timeline_points

    def predict_thread(self, thread: Dict[str, Any], fold_idx: Optional[int] = None) -> Dict[str, Any]:
        """
        Thực hiện đánh giá toàn diện một thread theo chuẩn bài báo & output mở rộng:
          1. Thông tin đầu vào chuẩn bài báo (Source Claim, Cây Cascade, Embeddings)
          2. Dự đoán TTT Baseline (Wu et al. 2025)
          3. Dự đoán UC-TTT Proposed (Nhóm 6)
          4. Trọng số giải thích của User Credibility (Gate Alpha)
          5. Diễn biến cảnh báo theo thời gian (Early Rumor Detection Curve)
          6. So sánh đối đầu song song và phân tích sửa lỗi
        """
        event = thread.get("event", "ottawashooting")
        if fold_idx is None:
            fold_idx = EVENT_FOLD_MAP.get(event, 3)
            
        model_ttt, model_uc = self.load_models_for_fold(fold_idx)
        inputs = self._prepare_thread_tensors(thread)
        
        texts = inputs["text_features"]
        depths = inputs["depths"]
        users = inputs["user_features"]
        adj = inputs["adj_mask"]
        tw = inputs["time_window_assignments"]
        nw = inputs["num_windows"]
        timestamps = inputs["timestamps"]
        
        with torch.no_grad():
            # ==========================================
            # 1. Forward Pass: TTT Baseline
            # ==========================================
            h_text_ttt = model_ttt.text_proj(texts) + model_ttt.depth_enc(depths)
            tree_attn_ttt = torch.zeros(adj.shape, dtype=texts.dtype, device=self.device).masked_fill(~adj, float("-inf")).repeat_interleave(model_ttt.nhead, dim=0)
            h_tree_ttt = model_ttt.tree_transformer(h_text_ttt, attn_mask=tree_attn_ttt)
            
            ttt_timeline = self._compute_timeline_progression(
                model_ttt, h_tree_ttt, tw, nw, timestamps, use_uc=False
            )
            final_ttt = ttt_timeline[-1]
            pred_ttt = final_ttt["pred_label"]
            prob_ttt = [final_ttt["prob_non_rumour"], final_ttt["prob_rumour"]]
            
            # ==========================================
            # 2. Forward Pass: UC-TTT Proposed
            # ==========================================
            h_text_uc = model_uc.text_proj(texts) + model_uc.depth_enc(depths)
            u_all = model_uc.user_encoder.encode_user(users)
            root_user_emb = u_all[:, 0, :]
            
            # Trích xuất Gate Alpha (Hệ số điều biến đóng góp User vs Text)
            combined_all = torch.cat([h_text_uc, u_all], dim=-1)
            alpha_all = model_uc.user_encoder.gate(combined_all) # [1, N, d_model]
            
            alpha_root_vec = alpha_all[0, 0, :].cpu().numpy()
            gate_root_mean = float(alpha_root_vec.mean())
            gate_overall_mean = float(alpha_all.mean().item())
            
            h_node_fused = alpha_all * h_text_uc + (1.0 - alpha_all) * u_all
            tree_attn_uc = torch.zeros(adj.shape, dtype=texts.dtype, device=self.device).masked_fill(~adj, float("-inf")).repeat_interleave(model_uc.nhead, dim=0)
            h_tree_uc = model_uc.tree_transformer(h_node_fused, attn_mask=tree_attn_uc)
            
            uc_timeline = self._compute_timeline_progression(
                model_uc, h_tree_uc, tw, nw, timestamps, use_uc=True, root_user_emb=root_user_emb
            )
            final_uc = uc_timeline[-1]
            pred_uc = final_uc["pred_label"]
            prob_uc = [final_uc["prob_non_rumour"], final_uc["prob_rumour"]]

        # Nhãn thực tế (Ground Truth)
        gt_label = int(thread.get("label", -1))
        
        # Phân tích tác động đối đầu giữa 2 mô hình (văn phong học thuật)
        if gt_label != -1:
            if pred_ttt != gt_label and pred_uc == gt_label:
                impact_status = "CORRECTED_BY_UC"
                if gt_label == 0:
                    impact_title = "Hiệu chỉnh phân loại (False Positive Mitigated): UC-TTT dự đoán đúng Non-rumour"
                    impact_desc = "TTT Baseline dự đoán sai thành Rumour do nhạy cảm với từ ngữ ngữ cảnh. UC-TTT kết hợp đặc trưng uy tín người dùng và cấu trúc cây phản hồi đã hiệu chỉnh chính xác về nhãn Non-rumour."
                else:
                    impact_title = "Phục hồi phân loại (False Negative Recovered): UC-TTT phát hiện đúng Rumour"
                    impact_desc = "TTT Baseline bỏ sót tin đồn do văn phong bài gốc mang tính tường thuật trung lập. UC-TTT tổng hợp tín hiệu người dùng và chuỗi phản hồi cộng đồng để xác định chính xác nhãn Rumour."
            elif pred_ttt == gt_label and pred_uc == gt_label:
                impact_status = "BOTH_CORRECT"
                impact_title = "Đồng thuận chính xác (Both Correct): Cả hai mô hình khớp với nhãn thực tế"
                impact_desc = "Cả TTT Baseline và UC-TTT đều đưa ra kết quả trùng khớp với nhãn thực tế của luồng hội thoại."
            elif pred_ttt == gt_label and pred_uc != gt_label:
                impact_status = "TTT_BETTER"
                impact_title = "Suy giảm cục bộ (TTT Baseline Accurate): TTT gốc chính xác hơn ở trường hợp này"
                impact_desc = "Tín hiệu metadata người dùng trong luồng hội thoại này gây nhiễu, khiến TTT Baseline bám sát ngữ nghĩa văn bản tốt hơn."
            else:
                impact_status = "BOTH_WRONG"
                impact_title = "Lỗi đồng thuận (Both Incorrect): Cả hai mô hình đều chưa khớp nhãn thực tế"
                impact_desc = "Trường hợp biên phức tạp (nhiễu cảm xúc hoặc thiếu tín hiệu phân biện thái độ), cả hai mô hình đều dự đoán lệch nhãn thực tế."
        else:
            impact_status = "UNANNOTATED"
            impact_title = "Đánh giá giả lập (Interactive Sandbox): Suy luận thời gian thực"
            impact_desc = "Kết quả chạy trực tiếp trên dữ liệu và thông số người dùng do người dùng tự thiết lập."

        src_raw_u = thread["source_tweet"].get("raw_user", thread["source_tweet"].get("user", {}))
        cred_score = self.user_extractor.compute_credibility_score(src_raw_u)
        
        text_weight_pct = round(gate_root_mean * 100.0, 1)
        user_weight_pct = round((1.0 - gate_root_mean) * 100.0, 1)
        text_weight_tree_pct = round(gate_overall_mean * 100.0, 1)
        user_weight_tree_pct = round((1.0 - gate_overall_mean) * 100.0, 1)

        if src_raw_u.get("verified", False) or cred_score >= 70:
            exp_text = (
                f"Cổng Gated Attention phân bổ {user_weight_pct}% trọng số vào uy tín tác giả gốc "
                f"(trung bình toàn cây: {user_weight_tree_pct}% User / {text_weight_tree_pct}% Text). "
                f"Tài khoản chính danh và chỉ số tương tác cao giúp cân bằng phán đoán qua từng tầng cây."
            )
        else:
            exp_text = (
                f"Cổng Gated Attention phân bổ {user_weight_pct}% trọng số vào uy tín tác giả gốc "
                f"(trung bình toàn cây: {user_weight_tree_pct}% User / {text_weight_tree_pct}% Text). "
                f"Tài khoản chưa xác minh nên mô hình dựa đồng thời vào ngữ nghĩa văn bản và cấu trúc phản hồi."
            )

        return {
            "thread_id": str(thread.get("thread_id", "")),
            "event": event,
            "ground_truth": gt_label,
            "ground_truth_name": LABEL_NAMES.get(gt_label, "Chưa gán nhãn"),
            "source_tweet": {
                "id": str(thread["source_tweet"].get("id", "")),
                "author_name": src_raw_u.get("name", "Unknown"),
                "screen_name": src_raw_u.get("screen_name", "user"),
                "verified": bool(src_raw_u.get("verified", False)),
                "followers_count": int(src_raw_u.get("followers_count", 0) or 0),
                "friends_count": int(src_raw_u.get("friends_count", 0) or 0),
                "reputation_ratio": float(src_raw_u.get("followers_count", 0) or 0) / (float(src_raw_u.get("friends_count", 0) or 0) + 1.0),
                "statuses_count": int(src_raw_u.get("statuses_count", 0) or 0),
                "credibility_score": cred_score,
                "text": thread["source_tweet"].get("text", ""),
                "created_at": thread["source_tweet"].get("created_at", ""),
                "description": src_raw_u.get("description", ""),
            },
            "num_nodes": len(inputs["nodes"]),
            "num_reactions": len(thread.get("reactions", [])),
            "ttt_prediction": {
                "label": pred_ttt,
                "label_name": LABEL_NAMES.get(pred_ttt, "Unknown"),
                "prob_non_rumour": float(prob_ttt[0]),
                "prob_rumour": float(prob_ttt[1]),
                "is_correct": (pred_ttt == gt_label) if gt_label != -1 else None,
            },
            "ucttt_prediction": {
                "label": pred_uc,
                "label_name": LABEL_NAMES.get(pred_uc, "Unknown"),
                "prob_non_rumour": float(prob_uc[0]),
                "prob_rumour": float(prob_uc[1]),
                "is_correct": (pred_uc == gt_label) if gt_label != -1 else None,
            },
            "interpretability": {
                "gate_root_alpha": gate_root_mean,
                "gate_overall_alpha": gate_overall_mean,
                "user_weight_pct": user_weight_pct,
                "text_weight_pct": text_weight_pct,
                "user_weight_tree_pct": user_weight_tree_pct,
                "text_weight_tree_pct": text_weight_tree_pct,
                "explanation_text": exp_text,
            },
            "timeline": {
                "ttt": ttt_timeline,
                "ucttt": uc_timeline,
            },
            "impact": {
                "status": impact_status,
                "title": impact_title,
                "description": impact_desc,
            },
            "misinformation_stage2": self.predict_misinformation_stage2(thread, fold_idx=fold_idx, inputs=inputs),
        }

    def get_ablation_benchmark_data(self) -> Dict[str, Any]:
        """Tải động toàn bộ kết quả 11 cấu hình đồng bộ 5,447 luồng (UC-TTT Full Gated + TTT Baseline + 9 Ablation Gated)."""
        abl_path = self.root_dir / "results" / "ablation" / "ablation_summary.json"
        ucttt_path = self.root_dir / "results" / "ucttt" / "ucttt_results.json"
        ttt_path = self.root_dir / "results" / "ttt_baseline" / "ttt_baseline_results.json"
        if not ttt_path.exists():
            ttt_path = self.root_dir / "results" / "ttt_baseline_results.json"

        with open(abl_path, "r", encoding="utf-8") as f:
            abl = json.load(f)
        with open(ucttt_path, "r", encoding="utf-8") as f:
            ucttt_res = json.load(f)
        with open(ttt_path, "r", encoding="utf-8") as f:
            ttt_base = json.load(f)

        full_event_map = {
            f_item["test_event"]: f_item.get("test_macro_f1", f_item.get("macro_f1", 0.0))
            for f_item in ucttt_res.get("folds", [])
        }
        ttt_event_map = {
            f_item["test_event"]: f_item.get("test_macro_f1", f_item.get("macro_f1", 0.0))
            for f_item in ttt_base.get("folds", [])
        }

        models = []
        full_info = abl["variants"]["full"]
        full_mean_f1 = full_info["mean_loeo"]["macro_f1"] * 100.0
        full_mean_acc = full_info["mean_loeo"]["accuracy"] * 100.0
        full_pooled_acc = full_info["pooled"]["accuracy"] * 100.0
        full_pooled_f1 = full_info["pooled"]["macro_f1"] * 100.0

        # 1. UC-TTT Full (Gated 12-d)
        models.append({
            "id": "full",
            "name": "UC-TTT Full (Gated 12-d)",
            "category": "1. Mô hình Cốt lõi & Chuẩn mực",
            "features_count": 12,
            "mean_f1": full_mean_f1,
            "f1_std": full_info["mean_loeo"]["macro_f1_std"] * 100.0,
            "accuracy": full_mean_acc,
            "pooled_acc": full_pooled_acc,
            "pooled_f1": full_pooled_f1,
            "delta_f1": "0.00% (Ref)",
            "vram": "~2.1 GB",
            "speed": "38.2p / 5F",
            "description": "Mô hình đề xuất tích hợp đủ 12 đặc trưng User Credibility toàn cây qua cơ chế Gated Attention.",
            "key_insight": f"Đỉnh Accuracy ({full_mean_acc:.2f}% Mean / {full_pooled_acc:.2f}% Pooled) & ổn định nhất toàn bảng (±{full_info['mean_loeo']['macro_f1_std']*100:.2f}%), giải cứu Germanwings (67.65% F1, 68.81% Recall).",
            "event_f1": full_event_map,
        })

        # 2. TTT Baseline (Wu et al. 2025 tái hiện)
        ttt_mean = ttt_base["mean_loeo"]["macro_f1"] * 100.0
        ttt_std = ttt_base["mean_loeo"]["macro_f1_std"] * 100.0
        ttt_acc = ttt_base["mean_loeo"]["accuracy"] * 100.0
        ttt_pooled_f1 = ttt_base["pooled"]["macro_f1"] * 100.0
        ttt_pooled_acc = ttt_base["pooled"]["accuracy"] * 100.0
        models.append({
            "id": "ttt_baseline",
            "name": "TTT Baseline (Wu et al. 2025 tái hiện)",
            "category": "1. Mô hình Cốt lõi & Chuẩn mực",
            "features_count": 0,
            "mean_f1": ttt_mean,
            "f1_std": ttt_std,
            "accuracy": ttt_acc,
            "pooled_acc": ttt_pooled_acc,
            "pooled_f1": ttt_pooled_f1,
            "delta_f1": f"{ttt_mean - full_mean_f1:+.2f}%",
            "vram": "~1.8 GB",
            "speed": "~14-16p / 5F*",
            "description": "Mô hình đối chứng 1-1 trên đúng 5,447 luồng & offline BERT 768-d (KHÔNG CÓ User Credibility).",
            "key_insight": f"Thấp hơn UC-TTT Full {full_mean_f1 - ttt_mean:.2f}% Mean F1 (thua ở 4/5 sự kiện), yếu tại Sydney Siege (64.90%) và Germanwings Crash (62.89%).",
            "event_f1": ttt_event_map,
        })

        # 3. 9 Biến thể Ablation đồng bộ 100% Gated Fusion
        meta_dict = {
            "without_profile": ("3. Bóc tách Loại trừ (Leave-Group-Out)", 8, "~2.0 GB", "36.6p / 5F", "Đỉnh Mean F1 (69.74% ± 4.35%) & Pooled F1 (71.96%), thắng 4/5 sự kiện trước TTT (p = 0.0802)."),
            "without_ratios": ("3. Bóc tách Loại trừ (Leave-Group-Out)", 9, "~2.0 GB", "39.2p / 5F", "Đạt 68.49% Mean F1 (-1.16%), giữ ổn định tốt tại Ottawa Shooting (71.44%)."),
            "without_tree_transformer": ("4. Bóc tách Kiến trúc (Architecture)", 12, "~1.7 GB", "6.8p / 5F", "Loại bỏ Tree Transformer làm Mean F1 giảm -1.64% (68.01%), chứng minh mặt nạ tổ tiên cần thiết."),
            "profile_only": ("2. Bóc tách Đặc trưng (Feature Subset)", 4, "~2.0 GB", "41.2p / 5F", "Chỉ dùng 4 đặc trưng hồ sơ đạt 67.75% Mean F1 (-1.90%), vẫn nhỉnh nhẹ hơn TTT tái hiện."),
            "ratios_only": ("2. Bóc tách Đặc trưng (Feature Subset)", 3, "~2.0 GB", "30.5p / 5F", "Chỉ dùng 3 tỷ số hành vi đạt 66.95% Mean F1 (-2.70%), kém ổn định ở Sydney Siege (61.13%)."),
            "source_only": ("2. Bóc tách Đặc trưng (Feature Subset)", 12, "~1.2 GB", "35.6p / 5F", "Chỉ nhìn tác giả gốc: sụp đổ ở Germanwings (53.91% F1, Rumour Recall 25.25%, bỏ sót 151/202 tin đồn)."),
            "counts_only": ("2. Bóc tách Đặc trưng (Feature Subset)", 5, "~2.0 GB", "36.8p / 5F", "Chỉ dùng 5 Counts đạt 66.34% Mean F1 (-3.31%), giảm sâu ở Sydney Siege (55.01%)."),
            "without_temporal_gru": ("4. Bóc tách Kiến trúc (Architecture)", 12, "~1.9 GB", "34.6p / 5F", "Loại bỏ Temporal Bi-GRU làm Mean F1 giảm -3.32% (66.33% ± 6.68%), hụt động lực thời gian."),
            "without_counts": ("3. Bóc tách Loại trừ (Leave-Group-Out)", 7, "~2.0 GB", "34.9p / 5F", "TỤT SÂU NHẤT TOÀN BẢNG (-4.51% xuống 65.14% F1, Germanwings 53.72%), chứng minh Counts là xương sống."),
        }

        ordered_variants = [
            "without_profile",
            "without_ratios",
            "without_tree_transformer",
            "profile_only",
            "ratios_only",
            "source_only",
            "counts_only",
            "without_temporal_gru",
            "without_counts",
        ]

        for k in ordered_variants:
            v = abl["variants"].get(k)
            if not v:
                continue
            cat_tuple = meta_dict.get(k, ("Bóc tách khác", v.get("user_input_dim", 12), "~2.0 GB", "—", ""))
            v_f1 = v["mean_loeo"]["macro_f1"] * 100.0
            v_std = v["mean_loeo"]["macro_f1_std"] * 100.0
            v_acc = v["mean_loeo"]["accuracy"] * 100.0
            v_pooled_f1 = v["pooled"]["macro_f1"] * 100.0
            v_pooled_acc = v["pooled"]["accuracy"] * 100.0
            delta = v.get("delta_mean_loeo_macro_f1", v_f1 - full_mean_f1)

            ev_map = {
                f_item["test_event"]: f_item.get("macro_f1", f_item.get("test_macro_f1", 0.0))
                for f_item in v.get("folds", [])
            }

            models.append({
                "id": k,
                "name": v.get("display_name", k),
                "category": cat_tuple[0],
                "features_count": v.get("user_input_dim", cat_tuple[1]),
                "mean_f1": v_f1,
                "f1_std": v_std,
                "accuracy": v_acc,
                "pooled_acc": v_pooled_acc,
                "pooled_f1": v_pooled_f1,
                "delta_f1": f"{delta:+.2f}%",
                "vram": cat_tuple[2],
                "speed": cat_tuple[3],
                "description": v.get("description", ""),
                "key_insight": cat_tuple[4],
                "event_f1": ev_map,
            })

        wop_info = abl["variants"].get("without_profile", {})
        wor_info = abl["variants"].get("without_ratios", {})
        src_info = abl["variants"].get("source_only", {})
        woc_info = abl["variants"].get("without_counts", {})

        def _fmt_f1_std(d):
            return f"{d['mean_loeo']['macro_f1']*100:.2f}% ± {d['mean_loeo']['macro_f1_std']*100:.2f}%"

        trade_off = [
            {
                "model": "Source User Only (12-d root)",
                "data_crawled_per_thread": "1 User (chỉ tác giả gốc)",
                "vram_footprint": "~1.2 GB",
                "relative_training_time": "~35.6 phút (2,138s / 5 folds)",
                "mean_loeo_f1": _fmt_f1_std(src_info) if src_info else "66.45% ± 7.45%",
                "failure_mode": "Sụp đổ Germanwings (53.91% F1, Rumour Rec. 25.25%, bỏ sót 151/202)",
                "practical_viability": "Rủi ro cao trong thảm kịch diễn tiến nhanh",
            },
            {
                "model": "TTT Baseline (Wu 2025 tái hiện)",
                "data_crawled_per_thread": "0 User (Text + Tree)",
                "vram_footprint": "~1.8 GB",
                "relative_training_time": "~14-16 phút* (ước lượng T4)",
                "mean_loeo_f1": f"{ttt_mean:.2f}% ± {ttt_std:.2f}%",
                "failure_mode": "Thiếu tín hiệu uy tín ở Germanwings (Rec. 45.54%) & Sydney (64.90%)",
                "practical_viability": "Baseline chuẩn nhưng thiếu độ nhạy nguồn tin",
            },
            {
                "model": "UC-TTT w/o Ratios (9-d)",
                "data_crawled_per_thread": "N Users (9 trường Profile+Counts)",
                "vram_footprint": "~2.0 GB",
                "relative_training_time": "~39.2 phút (2,354s / 5 folds)",
                "mean_loeo_f1": _fmt_f1_std(wor_info) if wor_info else "68.49% ± 4.84%",
                "failure_mode": "Giảm nhẹ ở Sydney Siege (63.51%), mạnh ở Ottawa (71.44%)",
                "practical_viability": "Khả thi tốt, bỏ được 3 tỷ số hành vi",
            },
            {
                "model": "UC-TTT w/o Profile (8-d)",
                "data_crawled_per_thread": "N Users (8 trường Counts+Ratios)",
                "vram_footprint": "~2.0 GB",
                "relative_training_time": "~36.6 phút (2,198s / 5 folds)",
                "mean_loeo_f1": _fmt_f1_std(wop_info) if wop_info else "69.74% ± 4.35%",
                "failure_mode": "Đỉnh Mean F1 (69.74%) & Pooled F1 (71.96%), Rumour Rec. 62.53%",
                "practical_viability": "Tối ưu nhẹ cho bài toán ưu tiên F1 & Recall",
            },
            {
                "model": "UC-TTT Full (Gated 12-d)",
                "data_crawled_per_thread": "N Users (12 trường cả cây)",
                "vram_footprint": "~2.1 GB",
                "relative_training_time": "~38.2 phút (2,291s / 5 folds)",
                "mean_loeo_f1": f"{full_mean_f1:.2f}% ± {full_info['mean_loeo']['macro_f1_std']*100:.2f}%",
                "failure_mode": "Không sụp đổ fold nào (Germanwings 67.65% F1, Recall 68.81%)",
                "practical_viability": "Đỉnh Accuracy (72.54% / 75.18%) & ít phương sai nhất (±4.00%)",
            },
        ]

        return {
            "models": models,
            "trade_off": trade_off,
            "summary_insights": {
                "best_acc_model": f"UC-TTT Full ({full_mean_acc:.2f}% Mean Acc / {full_mean_f1:.2f}% F1)",
                "best_f1_model": f"w/o Profile 8-d ({wop_info['mean_loeo']['macro_f1']*100:.2f}% Mean F1)" if wop_info else "w/o Profile 8-d (69.74%)",
                "worst_drop": f"{woc_info['delta_mean_loeo_macro_f1']:+.2f}% khi bỏ Raw Counts ({woc_info['mean_loeo']['macro_f1']*100:.2f}%)" if woc_info else "-4.51% (w/o Raw Counts)",
                "source_only_collapse": "Source Only: Germanwings 53.91% F1 (Rumour Recall 25.25%)",
                "total_models": len(models),
            }
        }

    def _select_ablation_user_tensor(self, user_tensor: torch.Tensor, feature_group: str) -> torch.Tensor:
        """Lọc đúng chiều/cột đặc trưng khớp 1-1 với lúc huấn luyện variant."""
        if feature_group == "source_only":
            u_out = user_tensor.clone()
            if u_out.shape[1] > 1:
                u_out[:, 1:, :] = 0.0
            return u_out
        if feature_group == "all":
            return user_tensor
        return self.train_user_extractor.select_feature_group(user_tensor, mode=feature_group)

    def load_ablation_model(
        self, variant_key: str, event_name: str
    ) -> Optional[Tuple[UserCredibilityTemporalTreeTransformer, str]]:
        """Nạp checkpoint thật của biến thể ablation khớp chính xác theo test event (chống leakage)."""
        cache_key = (variant_key, event_name)
        if cache_key in self.ablation_cache:
            return self.ablation_cache[cache_key]

        spec = ABLATION_SPECS.get(variant_key)
        if spec is None:
            return None

        ckpt_dir = self.root_dir / "results" / "checkpoints" / variant_key
        matches = sorted(ckpt_dir.glob(f"fold_*_{event_name}.pt"))
        if not matches:
            return None

        ckpt_path = matches[0]
        user_dim = TrainUserExtractor.get_feature_dim(spec["feature_group"])
        model = UserCredibilityTemporalTreeTransformer(
            text_input_dim=768,
            user_input_dim=user_dim,
            d_model=768,
            nhead=12,
            num_tree_layers=6,
            fc_hidden_dim=600,
            use_user_credibility=True,
            fusion_type="gated",
            window_aggregation="cumulative",
            use_tree_transformer=spec["use_tree"],
            use_temporal_gru=spec["use_gru"],
        ).to(self.device)

        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        model.load_state_dict(state)
        model.eval()

        rel_path = str(ckpt_path.relative_to(self.root_dir)).replace("\\", "/")
        self.ablation_cache[cache_key] = (model, rel_path)
        return model, rel_path

    def predict_ablation_variant(
        self,
        thread: Dict[str, Any],
        variant_key: str,
        fold_idx: Optional[int] = None,
        inputs: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Dự đoán bằng checkpoint thật của từng biến thể ablation (hoặc TTT Baseline / UC-TTT Full)."""
        event_name = thread.get("event") or FOLD_EVENT_MAP.get(fold_idx if fold_idx is not None else 3, "ottawashooting")
        if fold_idx is None:
            fold_idx = EVENT_FOLD_MAP.get(event_name, 3)

        if inputs is None:
            inputs = self._prepare_thread_tensors(thread)

        gt_label = int(thread.get("label", -1))
        used_real_ckpt = False
        ckpt_rel = ""

        if variant_key == "ttt_baseline":
            model_ttt, _ = self.load_models_for_fold(fold_idx)
            used_real_ckpt = True
            ckpt_rel = f"results/checkpoints/ttt_baseline/ttt_baseline_fold_{fold_idx}.pt"
            display_name = "TTT Baseline (Wu et al. 2025)"
            with torch.no_grad():
                logits = model_ttt(
                    text_features=inputs["text_features"],
                    depths=inputs["depths"],
                    time_window_assignments=inputs["time_window_assignments"],
                    adj_mask=inputs["adj_mask"],
                    node_padding_mask=inputs["node_padding_mask"],
                    num_windows=inputs["num_windows"],
                )
        elif variant_key == "full":
            _, model_uc = self.load_models_for_fold(fold_idx)
            used_real_ckpt = True
            ckpt_rel = f"results/checkpoints/ucttt/ucttt_fold_{fold_idx}.pt"
            display_name = "UC-TTT Full (Gated 12-d)"
            with torch.no_grad():
                logits = model_uc(
                    text_features=inputs["text_features"],
                    depths=inputs["depths"],
                    user_features=inputs["user_features"],
                    time_window_assignments=inputs["time_window_assignments"],
                    adj_mask=inputs["adj_mask"],
                    node_padding_mask=inputs["node_padding_mask"],
                    num_windows=inputs["num_windows"],
                )
        else:
            spec = ABLATION_SPECS[variant_key]
            display_name = spec["display_name"]
            loaded = self.load_ablation_model(variant_key, event_name)
            if loaded is not None:
                model_abl, ckpt_rel = loaded
                used_real_ckpt = True
                u_sel = self._select_ablation_user_tensor(inputs["user_features"], spec["feature_group"])
                with torch.no_grad():
                    logits = model_abl(
                        text_features=inputs["text_features"],
                        depths=inputs["depths"],
                        user_features=u_sel,
                        time_window_assignments=inputs["time_window_assignments"],
                        adj_mask=inputs["adj_mask"],
                        node_padding_mask=inputs["node_padding_mask"],
                        num_windows=inputs["num_windows"],
                    )
            else:
                # Fallback an toàn nếu thiếu file checkpoint
                _, model_uc = self.load_models_for_fold(fold_idx)
                u_feat = inputs["user_features"].clone()
                if spec["feature_group"] == "source_only" and u_feat.shape[1] > 1:
                    u_feat[:, 1:, :] = 0.0
                with torch.no_grad():
                    logits = model_uc(
                        text_features=inputs["text_features"],
                        depths=inputs["depths"],
                        user_features=u_feat,
                        time_window_assignments=inputs["time_window_assignments"],
                        adj_mask=inputs["adj_mask"],
                        node_padding_mask=inputs["node_padding_mask"],
                        num_windows=inputs["num_windows"],
                    )

        prob = torch.softmax(logits, dim=-1)[0].cpu().numpy()
        pred_label = int(np.argmax(prob))
        return {
            "variant_key": variant_key,
            "display_name": display_name,
            "event": event_name,
            "label": pred_label,
            "label_name": LABEL_NAMES.get(pred_label, "Unknown"),
            "prob_non_rumour": float(prob[0]),
            "prob_rumour": float(prob[1]),
            "is_correct": (pred_label == gt_label) if gt_label != -1 else None,
            "using_real_checkpoint": used_real_ckpt,
            "checkpoint_path": ckpt_rel,
        }

    def predict_all_models_for_thread(
        self, thread: Dict[str, Any], fold_idx: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """Chạy đối chứng toàn bộ 11 mô hình thật (Full + TTT Baseline + 9 Ablation) trên một luồng PHEME."""
        event_name = thread.get("event") or FOLD_EVENT_MAP.get(fold_idx if fold_idx is not None else 3, "ottawashooting")
        if fold_idx is None:
            fold_idx = EVENT_FOLD_MAP.get(event_name, 3)

        inputs = self._prepare_thread_tensors(thread)
        order = ["full", "ttt_baseline"] + list(ABLATION_SPECS.keys())
        return [
            self.predict_ablation_variant(thread, vk, fold_idx=fold_idx, inputs=inputs)
            for vk in order
        ]

    # =========================================================================
    # TẦNG 2: PHÁT HIỆN THÔNG TIN SAI LỆCH (MISINFORMATION / VERACITY VERIFICATION)
    # =========================================================================
    def load_misinformation_artifacts(self, force_reload: bool = False) -> Dict[str, Any]:
        """Tự động quét kết quả & checkpoint Tầng 2 (Multi-Task UC-TTT & TTT) trong results/misinformation/."""
        if self._misinfo_scanned and not force_reload:
            return self.misinfo_summary_meta

        self.misinfo_oof_preds = {}
        self.misinfo_summary_meta = {}
        if force_reload:
            self.misinfo_ckpt_cache = {}

        # 1. Tải thống kê Spread of Misinformation & điểm NLI Crowd-Debunking (nếu có)
        spread_path = self.root_dir / "results" / "misinformation_spread_analysis.json"
        if spread_path.exists():
            try:
                with open(spread_path, "r", encoding="utf-8") as f:
                    self.misinfo_spread_data = json.load(f)
            except Exception:
                self.misinfo_spread_data = None

        nli_path = self.root_dir / "data" / "processed" / "nli_stance_scores.pt"
        if nli_path.exists():
            try:
                self.nli_scores = load_nli_scores(str(nli_path))
            except Exception:
                self.nli_scores = None
        else:
            self.nli_scores = None

        # 2. Quét các file *_results.json và *_predictions.json từ Kaggle / Stage-2 NLI Benchmark
        search_dirs = [
            self.root_dir / "results" / "misinformation",
            self.root_dir / "results" / "misinfo_outputs",
            self.root_dir / "results" / "misinfo_cv5_outputs",
            self.root_dir / "results" / "stage2_misinformation",
        ]
        for sdir in search_dirs:
            if not sdir.exists():
                continue
            for res_file in sorted(sdir.glob("*_results.json")):
                fname = res_file.name
                is_cv5 = ("stratified_cv" in fname) or ("cv5" in sdir.name.lower())
                base_slot = "ucttt" if "_ucttt_" in fname else ("ttt" if "_ttt_" in fname else None)
                if base_slot is None:
                    continue
                slot = f"cv5_{base_slot}" if is_cv5 else base_slot
                try:
                    with open(res_file, "r", encoding="utf-8") as f:
                        summary = json.load(f)
                except Exception:
                    continue

                # Ưu tiên bản có đầy đủ nhất (nli / ctx_stance > ucttt thuần) nếu cùng slot
                if slot in self.misinfo_summary_meta and ("_nli_" not in fname and "_ctx_stance" not in fname):
                    continue

                run_tag = summary.get("run_tag", fname.replace("_results.json", ""))
                pred_file = sdir / f"{run_tag}_predictions.json"
                if not pred_file.exists():
                    pred_file = res_file.with_name(fname.replace("_results.json", "_predictions.json"))

                fold_thresh_by_event = {
                    str(fl.get("fold_name", "")): float(fl.get("val_tuned_misinfo_threshold", 0.5))
                    for fl in summary.get("folds", [])
                }
                mean_thresh = float(np.mean(list(fold_thresh_by_event.values()))) if fold_thresh_by_event else 0.5

                self.misinfo_summary_meta[slot] = {
                    "run_tag": run_tag,
                    "results_path": str(res_file.relative_to(self.root_dir)).replace("\\", "/"),
                    "predictions_path": str(pred_file.relative_to(self.root_dir)).replace("\\", "/") if pred_file.exists() else "",
                    "summary": summary,
                    "fold_thresholds": fold_thresh_by_event,
                    "mean_threshold": mean_thresh,
                    "hyperparameters": summary.get("hyperparameters", {}),
                }

                if pred_file.exists():
                    try:
                        with open(pred_file, "r", encoding="utf-8") as f:
                            pred_list = json.load(f)
                        self.misinfo_oof_preds[slot] = {str(p["thread_id"]): p for p in pred_list}
                    except Exception:
                        pass

        # 2b. Ưu tiên nạp kết quả Tầng 2 End-to-End CF-Twitter-RoBERTa + SNA + NLI (CV5 & LOEO) nếu có
        cf_dir = self.root_dir / "results" / "cf_evidence_outputs"
        if not cf_dir.exists():
            cf_dir = self.root_dir / "results" / "cf_evidence"
        if cf_dir.exists():
            for proto_key, slot_key in [("stratified_cv", "cv5_ucttt"), ("loeo", "ucttt")]:
                res_hits = sorted(cf_dir.glob(f"cf_*_{proto_key}_*_results.json"))
                if not res_hits:
                    continue
                rf = res_hits[0]
                pf = rf.with_name(rf.name.replace("_results.json", "_predictions.json"))
                if not pf.exists():
                    continue
                try:
                    with open(rf, "r", encoding="utf-8") as f:
                        summary = json.load(f)
                    with open(pf, "r", encoding="utf-8") as f:
                        pred_list = json.load(f)
                    f_th = {
                        str(fl.get("fold_name", "")): float(fl.get("val_tuned_misinfo_threshold", 0.5))
                        for fl in summary.get("folds", [])
                    }
                    mean_th = float(np.mean(list(f_th.values()))) if f_th else 0.5
                    self.misinfo_oof_preds[slot_key] = {str(p["thread_id"]): p for p in pred_list}
                    self.misinfo_summary_meta[slot_key] = {
                        "run_tag": "CF-Twitter-RoBERTa + SNA + NLI",
                        "results_path": str(rf.relative_to(self.root_dir)).replace("\\", "/"),
                        "predictions_path": str(pf.relative_to(self.root_dir)).replace("\\", "/"),
                        "summary": summary,
                        "fold_thresholds": f_th,
                        "mean_threshold": mean_th,
                        "hyperparameters": {"use_nli": True, "end_to_end_finetune": True},
                    }
                except Exception:
                    pass

        # 2b-bis. Ưu tiên cao nhất cho LOEO: v4a DEAR-GRL (λ=0.15 — AUROC 0.7339, Lift@5% 2.73×, Top-10% Rec 27.5%)
        dear_dir = self.root_dir / "results" / "dear_loeo_outputs"
        if dear_dir.exists():
            dear_rf = dear_dir / "cf_twroberta_sna_nli_dear_loeo_e5_lam015_results.json"
            if not dear_rf.exists():
                hits = sorted(dear_dir.glob("cf_*_dear_loeo_*_results.json"))
                dear_rf = hits[0] if hits else dear_rf
            dear_pf = dear_rf.with_name(dear_rf.name.replace("_results.json", "_predictions.json"))
            if dear_rf.exists() and dear_pf.exists():
                try:
                    with open(dear_rf, "r", encoding="utf-8") as f:
                        summary = json.load(f)
                    with open(dear_pf, "r", encoding="utf-8") as f:
                        pred_list = json.load(f)
                    f_th = {
                        str(fl.get("fold_name", "")): float(fl.get("val_tuned_misinfo_threshold", 0.5))
                        for fl in summary.get("folds", [])
                    }
                    mean_th = float(np.mean(list(f_th.values()))) if f_th else 0.5
                    self.misinfo_oof_preds["ucttt"] = {str(p["thread_id"]): p for p in pred_list}
                    self.misinfo_summary_meta["ucttt"] = {
                        "run_tag": "CF-Twitter-RoBERTa + SNA + NLI + DEAR-GRL (λ=0.15)",
                        "results_path": str(dear_rf.relative_to(self.root_dir)).replace("\\", "/"),
                        "predictions_path": str(dear_pf.relative_to(self.root_dir)).replace("\\", "/"),
                        "summary": summary,
                        "fold_thresholds": f_th,
                        "mean_threshold": mean_th,
                        "hyperparameters": {"use_nli": True, "end_to_end_finetune": True, "use_event_adversarial": True},
                    }
                except Exception:
                    pass

        # 2c. Fallback LOEO: nạp stage2_best_ucttt_nli_predictions.json nếu chưa có CF-Twitter-RoBERTa / DEAR LOEO
        s2_dir = self.root_dir / "results" / "stage2_misinformation"
        s2_pred = s2_dir / "stage2_best_ucttt_nli_predictions.json"
        s2_res = s2_dir / "stage2_benchmark_results.json"
        if s2_pred.exists() and ("CF-Twitter-RoBERTa" not in str(self.misinfo_summary_meta.get("ucttt", {}).get("run_tag", ""))):
            try:
                with open(s2_pred, "r", encoding="utf-8") as f:
                    pred_list = json.load(f)
                fold_th = {}
                best_mk = "hybrid_bert_sna_nli"
                if s2_res.exists():
                    with open(s2_res, "r", encoding="utf-8") as f:
                        bm = json.load(f)
                    best_mk = bm.get("best_e2e_model") or best_mk
                    fold_th = (bm.get("task_c_end_to_end_2stage", {}).get(best_mk, {}) or {}).get("fold_thresholds", {})
                self.misinfo_oof_preds["ucttt"] = {str(p["thread_id"]): p for p in pred_list}
                self.misinfo_summary_meta["ucttt"] = {
                    "run_tag": f"2-Stage UC-TTT + {best_mk}",
                    "results_path": str(s2_res.relative_to(self.root_dir)).replace("\\", "/") if s2_res.exists() else "",
                    "predictions_path": str(s2_pred.relative_to(self.root_dir)).replace("\\", "/"),
                    "summary": {},
                    "fold_thresholds": fold_th,
                    "hyperparameters": {"use_nli": self.nli_scores is not None},
                }
            except Exception:
                pass

        self._misinfo_scanned = True
        self.load_shap_summary(force_reload=force_reload)
        return self.misinfo_summary_meta

    def load_shap_summary(self, force_reload: bool = False) -> Optional[Dict[str, Any]]:
        """Tải kết quả Exact OOF TreeSHAP Tầng 2 (Kaggle) nếu có."""
        if self.shap_summary is not None and not force_reload:
            return self.shap_summary
        for rel in (
            "results/shap_explainability_results/shap_stage2_summary.json",
            "results/shap_explainability/shap_stage2_summary.json",
        ):
            p = self.root_dir / rel
            if p.exists():
                try:
                    with open(p, "r", encoding="utf-8") as f:
                        self.shap_summary = json.load(f)
                    return self.shap_summary
                except Exception:
                    continue
        self.shap_summary = None
        return None

    def explain_thread_local_shap(
        self, thread: Dict[str, Any], top_k: int = 8
    ) -> Optional[Dict[str, Any]]:
        """Trả về giải thích cục bộ Exact TreeSHAP (Top-K đặc trưng đẩy tăng/giảm log-odds False vs True).

        - Ưu tiên 1: Nếu thread nằm trong bộ Out-of-Fold Kaggle đã tính sẵn (shap_stage2_summary.json),
          trả về ngay tức thì (khớp 100% số liệu trong Báo cáo Final).
        - Ưu tiên 2: Với mọi luồng khác trong 5,447 luồng PHEME v5, huấn luyện/cache 1 LightGBM
          (loại trừ đúng sự kiện của luồng đó nếu thuộc 4 sự kiện resolved để chống leakage) và chạy
          Exact TreeSHAP (`pred_contrib=True`) trực tiếp theo thời gian thực.
        """
        self.load_misinformation_artifacts(force_reload=False)
        tid = str(thread.get("thread_id", ""))
        summary = self.load_shap_summary(force_reload=False)

        if summary:
            for item in summary.get("local_cases_resolved_cv5", []):
                if str(item.get("thread_id", "")) == tid:
                    out = dict(item)
                    out["source_type"] = "oof_kaggle_cv5"
                    out["top_factors"] = list(item.get("top_factors", []))[:top_k]
                    return out

        # Suy luận live Exact TreeSHAP bằng LightGBM (pred_contrib=True)
        try:
            from scipy.special import expit
            from experiments.explain_stage2_shap import (
                FEATURE_TO_GROUP,
                display_name,
            )
            from experiments.train_stage2_misinfo import (
                PHEME_4_RESOLVED_EVENTS,
                compute_sample_weights,
                make_gbm_classifier,
            )
        except Exception:
            return None

        if self._shap_resolved_cache is None:
            res_threads = [
                th for th in self.threads
                if th.get("event") in PHEME_4_RESOLVED_EVENTS
                and len(th.get("reactions", [])) >= 1
                and extract_veracity_label(th) in (0, 1)
            ]
            if not res_threads:
                return None
            X_res = np.stack([
                extract_misinfo_thread_features(th, nli_scores=self.nli_scores, include_nli=True)
                for th in res_threads
            ], axis=0).astype(np.float64)
            y_res = np.array([1 if extract_veracity_label(th) == 0 else 0 for th in res_threads], dtype=np.int64)
            self._shap_resolved_cache = (res_threads, X_res, y_res)

        res_threads, X_res, y_res = self._shap_resolved_cache
        ev = str(thread.get("event", ""))
        model_key = ev if ev in PHEME_4_RESOLVED_EVENTS else "_all_"
        if model_key not in self._shap_lgbm_models:
            if model_key != "_all_":
                tr_mask = np.array([th.get("event") != model_key for th in res_threads], dtype=bool)
            else:
                tr_mask = np.ones(len(res_threads), dtype=bool)
            clf = make_gbm_classifier("lgbm", num_classes=2, seed=42)
            sw = compute_sample_weights(y_res[tr_mask], mode="sqrt")
            clf.fit(X_res[tr_mask], y_res[tr_mask], sample_weight=sw)
            self._shap_lgbm_models[model_key] = clf

        clf = self._shap_lgbm_models[model_key]
        x_row = extract_misinfo_thread_features(
            thread, nli_scores=self.nli_scores, include_nli=True
        ).astype(np.float64).reshape(1, -1)
        contrib = np.asarray(clf.booster_.predict(x_row, pred_contrib=True), dtype=np.float64)[0]
        sv = contrib[:-1]
        bv = float(contrib[-1])
        raw_m = float(bv + sv.sum())
        prob = float(expit(raw_m))

        order = np.argsort(-np.abs(sv))[:top_k]
        top_factors = []
        for j in order:
            fn = SNA_WITH_NLI_NAMES[int(j)]
            top_factors.append({
                "feature": fn,
                "display_name": display_name(fn),
                "group": FEATURE_TO_GROUP.get(fn, "other"),
                "feature_value": round(float(x_row[0, int(j)]), 4),
                "shap_value": round(float(sv[int(j)]), 5),
            })

        return {
            "thread_id": tid,
            "event": ev,
            "base_log_odds": round(bv, 4),
            "base_prob": round(float(expit(bv)), 4),
            "final_log_odds": round(raw_m, 4),
            "oof_prob": round(prob, 4),
            "top_factors": top_factors,
            "source_type": "live_treeshap_loeo" if model_key != "_all_" else "live_treeshap_full",
        }

    def _find_misinfo_checkpoint(self, slot: str, fold_idx: int) -> Optional[Path]:
        """Tìm file checkpoint .pt của Multi-Task Misinformation cho slot ('ucttt' hoặc 'ttt') và fold_idx."""
        ckpt_dir = self.root_dir / "results" / "checkpoints" / "misinformation"
        if not ckpt_dir.exists():
            return None
        cands = sorted(ckpt_dir.glob(f"multitask_{slot}_*_fold_{fold_idx}.pt"))
        if not cands:
            return None
        # Ưu tiên bản có ctx_stance nếu tồn tại nhiều biến thể
        for c in cands:
            if "_ctx_stance_" in c.name:
                return c
        return cands[0]

    def _load_misinfo_checkpoint_model(
        self, slot: str, fold_idx: int
    ) -> Optional[Tuple[MultiTaskUCTTT, str, Dict[str, Any]]]:
        cache_key = (slot, fold_idx)
        if cache_key in self.misinfo_ckpt_cache:
            return self.misinfo_ckpt_cache[cache_key]

        ckpt_path = self._find_misinfo_checkpoint(slot, fold_idx)
        if ckpt_path is None:
            return None

        meta_hp = (self.misinfo_summary_meta.get(slot) or {}).get("hyperparameters", {})
        fname = ckpt_path.name
        use_user = bool(meta_hp.get("use_user_credibility", slot == "ucttt"))
        use_ctx = bool(meta_hp.get("use_interaction_features", "_ctx" in fname))
        use_stance = bool(meta_hp.get("use_stance", "_stance" in fname))
        user_dim = int(meta_hp.get("user_input_dim", 12 + (INTERACTION_DIM if use_ctx else 0)))

        model = MultiTaskUCTTT(
            text_input_dim=768,
            user_input_dim=user_dim,
            d_model=int(meta_hp.get("d_model", 768)),
            nhead=int(meta_hp.get("nhead", 12)),
            num_tree_layers=int(meta_hp.get("num_tree_layers", 6)),
            num_time_windows=8,
            gru_hidden_dim=128,
            fc_hidden_dim=600,
            veracity_hidden_dim=384,
            num_veracity_classes=3,
            use_user_credibility=use_user,
            fusion_type=str(meta_hp.get("fusion_type", "gated")),
            window_aggregation="cumulative",
            use_stance=use_stance,
        ).to(self.device)

        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        model.load_state_dict(state)
        model.eval()

        rel_path = str(ckpt_path.relative_to(self.root_dir)).replace("\\", "/")
        cfg = {"use_user": use_user, "use_ctx": use_ctx, "use_stance": use_stance}
        self.misinfo_ckpt_cache[cache_key] = (model, rel_path, cfg)
        return model, rel_path, cfg

    def compute_thread_spread_telemetry(self, thread: Dict[str, Any]) -> Dict[str, Any]:
        """Tính nhanh chỉ số lan truyền & thái độ phản biện (Deny/Query/Emotion/Δt) của luồng hiện tại."""
        src = thread["source_tweet"]
        reacs = list(thread.get("reactions", []))
        nodes = [src] + reacs
        parent, depths, _ = build_tree(nodes, thread.get("edges", []))
        times = np.array([_parse_time(x.get("created_at")) for x in nodes], dtype=np.float64)
        dt_min = np.maximum((times[1:] - times[0]) / 60.0, 0.0) if len(times) > 1 else np.array([0.0])
        virality = compute_structural_virality(parent)

        stance_sum = np.zeros(STANCE_DIM, dtype=np.float64)
        for r in reacs:
            stance_sum += stance_vector(r.get("text", ""), is_source=False)
        n_r = max(len(reacs), 1)
        return {
            "num_reactions": len(reacs),
            "max_depth": int(depths.max()) if len(depths) > 0 else 0,
            "structural_virality": round(float(virality), 2),
            "median_reply_min": round(float(np.median(dt_min)), 1),
            "deny_count": int(stance_sum[1]),
            "query_count": int(stance_sum[2]),
            "emotion_count": int(stance_sum[3]),
            "deny_pct": round(float(stance_sum[1] / n_r * 100.0), 2),
            "query_pct": round(float(stance_sum[2] / n_r * 100.0), 2),
            "support_pct": round(float(stance_sum[0] / n_r * 100.0), 2),
            "emotion_pct": round(float(stance_sum[3] / n_r * 100.0), 2),
        }

    def predict_misinformation_stage2(
        self,
        thread: Dict[str, Any],
        fold_idx: Optional[int] = None,
        inputs: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Suy luận Tầng 2: Misinformation / Veracity (False / True / Unverified) + P(Misinformation).

        Ưu tiên: (1) Suy luận trực tiếp từ checkpoint MultiTaskUCTTT (.pt) nếu có;
                 (2) Nạp xác suất Out-of-Fold thật từ *_predictions.json (Kaggle);
                 (3) Nếu chưa nạp kết quả Kaggle, vẫn trả về nhãn thật PHEME Veracity & Spread telemetry.
        """
        self.load_misinformation_artifacts(force_reload=False)

        tid = str(thread.get("thread_id", ""))
        event_name = thread.get("event") or FOLD_EVENT_MAP.get(fold_idx if fold_idx is not None else 3, "ottawashooting")
        if fold_idx is None:
            fold_idx = EVENT_FOLD_MAP.get(event_name, 3)

        v_gt = extract_veracity_label(thread)
        four_gt = extract_four_class_label(thread)
        misinfo_gt = extract_misinformation_binary_label(thread)
        telemetry = self.compute_thread_spread_telemetry(thread)

        slot_preds: Dict[str, Optional[Dict[str, Any]]] = {
            "ucttt": None, "ttt": None, "cv5_ucttt": None, "cv5_ttt": None
        }

        for slot in ("ucttt", "ttt", "cv5_ucttt", "cv5_ttt"):
            meta = self.misinfo_summary_meta.get(slot) or {}
            default_th = float(meta.get("mean_threshold", 0.25))
            thresh = float((meta.get("fold_thresholds") or {}).get(event_name, default_th))

            # Ưu tiên 1: Live checkpoint inference (.pt) — chỉ cho slot LOEO
            loaded = self._load_misinfo_checkpoint_model(slot, fold_idx) if not slot.startswith("cv5_") else None
            if loaded is not None:
                model, rel_path, cfg = loaded
                if inputs is None:
                    inputs = self._prepare_thread_tensors(thread)
                u_feat = inputs["user_features"]
                if cfg["use_ctx"]:
                    inter_np = extract_interaction_features(
                        inputs["nodes"], inputs["timestamps"], inputs["text_features"][0].detach().cpu()
                    )
                    inter_t = torch.from_numpy(inter_np).unsqueeze(0).to(self.device)
                    u_feat = torch.cat([u_feat, inter_t], dim=-1)

                stance_t = None
                if cfg["use_stance"]:
                    st_np = np.stack([
                        stance_vector(x.get("text", ""), is_source=(i == 0))
                        for i, x in enumerate(inputs["nodes"])
                    ])
                    stance_t = torch.from_numpy(st_np).unsqueeze(0).to(self.device)

                with torch.no_grad():
                    out = model(
                        text_features=inputs["text_features"],
                        depths=inputs["depths"],
                        user_features=u_feat if cfg["use_user"] else None,
                        time_window_assignments=inputs["time_window_assignments"],
                        adj_mask=inputs["adj_mask"],
                        node_padding_mask=inputs["node_padding_mask"],
                        num_windows=inputs["num_windows"],
                        stance_features=stance_t,
                    )
                    probs = MultiTaskUCTTT.compute_joint_probabilities(out["rumour_logits"], out["veracity_logits"])

                rp = probs["rumour_probs"][0].cpu().numpy()
                vp = probs["veracity_cond_probs"][0].cpu().numpy()
                fp = probs["four_class_probs"][0].cpu().numpy()
                p_misinfo = float(probs["misinfo_joint_prob"][0].item())
                v_pred = int(np.argmax(vp))
                f_pred = int(np.argmax(fp))
                slot_preds[slot] = {
                    "p_rumour": float(rp[1]),
                    "p_false_given_rumour": float(vp[0]),
                    "p_true_given_rumour": float(vp[1]),
                    "p_unverified_given_rumour": float(vp[2]),
                    "p_misinfo_joint": p_misinfo,
                    "veracity_pred": v_pred,
                    "veracity_pred_name": VERACITY_3CLASS_NAMES[v_pred],
                    "four_class_pred": f_pred,
                    "four_class_pred_name": VERACITY_4CLASS_NAMES[f_pred],
                    "misinfo_pred": int(p_misinfo >= thresh),
                    "threshold": thresh,
                    "source_type": "live_checkpoint",
                    "source_path": rel_path,
                }
                continue

            # Ưu tiên 2: Out-of-fold predictions thật từ Kaggle (*_predictions.json)
            oof_map = self.misinfo_oof_preds.get(slot)
            if oof_map and tid in oof_map:
                rec = oof_map[tid]
                vp = [
                    float(rec["p_false_given_rumour"]),
                    float(rec["p_true_given_rumour"]),
                    float(rec["p_unverified_given_rumour"]),
                ]
                v_pred = int(np.argmax(vp))
                f_pred = int(rec.get("four_class_pred", 0))
                slot_preds[slot] = {
                    "p_rumour": float(rec["p_rumour"]),
                    "p_false_given_rumour": vp[0],
                    "p_true_given_rumour": vp[1],
                    "p_unverified_given_rumour": vp[2],
                    "p_misinfo_joint": float(rec["p_misinfo_joint"]),
                    "veracity_pred": v_pred,
                    "veracity_pred_name": VERACITY_3CLASS_NAMES[v_pred],
                    "four_class_pred": f_pred,
                    "four_class_pred_name": VERACITY_4CLASS_NAMES[f_pred],
                    "misinfo_pred": int(rec["misinfo_pred"]),
                    "threshold": thresh,
                    "source_type": "oof_predictions",
                    "source_path": meta.get("predictions_path", ""),
                }

        cv5_avail = (slot_preds["cv5_ucttt"] is not None) or (slot_preds["cv5_ttt"] is not None)
        loeo_avail = (slot_preds["ucttt"] is not None) or (slot_preds["ttt"] is not None)
        return {
            "available": loeo_avail or cv5_avail,
            "cv5_available": cv5_avail,
            "loeo_available": loeo_avail,
            "ground_truth_veracity": v_gt,
            "ground_truth_veracity_name": VERACITY_3CLASS_NAMES[v_gt] if v_gt != IGNORE_VERACITY_INDEX else "Non-rumour",
            "ground_truth_4class": four_gt,
            "ground_truth_4class_name": VERACITY_4CLASS_NAMES[four_gt],
            "is_misinformation_gt": bool(misinfo_gt == 1),
            "ucttt": slot_preds["ucttt"],
            "ttt": slot_preds["ttt"],
            "cv5_ucttt": slot_preds["cv5_ucttt"],
            "cv5_ttt": slot_preds["cv5_ttt"],
            "ucttt_model_tag": (self.misinfo_summary_meta.get("ucttt") or {}).get("run_tag", "Multi-Task UC-TTT"),
            "cv5_ucttt_model_tag": (self.misinfo_summary_meta.get("cv5_ucttt") or {}).get("run_tag", "Multi-Task UC-TTT + NLI (CV5)"),
            "using_real_nli": self.nli_scores is not None,
            "top_debunking_replies": get_top_debunking_replies(thread, nli_scores=self.nli_scores, top_k=3),
            "spread_telemetry": telemetry,
            "spread_benchmark": self.misinfo_spread_data,
            "shap_global_summary": self.shap_summary,
        }

    def get_misinformation_benchmark_data(self) -> Dict[str, Any]:
        """Trả về kết quả đối chứng Multi-Task Misinformation (nếu có) + bảng Spread of Misinformation."""
        self.load_misinformation_artifacts(force_reload=False)
        return {
            "models": self.misinfo_summary_meta,
            "spread_analysis": self.misinfo_spread_data,
        }
