from dataclasses import dataclass, field
import math
import sys
from typing import Dict, Any, Optional, List, Tuple
import warnings
import cv2
import numpy as np
from PIL import Image, ImageOps
import streamlit as st
import torch
from transformers import AutoProcessor, AutoModelForCausalLM
from transformers.tokenization_utils_base import PreTrainedTokenizerBase
from ultralytics import YOLO

warnings.filterwarnings("ignore", category=UserWarning, module="torchao")


# ==========================================
# 0. Florence-2 向け transformers 互換パッチ
# ==========================================
def patch_florence2_compatibility() -> None:
    if not hasattr(PreTrainedTokenizerBase, "additional_special_tokens"):
        def _get_additional_special_tokens(self):
            extra = getattr(self, "extra_special_tokens", None)
            if isinstance(extra, dict):
                tokens = []
                for v in extra.values():
                    if isinstance(v, list):
                        tokens.extend(v)
                    elif isinstance(v, str):
                        tokens.append(v)
                return tokens
            if isinstance(extra, list):
                return extra
            return []

        def _set_additional_special_tokens(self, value):
            self.extra_special_tokens = value

        PreTrainedTokenizerBase.additional_special_tokens = property(
            _get_additional_special_tokens,
            _set_additional_special_tokens,
        )

    for mod_name, module in list(sys.modules.items()):
        if module is None:
            continue
        if "configuration_florence2" in mod_name:
            for attr_name, attr_val in vars(module).items():
                if isinstance(attr_val, type) and attr_name.endswith("Config"):
                    if not hasattr(attr_val, "forced_bos_token_id"):
                        setattr(attr_val, "forced_bos_token_id", None)
        if "modeling_florence2" in mod_name:
            for attr_name, attr_val in vars(module).items():
                if isinstance(attr_val, type) and issubclass(attr_val, torch.nn.Module):
                    if not hasattr(attr_val, "_supports_sdpa"):
                        setattr(attr_val, "_supports_sdpa", False)
                    if not hasattr(attr_val, "_supports_flash_attn_2"):
                        setattr(attr_val, "_supports_flash_attn_2", False)
                    if not hasattr(attr_val, "_supports_flex_attn"):
                        setattr(attr_val, "_supports_flex_attn", False)


def apply_post_load_florence2_patches(model: torch.nn.Module) -> None:
    if not hasattr(model, "_supports_sdpa"):
        setattr(model, "_supports_sdpa", False)
    if not hasattr(model, "_supports_flash_attn_2"):
        setattr(model, "_supports_flash_attn_2", False)
    if not hasattr(model, "_supports_flex_attn"):
        setattr(model, "_supports_flex_attn", False)

    cfg = getattr(model, "config", None)
    if cfg is not None:
        if not hasattr(cfg, "forced_bos_token_id"):
            setattr(cfg, "forced_bos_token_id", None)
        text_cfg = getattr(cfg, "text_config", None)
        if text_cfg is not None and not hasattr(text_cfg, "forced_bos_token_id"):
            setattr(text_cfg, "forced_bos_token_id", None)


def prepare_square_image(image: Image.Image, size: int = 768) -> Image.Image:
    rgb = image.convert("RGB")
    return ImageOps.pad(rgb, (size, size), color=(0, 0, 0), centering=(0.5, 0.5))


def crop_center_region(image: Image.Image, ratio: float = 0.75) -> Image.Image:
    w, h = image.size
    crop_w = max(1, int(w * ratio))
    crop_h = max(1, int(h * ratio))
    left = (w - crop_w) // 2
    top = (h - crop_h) // 2
    return image.crop((left, top, left + crop_w, top + crop_h))


def enhance_low_light_bgr(bgr_image: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l_ch)
    merged = cv2.merge((l_enhanced, a_ch, b_ch))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


# ==========================================
# 1. データ構造
# ==========================================
@dataclass
class ObjectProfile:
    description_text: str
    material: str = "不明"
    notable_features: str = ""
    raw_caption: str = ""


@dataclass
class LocationAnalysis:
    estimated_illuminance_lux: float = 0.0
    dust_detected: bool = False
    dust_count: int = 0
    damage_detected: bool = False
    damage_count: int = 0
    window_detected: bool = False
    window_count: int = 0
    structures: list = field(default_factory=list)
    detections_summary: list = field(default_factory=list)


@dataclass
class OutdoorWeatherInput:
    outdoor_temp_c: float
    outdoor_humidity_rh: float
    hvac_mode: str = "none"
    base_indoor_offset_c: float = 0.0


@dataclass
class EnvironmentInput:
    temperature_c: float
    humidity_rh: float
    source: str = "manual_input"
    estimated_temperature_c: Optional[float] = None
    estimated_humidity_rh: Optional[float] = None


# ==========================================
# 2. Florence-2 物体分析
# ==========================================
class Florence2ObjectAnalyzer:
    def __init__(self, model_name: str = "microsoft/Florence-2-base", device: Optional[str] = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32

        patch_florence2_compatibility()
        self.processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
        patch_florence2_compatibility()

        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                dtype=self.dtype,
                trust_remote_code=True,
                attn_implementation="eager",
            ).to(self.device)
        except TypeError:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=self.dtype,
                trust_remote_code=True,
                attn_implementation="eager",
            ).to(self.device)

        patch_florence2_compatibility()
        apply_post_load_florence2_patches(self.model)
        self.model.eval()

    def _run_task(self, image: Image.Image, task_prompt: str, text_input: Optional[str] = None) -> str:
        prompt = task_prompt if text_input is None else f"{task_prompt}{text_input}"
        inputs = self.processor(text=prompt, images=image, return_tensors="pt")
        input_ids = inputs["input_ids"].to(self.device)
        pixel_values = inputs["pixel_values"].to(self.device, dtype=self.dtype)

        patch_florence2_compatibility()
        apply_post_load_florence2_patches(self.model)

        with torch.no_grad():
            generated_ids = self.model.generate(
                input_ids=input_ids,
                pixel_values=pixel_values,
                max_new_tokens=512,
                do_sample=False,
                num_beams=3,
                use_cache=False,
            )

        generated_text = self.processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
        parsed = self.processor.post_process_generation(
            generated_text,
            task=task_prompt,
            image_size=(image.width, image.height),
        )
        return str(parsed.get(task_prompt, ""))

    def analyze_object(self, text_description: str, raw_image: Image.Image) -> ObjectProfile:
        rgb = raw_image.convert("RGB")
        full_sq = prepare_square_image(rgb, size=768)
        center_sq = prepare_square_image(crop_center_region(rgb, ratio=0.75), size=768)

        detailed_caption_full = self._run_task(full_sq, "<MORE_DETAILED_CAPTION>")
        detailed_caption_center = self._run_task(center_sq, "<MORE_DETAILED_CAPTION>")

        material_prompt = (
            f"Object description: '{text_description}'. "
            "What specific materials make up the main body and frame/surface of this object? "
            "Answer concisely with material names."
        )
        risk_prompt = (
            f"Object description: '{text_description}'. "
            "What storage risks apply to this object (humidity/mold, temperature, sunlight/UV, "
            "dust, scratch/fragility, rust/corrosion)?"
        )

        mat_answer = self._run_task(center_sq, "<VQA>", text_input=material_prompt)
        risk_answer = self._run_task(full_sq, "<VQA>", text_input=risk_prompt)

        combined_caption = f"{detailed_caption_full} / 中心部: {detailed_caption_center}"
        combined_features = f"材質推定: {mat_answer.strip()} | 保管上の留意点: {risk_answer.strip()}"
        material_guess = self._extract_material_hint(
            text_description + " " + mat_answer + " " + detailed_caption_full + " " + detailed_caption_center
        )

        return ObjectProfile(
            description_text=text_description,
            material=material_guess,
            notable_features=combined_features,
            raw_caption=combined_caption.strip(),
        )

    @staticmethod
    def _extract_material_hint(combined_text: str) -> str:
        text_lower = combined_text.lower()
        candidates = {
            "木材": ["wood", "wooden", "timber", "plywood", "oak", "pine", "bamboo", "木", "木材", "木製"],
            "金属": ["metal", "iron", "steel", "aluminum", "aluminium", "brass", "copper", "stainless", "金属", "鉄", "鋼", "アルミ", "真鍮", "銅"],
            "紙・布・繊維": ["paper", "cardboard", "canvas", "cloth", "fabric", "cotton", "silk", "wool", "leather", "紙", "布", "キャンバス", "革", "レザー", "繊維"],
            "プラスチック・樹脂": ["plastic", "resin", "polymer", "acrylic", "vinyl", "pvc", "abs", "プラスチック", "樹脂", "アクリル", "ビニル"],
            "ガラス・陶磁器": ["glass", "ceramic", "porcelain", "clay", "stoneware", "ガラス", "陶器", "磁器", "陶磁器"],
            "電子部品・機器": ["electronic", "circuit", "camera", "lens", "device", "battery", "cable", "電子", "機器", "レンズ", "カメラ"],
        }
        found = [label for label, keywords in candidates.items() if any(k in text_lower for k in keywords)]
        return " / ".join(found) if found else "複合・要確認"


# ==========================================
# 3. YOLOv8 + 保管場所分析
# ==========================================
class LocationConditionAnalyzer:
    def __init__(self, yolo_model_path: str = "yolov8s.pt", conf_threshold: float = 0.22):
        self.model = YOLO(yolo_model_path)
        self.conf_threshold = conf_threshold

    @staticmethod
    def estimate_illuminance_lux(bgr_image: np.ndarray) -> float:
        ycrcb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2YCrCb)
        y_channel = ycrcb[:, :, 0].astype(np.float32)
        mean_luminance = float(np.mean(y_channel))
        normalized = np.clip(mean_luminance / 255.0, 0.0, 1.0)
        return round(10.0 + (normalized ** 1.8) * 1500.0, 1)

    @staticmethod
    def _estimate_surface_dust_score(bgr_image: np.ndarray) -> float:
        gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY).astype(np.float32)
        laplacian_var = float(cv2.Laplacian(gray, cv2.CV_32F).var())
        blur_ratio = np.clip((120.0 - laplacian_var) / 120.0, 0.0, 1.0)
        return round(blur_ratio * 0.4, 3)

    @staticmethod
    def _compute_iou(box_a: List[float], box_b: List[float]) -> float:
        x1 = max(box_a[0], box_b[0])
        y1 = max(box_a[1], box_b[1])
        x2 = min(box_a[2], box_b[2])
        y2 = min(box_a[3], box_b[3])
        inter_w = max(0.0, x2 - x1)
        inter_h = max(0.0, y2 - y1)
        inter_area = inter_w * inter_h
        if inter_area <= 0.0:
            return 0.0
        area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
        area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
        return inter_area / max(area_a + area_b - inter_area, 1e-6)

    def _deduplicate_detections(self, raw_dets: List[Dict[str, Any]], iou_thresh: float = 0.5) -> List[Dict[str, Any]]:
        sorted_dets = sorted(raw_dets, key=lambda d: d["confidence"], reverse=True)
        kept: List[Dict[str, Any]] = []
        for det in sorted_dets:
            if not any(
                k["label"] == det["label"] and self._compute_iou(k["bbox"], det["bbox"]) >= iou_thresh
                for k in kept
            ):
                kept.append(det)
        return kept

    def _predict_tiles_and_full(self, enhanced_bgr: np.ndarray) -> List[Dict[str, Any]]:
        h, w = enhanced_bgr.shape[:2]
        crops: List[Tuple[np.ndarray, int, int]] = [(enhanced_bgr, 0, 0)]

        mid_x, mid_y = w // 2, h // 2
        pad_x, pad_y = int(w * 0.1), int(h * 0.1)
        tile_coords = [
            (0, 0, min(w, mid_x + pad_x), min(h, mid_y + pad_y)),
            (max(0, mid_x - pad_x), 0, w, min(h, mid_y + pad_y)),
            (0, max(0, mid_y - pad_y), min(w, mid_x + pad_x), h),
            (max(0, mid_x - pad_x), max(0, mid_y - pad_y), w, h),
        ]
        for x1, y1, x2, y2 in tile_coords:
            if x2 > x1 and y2 > y1:
                crops.append((enhanced_bgr[y1:y2, x1:x2], x1, y1))

        collected: List[Dict[str, Any]] = []
        for crop_img, offset_x, offset_y in crops:
            results = self.model.predict(source=crop_img, conf=self.conf_threshold, verbose=False)
            for r in results:
                names = r.names
                for box in r.boxes:
                    cls_id = int(box.cls[0].item())
                    conf = float(box.conf[0].item())
                    label = str(names.get(cls_id, cls_id)).lower()
                    bx1, by1, bx2, by2 = box.xyxy[0].tolist()
                    collected.append({
                        "label": label,
                        "confidence": round(conf, 3),
                        "bbox": [
                            round(bx1 + offset_x, 1),
                            round(by1 + offset_y, 1),
                            round(bx2 + offset_x, 1),
                            round(by2 + offset_y, 1),
                        ],
                    })

        return self._deduplicate_detections(collected, iou_thresh=0.5)

    def analyze_location(self, bgr_image: np.ndarray) -> LocationAnalysis:
        illuminance_lux = self.estimate_illuminance_lux(bgr_image)
        enhanced_bgr = enhance_low_light_bgr(bgr_image)
        detections_summary = self._predict_tiles_and_full(enhanced_bgr)

        structures = []
        dust_count = 0
        damage_count = 0
        window_count = 0

        for det in detections_summary:
            label = det["label"]
            if any(k in label for k in ["dust", "dirt", "debris", "soot", "ash", "埃", "ほこり"]):
                dust_count += 1
            elif any(k in label for k in ["damage", "crack", "rust", "mold", "stain", "leak", "peeling", "hole", "破損", "ひび", "カビ", "サビ", "汚れ"]):
                damage_count += 1
            elif any(k in label for k in ["window", "glass", "curtain", "blinds", "窓", "カーテン"]):
                window_count += 1
            elif any(k in label for k in [
                "shelf", "shelves", "rack", "cabinet", "cupboard", "wardrobe",
                "table", "desk", "wall", "door", "chair", "bench", "box", "棚", "壁", "机"
            ]):
                structures.append(det)

        surface_dust_hint = self._estimate_surface_dust_score(bgr_image)
        dust_detected = (dust_count > 0) or (surface_dust_hint >= 0.35)
        if dust_count == 0 and dust_detected:
            dust_count = 1

        return LocationAnalysis(
            estimated_illuminance_lux=illuminance_lux,
            dust_detected=dust_detected,
            dust_count=dust_count,
            damage_detected=damage_count > 0,
            damage_count=damage_count,
            window_detected=window_count > 0,
            window_count=window_count,
            structures=structures,
            detections_summary=detections_summary,
        )


# ==========================================
# 4. 室内補正・相対湿度推定
# ==========================================
class IndoorEnvironmentEstimator:
    @staticmethod
    def saturation_vapor_pressure_hpa(temp_c: float) -> float:
        return 6.1078 * math.exp((17.27 * temp_c) / (temp_c + 237.3))

    @classmethod
    def estimate_indoor_conditions(
        cls,
        weather: OutdoorWeatherInput,
        loc_analysis: LocationAnalysis,
    ) -> tuple[float, float]:
        if weather.hvac_mode == "cooling":
            est_temp = 0.35 * weather.outdoor_temp_c + 0.65 * 26.0 + weather.base_indoor_offset_c
        elif weather.hvac_mode == "heating":
            est_temp = 0.35 * weather.outdoor_temp_c + 0.65 * 21.0 + weather.base_indoor_offset_c
        else:
            solar_offset = 0.0
            if loc_analysis.window_detected:
                solar_offset += 1.0
            if loc_analysis.estimated_illuminance_lux > 500.0:
                solar_offset += 1.5
            est_temp = weather.outdoor_temp_c + weather.base_indoor_offset_c + solar_offset

        est_temp = round(float(np.clip(est_temp, -20.0, 60.0)), 1)

        es_out = cls.saturation_vapor_pressure_hpa(weather.outdoor_temp_c)
        es_in = cls.saturation_vapor_pressure_hpa(est_temp)
        raw_rh_in = weather.outdoor_humidity_rh * (es_out / max(es_in, 1e-6))

        if weather.hvac_mode == "cooling":
            raw_rh_in -= 3.0
        elif weather.hvac_mode == "heating":
            raw_rh_in -= 2.0

        est_rh = round(float(np.clip(raw_rh_in, 5.0, 99.0)), 1)
        return est_temp, est_rh


# ==========================================
# 5. スコア化・適正度算出
# ==========================================
class StorageSuitabilityEvaluator:
    DEFAULT_WEIGHTS: Dict[str, float] = {
        "temperature": 0.25,
        "humidity": 0.30,
        "illuminance": 0.15,
        "dust": 0.15,
        "damage": 0.15,
    }

    def __init__(self, weights: Optional[Dict[str, float]] = None):
        raw_weights = weights or self.DEFAULT_WEIGHTS
        total = sum(raw_weights.values())
        self.weights = {k: v / total for k, v in raw_weights.items()}

    @staticmethod
    def score_temperature(temp_c: float, optimal_min: float = 15.0, optimal_max: float = 25.0) -> float:
        if optimal_min <= temp_c <= optimal_max:
            return 100.0
        diff = (optimal_min - temp_c) if temp_c < optimal_min else (temp_c - optimal_max)
        return float(np.clip(100.0 - diff * 5.0, 0.0, 100.0))

    @staticmethod
    def score_humidity(rh: float, optimal_min: float = 40.0, optimal_max: float = 60.0) -> float:
        if optimal_min <= rh <= optimal_max:
            return 100.0
        diff = (optimal_min - rh) if rh < optimal_min else (rh - optimal_max)
        return float(np.clip(100.0 - diff * 3.0, 0.0, 100.0))

    @staticmethod
    def score_illuminance(lux: float, window_detected: bool, max_ideal_lux: float = 300.0) -> float:
        score = 100.0
        if lux > max_ideal_lux:
            score -= (lux - max_ideal_lux) * 0.08
        if window_detected:
            score -= 15.0
        return float(np.clip(score, 0.0, 100.0))

    @staticmethod
    def score_dust(dust_detected: bool, dust_count: int) -> float:
        if not dust_detected:
            return 100.0
        return float(np.clip(80.0 - (dust_count - 1) * 15.0, 0.0, 100.0))

    @staticmethod
    def score_damage(damage_detected: bool, damage_count: int) -> float:
        if not damage_detected:
            return 100.0
        return float(np.clip(70.0 - (damage_count - 1) * 20.0, 0.0, 100.0))

    def _adjust_optimal_ranges_by_material(self, material: str) -> tuple[tuple[float, float], tuple[float, float]]:
        temp_range = (15.0, 25.0)
        rh_range = (40.0, 60.0)
        if "金属" in material:
            rh_range = (35.0, 50.0)
        elif "紙・布・繊維" in material:
            rh_range = (40.0, 55.0)
        elif "電子部品・機器" in material:
            temp_range = (15.0, 24.0)
            rh_range = (35.0, 55.0)
        return temp_range, rh_range

    def evaluate(
        self,
        obj_profile: ObjectProfile,
        loc_analysis: LocationAnalysis,
        env_input: EnvironmentInput,
    ) -> Dict[str, Any]:
        (t_min, t_max), (h_min, h_max) = self._adjust_optimal_ranges_by_material(obj_profile.material)

        factor_scores = {
            "temperature": self.score_temperature(env_input.temperature_c, t_min, t_max),
            "humidity": self.score_humidity(env_input.humidity_rh, h_min, h_max),
            "illuminance": self.score_illuminance(loc_analysis.estimated_illuminance_lux, loc_analysis.window_detected),
            "dust": self.score_dust(loc_analysis.dust_detected, loc_analysis.dust_count),
            "damage": self.score_damage(loc_analysis.damage_detected, loc_analysis.damage_count),
        }

        weighted_contributions = {
            k: round(factor_scores[k] * self.weights[k], 2)
            for k in factor_scores
        }
        suitability_score = round(sum(weighted_contributions.values()), 2)

        if suitability_score >= 85.0:
            grade = "A（非常に良好）"
        elif suitability_score >= 70.0:
            grade = "B（良好・一部注意）"
        elif suitability_score >= 50.0:
            grade = "C（注意・対策推奨）"
        else:
            grade = "D（不適・リスク高）"

        return {
            "suitability_score": suitability_score,
            "grade": grade,
            "weights": {k: round(v, 3) for k, v in self.weights.items()},
            "factor_scores": {k: round(v, 2) for k, v in factor_scores.items()},
            "weighted_contributions": weighted_contributions,
            "recommended_ranges": {
                "temperature_c": [t_min, t_max],
                "humidity_rh": [h_min, h_max],
            },
        }


# ==========================================
# 6. Streamlit キャッシュ＆UI
# ==========================================
@st.cache_resource
def load_florence_model(model_name: str) -> Florence2ObjectAnalyzer:
    return Florence2ObjectAnalyzer(model_name=model_name)


@st.cache_resource
def load_yolo_model(yolo_path: str, conf_threshold: float) -> LocationConditionAnalyzer:
    return LocationConditionAnalyzer(yolo_model_path=yolo_path, conf_threshold=conf_threshold)


def main() -> None:
    st.set_page_config(page_title="保管適正度 判定システム", layout="wide")
    st.title("保管適正度 判定システム（Streamlit版）")
    st.caption("実行時にブラウザから画像を手動選択し、屋外気象情報・室内補正・手入力確定値から保管適正度を算出します。")

    with st.sidebar:
        st.header("モデル設定")
        florence_name = st.selectbox(
            "Florence-2 モデル",
            ["microsoft/Florence-2-base", "microsoft/Florence-2-large"],
            index=0,
        )
        yolo_name = st.selectbox(
            "YOLOv8 重み",
            ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt"],
            index=1,
        )
        conf_thresh = st.slider("YOLOv8 検出閾値", min_value=0.10, max_value=0.70, value=0.22, step=0.02)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("1. 置く物体（手動選択）")
        object_text = st.text_area(
            "物体の説明・保管上の希望",
            value="木製フレームの油絵。直射日光と高湿度を避けたい。",
            height=80,
        )
        object_file = st.file_uploader(
            "物体画像を選択してください",
            type=["png", "jpg", "jpeg", "webp"],
            key="object_uploader",
        )
        if object_file is not None:
            st.image(object_file, caption=f"選択中: {object_file.name}", use_container_width=True)

    with col2:
        st.subheader("2. 保管場所（手動選択）")
        location_file = st.file_uploader(
            "保管場所の室内画像を選択してください",
            type=["png", "jpg", "jpeg", "webp"],
            key="location_uploader",
        )
        if location_file is not None:
            st.image(location_file, caption=f"選択中: {location_file.name}", use_container_width=True)

    st.subheader("3. 屋外気象情報・室内補正・確定値（手入力）")
    w_col1, w_col2, w_col3, w_col4 = st.columns(4)
    with w_col1:
        out_temp = st.number_input("Web屋外気温（℃）", min_value=-40.0, max_value=60.0, value=18.0, step=0.5)
    with w_col2:
        out_rh = st.number_input("Web屋外相対湿度（%RH）", min_value=0.0, max_value=100.0, value=65.0, step=1.0)
    with w_col3:
        hvac_mode = st.selectbox("空調状態", ["none", "cooling", "heating"], index=0)
    with w_col4:
        base_offset = st.number_input("基本内外温度差補正（℃）", min_value=-15.0, max_value=15.0, value=0.0, step=0.5)

    estimator = IndoorEnvironmentEstimator()
    preview_loc = LocationAnalysis(estimated_illuminance_lux=300.0, window_detected=False)
    est_temp_preview, est_rh_preview = estimator.estimate_indoor_conditions(
        OutdoorWeatherInput(
            outdoor_temp_c=out_temp,
            outdoor_humidity_rh=out_rh,
            hvac_mode=hvac_mode,
            base_indoor_offset_c=base_offset,
        ),
        preview_loc,
    )
    st.info(f"室内推定目安（照度300lux・窓なし仮定）: 気温 **{est_temp_preview} ℃** / 相対湿度 **{est_rh_preview} %RH**")

    c_col1, c_col2 = st.columns(2)
    with c_col1:
        confirmed_temp = st.number_input(
            "確定する室内気温（℃・手入力可）",
            min_value=-40.0,
            max_value=80.0,
            value=float(est_temp_preview),
            step=0.1,
        )
    with c_col2:
        confirmed_rh = st.number_input(
            "確定する室内相対湿度（%RH・手入力可）",
            min_value=0.0,
            max_value=100.0,
            value=float(est_rh_preview),
            step=0.5,
        )

    st.subheader("4. 入力確認と解析実行")
    if object_file is not None and location_file is not None:
        st.success(f"選択確認 — 物体: `{object_file.name}` / 保管場所: `{location_file.name}`")
        confirm_run = st.button("選択した画像と入力内容で保管適正度を判定する", type="primary")
    else:
        st.warning("物体画像と保管場所画像の両方を手動で選択してください。")
        confirm_run = False

    if confirm_run:
        with st.spinner("モデル読み込み・画像解析を実行中..."):
            florence = load_florence_model(florence_name)
            yolo_loc = load_yolo_model(yolo_name, conf_thresh)

            obj_pil = Image.open(object_file).convert("RGB")
            obj_profile = florence.analyze_object(text_description=object_text, raw_image=obj_pil)

            loc_pil = Image.open(location_file).convert("RGB")
            loc_bgr = cv2.cvtColor(np.array(loc_pil), cv2.COLOR_RGB2BGR)
            loc_analysis = yolo_loc.analyze_location(bgr_image=loc_bgr)

            actual_est_temp, actual_est_rh = estimator.estimate_indoor_conditions(
                OutdoorWeatherInput(
                    outdoor_temp_c=out_temp,
                    outdoor_humidity_rh=out_rh,
                    hvac_mode=hvac_mode,
                    base_indoor_offset_c=base_offset,
                ),
                loc_analysis,
            )

            env_input = EnvironmentInput(
                temperature_c=confirmed_temp,
                humidity_rh=confirmed_rh,
                source="manual_input",
                estimated_temperature_c=actual_est_temp,
                estimated_humidity_rh=actual_est_rh,
            )

            evaluator = StorageSuitabilityEvaluator()
            evaluation = evaluator.evaluate(
                obj_profile=obj_profile,
                loc_analysis=loc_analysis,
                env_input=env_input,
            )

        st.divider()
        st.header("判定結果")

        m1, m2, m3 = st.columns(3)
        m1.metric("総合スコア", f"{evaluation['suitability_score']} / 100 点")
        m2.metric("判定ランク", evaluation["grade"])
        m3.metric("推定材質", obj_profile.material)

        r_col1, r_col2 = st.columns(2)
        with r_col1:
            st.subheader("物体分析（Florence-2）")
            st.write(f"**留意点**: {obj_profile.notable_features}")
            st.write(f"**画像描写**: {obj_profile.raw_caption}")
            st.write(
                f"**推奨温湿度目安**: "
                f"{evaluation['recommended_ranges']['temperature_c'][0]}〜{evaluation['recommended_ranges']['temperature_c'][1]}℃ / "
                f"{evaluation['recommended_ranges']['humidity_rh'][0]}〜{evaluation['recommended_ranges']['humidity_rh'][1]}%RH"
            )

        with r_col2:
            st.subheader("保管場所・温湿度分析")
            st.write(f"**推定照度**: {loc_analysis.estimated_illuminance_lux} lux")
            st.write(f"**窓の検出**: {'あり' if loc_analysis.window_detected else 'なし'} ({loc_analysis.window_count}件)")
            st.write(f"**埃の検出**: {'あり' if loc_analysis.dust_detected else 'なし'} ({loc_analysis.dust_count}件)")
            st.write(f"**損傷の検出**: {'あり' if loc_analysis.damage_detected else 'なし'} ({loc_analysis.damage_count}件)")
            st.write(f"**検出構造物数**: {len(loc_analysis.structures)}件")
            st.write(
                f"**実測反映後の室内推定値**: {actual_est_temp} ℃ / {actual_est_rh} %RH "
                f"（確定値: {confirmed_temp} ℃ / {confirmed_rh} %RH）"
            )

        st.subheader("要因別スコア内訳")
        rows = []
        for k, w in evaluation["weights"].items():
            s = evaluation["factor_scores"][k]
            c = evaluation["weighted_contributions"][k]
            rows.append({"要因": k, "重み": w, "スコア": s, "加重寄与": c})
        st.table(rows)


if __name__ == "__main__":
    main()
