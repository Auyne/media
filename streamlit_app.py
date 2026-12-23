from dataclasses import dataclass, field
import math
import sys
from typing import Any, Dict, List, Optional, Tuple
import warnings
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
import streamlit as st
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoProcessor,
    Owlv2ForObjectDetection,
    Owlv2Processor,
)
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

warnings.filterwarnings("ignore", category=UserWarning, module="torchao")

DEFAULT_STORAGE_QUERIES: List[str] = [
    "window", "glass window", "curtain", "blinds",
    "shelf", "bookshelf", "cabinet", "desk", "table", "wall", "door",
    "crack", "stain", "water damage", "mold", "rust", "dust",
]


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
            return extra if isinstance(extra, list) else []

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
                    for flag in ("_supports_sdpa", "_supports_flash_attn_2", "_supports_flex_attn"):
                        if not hasattr(attr_val, flag):
                            setattr(attr_val, flag, False)


def apply_post_load_florence2_patches(model: torch.nn.Module) -> None:
    for flag in ("_supports_sdpa", "_supports_flash_attn_2", "_supports_flex_attn"):
        if not hasattr(model, flag):
            setattr(model, flag, False)
    cfg = getattr(model, "config", None)
    if cfg is not None and not hasattr(cfg, "forced_bos_token_id"):
        setattr(cfg, "forced_bos_token_id", None)


def prepare_square_image(image: Image.Image, size: int = 768) -> Image.Image:
    return ImageOps.pad(image.convert("RGB"), (size, size), color=(0, 0, 0), centering=(0.5, 0.5))


def crop_center_region(image: Image.Image, ratio: float = 0.75) -> Image.Image:
    w, h = image.size
    cw, ch = max(1, int(w * ratio)), max(1, int(h * ratio))
    left, top = (w - cw) // 2, (h - ch) // 2
    return image.crop((left, top, left + cw, top + ch))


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


class Florence2ObjectAnalyzer:
    def __init__(self, model_name: str = "microsoft/Florence-2-base", device: Optional[str] = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        patch_florence2_compatibility()
        self.processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
        patch_florence2_compatibility()
        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name, dtype=self.dtype, trust_remote_code=True, attn_implementation="eager"
            ).to(self.device)
        except TypeError:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name, torch_dtype=self.dtype, trust_remote_code=True, attn_implementation="eager"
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
        text = self.processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
        parsed = self.processor.post_process_generation(
            text, task=task_prompt, image_size=(image.width, image.height)
        )
        return str(parsed.get(task_prompt, ""))

    def analyze_object(self, text_description: str, raw_image: Image.Image) -> ObjectProfile:
        rgb = raw_image.convert("RGB")
        full_sq = prepare_square_image(rgb, 768)
        center_sq = prepare_square_image(crop_center_region(rgb, 0.75), 768)
        cap_full = self._run_task(full_sq, "<MORE_DETAILED_CAPTION>")
        cap_center = self._run_task(center_sq, "<MORE_DETAILED_CAPTION>")
        mat_ans = self._run_task(center_sq, "<VQA>", text_input=f"Object note: '{text_description}'. Main materials?")
        risk_ans = self._run_task(full_sq, "<VQA>", text_input=f"Object note: '{text_description}'. Storage risks?")

        combined = f"{text_description} {mat_ans} {cap_full} {cap_center}".lower()
        candidates = {
            "木材": ["wood", "wooden", "timber", "木", "木製"],
            "金属": ["metal", "iron", "steel", "aluminum", "brass", "金属", "鉄", "アルミ"],
            "紙・布・繊維": ["paper", "cardboard", "canvas", "cloth", "fabric", "leather", "紙", "布", "革"],
            "プラスチック・樹脂": ["plastic", "resin", "acrylic", "プラスチック", "樹脂"],
            "ガラス・陶磁器": ["glass", "ceramic", "porcelain", "ガラス", "陶器", "磁器"],
            "電子部品・機器": ["electronic", "camera", "lens", "device", "電子", "機器"],
        }
        found = [k for k, kws in candidates.items() if any(w in combined for w in kws)]
        return ObjectProfile(
            description_text=text_description,
            material=" / ".join(found) if found else "複合・要確認",
            notable_features=f"材質: {mat_ans.strip()} | 注意点: {risk_ans.strip()}",
            raw_caption=f"{cap_full} / 中心: {cap_center}",
        )


class LocationConditionAnalyzer:
    def __init__(self, model_name: str = "google/owlv2-base-patch16-ensemble", conf_threshold: float = 0.15):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.conf_threshold = conf_threshold
        self.queries = DEFAULT_STORAGE_QUERIES
        self.processor = Owlv2Processor.from_pretrained(model_name)
        self.model = Owlv2ForObjectDetection.from_pretrained(model_name).to(self.device)
        self.model.eval()

    @staticmethod
    def _to_luma(rgb_image: Image.Image) -> np.ndarray:
        arr = np.asarray(rgb_image.convert("RGB"), dtype=np.float32)
        return 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

    @classmethod
    def estimate_illuminance_lux(cls, rgb_image: Image.Image) -> float:
        luma = cls._to_luma(rgb_image)
        norm = float(np.clip(np.mean(luma) / 255.0, 0.0, 1.0))
        return round(10.0 + (norm ** 1.8) * 1500.0, 1)

    @classmethod
    def _estimate_surface_dust_score(cls, rgb_image: Image.Image) -> float:
        gray = cls._to_luma(rgb_image)
        if gray.shape[0] < 3 or gray.shape[1] < 3:
            return 0.0
        lap = (
            gray[:-2, 1:-1]
            + gray[2:, 1:-1]
            + gray[1:-1, :-2]
            + gray[1:-1, 2:]
            - 4.0 * gray[1:-1, 1:-1]
        )
        lap_var = float(np.var(lap))
        blur_ratio = np.clip((120.0 - lap_var) / 120.0, 0.0, 1.0)
        return round(float(blur_ratio) * 0.4, 3)

    def analyze_location(self, rgb_image: Image.Image) -> Tuple[LocationAnalysis, Image.Image]:
        pil_img = rgb_image.convert("RGB")
        lux = self.estimate_illuminance_lux(pil_img)
        w, h = pil_img.size

        inputs = self.processor(text=[self.queries], images=pil_img, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
        res = self.processor.post_process_object_detection(
            outputs=outputs,
            target_sizes=torch.tensor([[h, w]], device=self.device),
            threshold=self.conf_threshold,
        )[0]

        detections = []
        canvas = pil_img.copy()
        draw = ImageDraw.Draw(canvas)
        font = ImageFont.load_default()
        structures, dust_count, damage_count, window_count = [], 0, 0, 0

        for box, score, lid in zip(
            res["boxes"].detach().cpu().numpy(),
            res["scores"].detach().cpu().numpy(),
            res["labels"].detach().cpu().numpy(),
        ):
            label = self.queries[int(lid)].lower()
            conf = round(float(score), 3)
            bbox = [round(float(v), 1) for v in box.tolist()]
            detections.append({"label": label, "confidence": conf, "bbox": bbox})

            x1, y1, x2, y2 = [int(v) for v in bbox]
            if any(k in label for k in ["window", "curtain", "blinds"]):
                window_count += 1
                color = (255, 200, 0)
            elif any(k in label for k in ["crack", "stain", "mold", "rust", "damage"]):
                damage_count += 1
                color = (255, 0, 0)
            elif "dust" in label:
                dust_count += 1
                color = (255, 0, 255)
            else:
                structures.append({"label": label, "confidence": conf, "bbox": bbox})
                color = (0, 200, 0)

            draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
            tag = f"{label} {conf:.2f}"
            ty = max(2, y1 - 14)
            draw.text((x1 + 2, ty), tag, fill=color, font=font)

        dust_detected = (dust_count > 0) or (self._estimate_surface_dust_score(pil_img) >= 0.35)
        if dust_count == 0 and dust_detected:
            dust_count = 1

        return LocationAnalysis(
            estimated_illuminance_lux=lux,
            dust_detected=dust_detected,
            dust_count=dust_count,
            damage_detected=damage_count > 0,
            damage_count=damage_count,
            window_detected=window_count > 0,
            window_count=window_count,
            structures=structures,
            detections_summary=detections,
        ), canvas


class IndoorEnvironmentEstimator:
    @staticmethod
    def saturation_vapor_pressure_hpa(temp_c: float) -> float:
        return 6.1078 * math.exp((17.27 * temp_c) / (temp_c + 237.3))

    @classmethod
    def estimate_indoor_conditions(cls, weather: OutdoorWeatherInput, loc: LocationAnalysis) -> tuple[float, float]:
        if weather.hvac_mode == "cooling":
            est_temp = 0.35 * weather.outdoor_temp_c + 0.65 * 26.0 + weather.base_indoor_offset_c
        elif weather.hvac_mode == "heating":
            est_temp = 0.35 * weather.outdoor_temp_c + 0.65 * 21.0 + weather.base_indoor_offset_c
        else:
            solar = (1.0 if loc.window_detected else 0.0) + (1.5 if loc.estimated_illuminance_lux > 500.0 else 0.0)
            est_temp = weather.outdoor_temp_c + weather.base_indoor_offset_c + solar
        est_temp = round(float(np.clip(est_temp, -20.0, 60.0)), 1)

        es_out = cls.saturation_vapor_pressure_hpa(weather.outdoor_temp_c)
        es_in = cls.saturation_vapor_pressure_hpa(est_temp)
        raw_rh = weather.outdoor_humidity_rh * (es_out / max(es_in, 1e-6))
        if weather.hvac_mode == "cooling":
            raw_rh -= 3.0
        elif weather.hvac_mode == "heating":
            raw_rh -= 2.0
        return est_temp, round(float(np.clip(raw_rh, 5.0, 99.0)), 1)


class StorageSuitabilityEvaluator:
    DEFAULT_WEIGHTS = {
        "temperature": 0.25,
        "humidity": 0.30,
        "illuminance": 0.15,
        "dust": 0.15,
        "damage": 0.15,
    }

    def evaluate(self, obj: ObjectProfile, loc: LocationAnalysis, env: EnvironmentInput) -> Dict[str, Any]:
        t_min, t_max, h_min, h_max = 15.0, 25.0, 40.0, 60.0
        if "金属" in obj.material:
            h_min, h_max = 35.0, 50.0
        elif "紙・布・繊維" in obj.material:
            h_min, h_max = 40.0, 55.0
        elif "電子部品・機器" in obj.material:
            t_min, t_max, h_min, h_max = 15.0, 24.0, 35.0, 55.0

        t_score = (
            100.0
            if t_min <= env.temperature_c <= t_max
            else float(
                np.clip(
                    100.0 - min(abs(t_min - env.temperature_c), abs(env.temperature_c - t_max)) * 5.0,
                    0.0,
                    100.0,
                )
            )
        )
        h_score = (
            100.0
            if h_min <= env.humidity_rh <= h_max
            else float(
                np.clip(
                    100.0 - min(abs(h_min - env.humidity_rh), abs(env.humidity_rh - h_max)) * 3.0,
                    0.0,
                    100.0,
                )
            )
        )
        l_score = float(
            np.clip(
                100.0
                - max(0.0, loc.estimated_illuminance_lux - 300.0) * 0.08
                - (15.0 if loc.window_detected else 0.0),
                0.0,
                100.0,
            )
        )
        d_score = 100.0 if not loc.dust_detected else float(np.clip(80.0 - (loc.dust_count - 1) * 15.0, 0.0, 100.0))
        dmg_score = (
            100.0 if not loc.damage_detected else float(np.clip(70.0 - (loc.damage_count - 1) * 20.0, 0.0, 100.0))
        )

        scores = {
            "temperature": t_score,
            "humidity": h_score,
            "illuminance": l_score,
            "dust": d_score,
            "damage": dmg_score,
        }
        contrib = {k: round(scores[k] * self.DEFAULT_WEIGHTS[k], 2) for k in scores}
        total = round(sum(contrib.values()), 2)
        grade = "A" if total >= 85 else "B" if total >= 70 else "C" if total >= 50 else "D"
        return {"score": total, "grade": grade, "scores": scores, "contrib": contrib}


@st.cache_resource
def load_florence(name: str) -> Florence2ObjectAnalyzer:
    return Florence2ObjectAnalyzer(model_name=name)


@st.cache_resource
def load_owlv2(name: str, thresh: float) -> LocationConditionAnalyzer:
    return LocationConditionAnalyzer(model_name=name, conf_threshold=thresh)


def main() -> None:
    st.set_page_config(page_title="保管適正度 判定システム", layout="wide")
    st.title("保管適正度 判定システム（Streamlit / cv2不使用）")

    with st.sidebar:
        florence_name = st.selectbox("Florence-2", ["microsoft/Florence-2-base", "microsoft/Florence-2-large"])
        owl_thresh = st.slider("OWLv2 閾値", 0.08, 0.45, 0.15, 0.01)

    c1, c2 = st.columns(2)
    with c1:
        obj_text = st.text_area("物体説明", "木製フレームの油絵。直射日光と高湿度を避けたい。")
        obj_file = st.file_uploader("物体画像を手動選択", type=["png", "jpg", "jpeg", "webp"])
        if obj_file:
            st.image(obj_file, use_container_width=True)
    with c2:
        loc_file = st.file_uploader("保管場所画像を手動選択", type=["png", "jpg", "jpeg", "webp"])
        if loc_file:
            st.image(loc_file, use_container_width=True)

    w1, w2, w3, w4 = st.columns(4)
    out_temp = w1.number_input("屋外気温 (℃)", -40.0, 60.0, 18.0, 0.5)
    out_rh = w2.number_input("屋外湿度 (%RH)", 0.0, 100.0, 65.0, 1.0)
    hvac = w3.selectbox("空調", ["none", "cooling", "heating"])
    offset = w4.number_input("内外差補正 (℃)", -15.0, 15.0, 0.0, 0.5)

    est = IndoorEnvironmentEstimator()
    est_t, est_h = est.estimate_indoor_conditions(
        OutdoorWeatherInput(out_temp, out_rh, hvac, offset),
        LocationAnalysis(estimated_illuminance_lux=300.0, window_detected=False),
    )
    st.info(f"推定目安: {est_t} ℃ / {est_h} %RH")
    conf_t = st.number_input("確定 室内気温 (℃)", -40.0, 80.0, float(est_t), 0.1)
    conf_h = st.number_input("確定 室内湿度 (%RH)", 0.0, 100.0, float(est_h), 0.5)

    if obj_file and loc_file and st.button("判定を実行", type="primary"):
        with st.spinner("解析中..."):
            florence = load_florence(florence_name)
            owl = load_owlv2("google/owlv2-base-patch16-ensemble", owl_thresh)
            obj_pil = Image.open(obj_file).convert("RGB")
            loc_pil = Image.open(loc_file).convert("RGB")
            obj_prof = florence.analyze_object(obj_text, obj_pil)
            loc_res, annotated_pil = owl.analyze_location(loc_pil)
            actual_t, actual_h = est.estimate_indoor_conditions(
                OutdoorWeatherInput(out_temp, out_rh, hvac, offset), loc_res
            )
            ev = StorageSuitabilityEvaluator().evaluate(
                obj_prof,
                loc_res,
                EnvironmentInput(conf_t, conf_h, estimated_temperature_c=actual_t, estimated_humidity_rh=actual_h),
            )
        st.metric("総合スコア", f"{ev['score']} / 100（ランク {ev['grade']}）")
        st.image(annotated_pil, caption="OWLv2 検出結果", use_container_width=True)
        st.write("推定材質:", obj_prof.material)
        st.write("留意点:", obj_prof.notable_features)
        st.write(
            f"窓: {loc_res.window_count}件 / 損傷: {loc_res.damage_count}件 / "
            f"埃: {loc_res.dust_count}件 / 推定照度: {loc_res.estimated_illuminance_lux} lux"
        )
        st.write(f"実測反映後 推定温湿度: {actual_t} ℃ / {actual_h} %RH")


if __name__ == "__main__":
    main()
