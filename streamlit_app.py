from dataclasses import dataclass, field
import math
import sys
from typing import Any, Dict, List, Optional
import warnings
import numpy as np
from PIL import Image, ImageOps
import streamlit as st
import torch
from transformers import AutoModelForCausalLM, AutoProcessor
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

warnings.filterwarnings("ignore", category=UserWarning, module="torchao")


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


def prepare_square_image(image: Image.Image, size: int = 512) -> Image.Image:
    return ImageOps.pad(image.convert("RGB"), (size, size), color=(0, 0, 0), centering=(0.5, 0.5))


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
    summary_text: str = ""
    detections_summary: List[str] = field(default_factory=list)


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
    estimated_temperature_c: Optional[float] = None
    estimated_humidity_rh: Optional[float] = None


class Florence2MinimalAnalyzer:
    MODEL_NAME = "microsoft/Florence-2-base"

    def __init__(self, device: Optional[str] = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        patch_florence2_compatibility()
        self.processor = AutoProcessor.from_pretrained(self.MODEL_NAME, trust_remote_code=True)
        patch_florence2_compatibility()
        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.MODEL_NAME, dtype=self.dtype, trust_remote_code=True, attn_implementation="eager"
            ).to(self.device)
        except TypeError:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.MODEL_NAME, torch_dtype=self.dtype, trust_remote_code=True, attn_implementation="eager"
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
                max_new_tokens=256,
                do_sample=False,
                num_beams=1,
                use_cache=False,
            )
        text = self.processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
        parsed = self.processor.post_process_generation(
            text, task=task_prompt, image_size=(image.width, image.height)
        )
        return str(parsed.get(task_prompt, ""))

    @staticmethod
    def _estimate_illuminance_lux(rgb_image: Image.Image) -> float:
        arr = np.asarray(rgb_image.convert("RGB"), dtype=np.float32)
        luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        norm = float(np.clip(np.mean(luma) / 255.0, 0.0, 1.0))
        return round(10.0 + (norm ** 1.8) * 1500.0, 1)

    @staticmethod
    def _estimate_surface_blur_dust(rgb_image: Image.Image) -> bool:
        arr = np.asarray(rgb_image.convert("RGB"), dtype=np.float32)
        gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        if gray.shape[0] < 3 or gray.shape[1] < 3:
            return False
        lap = gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:] - 4.0 * gray[1:-1, 1:-1]
        blur_ratio = float(np.clip((120.0 - float(np.var(lap))) / 120.0, 0.0, 1.0))
        return blur_ratio >= 0.35

    def analyze_object(self, text_description: str, raw_image: Image.Image) -> ObjectProfile:
        sq = prepare_square_image(raw_image, 512)
        caption = self._run_task(sq, "<MORE_DETAILED_CAPTION>")
        mat_ans = self._run_task(sq, "<VQA>", text_input=f"Note: {text_description}. Main material?")
        combined = f"{text_description} {mat_ans} {caption}".lower()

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
            notable_features=mat_ans.strip(),
            raw_caption=caption,
        )

    def analyze_location(self, raw_image: Image.Image) -> LocationAnalysis:
        rgb = raw_image.convert("RGB")
        sq = prepare_square_image(rgb, 512)
        caption = self._run_task(sq, "<MORE_DETAILED_CAPTION>")
        risk_ans = self._run_task(
            sq, "<VQA>", text_input="Any windows, curtains, mold, rust, cracks, stains, or dust?"
        )
        combined = f"{caption} {risk_ans}".lower()

        window_detected = any(k in combined for k in ["window", "curtain", "blinds", "glass", "窓", "カーテン"])
        damage_detected = any(k in combined for k in ["crack", "stain", "mold", "rust", "damage", "カビ", "サビ", "ひび"])
        dust_detected = ("dust" in combined) or self._estimate_surface_blur_dust(rgb)
        lux = self._estimate_illuminance_lux(rgb)

        summary = []
        if window_detected:
            summary.append("窓・採光要素あり")
        if damage_detected:
            summary.append("劣化・損傷の兆候あり")
        if dust_detected:
            summary.append("埃・ボケ傾向あり")

        return LocationAnalysis(
            estimated_illuminance_lux=lux,
            dust_detected=dust_detected,
            dust_count=1 if dust_detected else 0,
            damage_detected=damage_detected,
            damage_count=1 if damage_detected else 0,
            window_detected=window_detected,
            window_count=1 if window_detected else 0,
            summary_text=caption,
            detections_summary=summary or ["顕著なリスク記述なし"],
        )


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
    WEIGHTS = {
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

        t_score = 100.0 if t_min <= env.temperature_c <= t_max else float(
            np.clip(100.0 - min(abs(t_min - env.temperature_c), abs(env.temperature_c - t_max)) * 5.0, 0.0, 100.0)
        )
        h_score = 100.0 if h_min <= env.humidity_rh <= h_max else float(
            np.clip(100.0 - min(abs(h_min - env.humidity_rh), abs(env.humidity_rh - h_max)) * 3.0, 0.0, 100.0)
        )
        l_score = float(
            np.clip(
                100.0 - max(0.0, loc.estimated_illuminance_lux - 300.0) * 0.08 - (15.0 if loc.window_detected else 0.0),
                0.0,
                100.0,
            )
        )
        d_score = 75.0 if loc.dust_detected else 100.0
        dmg_score = 65.0 if loc.damage_detected else 100.0

        scores = {
            "temperature": t_score,
            "humidity": h_score,
            "illuminance": l_score,
            "dust": d_score,
            "damage": dmg_score,
        }
        contrib = {k: round(scores[k] * self.WEIGHTS[k], 2) for k in scores}
        total = round(sum(contrib.values()), 2)
        grade = "A" if total >= 85 else "B" if total >= 70 else "C" if total >= 50 else "D"
        return {"score": total, "grade": grade, "scores": scores, "contrib": contrib}


@st.cache_resource
def load_analyzer() -> Florence2MinimalAnalyzer:
    return Florence2MinimalAnalyzer()


def main() -> None:
    st.set_page_config(page_title="保管適正度 判定システム（最小構成）", layout="wide")
    st.title("保管適正度 判定システム（Florence-2-base 1モデル構成）")

    c1, c2 = st.columns(2)
    with c1:
        obj_text = st.text_area("物体説明", "木製フレームの油絵。直射日光と高湿度を避けたい。")
        obj_file = st.file_uploader("物体画像", type=["png", "jpg", "jpeg", "webp"])
        if obj_file:
            st.image(obj_file, use_container_width=True)
    with c2:
        loc_file = st.file_uploader("保管場所画像", type=["png", "jpg", "jpeg", "webp"])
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
            analyzer = load_analyzer()
            obj_pil = Image.open(obj_file).convert("RGB")
            loc_pil = Image.open(loc_file).convert("RGB")
            obj_prof = analyzer.analyze_object(obj_text, obj_pil)
            loc_res = analyzer.analyze_location(loc_pil)
            actual_t, actual_h = est.estimate_indoor_conditions(
                OutdoorWeatherInput(out_temp, out_rh, hvac, offset), loc_res
            )
            ev = StorageSuitabilityEvaluator().evaluate(
                obj_prof,
                loc_res,
                EnvironmentInput(conf_t, conf_h, actual_t, actual_h),
            )
        st.metric("総合スコア", f"{ev['score']} / 100（ランク {ev['grade']}）")
        st.write("推定材質:", obj_prof.material)
        st.write("物体メモ:", obj_prof.notable_features)
        st.write("場所フラグ:", ", ".join(loc_res.detections_summary))
        st.write("場所キャプション:", loc_res.summary_text)
        st.write(f"推定照度: {loc_res.estimated_illuminance_lux} lux / 実測反映後 推定温湿度: {actual_t} ℃ / {actual_h} %RH")


if __name__ == "__main__":
    main()
