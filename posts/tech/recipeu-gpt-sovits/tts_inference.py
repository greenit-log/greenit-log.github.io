"""
GPT-SoVITS TTS 추론 모듈
- 공식 GPT-SoVITS TTS_infer_pack/TTS.py 기반
- 4가지 톤(밝은/차분/진지/신나는)의 레퍼런스 오디오 지원
- 문장 입력 → 음성 파일 반환

사용법:
    from tts_inference import TTSInference

    tts = TTSInference()
    audio_path = tts.synthesize("안녕하세요", tone="bright")

작업 폴더에는 GPT-SoVITS/와 references/를 둡니다.
"""

import os
import sys
import numpy as np
import soundfile as sf
from typing import Optional, Literal, Tuple
from datetime import datetime

# ============================================================================
# 경로 설정
# ============================================================================

# 작업 폴더 (tts_inference.py가 있는 위치)
WORK_DIR = os.path.dirname(os.path.abspath(__file__))

# GPT-SoVITS 루트 (작업 폴더 내에 있음)
GPT_SOVITS_ROOT = os.path.join(WORK_DIR, "GPT-SoVITS")

# GPT_SoVITS 모듈 경로 (AR, BigVGAN 등이 있는 곳)
GPT_SOVITS_MODULE = os.path.join(GPT_SOVITS_ROOT, "GPT_SoVITS")

# 학습된 모델 경로 (GPT-SoVITS 내부)
TRAINED_MODELS_DIR = GPT_SOVITS_ROOT

# 레퍼런스 오디오 경로
REFERENCES_DIR = os.path.join(WORK_DIR, "references")

# 출력 폴더 경로
OUTPUTS_DIR = os.path.join(WORK_DIR, "outputs")

# 모듈 경로 추가 (AR, BigVGAN 등을 찾기 위해)
sys.path.insert(0, GPT_SOVITS_ROOT)
sys.path.insert(0, GPT_SOVITS_MODULE)

# 작업 디렉토리를 GPT-SoVITS 루트로 변경 (상대 경로 참조를 위해)
os.chdir(GPT_SOVITS_ROOT)

from TTS_infer_pack.TTS import TTS, TTS_Config


# 톤 타입 정의
ToneType = Literal["bright", "calm", "serious", "excited"]


class ReferenceAudio:
    """레퍼런스 오디오 정보를 담는 클래스"""
    def __init__(self, path: str, text: str, lang: str = "ko"):
        self.path = path
        self.text = text
        self.lang = lang


class TTSInference:
    """
    GPT-SoVITS 기반 TTS 추론 클래스

    Args:
        gpt_model_path: GPT 모델 경로 (.ckpt)
        sovits_model_path: SoVITS 모델 경로 (.pth)
        device: 사용할 디바이스 ("cuda" 또는 "cpu")
        is_half: half precision 사용 여부 (GPU에서만 가능)
    """

    # 톤별 레퍼런스 오디오 설정 (절대 경로 사용)
    TONE_REFERENCES = {
        "bright": ReferenceAudio(
            path=os.path.join(REFERENCES_DIR, "bright.wav"),
            text="오늘은 아주 맛있는 감자수프를 만들어볼게요!",
            lang="ko"
        ),
        "calm": ReferenceAudio(
            path=os.path.join(REFERENCES_DIR, "calm.wav"),
            text="오늘은 아주 맛있는 감자수프를 함께 만들어보도록 하겠습니다.",
            lang="ko"
        ),
        "serious": ReferenceAudio(
            path=os.path.join(REFERENCES_DIR, "serious.wav"),
            text="오늘은 아주 맛있는 감자수프를 한 번 만들어보도록 할게요.",
            lang="ko"
        ),
        "excited": ReferenceAudio(
            path=os.path.join(REFERENCES_DIR, "excited.wav"),
            text="오늘은 아주 맛있는 감자수프를 한 번 만들어봐요!",
            lang="ko"
        ),
    }

    def __init__(
        self,
        gpt_model_path: str = None,
        sovits_model_path: str = None,
        device: str = "cuda",
        is_half: bool = True,
    ):
        self.device = device
        self.is_half = is_half

        # 기본 모델 경로 설정 (학습된 모델 - 작업 폴더 내)
        if gpt_model_path is None:
            gpt_model_path = os.path.join(TRAINED_MODELS_DIR, "GPT_weights_v2/model.ckpt")
        if sovits_model_path is None:
            sovits_model_path = os.path.join(TRAINED_MODELS_DIR, "SoVITS_weights_v2/model.pth")

        # pretrained_models 경로 (GPT_SoVITS 모듈 내부)
        cnhuhbert_path = os.path.join(GPT_SOVITS_MODULE, "pretrained_models/chinese-hubert-base")
        bert_path = os.path.join(GPT_SOVITS_MODULE, "pretrained_models/chinese-roberta-wwm-ext-large")

        # TTS 설정 생성
        config_dict = {
            "device": device,
            "is_half": is_half,
            "version": "v2",
            "t2s_weights_path": gpt_model_path,
            "vits_weights_path": sovits_model_path,
            "cnhuhbert_base_path": cnhuhbert_path,
            "bert_base_path": bert_path,
        }

        print(f"[TTSInference] 초기화 중...")
        print(f"  - GPT 모델: {gpt_model_path}")
        print(f"  - SoVITS 모델: {sovits_model_path}")
        print(f"  - Device: {device}")
        print(f"  - Half Precision: {is_half}")

        # TTS 파이프라인 초기화
        tts_config = TTS_Config({"custom": config_dict})
        self.tts_pipeline = TTS(tts_config)

        print(f"[TTSInference] 초기화 완료!")

    def set_reference(self, tone: ToneType, audio_path: str, text: str, lang: str = "ko"):
        """
        특정 톤의 레퍼런스 오디오 설정

        Args:
            tone: 톤 타입 ("bright", "calm", "serious", "excited")
            audio_path: 레퍼런스 오디오 파일 경로
            text: 레퍼런스 오디오의 텍스트 내용
            lang: 언어 코드 (기본: "ko")
        """
        self.TONE_REFERENCES[tone] = ReferenceAudio(
            path=audio_path,
            text=text,
            lang=lang
        )
        print(f"[TTSInference] '{tone}' 톤 레퍼런스 설정 완료: {audio_path}")

    def get_reference(self, tone: ToneType) -> ReferenceAudio:
        """톤에 해당하는 레퍼런스 오디오 정보 반환"""
        if tone not in self.TONE_REFERENCES:
            raise ValueError(f"지원하지 않는 톤입니다: {tone}. 가능한 톤: {list(self.TONE_REFERENCES.keys())}")
        return self.TONE_REFERENCES[tone]

    def synthesize(
        self,
        text: str,
        tone: ToneType = "calm",
        output_path: Optional[str] = None,
        text_lang: str = "ko",
        speed_factor: float = 1.0,
        top_k: int = 15,
        top_p: float = 1.0,
        temperature: float = 1.0,
        batch_size: int = 1,
        seed: int = -1,
    ) -> str:
        """
        텍스트를 음성으로 합성

        Args:
            text: 합성할 텍스트
            tone: 톤 타입 ("bright", "calm", "serious", "excited")
            output_path: 출력 파일 경로 (None이면 자동 생성)
            text_lang: 텍스트 언어 ("ko", "en", "zh", "ja" 등)
            speed_factor: 음성 속도 (1.0 = 기본)
            top_k: 샘플링 top_k
            top_p: 샘플링 top_p
            temperature: 샘플링 온도
            batch_size: 배치 크기
            seed: 랜덤 시드 (-1 = 랜덤)

        Returns:
            생성된 오디오 파일 경로
        """
        # 레퍼런스 오디오 가져오기
        ref = self.get_reference(tone)

        # 레퍼런스 파일 존재 확인
        if not os.path.exists(ref.path):
            raise FileNotFoundError(f"레퍼런스 오디오 파일을 찾을 수 없습니다: {ref.path}")

        # 출력 경로 자동 생성
        if output_path is None:
            os.makedirs(OUTPUTS_DIR, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = os.path.join(OUTPUTS_DIR, f"tts_{tone}_{timestamp}.wav")

        # 추론 요청 파라미터 구성
        req = {
            "text": text,
            "text_lang": text_lang,
            "ref_audio_path": ref.path,
            "prompt_text": ref.text,
            "prompt_lang": ref.lang,
            "top_k": top_k,
            "top_p": top_p,
            "temperature": temperature,
            "text_split_method": "cut5",
            "batch_size": batch_size,
            "batch_threshold": 0.75,
            "split_bucket": True,
            "speed_factor": speed_factor,
            "fragment_interval": 0.3,
            "seed": seed,
            "parallel_infer": True,
            "repetition_penalty": 1.35,
            "streaming_mode": False,
            "return_fragment": False,
        }

        print(f"[TTSInference] 합성 중...")
        print(f"  - 텍스트: {text[:50]}{'...' if len(text) > 50 else ''}")
        print(f"  - 톤: {tone}")
        print(f"  - 레퍼런스: {ref.path}")

        # 추론 실행
        audio_chunks = []
        sample_rate = None

        for sr, audio_chunk in self.tts_pipeline.run(req):
            sample_rate = sr
            audio_chunks.append(audio_chunk)

        # 오디오 청크 합치기
        if audio_chunks:
            audio_data = np.concatenate(audio_chunks)
        else:
            raise RuntimeError("음성 합성에 실패했습니다.")

        # 파일 저장
        sf.write(output_path, audio_data, sample_rate)
        print(f"[TTSInference] 저장 완료: {output_path}")

        return output_path

    def synthesize_to_bytes(
        self,
        text: str,
        tone: ToneType = "calm",
        text_lang: str = "ko",
        speed_factor: float = 1.0,
        **kwargs
    ) -> Tuple[int, np.ndarray]:
        """
        텍스트를 음성으로 합성하여 numpy array로 반환

        Args:
            text: 합성할 텍스트
            tone: 톤 타입
            text_lang: 텍스트 언어
            speed_factor: 음성 속도
            **kwargs: 추가 파라미터

        Returns:
            (sample_rate, audio_data) 튜플
        """
        ref = self.get_reference(tone)

        if not os.path.exists(ref.path):
            raise FileNotFoundError(f"레퍼런스 오디오 파일을 찾을 수 없습니다: {ref.path}")

        req = {
            "text": text,
            "text_lang": text_lang,
            "ref_audio_path": ref.path,
            "prompt_text": ref.text,
            "prompt_lang": ref.lang,
            "top_k": kwargs.get("top_k", 15),
            "top_p": kwargs.get("top_p", 1.0),
            "temperature": kwargs.get("temperature", 1.0),
            "text_split_method": "cut5",
            "batch_size": kwargs.get("batch_size", 1),
            "batch_threshold": 0.75,
            "split_bucket": True,
            "speed_factor": speed_factor,
            "fragment_interval": 0.3,
            "seed": kwargs.get("seed", -1),
            "parallel_infer": True,
            "repetition_penalty": 1.35,
            "streaming_mode": False,
            "return_fragment": False,
        }

        audio_chunks = []
        sample_rate = None

        for sr, audio_chunk in self.tts_pipeline.run(req):
            sample_rate = sr
            audio_chunks.append(audio_chunk)

        if audio_chunks:
            audio_data = np.concatenate(audio_chunks)
            return sample_rate, audio_data
        else:
            raise RuntimeError("음성 합성에 실패했습니다.")


def main():
    """테스트용 메인 함수"""

    print("=" * 60)
    print("GPT-SoVITS TTS 추론 테스트")
    print("=" * 60)
    print(f"작업 폴더: {WORK_DIR}")
    print(f"GPT-SoVITS 루트: {GPT_SOVITS_ROOT}")
    print(f"학습 모델 폴더: {TRAINED_MODELS_DIR}")
    print(f"레퍼런스 폴더: {REFERENCES_DIR}")
    print(f"출력 폴더: {OUTPUTS_DIR}")
    print("=" * 60)

    # TTS 초기화 (기본 경로 사용)
    tts = TTSInference(
        device="cuda",
        is_half=True,
    )

    # 테스트 합성
    test_texts = [
        ("안녕하세요! 반갑습니다!", "bright"),
        ("오늘의 날씨를 알려드리겠습니다.", "calm"),
        ("이 부분은 매우 중요합니다. 주의해서 들어주세요.", "serious"),
        ("축하합니다! 당첨되셨습니다!", "excited"),
    ]

    for text, tone in test_texts:
        try:
            output_path = tts.synthesize(text, tone=tone)
            print(f"[성공] {tone}: {output_path}")
        except FileNotFoundError as e:
            print(f"[오류] 레퍼런스 파일 없음: {e}")
        except Exception as e:
            print(f"[오류] {e}")


if __name__ == "__main__":
    main()
