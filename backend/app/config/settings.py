from functools import lru_cache
from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


root_path = Path(__file__).resolve().parent.parent.parent
test_uuid: str = "c455b809-4f00-4b50-9403-faf6419262fa"

class Settings(BaseSettings):
    APP_NAME: str = ""

    HOST: str = ""
    PORT: int = 8000

    GARMENT_SEG_MODEL_PATH: str =""
    MP_MODEL_PATH: str = ""

    HMR2_MODEL_PATH: str = ""
    HMR2_LOGS_PATH: str = ""
    HMR2_CKPT: str = ""
    HMR2_CONFIG_PATH: str = ""

    SUPABASE_URL: str= ""
    SUPABASE_KEY: str=""
    SUPABASE_SECRET_KEY: str=""
    SUPABASE_BUCKET: str=""


    model_config = SettingsConfigDict(
        env_file=".env"
    )

@lru_cache
def get_settings():
    return Settings()


settings = get_settings()

def mp_model(model_name: str) -> str:
    mp_model_path = settings.MP_MODEL_PATH
    model = Path(root_path / mp_model_path / f"pose_landmarker_{model_name}.task").resolve()

    return str(model)

def hmr2_root() -> Path:
    return (root_path / settings.HMR2_MODEL_PATH ).resolve()


def hmr2_logs() -> Path:
    return (hmr2_root() / settings.HMR2_LOGS_PATH).resolve()

def hmr2_ckpt() -> Path:
    return (hmr2_logs() / settings.HMR2_CKPT).resolve()

def hmr2_config():
    return (hmr2_logs() / settings.HMR2_CONFIG_PATH).resolve()

def load_image(name: str):
    return (root_path / "image" / name).resolve()

def smpl_seg_path():
    return(hmr2_root() / "data" / "smpl_vert_seg.json").resolve()

def germent_seg_model():
    return (root_path / settings.GARMENT_SEG_MODEL_PATH).resolve()