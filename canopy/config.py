from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class DataConfig:
    raw: Path = Path("data")
    processed: Path = Path("data/processed")
    sources: dict = field(default_factory=lambda: {
        "hotpotqa": "hotpot", "mmqa": "mmqa", "nq": "dpr", "ottqa": "ottqa", "lvbench": "lvbench"})
    split_seed: int = 42
    test_size: dict = field(default_factory=lambda: {
        "hotpotqa": 1000, "mmqa": 1000, "nq": 1000, "ottqa": 1000, "lvbench": 500})
    nq_min_coverage: float = 0.3

    @property
    def frames(self):
        return self.processed / "frames"


@dataclass(frozen=True)
class EncoderConfig:
    model: str = "Qwen/Qwen3-VL-Embedding-2B"
    dim: int = 2048
    instruction: str = ("Retrieve heterogeneous evidence (text, table, or image) relevant to "
                        "answering the given multimodal question.")
    batch: dict = field(default_factory=lambda: {"text": 16, "image": 8, "video": 1})
    index_batch: int = 64
    index_part: int = 20000


@dataclass(frozen=True)
class TrainConfig:
    lora_rank: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_targets: str = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
    limit: int = 1000
    passes: int = 2
    batch: int = 16
    lam: float = 20.0
    lr: float = 5e-5
    seed: int = 0


@dataclass(frozen=True)
class ReaderConfig:
    model: str = "Qwen/Qwen3-VL-8B-Instruct"
    endpoint: str = "http://localhost:8000/v1"
    context_limit: int = 16384
    max_tokens: int = 256
    margin: int = 256
    temperature: float = 0.0
    timeout: int = 300
    max_edge: int = 1280
    qwen_factor: int = 32
    qwen_min_pixels: int = 65536
    qwen_max_pixels: int = 1638400
    internvl_tile: int = 448
    internvl_max_tiles: int = 12


@dataclass(frozen=True)
class PipelineConfig:
    k: int = 10
    rounds: int = 3
    workers: int = 32


@dataclass(frozen=True)
class HierarchyConfig:
    branch: int = 2
    clip_seconds: int = 30
    seconds_per_frame: int = 10
    frames_max: int = 32
    threshold: dict = field(default_factory=lambda: {"text": 6, "table": 10})
    depth: int = 2


@dataclass(frozen=True)
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    hierarchy: HierarchyConfig = field(default_factory=HierarchyConfig)
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    reader: ReaderConfig = field(default_factory=ReaderConfig)
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)


CFG = Config()
