pub mod dataset;
pub mod distill;
pub mod dstreamer_train;
pub mod trainer;

pub use dataset::{builtin_distill_prompts, load_jsonl, save_jsonl, TrainExample, TrainMessage};
pub use distill::{distill_from_teacher, http_post_json, query_teacher_once, DistillStats, TeacherConfig};
pub use dstreamer_train::{
    export_dstreamer_distill_dataset, generate_completions_dstreamer, train_dstreamer_adapter,
    DStreamerExportReport, DStreamerOnlineUpdater, DStreamerRolloutReport, DStreamerTrainConfig,
    DStreamerTrainReport,
};
pub use trainer::{train_lora_inkling, TrainConfig, TrainReport};
