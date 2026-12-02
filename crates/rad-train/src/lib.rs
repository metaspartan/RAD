pub mod dataset;
pub mod distill;
pub mod trainer;

pub use dataset::{builtin_distill_prompts, load_jsonl, save_jsonl, TrainExample, TrainMessage};
pub use distill::{distill_from_teacher, http_post_json, query_teacher_once, DistillStats, TeacherConfig};
pub use trainer::{train_lora_inkling, TrainConfig, TrainReport};
