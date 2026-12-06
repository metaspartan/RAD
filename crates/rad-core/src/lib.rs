#[cfg(rad_win_universal)]
include!(concat!(env!("OUT_DIR"), "/rad_universal_win.rs"));

pub mod arch;
pub mod comm;
pub mod dflash2;
pub mod dspark;
pub mod lora;
pub mod model;
pub mod mtp_policy;
pub mod ops;
pub mod paged_kv;
pub mod qwen_mtp;
pub mod safetensors;
pub mod suffix_spec;
pub mod tp;
pub mod ubtree;
pub mod vision;
pub mod weights;

pub use arch::{ArchKind, LlmConfig, StandardLlm, StandardShardSpec, StdPrefixSnap};
pub use arch::looped::LoopAdapterOpts;
pub use comm::{GpuDeviceInfo, GpuTopology, MultiGpuComm};
pub use dflash2::DFlash2Drafter;
pub use dspark::DsparkDrafter;
pub use lora::{LoraGpuAdapter, LoraMetadata, LoraWeights};
pub use model::{InklingConfig, InklingEngine};
pub use paged_kv::{PagedKvManager, PagedKvStats};
pub use qwen_mtp::{MtpPrefixSnap, QwenMtpDrafter};
pub use suffix_spec::{AdaptiveSuffixStats, SuffixCorpus, SuffixDraft, SuffixIndex};
pub use tokenizers::Tokenizer;
pub use tp::{TpConfig, TpShardPlan};
pub use ubtree::{UBTreeDrafter, UBTreeProposal, UbtPrefixSnap};
pub use vision::VisionEncoder;

pub fn clear_gpu_caches() {
    unsafe {
        let _ = crate::arch::ops_ext::rad_cache_clear();
    }
}
