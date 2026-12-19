#[cfg(rad_win_universal)]
include!(concat!(env!("OUT_DIR"), "/rad_universal_win.rs"));

pub mod arch;
pub mod comm;
pub mod dflash2;
pub mod dspark;
pub mod dstreamer;
pub mod lora;
pub mod mflashkv;
pub mod model;
pub mod mtp_policy;
pub mod ops;
pub mod paged_kv;
pub mod pt_loader;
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
pub use dstreamer::{DStreamerConfig, DStreamerDrafter, DStreamerVerifyResult, GruFeedbackMode};
pub use lora::{LoraGpuAdapter, LoraMetadata, LoraWeights};
pub use mflashkv::{compute_model_fingerprint, MFlashIoBatch, MFlashIoCode, MFlashIoRequest, MFlashIoStatus, MFlashKvConfig, MFlashKvStats, MFlashKvStore, MFlashOperation, SharedMFlashKv, SnapBundle, MFLASHKV_BLOCK_BYTES};
pub use model::{InklingConfig, InklingEngine};
pub use paged_kv::{PagedKvManager, PagedKvStats};
pub use qwen_mtp::{MtpPrefixSnap, QwenMtpDrafter};
pub use suffix_spec::{AdaptiveSuffixStats, SuffixCorpus, SuffixDraft, SuffixIndex};
pub use tokenizers::Tokenizer;
pub use tp::{TpConfig, TpShardPlan};
pub use ubtree::{UBTreeDrafter, UBTreeProposal, UbtPrefixSnap};
pub use vision::{VisionEncoder, VisionKind};

pub fn clear_gpu_caches() {
    unsafe {
        let _ = crate::arch::ops_ext::rad_cache_clear();
    }
}
