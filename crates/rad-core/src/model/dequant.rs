pub fn is_convertible_to_q8_0(ggml_type: u32) -> bool {
    matches!(ggml_type, 1 | 2 | 3 | 6 | 7 | 10 | 11 | 12 | 13 | 14 | 20 | 23 | 39)
}

pub fn convert_to_q8_0(ggml_type: u32, src: &[u8]) -> Vec<u8> {
    crate::weights::dequant::convert_gguf_to_q8_0(ggml_type, src)
}
