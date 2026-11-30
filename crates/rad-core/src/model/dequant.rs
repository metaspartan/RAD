pub fn is_convertible_to_q8_0(ggml_type: u32) -> bool {
    matches!(
        ggml_type,
        1 | 2 | 3 | 6 | 7 | 10 | 11 | 12 | 13 | 14 | 16 | 17 | 18 | 20 | 21 | 22 | 23 | 34 | 35 | 39 | 40 | 41 | 42 | 43
    )
}

pub fn convert_to_q8_0(ggml_type: u32, src: &[u8]) -> Vec<u8> {
    crate::weights::dequant::convert_gguf_to_q8_0(ggml_type, src)
}
