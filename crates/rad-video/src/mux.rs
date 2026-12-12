use anyhow::{anyhow, Result};
use std::io::Write;
use std::process::{Command, Stdio};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VideoFormat {
    Mp4,
    Avi,
}

impl VideoFormat {
    pub fn from_ext(path_or_fmt: &str) -> Self {
        let lower = path_or_fmt.to_ascii_lowercase();
        if lower.ends_with(".avi") || lower == "avi" {
            Self::Avi
        } else {
            Self::Mp4
        }
    }

    pub fn content_type(self) -> &'static str {
        match self {
            Self::Mp4 => "video/mp4",
            Self::Avi => "video/x-msvideo",
        }
    }
}

pub fn encode_uncompressed_avi(frames_rgb: &[Vec<u8>], width: usize, height: usize, fps: usize) -> Vec<u8> {
    let n_frames = frames_rgb.len().max(1);
    let stride = (width * 3 + 3) & !3;
    let frame_bytes = stride * height;
    let us_per_frame = (1_000_000usize / fps.max(1)) as u32;
    let max_bytes_per_sec = (frame_bytes * fps.max(1)) as u32;

    let mut avih = Vec::with_capacity(56);
    for &v in &[
        us_per_frame,
        max_bytes_per_sec,
        0u32,
        0x10u32,
        n_frames as u32,
        0u32,
        1u32,
        frame_bytes as u32,
        width as u32,
        height as u32,
        0u32,
        0u32,
        0u32,
        0u32,
    ] {
        avih.extend_from_slice(&v.to_le_bytes());
    }

    let mut strh = Vec::with_capacity(56);
    strh.extend_from_slice(b"vids");
    strh.extend_from_slice(b"DIB ");
    for &v in &[
        0u32,
        0u32,
        0u32,
        1u32,
        fps.max(1) as u32,
        0u32,
        n_frames as u32,
        frame_bytes as u32,
        0u32,
        0u32,
    ] {
        strh.extend_from_slice(&v.to_le_bytes());
    }
    strh.extend_from_slice(&0i16.to_le_bytes());
    strh.extend_from_slice(&0i16.to_le_bytes());
    strh.extend_from_slice(&(width as i16).to_le_bytes());
    strh.extend_from_slice(&(height as i16).to_le_bytes());

    let mut strf = Vec::with_capacity(40);
    strf.extend_from_slice(&40u32.to_le_bytes());
    strf.extend_from_slice(&(width as i32).to_le_bytes());
    strf.extend_from_slice(&(height as i32).to_le_bytes());
    strf.extend_from_slice(&1u16.to_le_bytes());
    strf.extend_from_slice(&24u16.to_le_bytes());
    strf.extend_from_slice(&0u32.to_le_bytes());
    strf.extend_from_slice(&(frame_bytes as u32).to_le_bytes());
    strf.extend_from_slice(&0i32.to_le_bytes());
    strf.extend_from_slice(&0i32.to_le_bytes());
    strf.extend_from_slice(&0u32.to_le_bytes());
    strf.extend_from_slice(&0u32.to_le_bytes());

    let mut strl = Vec::new();
    strl.extend_from_slice(b"strl");
    push_chunk(&mut strl, b"strh", &strh);
    push_chunk(&mut strl, b"strf", &strf);

    let mut hdrl = Vec::new();
    hdrl.extend_from_slice(b"hdrl");
    push_chunk(&mut hdrl, b"avih", &avih);
    push_chunk(&mut hdrl, b"LIST", &strl);

    let mut movi = Vec::with_capacity(4 + n_frames * (8 + frame_bytes));
    movi.extend_from_slice(b"movi");
    let mut idx1 = Vec::with_capacity(n_frames * 16);
    let mut movi_off = 4u32;
    let mut bgr_frame = vec![0u8; frame_bytes];
    for frame in frames_rgb {
        for y in 0..height {
            let src_y = height - 1 - y;
            let dst_row = &mut bgr_frame[y * stride..y * stride + width * 3];
            let src_row = &frame[src_y * width * 3..(src_y + 1) * width * 3];
            for x in 0..width {
                dst_row[x * 3] = src_row[x * 3 + 2];
                dst_row[x * 3 + 1] = src_row[x * 3 + 1];
                dst_row[x * 3 + 2] = src_row[x * 3];
            }
        }
        push_chunk(&mut movi, b"00db", &bgr_frame);
        idx1.extend_from_slice(b"00db");
        idx1.extend_from_slice(&0x10u32.to_le_bytes());
        idx1.extend_from_slice(&movi_off.to_le_bytes());
        idx1.extend_from_slice(&(frame_bytes as u32).to_le_bytes());
        movi_off += 8 + frame_bytes as u32;
    }

    let mut body = Vec::new();
    body.extend_from_slice(b"AVI ");
    push_chunk(&mut body, b"LIST", &hdrl);
    push_chunk(&mut body, b"LIST", &movi);
    push_chunk(&mut body, b"idx1", &idx1);

    let mut out = Vec::with_capacity(8 + body.len());
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(&body);
    out
}

fn push_chunk(dst: &mut Vec<u8>, tag: &[u8; 4], payload: &[u8]) {
    dst.extend_from_slice(tag);
    dst.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    dst.extend_from_slice(payload);
    if (payload.len() & 1) != 0 {
        dst.push(0);
    }
}

pub fn encode_video(
    frames_rgb: &[Vec<u8>],
    width: usize,
    height: usize,
    fps: usize,
    fmt: VideoFormat,
) -> Result<(Vec<u8>, VideoFormat)> {
    encode_video_with_audio(frames_rgb, width, height, fps, fmt, None)
}

pub fn encode_wav_pcm16(samples: &[f32], sample_rate: u32, channels: usize) -> Vec<u8> {
    let ch = channels.max(1) as u16;
    let byte_rate = sample_rate * (ch as u32) * 2;
    let block_align = ch * 2;
    let data_bytes = (samples.len() * 2) as u32;
    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36u32 + data_bytes).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&ch.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        let v = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub fn encode_video_with_audio(
    frames_rgb: &[Vec<u8>],
    width: usize,
    height: usize,
    fps: usize,
    fmt: VideoFormat,
    audio_pcm: Option<(&[f32], u32, usize)>,
) -> Result<(Vec<u8>, VideoFormat)> {
    if frames_rgb.is_empty() {
        return Err(anyhow!("cannot encode empty video frame list"));
    }
    let has_audio = audio_pcm.map(|(s, _, _)| !s.is_empty()).unwrap_or(false);
    if fmt == VideoFormat::Mp4 {
        match try_encode_mp4_ffmpeg(frames_rgb, width, height, fps, audio_pcm) {
            Ok(mp4) => return Ok((mp4, VideoFormat::Mp4)),
            Err(e) if has_audio => return Err(anyhow!("failed to mux MP4 with audio via ffmpeg: {e}")),
            Err(_) => {}
        }
    } else if has_audio {
        return Err(anyhow!("uncompressed AVI muxer does not support audio; use MP4 with ffmpeg"));
    }
    Ok((encode_uncompressed_avi(frames_rgb, width, height, fps), VideoFormat::Avi))
}

fn try_encode_mp4_ffmpeg(
    frames_rgb: &[Vec<u8>],
    width: usize,
    height: usize,
    fps: usize,
    audio_pcm: Option<(&[f32], u32, usize)>,
) -> Result<Vec<u8>> {
    let pid = std::process::id();
    let tmp = std::env::temp_dir().join(format!("rad_vid_{pid}.mp4"));
    let tmp_wav = if let Some((samples, sr, ch)) = audio_pcm {
        if !samples.is_empty() {
            let wp = std::env::temp_dir().join(format!("rad_vid_{pid}.wav"));
            std::fs::write(&wp, encode_wav_pcm16(samples, sr, ch))?;
            Some(wp)
        } else {
            None
        }
    } else {
        None
    };
    let mut args = vec![
        "-y".to_string(),
        "-loglevel".to_string(),
        "error".to_string(),
        "-f".to_string(),
        "rawvideo".to_string(),
        "-pix_fmt".to_string(),
        "rgb24".to_string(),
        "-s".to_string(),
        format!("{width}x{height}"),
        "-r".to_string(),
        fps.max(1).to_string(),
        "-i".to_string(),
        "-".to_string(),
    ];
    if let Some(ref wp) = tmp_wav {
        args.push("-i".to_string());
        args.push(wp.to_string_lossy().to_string());
    }
    let crf = std::env::var("RAD_VIDEO_CRF").unwrap_or_else(|_| "17".to_string());
    args.extend([
        "-c:v".to_string(),
        "libx264".to_string(),
        "-crf".to_string(),
        crf,
        "-preset".to_string(),
        "medium".to_string(),
        "-pix_fmt".to_string(),
        "yuv420p".to_string(),
    ]);
    if tmp_wav.is_some() {
        args.extend([
            "-c:a".to_string(),
            "aac".to_string(),
            "-b:a".to_string(),
            "192k".to_string(),
            "-shortest".to_string(),
        ]);
    }
    args.extend([
        "-movflags".to_string(),
        "+faststart".to_string(),
        tmp.to_string_lossy().to_string(),
    ]);
    let mut child = Command::new("ffmpeg")
        .args(&args)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()?;
    if let Some(mut stdin) = child.stdin.take() {
        for f in frames_rgb {
            stdin.write_all(f)?;
        }
    }
    let status = child.wait()?;
    if let Some(ref wp) = tmp_wav {
        let _ = std::fs::remove_file(wp);
    }
    if !status.success() {
        let _ = std::fs::remove_file(&tmp);
        return Err(anyhow!("ffmpeg exited with {status}"));
    }
    let data = std::fs::read(&tmp)?;
    let _ = std::fs::remove_file(&tmp);
    Ok(data)
}
