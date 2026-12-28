use super::*;
use crate::subplots;

fn solid_frame(w: u32, h: u32, rgba: [u8; 4]) -> RgbaImage {
    let mut pixels = Vec::with_capacity((w * h * 4) as usize);
    for _ in 0..(w * h) {
        pixels.extend_from_slice(&rgba);
    }
    RgbaImage {
        width: w,
        height: h,
        pixels,
    }
}

#[test]
fn encode_apng_produces_valid_actl_fctl_and_frames() {
    let frames = vec![
        solid_frame(16, 12, [220, 40, 40, 255]),
        solid_frame(16, 12, [40, 180, 60, 255]),
        solid_frame(16, 12, [40, 80, 220, 255]),
    ];
    let bytes = encode_apng(&frames, 24.0, 0).expect("encode_apng");
    assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n");
    assert!(bytes.windows(4).any(|w| w == b"acTL"), "missing acTL chunk");
    assert!(bytes.windows(4).any(|w| w == b"fcTL"), "missing fcTL chunk");
    assert!(bytes.windows(4).any(|w| w == b"fdAT"), "missing fdAT chunk");

    let decoder = png::Decoder::new(std::io::Cursor::new(&bytes));
    let reader = decoder.read_info().expect("decode APNG header");
    let info = reader.info();
    assert_eq!(info.width, 16);
    assert_eq!(info.height, 12);
    let ac = info.animation_control.expect("animation_control present");
    assert_eq!(ac.num_frames, 3);
    assert_eq!(ac.num_plays, 0);
}

#[test]
fn encode_gif_produces_valid_gif89a_with_netscape_loop_and_decodes() {
    let frames = vec![
        solid_frame(20, 14, [255, 255, 255, 255]),
        solid_frame(20, 14, [30, 100, 200, 255]),
        solid_frame(20, 14, [200, 60, 40, 255]),
    ];
    let bytes = encode_gif(&frames, 20.0, 0).expect("encode_gif");
    assert!(bytes.starts_with(b"GIF89a"));
    assert!(
        bytes.windows(11).any(|w| w == b"NETSCAPE2.0"),
        "missing NETSCAPE2.0 loop extension"
    );

    let mut opts = gif::DecodeOptions::new();
    opts.set_color_output(gif::ColorOutput::RGBA);
    let mut decoder = opts
        .read_info(std::io::Cursor::new(&bytes))
        .expect("decode GIF header");
    assert_eq!(decoder.width(), 20);
    assert_eq!(decoder.height(), 14);
    let mut decoded = Vec::new();
    while let Some(fr) = decoder.read_next_frame().expect("read GIF frame") {
        assert_eq!(fr.delay, 5); // 100 / 20fps = 5 cs
        decoded.push(fr.buffer.to_vec());
    }
    assert_eq!(decoded.len(), 3);
    assert_ne!(decoded[0], decoded[1]);
    assert_ne!(decoded[1], decoded[2]);
}

#[test]
fn animation_validation_rejects_mismatched_dimensions_and_bad_fps() {
    let f1 = solid_frame(16, 12, [10, 20, 30, 255]);
    let f2 = solid_frame(18, 12, [10, 20, 30, 255]);
    assert!(encode_apng(&[], 30.0, 0).is_err());
    assert!(encode_gif(&[], 30.0, 0).is_err());
    assert!(encode_apng(std::slice::from_ref(&f1), 0.0, 0).is_err());
    assert!(encode_apng(std::slice::from_ref(&f1), -5.0, 0).is_err());
    assert!(encode_gif(std::slice::from_ref(&f1), f64::NAN, 0).is_err());
    assert!(encode_apng(&[f1.clone(), f2.clone()], 24.0, 0).is_err());
    assert!(encode_gif(&[f1, f2], 24.0, 0).is_err());
}

#[test]
fn render_animation_frames_cpu_produces_distinct_frames() {
    let mut specs = Vec::new();
    for k in 0..4 {
        let mut fig = subplots(1, 1);
        fig.size_in(3.0, 2.0);
        let phase = (k as f64) * 0.8;
        let xs: Vec<f64> = (0..25).map(|i| i as f64 * 0.25).collect();
        let ys: Vec<f64> = xs.iter().map(|&x| (x + phase).sin()).collect();
        fig.axes(0)
            .plot(&xs, &ys, Some("Wave"))
            .xlim(0.0, 6.0)
            .ylim(-1.2, 1.2)
            .title(format!("Frame {k}"));
        specs.push(fig.into_spec());
    }
    let frames = render_animation_frames(&specs, 72.0, "cpu").expect("render cpu frames");
    assert_eq!(frames.len(), 4);
    assert!(frames[0].width > 50 && frames[0].height > 50);
    assert_ne!(frames[0].pixels, frames[1].pixels);
    assert_ne!(frames[1].pixels, frames[2].pixels);

    let apng = encode_apng(&frames, 15.0, 0).expect("apng from rendered frames");
    assert_eq!(&apng[..8], b"\x89PNG\r\n\x1a\n");

    let gif_bytes = encode_gif(&frames, 15.0, 0).expect("gif from rendered frames");
    assert!(gif_bytes.starts_with(b"GIF89a"));
}

#[test]
fn gif_preserves_frame7_transparency_single_pixel_and_exact_dark_shades() {
    // 1. Nine 8x8 white frames with frame 7 red + 1 transparent pixel
    let mut frames = vec![solid_frame(8, 8, [255, 255, 255, 255]); 9];
    frames[7] = solid_frame(8, 8, [220, 20, 30, 255]);
    frames[7].pixels[0] = 0;
    frames[7].pixels[1] = 0;
    frames[7].pixels[2] = 0;
    frames[7].pixels[3] = 0; // transparent pixel at (0, 0)

    let bytes = encode_gif(&frames, 10.0, 1).expect("encode_gif");
    // loops=1 (play once) must NOT emit NETSCAPE2.0 loop extension
    assert!(!bytes.windows(11).any(|w| w == b"NETSCAPE2.0"));

    let mut opts = gif::DecodeOptions::new();
    opts.set_color_output(gif::ColorOutput::RGBA);
    let mut dec = opts.read_info(std::io::Cursor::new(&bytes)).unwrap();
    let mut decoded = Vec::new();
    while let Some(fr) = dec.read_next_frame().unwrap() {
        decoded.push(fr.buffer.to_vec());
    }
    assert_eq!(decoded.len(), 9);
    // Frame 7 pixel (0,0) is transparent, pixel (1,0) is exact red [220, 20, 30, 255]
    assert_eq!(decoded[7][3], 0);
    assert_eq!(&decoded[7][4..8], &[220, 20, 30, 255]);

    // 2. Single black pixel at (1, 1) in 128x128 white image
    let mut f_single = solid_frame(128, 128, [255, 255, 255, 255]);
    let off = (128 + 1) * 4;
    f_single.pixels[off..off + 4].copy_from_slice(&[0, 0, 0, 255]);
    let bytes2 = encode_gif(&[f_single], 10.0, 0).expect("encode single pixel");
    let mut opts2 = gif::DecodeOptions::new();
    opts2.set_color_output(gif::ColorOutput::RGBA);
    let mut dec2 = opts2.read_info(std::io::Cursor::new(&bytes2)).unwrap();
    let fr2 = dec2.read_next_frame().unwrap().unwrap();
    assert_eq!(&fr2.buffer[off..off + 4], &[0, 0, 0, 255]);

    // 3. Distinct #000000 and #070707 preserved exactly (never collapsed by 5-bit LUT)
    let mut f_shades = solid_frame(4, 1, [255, 255, 255, 255]);
    f_shades.pixels[0..4].copy_from_slice(&[0, 0, 0, 255]);
    f_shades.pixels[4..8].copy_from_slice(&[7, 7, 7, 255]);
    let bytes3 = encode_gif(&[f_shades], 10.0, 0).expect("encode dark shades");
    let mut opts3 = gif::DecodeOptions::new();
    opts3.set_color_output(gif::ColorOutput::RGBA);
    let mut dec3 = opts3.read_info(std::io::Cursor::new(&bytes3)).unwrap();
    let fr3 = dec3.read_next_frame().unwrap().unwrap();
    assert_eq!(&fr3.buffer[0..4], &[0, 0, 0, 255]);
    assert_eq!(&fr3.buffer[4..8], &[7, 7, 7, 255]);
}

#[test]
fn apng_rational_delay_handles_0_01_fps_ntsc_and_rejects_out_of_range() {
    let (n1, d1) = apng_frame_delay(0.01).expect("0.01 fps");
    assert!(((n1 as f64 / d1 as f64) - 100.0).abs() < 1e-6);

    let (n2, d2) = apng_frame_delay(29.97).expect("29.97 fps");
    assert!(((n2 as f64 / d2 as f64) - (1.0 / 29.97)).abs() < 1e-7);

    let (n3, d3) = apng_frame_delay(30000.0 / 1001.0).expect("NTSC 30000/1001 fps");
    assert_eq!((n3, d3), (1001, 30000));

    assert!(apng_frame_delay(1e-7).is_err());
    assert!(apng_frame_delay(100_000.0).is_err());
}
