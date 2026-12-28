//! Private zero-dependency RFC 4648 base64 little-endian + JSON-array serde codecs
//! for reference-counted layer buffers (`Arc<[f32]>`, `Arc<[[f32; 3]]>`, `Arc<[[u32; 3]]>`,
//! and `Arc<[Color]>`).

use plotato_style::Color;
use serde::de::{self, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::fmt;
use std::sync::Arc;

const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

pub(crate) fn b64_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    let (chunks, rem) = bytes.as_chunks::<3>();
    for c in chunks {
        let n = (u32::from(c[0]) << 16) | (u32::from(c[1]) << 8) | u32::from(c[2]);
        for shift in [18, 12, 6, 0] {
            out.push(TABLE[((n >> shift) & 63) as usize] as char);
        }
    }
    if rem.len() == 1 {
        let n = u32::from(rem[0]) << 16;
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        out.push_str("==");
    } else if rem.len() == 2 {
        let n = (u32::from(rem[0]) << 16) | (u32::from(rem[1]) << 8);
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        out.push(TABLE[((n >> 6) & 63) as usize] as char);
        out.push('=');
    }
    out
}

fn b64_val(b: u8) -> Option<u8> {
    match b {
        b'A'..=b'Z' => Some(b - b'A'),
        b'a'..=b'z' => Some(b - b'a' + 26),
        b'0'..=b'9' => Some(b - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

pub(crate) fn b64_decode(s: &str) -> Result<Vec<u8>, String> {
    let raw = s.as_bytes();
    if !raw.len().is_multiple_of(4) {
        return Err("invalid base64 length".into());
    }
    let mut out = Vec::with_capacity((raw.len() / 4) * 3);
    let n_chunks = raw.len() / 4;
    for (ci, c) in raw.as_chunks::<4>().0.iter().enumerate() {
        let a = b64_val(c[0]).ok_or("invalid base64 character")?;
        let b = b64_val(c[1]).ok_or("invalid base64 character")?;
        let last = ci + 1 == n_chunks;
        if c[2] == b'=' {
            if !last || c[3] != b'=' {
                return Err("invalid base64 padding".into());
            }
            out.push((a << 2) | (b >> 4));
        } else if c[3] == b'=' {
            if !last {
                return Err("invalid base64 padding".into());
            }
            let d = b64_val(c[2]).ok_or("invalid base64 character")?;
            out.push((a << 2) | (b >> 4));
            out.push((b << 4) | (d >> 2));
        } else {
            let d = b64_val(c[2]).ok_or("invalid base64 character")?;
            let e = b64_val(c[3]).ok_or("invalid base64 character")?;
            out.push((a << 2) | (b >> 4));
            out.push((b << 4) | (d >> 2));
            out.push((d << 6) | e);
        }
    }
    Ok(out)
}

pub(crate) mod color_arc {
    use super::*;

    pub(crate) fn serialize<S: Serializer>(val: &Arc<[Color]>, ser: S) -> Result<S::Ok, S::Error> {
        val.as_ref().serialize(ser)
    }

    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(de: D) -> Result<Arc<[Color]>, D::Error> {
        let v = Vec::<Color>::deserialize(de)?;
        Ok(Arc::from(v))
    }
}

pub(crate) mod f32_arc {
    use super::*;

    pub(crate) fn serialize<S: Serializer>(val: &Arc<[f32]>, ser: S) -> Result<S::Ok, S::Error> {
        let mut bytes = Vec::with_capacity(val.len() * 4);
        for &v in val.iter() {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        ser.serialize_str(&b64_encode(&bytes))
    }

    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(de: D) -> Result<Arc<[f32]>, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = Arc<[f32]>;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("base64 little-endian f32 string or JSON array of numbers/nulls")
            }
            fn visit_str<E: de::Error>(self, s: &str) -> Result<Self::Value, E> {
                let bytes = b64_decode(s).map_err(E::custom)?;
                if !bytes.len().is_multiple_of(4) {
                    return Err(E::custom("f32 base64 byte length not divisible by 4"));
                }
                Ok(Arc::from(
                    bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|&c| f32::from_le_bytes(c))
                        .collect::<Vec<_>>(),
                ))
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut out = Vec::with_capacity(seq.size_hint().unwrap_or(0).min(4096));
                while let Some(v) = seq.next_element::<Option<f32>>()? {
                    out.push(v.unwrap_or(f32::NAN));
                }
                Ok(Arc::from(out))
            }
        }
        de.deserialize_any(V)
    }
}

pub(crate) mod opt_f32_arc {
    use super::*;

    pub(crate) fn serialize<S: Serializer>(
        val: &Option<Arc<[f32]>>,
        ser: S,
    ) -> Result<S::Ok, S::Error> {
        match val {
            Some(a) => f32_arc::serialize(a, ser),
            None => ser.serialize_none(),
        }
    }

    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
        de: D,
    ) -> Result<Option<Arc<[f32]>>, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = Option<Arc<[f32]>>;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("null or f32 array")
            }
            fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
                Ok(None)
            }
            fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
                Ok(None)
            }
            fn visit_some<D: Deserializer<'de>>(self, de: D) -> Result<Self::Value, D::Error> {
                f32_arc::deserialize(de).map(Some)
            }
        }
        de.deserialize_option(V)
    }
}

pub(crate) mod f32x3_arc {
    use super::*;

    pub(crate) fn serialize<S: Serializer>(
        val: &Arc<[[f32; 3]]>,
        ser: S,
    ) -> Result<S::Ok, S::Error> {
        let mut bytes = Vec::with_capacity(val.len() * 12);
        for &[x, y, z] in val.iter() {
            bytes.extend_from_slice(&x.to_le_bytes());
            bytes.extend_from_slice(&y.to_le_bytes());
            bytes.extend_from_slice(&z.to_le_bytes());
        }
        ser.serialize_str(&b64_encode(&bytes))
    }

    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
        de: D,
    ) -> Result<Arc<[[f32; 3]]>, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = Arc<[[f32; 3]]>;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("base64 little-endian [f32; 3] string or JSON array of triples")
            }
            fn visit_str<E: de::Error>(self, s: &str) -> Result<Self::Value, E> {
                let bytes = b64_decode(s).map_err(E::custom)?;
                if !bytes.len().is_multiple_of(12) {
                    return Err(E::custom("[f32; 3] base64 byte length not divisible by 12"));
                }
                Ok(Arc::from(
                    bytes
                        .as_chunks::<12>()
                        .0
                        .iter()
                        .map(|c| {
                            [
                                f32::from_le_bytes([c[0], c[1], c[2], c[3]]),
                                f32::from_le_bytes([c[4], c[5], c[6], c[7]]),
                                f32::from_le_bytes([c[8], c[9], c[10], c[11]]),
                            ]
                        })
                        .collect::<Vec<_>>(),
                ))
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut out = Vec::with_capacity(seq.size_hint().unwrap_or(0).min(4096));
                while let Some([x, y, z]) = seq.next_element::<[Option<f32>; 3]>()? {
                    out.push([
                        x.unwrap_or(f32::NAN),
                        y.unwrap_or(f32::NAN),
                        z.unwrap_or(f32::NAN),
                    ]);
                }
                Ok(Arc::from(out))
            }
        }
        de.deserialize_any(V)
    }
}

pub(crate) mod opt_f32x3_arc {
    use super::*;

    type OptVec3Arc = Option<Arc<[[f32; 3]]>>;

    pub(crate) fn serialize<S: Serializer>(val: &OptVec3Arc, ser: S) -> Result<S::Ok, S::Error> {
        match val {
            Some(a) => f32x3_arc::serialize(a, ser),
            None => ser.serialize_none(),
        }
    }

    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(de: D) -> Result<OptVec3Arc, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = OptVec3Arc;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("null or [f32; 3] array")
            }
            fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
                Ok(None)
            }
            fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
                Ok(None)
            }
            fn visit_some<D: Deserializer<'de>>(self, de: D) -> Result<Self::Value, D::Error> {
                f32x3_arc::deserialize(de).map(Some)
            }
        }
        de.deserialize_option(V)
    }
}

pub(crate) mod u32x3_arc {
    use super::*;

    pub(crate) fn serialize<S: Serializer>(
        val: &Arc<[[u32; 3]]>,
        ser: S,
    ) -> Result<S::Ok, S::Error> {
        let mut bytes = Vec::with_capacity(val.len() * 12);
        for &[a, b, c] in val.iter() {
            bytes.extend_from_slice(&a.to_le_bytes());
            bytes.extend_from_slice(&b.to_le_bytes());
            bytes.extend_from_slice(&c.to_le_bytes());
        }
        ser.serialize_str(&b64_encode(&bytes))
    }

    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
        de: D,
    ) -> Result<Arc<[[u32; 3]]>, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = Arc<[[u32; 3]]>;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("base64 little-endian [u32; 3] string or JSON array of index triples")
            }
            fn visit_str<E: de::Error>(self, s: &str) -> Result<Self::Value, E> {
                let bytes = b64_decode(s).map_err(E::custom)?;
                if !bytes.len().is_multiple_of(12) {
                    return Err(E::custom("[u32; 3] base64 byte length not divisible by 12"));
                }
                Ok(Arc::from(
                    bytes
                        .as_chunks::<12>()
                        .0
                        .iter()
                        .map(|c| {
                            [
                                u32::from_le_bytes([c[0], c[1], c[2], c[3]]),
                                u32::from_le_bytes([c[4], c[5], c[6], c[7]]),
                                u32::from_le_bytes([c[8], c[9], c[10], c[11]]),
                            ]
                        })
                        .collect::<Vec<_>>(),
                ))
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut out = Vec::with_capacity(seq.size_hint().unwrap_or(0).min(4096));
                while let Some(tri) = seq.next_element::<[u32; 3]>()? {
                    out.push(tri);
                }
                Ok(Arc::from(out))
            }
        }
        de.deserialize_any(V)
    }
}
