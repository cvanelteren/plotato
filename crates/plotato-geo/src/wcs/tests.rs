#[allow(unused_imports)]
use super::format::*;
#[allow(unused_imports)]
use super::grid::*;
#[allow(unused_imports)]
use super::project::{ncp_pixel_to_world, ncp_world_to_plane};
#[allow(unused_imports)]
use super::spec::*;

#[test]
fn all_14_fits_projections_round_trip_and_sign_convention() {
    for proj in [
        WcsProjection::Tan,
        WcsProjection::Sin,
        WcsProjection::Arc,
        WcsProjection::Stg,
        WcsProjection::Zea,
        WcsProjection::Ncp,
        WcsProjection::Ait,
        WcsProjection::Mol,
        WcsProjection::Car,
        WcsProjection::Mer,
        WcsProjection::Cea,
        WcsProjection::Sfl,
        WcsProjection::Par,
        WcsProjection::Cyp,
    ] {
        let wcs = WcsSpec {
            projection: proj,
            crpix: [128.0, 128.0],
            crval: [180.0, 30.0],
            cd: [[-0.01, 0.002], [0.002, 0.01]],
            ..WcsSpec::default()
        };
        let (ra0, dec0) = wcs.pixel_to_world(127.0, 127.0).unwrap();
        assert!((ra0 - 180.0).abs() < 1e-8, "{proj:?}: ra0={ra0}");
        assert!((dec0 - 30.0).abs() < 1e-8, "{proj:?}: dec0={dec0}");

        for &(px, py) in &[(0.0, 0.0), (255.0, 0.0), (0.0, 255.0), (255.0, 255.0)] {
            let (ra, dec) = wcs.pixel_to_world(px, py).unwrap();
            let (rx, ry) = wcs.world_to_pixel(ra, dec).unwrap();
            assert!(
                (rx - px).abs() < 1e-5 && (ry - py).abs() < 1e-5,
                "{proj:?}: ({px},{py}) -> ({ra},{dec}) -> ({rx},{ry})"
            );
        }
    }
}

#[test]
fn sip_polynomial_distortion_and_celestial_frame_transforms() {
    let sip = WcsSip {
        a: vec![
            vec![0.0, 0.0, 1.5e-5],
            vec![0.0, -2.0e-5, 0.0],
            vec![3.0e-5, 0.0, 0.0],
        ],
        b: vec![
            vec![0.0, 0.0, -1.8e-5],
            vec![0.0, 2.2e-5, 0.0],
            vec![-1.2e-5, 0.0, 0.0],
        ],
        ap: Vec::new(),
        bp: Vec::new(),
    };
    let wcs = WcsSpec {
        sip: Some(sip),
        ..WcsSpec::default()
    };
    for &(px, py) in &[(10.0, 20.0), (240.0, 180.0), (127.0, 127.0)] {
        let (ra, dec) = wcs.pixel_to_world(px, py).unwrap();
        let (rx, ry) = wcs.world_to_pixel(ra, dec).unwrap();
        assert!((rx - px).abs() < 1e-9 && (ry - py).abs() < 1e-9);
    }

    // Galactic center (l=0, b=0) -> ICRS (~266.405°, -28.936°)
    let (ra_gc, dec_gc) =
        transform_celestial_frame(0.0, 0.0, CelestialFrame::Galactic, CelestialFrame::Icrs);
    assert!((ra_gc - 266.405).abs() < 0.01, "ra_gc={ra_gc}");
    assert!((dec_gc - (-28.936)).abs() < 0.01, "dec_gc={dec_gc}");

    // Round-trip ICRS -> Galactic -> Ecliptic -> ICRS
    let (gl, gb) =
        transform_celestial_frame(180.0, 30.0, CelestialFrame::Icrs, CelestialFrame::Galactic);
    let (el, eb) =
        transform_celestial_frame(gl, gb, CelestialFrame::Galactic, CelestialFrame::Ecliptic);
    let (ra2, dec2) =
        transform_celestial_frame(el, eb, CelestialFrame::Ecliptic, CelestialFrame::Icrs);
    assert!((ra2 - 180.0).abs() < 1e-9 && (dec2 - 30.0).abs() < 1e-9);
}

#[test]
fn wcs_overlay_grid_and_angular_scale_formatting() {
    let wcs = WcsSpec::default();
    let overlay = WcsOverlaySpec {
        frame: "GALACTIC".to_string(),
        show_grid: true,
        grid_color_hex: Some("#00FFFF".to_string()),
        grid_alpha: 0.7,
        grid_linestyle: ":".to_string(),
        grid_linewidth: 0.6,
        spacing_lon_deg: None,
        spacing_lat_deg: None,
        formatter_lon: WcsTickFormat::Auto,
        formatter_lat: WcsTickFormat::Auto,
        show_top_ticks: true,
        show_right_ticks: true,
        label_lon: Some("Galactic l".to_string()),
        label_lat: Some("Galactic b".to_string()),
    };
    let og = compute_wcs_overlay_grid(
        &wcs,
        &overlay,
        (-0.5, 255.5),
        (-0.5, 255.5),
        false,
        false,
        4,
    );
    assert!(!og.grid_polylines.is_empty());
    assert!(!og.top_ticks.is_empty() || !og.right_ticks.is_empty());

    assert_eq!(format_angular_length(1.0), "1°");
    assert_eq!(format_angular_length(0.5), "30'");
    assert_eq!(format_angular_length(15.0 / 3600.0), "15\"");
}

#[test]
fn ncp_pixel_to_world_handles_delta_alpha_pm90_without_division_by_zero() {
    for &(crval, target_lon, target_lat) in &[
        ([100.0, 45.0], 190.0, 30.0),
        ([100.0, 45.0], 10.0, 30.0),
        ([200.0, -50.0], 290.0, -25.0),
        ([200.0, -50.0], 110.0, -25.0),
    ] {
        let (xi, eta) = ncp_world_to_plane(target_lon, target_lat, crval).unwrap();
        let (ra, dec) = ncp_pixel_to_world(xi, eta, crval).unwrap();
        let dra = ((ra - target_lon + 540.0).rem_euclid(360.0)) - 180.0;
        assert!(
            dra.abs() < 1e-9 && (dec - target_lat).abs() < 1e-9,
            "crval={crval:?} target=({target_lon}, {target_lat}) got=({ra}, {dec})"
        );
    }
}

#[test]
fn sip_inverse_rejects_uninvertible_divergence_and_damps_steep_distortion() {
    // u_undist = u + 0.01 * u^2 has global minimum -25 at u = -50 -> target -100 has NO real root
    let uninvertible = WcsSip {
        a: vec![vec![0.0], vec![0.0], vec![0.01]],
        b: vec![vec![0.0]],
        ap: Vec::new(),
        bp: Vec::new(),
    };
    let (u_bad, v_bad) = uninvertible.inverse(-100.0, 0.0);
    assert!(u_bad.is_nan() && v_bad.is_nan());

    // Inside the valid domain, inverse converges accurately to < 1e-9 px
    let (u_fwd, v_fwd) = uninvertible.forward(15.0, -3.0);
    let (u_inv, v_inv) = uninvertible.inverse(u_fwd, v_fwd);
    assert!((u_inv - 15.0).abs() < 1e-9 && (v_inv - (-3.0)).abs() < 1e-9);
}

#[test]
fn all_sky_wcs_grid_splits_seam_jumps_without_streaking() {
    for proj in [
        WcsProjection::Ait,
        WcsProjection::Mol,
        WcsProjection::Car,
        WcsProjection::Sfl,
    ] {
        let wcs = WcsSpec {
            projection: proj,
            crpix: [180.5, 90.5],
            crval: [0.0, 0.0],
            cd: [[-1.0, 0.0], [0.0, 1.0]],
            ..WcsSpec::default()
        };
        let grid = compute_wcs_grid(&wcs, (0.0, 360.0), (0.0, 180.0), false, false, 6);
        assert!(!grid.grid_polylines.is_empty(), "{proj:?} had empty grid");
        for poly in &grid.grid_polylines {
            for seg in poly.windows(2) {
                let dx = (seg[1].0 - seg[0].0).abs();
                let dy = (seg[1].1 - seg[0].1).abs();
                assert!(
                    dx <= 360.0 * 0.35 && dy <= 180.0 * 0.35,
                    "{proj:?} streaked across seam: {:?} -> {:?}",
                    seg[0],
                    seg[1]
                );
            }
        }
    }
}

#[test]
fn explicit_tick_values_and_ticklabel_position_roundtrip() {
    let wcs = WcsSpec {
        projection: WcsProjection::Tan,
        crpix: [128.0, 128.0],
        crval: [180.0, 30.0],
        cd: [[-0.01, 0.0], [0.0, 0.01]],
        tick_values_lon_deg: Some(vec![179.5, 180.0, 180.5]),
        tick_values_lat_deg: Some(vec![29.5, 30.0, 30.5]),
        ticklabel_position_lon: Some("bt".to_string()),
        ticklabel_position_lat: Some("lr".to_string()),
        ..WcsSpec::default()
    };

    let grid = compute_wcs_grid(&wcs, (-0.5, 255.5), (-0.5, 255.5), false, false, 6);
    assert_eq!(grid.bottom_ticks.len(), 3);
    assert_eq!(grid.left_ticks.len(), 3);

    // Verify each bottom tick crosses the bottom spine (y = -0.5) at the requested RA
    let mut expected_lons = vec![179.5, 180.0, 180.5];
    expected_lons.sort_by(f64::total_cmp);
    let mut got_lons: Vec<f64> = grid
        .bottom_ticks
        .iter()
        .map(|t| wcs.pixel_to_world(t.pixel_pos, -0.5).unwrap().0)
        .collect();
    got_lons.sort_by(f64::total_cmp);
    for (got, exp) in got_lons.iter().zip(&expected_lons) {
        assert!(
            (got - exp).abs() < 1e-3,
            "expected lon crossing {exp}, got {got}"
        );
    }

    // Verify each left tick crosses the left spine (x = -0.5) at the requested Dec
    let mut expected_lats = vec![29.5, 30.0, 30.5];
    expected_lats.sort_by(f64::total_cmp);
    let mut got_lats: Vec<f64> = grid
        .left_ticks
        .iter()
        .map(|t| wcs.pixel_to_world(-0.5, t.pixel_pos).unwrap().1)
        .collect();
    got_lats.sort_by(f64::total_cmp);
    for (got, exp) in got_lats.iter().zip(&expected_lats) {
        assert!(
            (got - exp).abs() < 1e-3,
            "expected lat crossing {exp}, got {got}"
        );
    }

    // Serde roundtrip with explicit fields + backwards-compatible defaults when omitted
    let val = test_serde::to_val(&wcs);
    let parsed: WcsSpec = test_serde::from_val(val.clone());
    assert_eq!(parsed, wcs);

    // Simulate older serialized payload missing the 4 new fields
    let compat_val = match val {
        test_serde::Val::Map(entries) => test_serde::Val::Map(
            entries
                .into_iter()
                .filter(|(k, _)| {
                    !matches!(
                        k.as_str(),
                        "tick_values_lon_deg"
                            | "tick_values_lat_deg"
                            | "ticklabel_position_lon"
                            | "ticklabel_position_lat"
                    )
                })
                .collect(),
        ),
        other => other,
    };
    let compat: WcsSpec = test_serde::from_val(compat_val);
    assert_eq!(compat.tick_values_lon_deg, None);
    assert_eq!(compat.tick_values_lat_deg, None);
    assert_eq!(compat.ticklabel_position_lon, None);
    assert_eq!(compat.ticklabel_position_lat, None);
    assert_eq!(compat.crpix, wcs.crpix);
    assert_eq!(compat.crval, wcs.crval);
    assert_eq!(compat.cd, wcs.cd);
}

mod test_serde {
    use serde::de::value::{Error as DeError, MapDeserializer, SeqDeserializer};
    use serde::de::{DeserializeOwned, IntoDeserializer};
    use serde::ser::{self, Serialize};

    #[derive(Debug, Clone)]
    pub enum Val {
        Bool(bool),
        F32(f32),
        F64(f64),
        Str(String),
        None,
        Some(Box<Val>),
        Seq(Vec<Val>),
        Map(Vec<(String, Val)>),
    }

    pub fn to_val<T: Serialize>(v: &T) -> Val {
        v.serialize(ValSer).expect("serialize to test Val")
    }

    pub fn from_val<T: DeserializeOwned>(v: Val) -> T {
        T::deserialize(v).expect("deserialize from test Val")
    }

    struct ValSer;

    struct SeqSer(Vec<Val>);
    impl ser::SerializeSeq for SeqSer {
        type Ok = Val;
        type Error = DeError;
        fn serialize_element<T: ?Sized + Serialize>(&mut self, v: &T) -> Result<(), DeError> {
            self.0.push(v.serialize(ValSer)?);
            Ok(())
        }
        fn end(self) -> Result<Val, DeError> {
            Ok(Val::Seq(self.0))
        }
    }
    impl ser::SerializeTuple for SeqSer {
        type Ok = Val;
        type Error = DeError;
        fn serialize_element<T: ?Sized + Serialize>(&mut self, v: &T) -> Result<(), DeError> {
            self.0.push(v.serialize(ValSer)?);
            Ok(())
        }
        fn end(self) -> Result<Val, DeError> {
            Ok(Val::Seq(self.0))
        }
    }
    impl ser::SerializeTupleStruct for SeqSer {
        type Ok = Val;
        type Error = DeError;
        fn serialize_field<T: ?Sized + Serialize>(&mut self, v: &T) -> Result<(), DeError> {
            self.0.push(v.serialize(ValSer)?);
            Ok(())
        }
        fn end(self) -> Result<Val, DeError> {
            Ok(Val::Seq(self.0))
        }
    }
    impl ser::SerializeTupleVariant for SeqSer {
        type Ok = Val;
        type Error = DeError;
        fn serialize_field<T: ?Sized + Serialize>(&mut self, v: &T) -> Result<(), DeError> {
            self.0.push(v.serialize(ValSer)?);
            Ok(())
        }
        fn end(self) -> Result<Val, DeError> {
            Ok(Val::Seq(self.0))
        }
    }

    struct StructSer(Vec<(String, Val)>);
    impl ser::SerializeStruct for StructSer {
        type Ok = Val;
        type Error = DeError;
        fn serialize_field<T: ?Sized + Serialize>(
            &mut self,
            key: &'static str,
            v: &T,
        ) -> Result<(), DeError> {
            self.0.push((key.to_string(), v.serialize(ValSer)?));
            Ok(())
        }
        fn end(self) -> Result<Val, DeError> {
            Ok(Val::Map(self.0))
        }
    }
    impl ser::SerializeMap for StructSer {
        type Ok = Val;
        type Error = DeError;
        fn serialize_key<T: ?Sized + Serialize>(&mut self, key: &T) -> Result<(), DeError> {
            if let Val::Str(s) = key.serialize(ValSer)? {
                self.0.push((s, Val::None));
            }
            Ok(())
        }
        fn serialize_value<T: ?Sized + Serialize>(&mut self, v: &T) -> Result<(), DeError> {
            if let Some(last) = self.0.last_mut() {
                last.1 = v.serialize(ValSer)?;
            }
            Ok(())
        }
        fn end(self) -> Result<Val, DeError> {
            Ok(Val::Map(self.0))
        }
    }
    impl ser::SerializeStructVariant for StructSer {
        type Ok = Val;
        type Error = DeError;
        fn serialize_field<T: ?Sized + Serialize>(
            &mut self,
            key: &'static str,
            v: &T,
        ) -> Result<(), DeError> {
            self.0.push((key.to_string(), v.serialize(ValSer)?));
            Ok(())
        }
        fn end(self) -> Result<Val, DeError> {
            Ok(Val::Map(self.0))
        }
    }

    impl serde::Serializer for ValSer {
        type Ok = Val;
        type Error = DeError;
        type SerializeSeq = SeqSer;
        type SerializeTuple = SeqSer;
        type SerializeTupleStruct = SeqSer;
        type SerializeTupleVariant = SeqSer;
        type SerializeMap = StructSer;
        type SerializeStruct = StructSer;
        type SerializeStructVariant = StructSer;

        fn serialize_bool(self, v: bool) -> Result<Val, DeError> {
            Ok(Val::Bool(v))
        }
        fn serialize_i8(self, v: i8) -> Result<Val, DeError> {
            Ok(Val::F64(v as f64))
        }
        fn serialize_i16(self, v: i16) -> Result<Val, DeError> {
            Ok(Val::F64(v as f64))
        }
        fn serialize_i32(self, v: i32) -> Result<Val, DeError> {
            Ok(Val::F64(v as f64))
        }
        fn serialize_i64(self, v: i64) -> Result<Val, DeError> {
            Ok(Val::F64(v as f64))
        }
        fn serialize_u8(self, v: u8) -> Result<Val, DeError> {
            Ok(Val::F64(v as f64))
        }
        fn serialize_u16(self, v: u16) -> Result<Val, DeError> {
            Ok(Val::F64(v as f64))
        }
        fn serialize_u32(self, v: u32) -> Result<Val, DeError> {
            Ok(Val::F64(v as f64))
        }
        fn serialize_u64(self, v: u64) -> Result<Val, DeError> {
            Ok(Val::F64(v as f64))
        }
        fn serialize_f32(self, v: f32) -> Result<Val, DeError> {
            Ok(Val::F32(v))
        }
        fn serialize_f64(self, v: f64) -> Result<Val, DeError> {
            Ok(Val::F64(v))
        }
        fn serialize_char(self, v: char) -> Result<Val, DeError> {
            Ok(Val::Str(v.to_string()))
        }
        fn serialize_str(self, v: &str) -> Result<Val, DeError> {
            Ok(Val::Str(v.to_string()))
        }
        fn serialize_bytes(self, _v: &[u8]) -> Result<Val, DeError> {
            Ok(Val::None)
        }
        fn serialize_none(self) -> Result<Val, DeError> {
            Ok(Val::None)
        }
        fn serialize_some<T: ?Sized + Serialize>(self, v: &T) -> Result<Val, DeError> {
            Ok(Val::Some(Box::new(v.serialize(ValSer)?)))
        }
        fn serialize_unit(self) -> Result<Val, DeError> {
            Ok(Val::None)
        }
        fn serialize_unit_struct(self, _name: &'static str) -> Result<Val, DeError> {
            Ok(Val::None)
        }
        fn serialize_unit_variant(
            self,
            _name: &'static str,
            _idx: u32,
            variant: &'static str,
        ) -> Result<Val, DeError> {
            Ok(Val::Str(variant.to_string()))
        }
        fn serialize_newtype_struct<T: ?Sized + Serialize>(
            self,
            _name: &'static str,
            v: &T,
        ) -> Result<Val, DeError> {
            v.serialize(ValSer)
        }
        fn serialize_newtype_variant<T: ?Sized + Serialize>(
            self,
            _name: &'static str,
            _idx: u32,
            _variant: &'static str,
            v: &T,
        ) -> Result<Val, DeError> {
            v.serialize(ValSer)
        }
        fn serialize_seq(self, len: Option<usize>) -> Result<SeqSer, DeError> {
            Ok(SeqSer(Vec::with_capacity(len.unwrap_or(0))))
        }
        fn serialize_tuple(self, len: usize) -> Result<SeqSer, DeError> {
            Ok(SeqSer(Vec::with_capacity(len)))
        }
        fn serialize_tuple_struct(
            self,
            _name: &'static str,
            len: usize,
        ) -> Result<SeqSer, DeError> {
            Ok(SeqSer(Vec::with_capacity(len)))
        }
        fn serialize_tuple_variant(
            self,
            _name: &'static str,
            _idx: u32,
            _variant: &'static str,
            len: usize,
        ) -> Result<SeqSer, DeError> {
            Ok(SeqSer(Vec::with_capacity(len)))
        }
        fn serialize_map(self, len: Option<usize>) -> Result<StructSer, DeError> {
            Ok(StructSer(Vec::with_capacity(len.unwrap_or(0))))
        }
        fn serialize_struct(self, _name: &'static str, len: usize) -> Result<StructSer, DeError> {
            Ok(StructSer(Vec::with_capacity(len)))
        }
        fn serialize_struct_variant(
            self,
            _name: &'static str,
            _idx: u32,
            _variant: &'static str,
            len: usize,
        ) -> Result<StructSer, DeError> {
            Ok(StructSer(Vec::with_capacity(len)))
        }
    }

    impl<'de> IntoDeserializer<'de, DeError> for Val {
        type Deserializer = Self;
        fn into_deserializer(self) -> Self {
            self
        }
    }

    impl<'de> serde::Deserializer<'de> for Val {
        type Error = DeError;

        fn deserialize_any<V: serde::de::Visitor<'de>>(self, v: V) -> Result<V::Value, DeError> {
            match self {
                Val::Bool(b) => v.visit_bool(b),
                Val::F32(x) => v.visit_f32(x),
                Val::F64(x) => v.visit_f64(x),
                Val::Str(s) => v.visit_string(s),
                Val::None => v.visit_none(),
                Val::Some(inner) => v.visit_some(*inner),
                Val::Seq(seq) => v.visit_seq(SeqDeserializer::new(seq.into_iter())),
                Val::Map(entries) => v.visit_map(MapDeserializer::new(entries.into_iter())),
            }
        }

        fn deserialize_option<V: serde::de::Visitor<'de>>(self, v: V) -> Result<V::Value, DeError> {
            match self {
                Val::None => v.visit_none(),
                Val::Some(inner) => v.visit_some(*inner),
                other => v.visit_some(other),
            }
        }

        fn deserialize_enum<V: serde::de::Visitor<'de>>(
            self,
            _name: &'static str,
            _variants: &'static [&'static str],
            v: V,
        ) -> Result<V::Value, DeError> {
            match self {
                Val::Str(s) => v.visit_enum(s.into_deserializer()),
                other => other.deserialize_any(v),
            }
        }

        serde::forward_to_deserialize_any! {
            bool i8 i16 i32 i64 u8 u16 u32 u64 f32 f64 char str string bytes byte_buf
            unit unit_struct newtype_struct seq tuple tuple_struct map struct identifier
            ignored_any
        }
    }
}
