use super::*;
use plotato_geo::{GeoProjection, projection_bounds};

#[test]
fn wmo_barb_decomposition_standard_and_custom_increments() {
    let wmo = BarbIncrements::default();
    assert_eq!(
        decompose_wind_barb(0.0, wmo),
        BarbDecomposition {
            calm: true,
            flags: 0,
            full_barbs: 0,
            half_barbs: 0
        }
    );
    assert_eq!(
        decompose_wind_barb(2.4, wmo),
        BarbDecomposition {
            calm: true,
            flags: 0,
            full_barbs: 0,
            half_barbs: 0
        }
    );
    assert_eq!(
        decompose_wind_barb(5.0, wmo),
        BarbDecomposition {
            calm: false,
            flags: 0,
            full_barbs: 0,
            half_barbs: 1
        }
    );
    assert_eq!(
        decompose_wind_barb(10.0, wmo),
        BarbDecomposition {
            calm: false,
            flags: 0,
            full_barbs: 1,
            half_barbs: 0
        }
    );
    assert_eq!(
        decompose_wind_barb(25.0, wmo),
        BarbDecomposition {
            calm: false,
            flags: 0,
            full_barbs: 2,
            half_barbs: 1
        }
    );
    assert_eq!(
        decompose_wind_barb(50.0, wmo),
        BarbDecomposition {
            calm: false,
            flags: 1,
            full_barbs: 0,
            half_barbs: 0
        }
    );
    assert_eq!(
        decompose_wind_barb(65.0, wmo),
        BarbDecomposition {
            calm: false,
            flags: 1,
            full_barbs: 1,
            half_barbs: 1
        }
    );
    assert_eq!(
        decompose_wind_barb(115.0, wmo),
        BarbDecomposition {
            calm: false,
            flags: 2,
            full_barbs: 1,
            half_barbs: 1
        }
    );

    // Metric m/s increments: half=2.5, full=5.0, flag=25.0
    let metric = BarbIncrements::new(2.5, 5.0, 25.0);
    assert_eq!(
        decompose_wind_barb(32.5, metric),
        BarbDecomposition {
            calm: false,
            flags: 1,
            full_barbs: 1,
            half_barbs: 1
        }
    );
}

#[test]
fn southern_hemisphere_auto_flip_mirrors_feathers_across_shaft() {
    assert!(!resolve_barb_flip(None, 0, true, 30.0));
    assert!(resolve_barb_flip(None, 0, true, -30.0));
    assert!(!resolve_barb_flip(None, 0, false, -30.0));
    assert!(resolve_barb_flip(
        Some(&BarbFlip::Uniform(true)),
        0,
        true,
        30.0
    ));
    assert!(!resolve_barb_flip(
        Some(&BarbFlip::PerPoint(vec![false, true])),
        0,
        true,
        -45.0
    ));
    assert!(resolve_barb_flip(
        Some(&BarbFlip::PerPoint(vec![false, true])),
        1,
        true,
        45.0
    ));

    // Westerly wind blowing right (+1, 0): shaft points left (-1, 0).
    // NH (flip=false): feathers point UP (-y in screen coords).
    // SH (flip=true): feathers point DOWN (+y in screen coords).
    let nh = build_barb_geometry(
        100.0,
        100.0,
        10.0,
        0.0,
        10.0,
        15.0,
        false,
        BarbIncrements::default(),
    );
    let sh = build_barb_geometry(
        100.0,
        100.0,
        10.0,
        0.0,
        10.0,
        15.0,
        true,
        BarbIncrements::default(),
    );
    assert_eq!(nh.barbs.len(), 1);
    assert_eq!(sh.barbs.len(), 1);
    assert!(nh.barbs[0].1[1] < 100.0, "NH barb should point up (-y)");
    assert!(sh.barbs[0].1[1] > 100.0, "SH barb should point down (+y)");
}

#[test]
fn spherical_rk4_streamlines_cross_north_pole_smoothly() {
    // Cross-polar jet blowing straight from lon=0 across the North Pole to lon=180
    // (constant 3D velocity V = [-10, 0, 0] projected onto local ENU at every grid point).
    let ncols = 37usize;
    let nrows = 19usize;
    let lons: Vec<f64> = (0..ncols).map(|c| -180.0 + 10.0 * c as f64).collect();
    let lats: Vec<f64> = (0..nrows).map(|r| 0.0 + 5.0 * r as f64).collect();
    let mut u = Vec::with_capacity(nrows * ncols);
    let mut v = Vec::with_capacity(nrows * ncols);
    for &lat in &lats {
        let lat_r = lat.to_radians();
        for &lon in &lons {
            let lon_r = lon.to_radians();
            // Dot V=[-10, 0, 0] with e_east=[-sin(lon), cos(lon), 0] and e_north=[-sin(lat)cos(lon), -sin(lat)sin(lon), cos(lat)]
            u.push(10.0 * lon_r.sin());
            v.push(10.0 * lat_r.sin() * lon_r.cos());
        }
    }

    let streams = compute_geo_streamlines(
        &lons,
        &lats,
        &u,
        &v,
        None,
        nrows,
        ncols,
        0.8,
        GeoProjection::NorthPolarStereo { center_lon: 0.0 },
        0.0,
        None,
        None,
        Some(30.0),
    );
    assert!(!streams.is_empty(), "expected polar streamlines");
    // At least one streamline should pass very close to the North Pole (lat > 85) continuously.
    let crosses_pole = streams.iter().any(|sl| {
        sl.lonlat_segments
            .iter()
            .any(|seg| seg.len() >= 10 && seg.iter().any(|p| p[1] > 85.0))
    });
    assert!(
        crosses_pole,
        "expected continuous cross-polar streamline near lat > 85"
    );
}

#[test]
fn spherical_rk4_streamlines_wrap_seamlessly_across_antimeridian() {
    // Pure global zonal westerly wind (u=10, v=0) on 0..350 cyclic grid.
    let ncols = 36usize;
    let nrows = 19usize;
    let lons: Vec<f64> = (0..ncols).map(|c| 10.0 * c as f64).collect();
    let lats: Vec<f64> = (0..nrows).map(|r| -90.0 + 10.0 * r as f64).collect();
    let u = vec![10.0; nrows * ncols];
    let v = vec![0.0; nrows * ncols];

    let streams = compute_geo_streamlines(
        &lons,
        &lats,
        &u,
        &v,
        None,
        nrows,
        ncols,
        0.6,
        GeoProjection::Robinson,
        0.0,
        None,
        None,
        None,
    );
    assert!(!streams.is_empty());
    // No segment may contain a wraparound chord across the Robinson map width.
    let (xmin, xmax, _, _) = projection_bounds(GeoProjection::Robinson);
    let max_seg_jump = 0.35 * (xmax - xmin);
    for sl in &streams {
        for seg in &sl.segments {
            for w in seg.windows(2) {
                assert!(
                    (w[1][0] - w[0][0]).abs() <= max_seg_jump,
                    "detected antimeridian wrap jump in Robinson streamline: {:?} -> {:?}",
                    w[0],
                    w[1]
                );
            }
        }
    }
}
