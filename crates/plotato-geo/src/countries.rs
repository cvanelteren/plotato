//! Public-domain Natural Earth 110m admin-0 country polygons (CC0).
//!
//! Packed at 0.02-degree fixed-point precision (`data/ne_110m_countries.bin`, ~44.6 KB,
//! 177 countries / 287 exterior polygon rings / 10,291 vertices) and decoded lazily
//! once on first access via [`world_countries`].

use std::sync::OnceLock;

static NE_110M_COUNTRIES_BYTES: &[u8] = include_bytes!("../data/ne_110m_countries.bin");

/// A bundled Natural Earth 110m sovereign country/territory record with exterior polygon rings.
#[derive(Debug, Clone, PartialEq)]
pub struct CountryRecord {
    /// 3-letter ISO-3166-1 alpha-3 code (falling back to Natural Earth `ADM0_A3` when `-99`,
    /// e.g. `"FRA"`, `"NOR"`, `"SOL"`, `"KOS"`, `"CYN"`).
    pub iso_a3: String,
    /// 2-letter ISO-3166-1 alpha-2 code (falling back to `ISO_A2_EH` when `-99`; empty when none).
    pub iso_a2: String,
    /// Canonical English short name from Natural Earth `NAME`.
    pub name: String,
    /// Exterior polygon rings in `(lon_deg, lat_deg)` coordinates.
    pub rings: Vec<Vec<(f64, f64)>>,
}

fn decode_countries(bytes: &[u8]) -> Vec<CountryRecord> {
    assert!(
        bytes.len() >= 8 && &bytes[0..4] == b"PGEO",
        "invalid packed Natural Earth countries header"
    );
    let version = bytes[4];
    assert_eq!(version, 1, "unsupported packed countries version {version}");
    let scale_inv = bytes[5] as f64;
    assert!(scale_inv > 0.0, "invalid coordinate scale");
    let count = u16::from_le_bytes([bytes[6], bytes[7]]) as usize;

    let mut offset = 8usize;
    let mut records = Vec::with_capacity(count);
    for _ in 0..count {
        let iso_a3 = std::str::from_utf8(&bytes[offset..offset + 3])
            .expect("valid ASCII iso_a3")
            .trim()
            .to_string();
        offset += 3;

        let iso_a2 = std::str::from_utf8(&bytes[offset..offset + 2])
            .expect("valid ASCII iso_a2")
            .trim()
            .to_string();
        offset += 2;

        let name_len = bytes[offset] as usize;
        offset += 1;
        let name = std::str::from_utf8(&bytes[offset..offset + name_len])
            .expect("valid UTF-8 country name")
            .to_string();
        offset += name_len;

        let ring_count = u16::from_le_bytes([bytes[offset], bytes[offset + 1]]) as usize;
        offset += 2;

        let mut rings = Vec::with_capacity(ring_count);
        for _ in 0..ring_count {
            let pt_count = u16::from_le_bytes([bytes[offset], bytes[offset + 1]]) as usize;
            offset += 2;
            let mut ring = Vec::with_capacity(pt_count);
            for _ in 0..pt_count {
                let qlon = i16::from_le_bytes([bytes[offset], bytes[offset + 1]]);
                let qlat = i16::from_le_bytes([bytes[offset + 2], bytes[offset + 3]]);
                offset += 4;
                ring.push((qlon as f64 / scale_inv, qlat as f64 / scale_inv));
            }
            rings.push(ring);
        }

        records.push(CountryRecord {
            iso_a3,
            iso_a2,
            name,
            rings,
        });
    }
    assert_eq!(
        offset,
        bytes.len(),
        "trailing bytes in packed countries buffer"
    );
    records
}

/// Returns all ~177 public-domain Natural Earth 110m country records.
pub fn world_countries() -> &'static [CountryRecord] {
    static COUNTRIES: OnceLock<Vec<CountryRecord>> = OnceLock::new();
    COUNTRIES.get_or_init(|| decode_countries(NE_110M_COUNTRIES_BYTES))
}

fn alias_to_iso_a3(normalized: &str) -> Option<&'static str> {
    match normalized {
        "uk" | "britain" | "great britain" | "united kingdom" => Some("GBR"),
        "us" | "usa" | "united states" | "united states of america" | "u.s." | "u.s.a." => {
            Some("USA")
        }
        "russia" | "russian federation" => Some("RUS"),
        "south korea" | "korea, south" | "republic of korea" | "korea, republic of" => Some("KOR"),
        "north korea" | "korea, north" | "dprk" | "democratic people's republic of korea" => {
            Some("PRK")
        }
        "netherlands" | "holland" | "the netherlands" => Some("NLD"),
        "czech republic" | "czechia" => Some("CZE"),
        "turkey" | "turkiye" | "türkiye" => Some("TUR"),
        "iran" | "islamic republic of iran" => Some("IRN"),
        "vietnam" | "viet nam" => Some("VNM"),
        "taiwan" | "chinese taipei" => Some("TWN"),
        "uae" | "u.a.e." | "united arab emirates" => Some("ARE"),
        "ivory coast" | "cote d'ivoire" | "côte d'ivoire" => Some("CIV"),
        "drc"
        | "dr congo"
        | "democratic republic of the congo"
        | "democratic republic of congo"
        | "congo-kinshasa" => Some("COD"),
        "republic of the congo" | "republic of congo" | "congo-brazzaville" => Some("COG"),
        "bolivia" | "plurinational state of bolivia" => Some("BOL"),
        "venezuela" | "bolivarian republic of venezuela" => Some("VEN"),
        "syria" | "syrian arab republic" => Some("SYR"),
        "tanzania" | "united republic of tanzania" => Some("TZA"),
        "laos" | "lao pdr" | "lao people's democratic republic" => Some("LAO"),
        "moldova" | "republic of moldova" => Some("MDA"),
        "bosnia" | "bosnia and herzegovina" => Some("BIH"),
        "central african republic" | "car" => Some("CAF"),
        "dominican republic" => Some("DOM"),
        "equatorial guinea" => Some("GNQ"),
        "eswatini" | "swaziland" => Some("SWZ"),
        "macedonia" | "north macedonia" => Some("MKD"),
        "myanmar" | "burma" => Some("MMR"),
        "palestine" | "state of palestine" => Some("PSE"),
        "south sudan" => Some("SSD"),
        "western sahara" => Some("ESH"),
        "northern cyprus" | "north cyprus" => Some("CYN"),
        "falkland islands" => Some("FLK"),
        "solomon islands" => Some("SLB"),
        "trinidad and tobago" => Some("TTO"),
        "brunei" | "brunei darussalam" => Some("BRN"),
        "timor-leste" | "east timor" => Some("TLS"),
        "bahamas" | "the bahamas" => Some("BHS"),
        "gambia" | "the gambia" => Some("GMB"),
        _ => None,
    }
}

/// Look up a bundled country by ISO-3166 alpha-3 code, alpha-2 code, canonical name,
/// or common English alias (case-insensitive).
pub fn find_country(query: &str) -> Option<&'static CountryRecord> {
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return None;
    }
    let countries = world_countries();

    // 1. Direct case-insensitive match on ISO-A3 or ISO-A2.
    if trimmed.len() == 3 && trimmed.is_ascii() {
        if let Some(rec) = countries
            .iter()
            .find(|c| c.iso_a3.eq_ignore_ascii_case(trimmed))
        {
            return Some(rec);
        }
    } else if trimmed.len() == 2 && trimmed.is_ascii() {
        if let Some(rec) = countries
            .iter()
            .find(|c| !c.iso_a2.is_empty() && c.iso_a2.eq_ignore_ascii_case(trimmed))
        {
            return Some(rec);
        }
    }

    // 2. Direct case-insensitive match on canonical Natural Earth NAME.
    let lower = trimmed.to_lowercase();
    if let Some(rec) = countries.iter().find(|c| c.name.to_lowercase() == lower) {
        return Some(rec);
    }

    // 3. Common alias lookup (collapsing internal whitespace).
    let normalized = lower.split_whitespace().collect::<Vec<_>>().join(" ");
    if let Some(target_iso3) = alias_to_iso_a3(&normalized) {
        return countries.iter().find(|c| c.iso_a3 == target_iso3);
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn world_countries_loads_all_natural_earth_records() {
        let countries = world_countries();
        assert!(
            countries.len() >= 170,
            "expected >= 170 bundled countries, got {}",
            countries.len()
        );
        for c in countries {
            assert_eq!(c.iso_a3.len(), 3, "invalid iso_a3 for {}", c.name);
            assert!(!c.name.is_empty(), "empty country name for {}", c.iso_a3);
            assert!(!c.rings.is_empty(), "no rings for {}", c.name);
            for ring in &c.rings {
                assert!(
                    ring.len() >= 3,
                    "degenerate ring ({} pts) in {}",
                    ring.len(),
                    c.name
                );
                for &(lon, lat) in ring {
                    assert!(
                        (-180.05..=180.05).contains(&lon) && (-90.05..=90.05).contains(&lat),
                        "out-of-range coordinate ({lon}, {lat}) in {}",
                        c.name
                    );
                }
            }
        }
    }

    #[test]
    fn find_country_resolves_iso_codes_names_and_aliases() {
        assert_eq!(find_country("USA").unwrap().iso_a3, "USA");
        assert_eq!(find_country("us").unwrap().iso_a3, "USA");
        assert_eq!(find_country("United States").unwrap().iso_a3, "USA");

        // Fallback ADM0_A3 / ISO_A2_EH countries where Natural Earth has ISO_A3 == "-99"
        let fra = find_country("FRA").unwrap();
        assert_eq!(fra.iso_a3, "FRA");
        assert_eq!(fra.iso_a2, "FR");
        assert_eq!(find_country("FR").unwrap().iso_a3, "FRA");
        assert_eq!(find_country("France").unwrap().iso_a3, "FRA");

        let nor = find_country("NOR").unwrap();
        assert_eq!(nor.iso_a3, "NOR");
        assert_eq!(nor.iso_a2, "NO");
        assert_eq!(find_country("no").unwrap().iso_a3, "NOR");

        assert_eq!(find_country("SOL").unwrap().name, "Somaliland");
        assert_eq!(find_country("KOS").unwrap().name, "Kosovo");

        // Common aliases
        assert_eq!(find_country("NLD").unwrap().iso_a3, "NLD");
        assert_eq!(find_country("Holland").unwrap().iso_a3, "NLD");
        assert_eq!(find_country("UK").unwrap().iso_a3, "GBR");
        assert_eq!(find_country("Britain").unwrap().iso_a3, "GBR");
        assert_eq!(find_country("United Kingdom").unwrap().iso_a3, "GBR");
        assert_eq!(find_country("Russia").unwrap().iso_a3, "RUS");
        assert_eq!(find_country("South Korea").unwrap().iso_a3, "KOR");
        assert_eq!(find_country("North Korea").unwrap().iso_a3, "PRK");
        assert_eq!(find_country("Czech Republic").unwrap().iso_a3, "CZE");
        assert_eq!(find_country("Czechia").unwrap().iso_a3, "CZE");
        assert_eq!(find_country("Turkiye").unwrap().iso_a3, "TUR");
        assert_eq!(find_country("Iran").unwrap().iso_a3, "IRN");
        assert_eq!(find_country("Vietnam").unwrap().iso_a3, "VNM");
        assert_eq!(find_country("Taiwan").unwrap().iso_a3, "TWN");
        assert_eq!(find_country("TW").unwrap().iso_a3, "TWN");
        assert_eq!(find_country("UAE").unwrap().iso_a3, "ARE");
        assert_eq!(find_country("Ivory Coast").unwrap().iso_a3, "CIV");
        assert_eq!(find_country("DRC").unwrap().iso_a3, "COD");
        assert_eq!(find_country("Bolivia").unwrap().iso_a3, "BOL");
        assert_eq!(find_country("Venezuela").unwrap().iso_a3, "VEN");
        assert_eq!(find_country("Syria").unwrap().iso_a3, "SYR");
        assert_eq!(find_country("Tanzania").unwrap().iso_a3, "TZA");
        assert_eq!(find_country("Laos").unwrap().iso_a3, "LAO");
        assert_eq!(find_country("Moldova").unwrap().iso_a3, "MDA");

        // Ensure no ISO-A2 collisions with CN (China) or SL (Sierra Leone)
        assert_eq!(find_country("CN").unwrap().iso_a3, "CHN");
        assert_eq!(find_country("SL").unwrap().iso_a3, "SLE");

        // Unknown / empty
        assert!(find_country("").is_none());
        assert!(find_country("   ").is_none());
        assert!(find_country("Atlantis").is_none());
    }
}
