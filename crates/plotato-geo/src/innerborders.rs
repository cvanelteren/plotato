//! Bundled simplified (~110m Natural Earth style) internal administrative borders
//! (US states, Canadian provinces/territories, and Australian states/territories)
//! in `(lon_deg, lat_deg)`.

// ============================================================================
// United States — Interior State Borders (Contiguous 48 States)
// ============================================================================

/// Washington – Oregon (Columbia River & 46°N)
const US_WA_OR: &[(f64, f64)] = &[
    (-124.06, 46.26),
    (-123.38, 46.18),
    (-122.90, 46.12),
    (-122.76, 45.65),
    (-121.94, 45.64),
    (-121.18, 45.63),
    (-119.80, 45.84),
    (-118.99, 46.00),
    (-116.92, 46.00),
];

/// Washington – Idaho (~117.04°W)
const US_WA_ID: &[(f64, f64)] = &[
    (-117.04, 49.00),
    (-117.04, 46.42),
    (-117.03, 46.00),
    (-116.92, 46.00),
];

/// Oregon – Idaho (Snake River & ~117.03°W)
const US_OR_ID: &[(f64, f64)] = &[
    (-116.92, 46.00),
    (-116.47, 45.62),
    (-116.84, 45.10),
    (-117.24, 44.28),
    (-116.97, 43.82),
    (-117.03, 43.30),
    (-117.03, 42.00),
];

/// Oregon – California & Nevada (42°N)
const US_OR_CA_NV: &[(f64, f64)] = &[(-124.21, 42.00), (-120.00, 42.00), (-117.03, 42.00)];

/// California – Nevada (120°W then diagonal SE to Colorado River)
const US_CA_NV: &[(f64, f64)] = &[
    (-120.00, 42.00),
    (-120.00, 39.00),
    (-117.50, 37.18),
    (-114.63, 35.00),
];

/// California – Arizona (Colorado River)
const US_CA_AZ: &[(f64, f64)] = &[
    (-114.63, 35.00),
    (-114.13, 34.25),
    (-114.62, 33.40),
    (-114.47, 32.85),
    (-114.72, 32.72),
];

/// Idaho – Nevada & Utah (42°N)
const US_ID_NV_UT: &[(f64, f64)] = &[(-117.03, 42.00), (-114.04, 42.00), (-111.05, 42.00)];

/// Idaho – Montana (Bitterroot & Continental Divide)
const US_ID_MT: &[(f64, f64)] = &[
    (-116.05, 49.00),
    (-116.05, 48.00),
    (-115.65, 47.45),
    (-114.55, 46.65),
    (-113.82, 45.55),
    (-113.45, 44.80),
    (-112.22, 44.56),
    (-111.05, 44.48),
];

/// Idaho – Wyoming (111.05°W)
const US_ID_WY: &[(f64, f64)] = &[(-111.05, 44.48), (-111.05, 42.00)];

/// Nevada – Utah (114.04°W) & Nevada – Arizona (114.04°W / Colorado River)
const US_NV_UT_AZ: &[(f64, f64)] = &[
    (-114.04, 42.00),
    (-114.04, 37.00),
    (-114.05, 36.19),
    (-114.73, 36.02),
    (-114.63, 35.00),
];

/// Utah – Wyoming (41°N & 111.05°W)
const US_UT_WY: &[(f64, f64)] = &[(-111.05, 42.00), (-111.05, 41.00), (-109.05, 41.00)];

/// Utah – Colorado (109.05°W) & Arizona – New Mexico (109.05°W)
const US_UT_CO_AZ_NM: &[(f64, f64)] = &[(-109.05, 41.00), (-109.05, 37.00), (-109.05, 31.33)];

/// Utah – Arizona & Colorado – New Mexico (37°N, passing through Four Corners)
const US_UT_AZ_CO_NM: &[(f64, f64)] = &[(-114.04, 37.00), (-109.05, 37.00), (-103.00, 37.00)];

/// Montana – Wyoming (45°N)
const US_MT_WY: &[(f64, f64)] = &[(-111.05, 45.00), (-104.05, 45.00)];

/// Montana – North Dakota & South Dakota (104.05°W)
const US_MT_ND_SD: &[(f64, f64)] = &[(-104.05, 49.00), (-104.05, 45.94), (-104.05, 45.00)];

/// Wyoming – South Dakota & Nebraska (104.05°W)
const US_WY_SD_NE: &[(f64, f64)] = &[(-104.05, 45.00), (-104.05, 43.00), (-104.05, 41.00)];

/// Wyoming – Colorado & Nebraska – Colorado (41°N, 102.05°W, 40°N)
const US_WY_NE_CO: &[(f64, f64)] = &[
    (-109.05, 41.00),
    (-104.05, 41.00),
    (-102.05, 41.00),
    (-102.05, 40.00),
    (-95.31, 40.00),
];

/// Colorado – Kansas & Oklahoma Panhandle (102.05°W)
const US_CO_KS_OK: &[(f64, f64)] = &[(-102.05, 40.00), (-102.05, 37.00)];

/// New Mexico – Oklahoma & Texas (103.00°W, 32°N, Rio Grande)
const US_NM_OK_TX: &[(f64, f64)] = &[
    (-103.00, 37.00),
    (-103.00, 36.50),
    (-103.05, 32.00),
    (-106.62, 32.00),
    (-106.53, 31.78),
];

/// Oklahoma Panhandle – Texas (36.5°N & 100°W)
const US_OK_TX_PANHANDLE: &[(f64, f64)] = &[(-103.00, 36.50), (-100.00, 36.50), (-100.00, 34.56)];

/// Oklahoma – Texas (Red River)
const US_OK_TX_RED_RIVER: &[(f64, f64)] = &[
    (-100.00, 34.56),
    (-99.18, 34.22),
    (-98.08, 34.14),
    (-97.14, 33.74),
    (-96.40, 33.83),
    (-95.30, 33.88),
    (-94.49, 33.64),
];

/// North Dakota – South Dakota (45.94°N)
const US_ND_SD: &[(f64, f64)] = &[(-104.05, 45.94), (-96.56, 45.94)];

/// South Dakota – Nebraska (43°N & Missouri River)
const US_SD_NE: &[(f64, f64)] = &[
    (-104.05, 43.00),
    (-98.48, 43.00),
    (-97.42, 42.85),
    (-96.48, 42.49),
];

/// Kansas – Oklahoma (37°N)
const US_KS_OK: &[(f64, f64)] = &[(-102.05, 37.00), (-94.62, 37.00)];

/// North Dakota & South Dakota – Minnesota (Red River of the North & Big Stone Lake)
const US_ND_SD_MN: &[(f64, f64)] = &[
    (-97.23, 49.00),
    (-97.13, 47.92),
    (-96.79, 46.88),
    (-96.56, 45.94),
    (-96.45, 45.30),
    (-96.45, 43.50),
];

/// South Dakota & Nebraska – Iowa (Big Sioux & Missouri Rivers)
const US_SD_NE_IA: &[(f64, f64)] = &[
    (-96.45, 43.50),
    (-96.48, 42.49),
    (-96.08, 41.80),
    (-95.92, 41.25),
    (-95.77, 40.58),
];

/// Nebraska & Kansas – Missouri (Missouri River & 94.62°W)
const US_NE_KS_MO: &[(f64, f64)] = &[
    (-95.77, 40.58),
    (-95.31, 40.00),
    (-94.88, 39.75),
    (-94.61, 39.12),
    (-94.62, 37.00),
];

/// Oklahoma – Arkansas (94.43°W)
const US_OK_AR: &[(f64, f64)] = &[(-94.62, 37.00), (-94.43, 35.39), (-94.49, 33.64)];

/// Texas – Arkansas & Louisiana (94.04°W & Sabine River)
const US_TX_AR_LA: &[(f64, f64)] = &[
    (-94.49, 33.64),
    (-94.04, 33.55),
    (-94.04, 33.02),
    (-94.04, 32.00),
    (-93.82, 31.48),
    (-93.53, 31.02),
    (-93.72, 30.10),
    (-93.86, 29.68),
];

/// Minnesota – Iowa (43.5°N)
const US_MN_IA: &[(f64, f64)] = &[(-96.45, 43.50), (-91.22, 43.50)];

/// Iowa – Missouri (40.58°N)
const US_IA_MO: &[(f64, f64)] = &[(-95.77, 40.58), (-91.73, 40.61), (-91.42, 40.38)];

/// Missouri – Arkansas (36.5°N & Bootheel)
const US_MO_AR: &[(f64, f64)] = &[
    (-94.62, 36.50),
    (-90.15, 36.50),
    (-90.38, 36.00),
    (-89.70, 36.00),
];

/// Arkansas – Louisiana (33°N)
const US_AR_LA: &[(f64, f64)] = &[(-94.04, 33.02), (-91.17, 33.00)];

/// Minnesota – Wisconsin (St. Croix & Mississippi Rivers)
const US_MN_WI: &[(f64, f64)] = &[
    (-92.09, 46.75),
    (-92.29, 46.02),
    (-92.78, 45.40),
    (-92.80, 44.75),
    (-91.90, 44.20),
    (-91.22, 43.50),
];

/// Iowa & Missouri – Wisconsin & Illinois (Mississippi River)
const US_IA_MO_WI_IL: &[(f64, f64)] = &[
    (-91.22, 43.50),
    (-90.64, 42.51),
    (-90.17, 41.80),
    (-91.05, 41.15),
    (-91.42, 40.38),
    (-91.18, 39.42),
    (-90.18, 38.63),
    (-89.51, 37.30),
    (-89.13, 36.98),
];

/// Missouri, Arkansas & Louisiana – Kentucky, Tennessee & Mississippi (Mississippi River)
const US_MISSISSIPPI_SOUTH: &[(f64, f64)] = &[
    (-89.13, 36.98),
    (-89.54, 36.50),
    (-89.70, 36.00),
    (-90.06, 35.15),
    (-90.63, 34.48),
    (-91.17, 33.00),
    (-90.89, 32.35),
    (-91.42, 31.56),
    (-91.64, 31.00),
];

/// Louisiana – Mississippi (31°N & Pearl River)
const US_LA_MS: &[(f64, f64)] = &[(-91.64, 31.00), (-89.74, 31.00), (-89.62, 30.18)];

/// Wisconsin – Illinois (42.5°N)
const US_WI_IL: &[(f64, f64)] = &[(-90.64, 42.51), (-87.80, 42.50)];

/// Wisconsin – Michigan Upper Peninsula
const US_WI_MI: &[(f64, f64)] = &[
    (-90.42, 46.57),
    (-89.20, 46.15),
    (-88.12, 45.80),
    (-87.60, 45.10),
];

/// Illinois – Indiana (87.53°W & Wabash River)
const US_IL_IN: &[(f64, f64)] = &[
    (-87.53, 41.76),
    (-87.53, 39.35),
    (-87.64, 38.70),
    (-88.03, 37.80),
];

/// Indiana – Michigan (41.76°N) & Ohio – Michigan (41.70°N)
const US_IN_OH_MI: &[(f64, f64)] = &[(-86.82, 41.76), (-84.81, 41.76), (-83.45, 41.73)];

/// Indiana – Ohio (84.81°W)
const US_IN_OH: &[(f64, f64)] = &[(-84.81, 41.76), (-84.82, 39.11)];

/// Illinois, Indiana & Ohio – Kentucky & West Virginia (Ohio River)
const US_OHIO_RIVER: &[(f64, f64)] = &[
    (-89.13, 36.98),
    (-88.03, 37.80),
    (-87.11, 37.78),
    (-85.76, 38.25),
    (-84.82, 39.11),
    (-84.51, 39.10),
    (-83.00, 38.73),
    (-82.59, 38.42),
    (-81.55, 39.27),
    (-80.72, 40.06),
    (-80.52, 40.64),
];

/// Kentucky – Tennessee (36.5°N)
const US_KY_TN: &[(f64, f64)] = &[
    (-89.54, 36.50),
    (-88.07, 36.50),
    (-88.05, 36.68),
    (-83.67, 36.60),
];

/// Kentucky – Virginia & West Virginia (Big Sandy & Cumberland)
const US_KY_WV_VA: &[(f64, f64)] = &[
    (-82.59, 38.42),
    (-82.34, 37.82),
    (-81.97, 37.54),
    (-82.87, 36.89),
    (-83.67, 36.60),
];

/// Tennessee – Mississippi, Alabama & Georgia (35°N)
const US_TN_MS_AL_GA: &[(f64, f64)] = &[
    (-90.26, 35.00),
    (-88.20, 35.00),
    (-85.61, 35.00),
    (-84.32, 35.00),
];

/// Tennessee – North Carolina (Appalachian / Blue Ridge crest)
const US_TN_NC: &[(f64, f64)] = &[
    (-84.32, 35.00),
    (-83.93, 35.46),
    (-83.25, 35.72),
    (-82.42, 36.02),
    (-81.68, 36.59),
];

/// Mississippi – Alabama
const US_MS_AL: &[(f64, f64)] = &[
    (-88.20, 35.00),
    (-88.14, 34.00),
    (-88.47, 31.89),
    (-88.40, 30.38),
];

/// Alabama – Georgia (Chattahoochee River)
const US_AL_GA: &[(f64, f64)] = &[
    (-85.61, 35.00),
    (-85.18, 32.87),
    (-84.99, 32.46),
    (-85.10, 31.62),
    (-84.86, 31.00),
];

/// Alabama & Georgia – Florida (31°N, Perdido River & St. Marys River)
const US_AL_GA_FL: &[(f64, f64)] = &[
    (-87.52, 30.28),
    (-87.60, 31.00),
    (-84.86, 31.00),
    (-84.86, 30.71),
    (-82.22, 30.57),
    (-82.05, 30.82),
    (-81.46, 30.71),
];

/// Georgia – South Carolina (Savannah River)
const US_GA_SC: &[(f64, f64)] = &[
    (-83.11, 35.00),
    (-82.78, 34.48),
    (-82.00, 33.48),
    (-81.42, 32.85),
    (-80.88, 32.04),
];

/// North Carolina – South Carolina
const US_NC_SC: &[(f64, f64)] = &[
    (-83.11, 35.00),
    (-82.28, 35.20),
    (-81.04, 35.15),
    (-80.78, 34.82),
    (-79.68, 34.80),
    (-78.55, 33.86),
];

/// Virginia – North Carolina (36.55°N)
const US_VA_NC: &[(f64, f64)] = &[(-81.68, 36.59), (-75.86, 36.55)];

/// West Virginia – Virginia (Allegheny Front)
const US_WV_VA: &[(f64, f64)] = &[
    (-81.97, 37.54),
    (-81.22, 37.24),
    (-80.47, 37.42),
    (-79.96, 38.05),
    (-79.18, 38.75),
    (-78.35, 39.15),
    (-77.72, 39.32),
];

/// West Virginia – Maryland & Pennsylvania
const US_WV_MD_PA: &[(f64, f64)] = &[
    (-80.52, 40.64),
    (-80.52, 39.72),
    (-79.48, 39.72),
    (-79.48, 39.20),
    (-78.75, 39.65),
    (-77.72, 39.32),
];

/// Virginia – Maryland (Potomac River)
const US_VA_MD: &[(f64, f64)] = &[
    (-77.72, 39.32),
    (-77.04, 38.89),
    (-77.22, 38.40),
    (-76.35, 38.00),
];

/// Ohio – Pennsylvania (80.52°W)
const US_OH_PA: &[(f64, f64)] = &[(-80.52, 41.98), (-80.52, 40.64)];

/// Pennsylvania – Maryland & Delaware (Mason-Dixon Line ~39.72°N)
const US_PA_MD_DE: &[(f64, f64)] = &[(-79.48, 39.72), (-75.79, 39.72), (-75.46, 39.82)];

/// Maryland – Delaware (75.79°W & 38.45°N)
const US_MD_DE: &[(f64, f64)] = &[(-75.79, 39.72), (-75.70, 38.45), (-75.05, 38.45)];

/// Pennsylvania – New Jersey (Delaware River)
const US_PA_NJ: &[(f64, f64)] = &[
    (-75.46, 39.82),
    (-74.77, 40.22),
    (-75.18, 40.69),
    (-74.70, 41.36),
];

/// Pennsylvania – New York (42°N)
const US_PA_NY: &[(f64, f64)] = &[
    (-79.76, 42.26),
    (-79.76, 42.00),
    (-75.36, 42.00),
    (-74.70, 41.36),
];

/// New York – New Jersey
const US_NY_NJ: &[(f64, f64)] = &[(-74.70, 41.36), (-73.90, 41.00)];

/// New York – Vermont, Massachusetts & Connecticut
const US_NY_NEW_ENGLAND: &[(f64, f64)] = &[
    (-73.34, 45.01),
    (-73.35, 43.60),
    (-73.26, 42.75),
    (-73.49, 42.05),
    (-73.55, 41.29),
    (-73.66, 41.00),
];

/// Vermont – New Hampshire (Connecticut River)
const US_VT_NH: &[(f64, f64)] = &[
    (-71.50, 45.01),
    (-72.05, 44.15),
    (-72.32, 43.65),
    (-72.55, 42.73),
];

/// New Hampshire – Maine
const US_NH_ME: &[(f64, f64)] = &[
    (-71.08, 45.30),
    (-71.01, 44.00),
    (-70.95, 43.35),
    (-70.71, 43.07),
];

/// Massachusetts – Vermont & New Hampshire (42.73°N)
const US_MA_VT_NH: &[(f64, f64)] = &[
    (-73.26, 42.75),
    (-72.55, 42.73),
    (-71.25, 42.73),
    (-70.82, 42.88),
];

/// Massachusetts – Connecticut & Rhode Island (42.03°N)
const US_MA_CT_RI: &[(f64, f64)] = &[
    (-73.49, 42.05),
    (-71.80, 42.02),
    (-71.38, 42.02),
    (-71.12, 41.50),
];

/// Connecticut – Rhode Island (71.80°W)
const US_CT_RI: &[(f64, f64)] = &[(-71.80, 42.02), (-71.86, 41.32)];

// ============================================================================
// Canada — Province & Territory Borders
// ============================================================================

/// Yukon – Northwest Territories (Mackenzie Mountains)
const CA_YT_NT: &[(f64, f64)] = &[
    (-136.45, 68.90),
    (-136.00, 67.00),
    (-133.20, 65.50),
    (-130.50, 64.20),
    (-128.40, 63.00),
    (-125.75, 61.50),
    (-123.81, 60.00),
];

/// 60°N Border: Yukon/BC, NWT/BC, NWT/AB, NWT/SK, Nunavut/MB
const CA_60N_BORDER: &[(f64, f64)] = &[
    (-139.06, 60.00),
    (-123.81, 60.00),
    (-120.00, 60.00),
    (-110.00, 60.00),
    (-102.00, 60.00),
    (-94.82, 60.00),
];

/// Northwest Territories – Nunavut (mainland boundary)
const CA_NT_NU: &[(f64, f64)] = &[
    (-102.00, 60.00),
    (-102.00, 61.60),
    (-105.00, 63.50),
    (-110.00, 65.00),
    (-114.00, 67.20),
    (-116.80, 68.80),
    (-120.00, 69.50),
];

/// British Columbia – Alberta (120°W then Continental Divide)
const CA_BC_AB: &[(f64, f64)] = &[
    (-120.00, 60.00),
    (-120.00, 54.00),
    (-118.45, 52.85),
    (-116.95, 51.75),
    (-115.60, 50.85),
    (-114.68, 49.88),
    (-114.07, 49.00),
];

/// Alberta – Saskatchewan (110°W)
const CA_AB_SK: &[(f64, f64)] = &[(-110.00, 60.00), (-110.00, 49.00)];

/// Saskatchewan – Manitoba (~102°W to ~101.36°W)
const CA_SK_MB: &[(f64, f64)] = &[
    (-102.00, 60.00),
    (-102.00, 55.70),
    (-101.70, 53.50),
    (-101.36, 49.00),
];

/// Manitoba – Ontario
const CA_MB_ON: &[(f64, f64)] = &[
    (-89.00, 56.85),
    (-92.20, 54.80),
    (-95.15, 52.82),
    (-95.15, 49.00),
];

/// Ontario – Quebec (James Bay, Lake Timiskaming & Ottawa River)
const CA_ON_QC: &[(f64, f64)] = &[
    (-79.52, 51.45),
    (-79.52, 47.55),
    (-78.90, 46.70),
    (-77.20, 46.00),
    (-75.70, 45.42),
    (-74.35, 45.01),
];

/// Quebec – Newfoundland and Labrador
const CA_QC_NL: &[(f64, f64)] = &[
    (-64.60, 60.30),
    (-64.00, 58.00),
    (-65.40, 55.20),
    (-66.90, 54.50),
    (-65.80, 53.00),
    (-67.10, 52.00),
    (-57.10, 52.00),
    (-57.10, 51.42),
];

/// Quebec – New Brunswick
const CA_QC_NB: &[(f64, f64)] = &[
    (-69.00, 47.42),
    (-68.25, 47.80),
    (-66.65, 48.00),
    (-66.35, 48.07),
];

/// New Brunswick – Nova Scotia (Isthmus of Chignecto)
const CA_NB_NS: &[(f64, f64)] = &[(-64.25, 45.88), (-63.92, 46.02)];

// ============================================================================
// Australia — State & Territory Borders
// ============================================================================

/// Western Australia – Northern Territory & South Australia (129°E)
const AU_WA_NT_SA: &[(f64, f64)] = &[(129.00, -14.88), (129.00, -26.00), (129.00, -31.69)];

/// Northern Territory – South Australia (26°S)
const AU_NT_SA: &[(f64, f64)] = &[(129.00, -26.00), (138.00, -26.00)];

/// Northern Territory – Queensland (138°E)
const AU_NT_QLD: &[(f64, f64)] = &[(138.00, -16.82), (138.00, -26.00)];

/// South Australia – Queensland (26°S & 141°E)
const AU_SA_QLD: &[(f64, f64)] = &[(138.00, -26.00), (141.00, -26.00), (141.00, -29.00)];

/// South Australia – New South Wales & Victoria (141°E / 140.96°E)
const AU_SA_NSW_VIC: &[(f64, f64)] = &[
    (141.00, -29.00),
    (141.00, -34.02),
    (140.96, -34.02),
    (140.96, -38.06),
];

/// Queensland – New South Wales (29°S & Macintyre / McPherson Range)
const AU_QLD_NSW: &[(f64, f64)] = &[
    (141.00, -29.00),
    (149.00, -29.00),
    (150.55, -28.62),
    (152.00, -28.88),
    (153.55, -28.16),
];

/// New South Wales – Victoria (Murray River & Cape Howe)
const AU_NSW_VIC: &[(f64, f64)] = &[
    (140.96, -34.02),
    (142.16, -34.18),
    (143.55, -35.34),
    (145.65, -35.80),
    (146.92, -36.08),
    (148.13, -36.80),
    (149.98, -37.50),
];

/// Australian Capital Territory (Canberra enclave inside NSW)
const AU_ACT: &[(f64, f64)] = &[
    (148.95, -35.12),
    (149.39, -35.32),
    (149.18, -35.92),
    (148.76, -35.65),
    (148.95, -35.12),
];

const WORLD_INNERBORDERS: &[&[(f64, f64)]] = &[
    // United States (46 shared interior state border polylines)
    US_WA_OR,
    US_WA_ID,
    US_OR_ID,
    US_OR_CA_NV,
    US_CA_NV,
    US_CA_AZ,
    US_ID_NV_UT,
    US_ID_MT,
    US_ID_WY,
    US_NV_UT_AZ,
    US_UT_WY,
    US_UT_CO_AZ_NM,
    US_UT_AZ_CO_NM,
    US_MT_WY,
    US_MT_ND_SD,
    US_WY_SD_NE,
    US_WY_NE_CO,
    US_CO_KS_OK,
    US_NM_OK_TX,
    US_OK_TX_PANHANDLE,
    US_OK_TX_RED_RIVER,
    US_ND_SD,
    US_SD_NE,
    US_KS_OK,
    US_ND_SD_MN,
    US_SD_NE_IA,
    US_NE_KS_MO,
    US_OK_AR,
    US_TX_AR_LA,
    US_MN_IA,
    US_IA_MO,
    US_MO_AR,
    US_AR_LA,
    US_MN_WI,
    US_IA_MO_WI_IL,
    US_MISSISSIPPI_SOUTH,
    US_LA_MS,
    US_WI_IL,
    US_WI_MI,
    US_IL_IN,
    US_IN_OH_MI,
    US_IN_OH,
    US_OHIO_RIVER,
    US_KY_TN,
    US_KY_WV_VA,
    US_TN_MS_AL_GA,
    US_TN_NC,
    US_MS_AL,
    US_AL_GA,
    US_AL_GA_FL,
    US_GA_SC,
    US_NC_SC,
    US_VA_NC,
    US_WV_VA,
    US_WV_MD_PA,
    US_VA_MD,
    US_OH_PA,
    US_PA_MD_DE,
    US_MD_DE,
    US_PA_NJ,
    US_PA_NY,
    US_NY_NJ,
    US_NY_NEW_ENGLAND,
    US_VT_NH,
    US_NH_ME,
    US_MA_VT_NH,
    US_MA_CT_RI,
    US_CT_RI,
    // Canada (11 province/territory border polylines)
    CA_YT_NT,
    CA_60N_BORDER,
    CA_NT_NU,
    CA_BC_AB,
    CA_AB_SK,
    CA_SK_MB,
    CA_MB_ON,
    CA_ON_QC,
    CA_QC_NL,
    CA_QC_NB,
    CA_NB_NS,
    // Australia (8 state/territory border polylines)
    AU_WA_NT_SA,
    AU_NT_SA,
    AU_NT_QLD,
    AU_SA_QLD,
    AU_SA_NSW_VIC,
    AU_QLD_NSW,
    AU_NSW_VIC,
    AU_ACT,
];

/// Returns bundled internal administrative borders (US states, Canadian provinces/territories,
/// and Australian states/territories) as `(lon_deg, lat_deg)` polylines.
pub fn world_innerborders() -> &'static [&'static [(f64, f64)]] {
    WORLD_INNERBORDERS
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::projections::{GeoProjection, project_polyline_lonlat, projection_bounds};

    #[test]
    fn world_innerborders_coordinates_are_valid_and_cover_us_ca_au() {
        let borders = world_innerborders();
        assert!(
            borders.len() >= 80,
            "expected >= 80 innerborder polylines, got {}",
            borders.len()
        );

        let mut has_us = false;
        let mut has_ca = false;
        let mut has_au = false;

        for (i, line) in borders.iter().enumerate() {
            assert!(line.len() >= 2, "innerborder {i} has fewer than 2 points");
            for &(lon, lat) in *line {
                assert!(
                    lon.is_finite() && lat.is_finite(),
                    "non-finite coord in innerborder {i}"
                );
                assert!(
                    (-180.0..=180.0).contains(&lon) && (-90.0..=90.0).contains(&lat),
                    "out-of-range coord ({lon}, {lat}) in innerborder {i}"
                );
                if (-125.0..=-66.0).contains(&lon) && (24.0..=49.5).contains(&lat) {
                    has_us = true;
                }
                if (-140.0..=-55.0).contains(&lon) && (49.5..=70.0).contains(&lat) {
                    has_ca = true;
                }
                if (112.0..=155.0).contains(&lon) && (-44.0..=-10.0).contains(&lat) {
                    has_au = true;
                }
            }
        }
        assert!(has_us, "missing US state borders");
        assert!(has_ca, "missing Canadian province/territory borders");
        assert!(has_au, "missing Australian state/territory borders");
    }

    #[test]
    fn world_innerborders_project_cleanly_across_projections() {
        let projs = [
            GeoProjection::PlateCarree,
            GeoProjection::Robinson,
            GeoProjection::LambertConformal {
                center_lon: -96.0,
                center_lat: 39.0,
                std_parallels: (33.0, 45.0),
            },
            GeoProjection::InterruptedGoodeHomolosine { center_lon: 0.0 },
            GeoProjection::NearsidePerspective {
                center_lon: -95.0,
                center_lat: 40.0,
                satellite_height: 35_785_831.0,
            },
        ];
        for proj in projs {
            let (xmin, xmax, ymin, ymax) = projection_bounds(proj);
            let mut total_segs = 0usize;
            for line in world_innerborders() {
                for seg in project_polyline_lonlat(line, proj) {
                    assert!(seg.len() >= 2);
                    total_segs += 1;
                    for p in seg {
                        assert!(p[0].is_finite() && p[1].is_finite());
                        assert!(
                            p[0] >= xmin - 1e-6
                                && p[0] <= xmax + 1e-6
                                && p[1] >= ymin - 1e-6
                                && p[1] <= ymax + 1e-6,
                            "projected innerborder out of bounds for {proj:?}: {p:?}"
                        );
                    }
                }
            }
            assert!(total_segs > 0, "no projected segments for {proj:?}");
        }
    }
}
