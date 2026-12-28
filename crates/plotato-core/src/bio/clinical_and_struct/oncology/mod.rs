//! Oncology response plots: waterfall, swimmer, and OncoPrint layouts.

mod oncoprint;
mod swimmer;
mod waterfall;

pub use oncoprint::{
    AlterationKind, OncoPrintConfig, OncoPrintLayout, apply_oncoprint, sort_oncoprint_samples,
};
pub use swimmer::{
    SwimmerConfig, SwimmerEvent, SwimmerEventKind, SwimmerLayout, SwimmerPatient, apply_swimmer,
};
pub use waterfall::{
    RecistResponse, WaterfallConfig, WaterfallEntry, WaterfallLayout, apply_waterfall,
};
