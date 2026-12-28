#[cfg(not(target_arch = "wasm32"))]
use std::sync::Mutex;

#[cfg(not(target_arch = "wasm32"))]
const PARALLEL_THRESHOLD: usize = 100_000;
#[cfg(not(target_arch = "wasm32"))]
const MAX_CACHED_U32_SLAB: usize = 6_000_000;
#[cfg(not(target_arch = "wasm32"))]
const MAX_CACHED_ACC_SLAB: usize = 2_000_000;
#[cfg(not(target_arch = "wasm32"))]
const MAX_CACHED_STD_SLAB: usize = 1_500_000;

#[cfg(not(target_arch = "wasm32"))]
static COUNT_SLAB_CACHE: Mutex<Vec<u32>> = Mutex::new(Vec::new());
#[cfg(not(target_arch = "wasm32"))]
static ACC_SLAB_CACHE: Mutex<Vec<CellAcc>> = Mutex::new(Vec::new());
#[cfg(not(target_arch = "wasm32"))]
static STD_SLAB_CACHE: Mutex<Vec<StdCell>> = Mutex::new(Vec::new());

#[cfg(not(target_arch = "wasm32"))]
fn take_slab<T: Copy>(cache: &Mutex<Vec<T>>, len: usize, fill: T) -> Vec<T> {
    let mut buf = cache
        .try_lock()
        .map(|mut g| std::mem::take(&mut *g))
        .unwrap_or_default();
    if buf.len() < len {
        buf.resize(len, fill);
    } else {
        buf.truncate(len);
    }
    buf
}

#[cfg(not(target_arch = "wasm32"))]
fn return_slab<T>(cache: &Mutex<Vec<T>>, buf: Vec<T>, max_cap: usize) {
    if buf.capacity() <= max_cap
        && let Ok(mut g) = cache.try_lock()
    {
        *g = buf;
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) fn worker_count(n: usize) -> usize {
    if n < PARALLEL_THRESHOLD {
        return 1;
    }
    let hw = std::thread::available_parallelism().map_or(1, |p| p.get());
    let cap = if n >= 500_000 { 6 } else { 4 };
    hw.min(cap).max(1)
}

#[cfg(target_arch = "wasm32")]
pub(super) fn worker_count(_n: usize) -> usize {
    1
}

#[derive(Clone, Copy)]
pub(super) struct LinearGridParams {
    pub(super) nx: usize,
    pub(super) n_cells: usize,
    pub(super) nx_max: usize,
    pub(super) ny_max: usize,
    pub(super) tx0: f64,
    pub(super) tx1: f64,
    pub(super) ty0: f64,
    pub(super) ty1: f64,
    pub(super) inv_dx: f64,
    pub(super) inv_dy: f64,
}

impl LinearGridParams {
    #[inline]
    pub(super) fn map(&self, xi: f64, yi: f64) -> Option<usize> {
        if xi >= self.tx0 && xi <= self.tx1 && yi >= self.ty0 && yi <= self.ty1 {
            let col = (((xi - self.tx0) * self.inv_dx) as usize).min(self.nx_max);
            let iy = (((yi - self.ty0) * self.inv_dy) as usize).min(self.ny_max);
            Some((self.ny_max - iy) * self.nx + col)
        } else {
            None
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy)]
struct CellAcc {
    val: f64,
    count: u32,
}

#[derive(Clone, Copy)]
struct StdCell {
    mean: f64,
    m2: f64,
    count: u64,
}

fn scan_linear_bounds_chunk(
    x: &[f64],
    y: &[f64],
    vals: Option<&[f64]>,
) -> (f64, f64, f64, f64, bool) {
    let mut xmin = f64::INFINITY;
    let mut xmax = f64::NEG_INFINITY;
    let mut ymin = f64::INFINITY;
    let mut ymax = f64::NEG_INFINITY;
    let mut any_valid = false;

    if let Some(vs) = vals {
        for ((&xi, &yi), &vi) in x.iter().zip(y.iter()).zip(vs.iter()) {
            if xi.is_finite() && yi.is_finite() && vi.is_finite() {
                if xi < xmin {
                    xmin = xi;
                }
                if xi > xmax {
                    xmax = xi;
                }
                if yi < ymin {
                    ymin = yi;
                }
                if yi > ymax {
                    ymax = yi;
                }
                any_valid = true;
            }
        }
    } else {
        for (&xi, &yi) in x.iter().zip(y.iter()) {
            if xi.is_finite() && yi.is_finite() {
                if xi < xmin {
                    xmin = xi;
                }
                if xi > xmax {
                    xmax = xi;
                }
                if yi < ymin {
                    ymin = yi;
                }
                if yi > ymax {
                    ymax = yi;
                }
                any_valid = true;
            }
        }
    }

    (xmin, xmax, ymin, ymax, any_valid)
}

pub(super) fn scan_linear_bounds(
    x: &[f64],
    y: &[f64],
    values: Option<&[f64]>,
    require_finite_values: bool,
) -> (f64, f64, f64, f64, bool) {
    let vals = if require_finite_values {
        Some(values.unwrap_or(&[]))
    } else {
        None
    };
    let n = x.len();
    let n_threads = worker_count(n);
    if n_threads <= 1 {
        return scan_linear_bounds_chunk(x, y, vals);
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        let chunk = n.div_ceil(n_threads);
        let mut partials = vec![
            (
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::INFINITY,
                f64::NEG_INFINITY,
                false
            );
            n_threads
        ];
        std::thread::scope(|scope| {
            for (tid, slot) in partials.iter_mut().enumerate() {
                let start = tid * chunk;
                if start >= n {
                    break;
                }
                let end = (start + chunk).min(n);
                let xc = &x[start..end];
                let yc = &y[start..end];
                let vc = vals.map(|v| &v[start.min(v.len())..end.min(v.len())]);
                scope.spawn(move || {
                    *slot = scan_linear_bounds_chunk(xc, yc, vc);
                });
            }
        });
        let mut xmin = f64::INFINITY;
        let mut xmax = f64::NEG_INFINITY;
        let mut ymin = f64::INFINITY;
        let mut ymax = f64::NEG_INFINITY;
        let mut any_valid = false;
        for (lx0, lx1, ly0, ly1, ok) in partials {
            if ok {
                if lx0 < xmin {
                    xmin = lx0;
                }
                if lx1 > xmax {
                    xmax = lx1;
                }
                if ly0 < ymin {
                    ymin = ly0;
                }
                if ly1 > ymax {
                    ymax = ly1;
                }
                any_valid = true;
            }
        }
        (xmin, xmax, ymin, ymax, any_valid)
    }

    #[cfg(target_arch = "wasm32")]
    {
        scan_linear_bounds_chunk(x, y, vals)
    }
}

pub(super) fn bin_linear_count_or_any(
    x: &[f64],
    y: &[f64],
    p: LinearGridParams,
    is_any: bool,
) -> (Vec<f64>, Vec<u64>, u64) {
    let n = x.len();
    let n_threads = if n <= u32::MAX as usize {
        worker_count(n)
    } else {
        1
    };
    let mut counts = vec![0u64; p.n_cells];

    if n_threads <= 1 {
        let mut total = 0u64;
        if n <= u32::MAX as usize && n >= 16_384 {
            let mut local = vec![0u32; p.n_cells];
            for (&xi, &yi) in x.iter().zip(y.iter()) {
                if let Some(idx) = p.map(xi, yi) {
                    local[idx] += 1;
                    total += 1;
                }
            }
            for (dst, &src) in counts.iter_mut().zip(local.iter()) {
                *dst = src as u64;
            }
        } else {
            for (&xi, &yi) in x.iter().zip(y.iter()) {
                if let Some(idx) = p.map(xi, yi) {
                    counts[idx] += 1;
                    total += 1;
                }
            }
        }
        let values = counts
            .iter()
            .map(|&c| {
                if c > 0 {
                    if is_any { 1.0 } else { c as f64 }
                } else {
                    f64::NAN
                }
            })
            .collect();
        return (values, counts, total);
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        let chunk = n.div_ceil(n_threads);
        let mut slabs = take_slab(&COUNT_SLAB_CACHE, n_threads * p.n_cells, 0u32);
        let mut totals = vec![0u64; n_threads];
        std::thread::scope(|scope| {
            for (tid, (slab, tot_slot)) in slabs
                .chunks_exact_mut(p.n_cells)
                .zip(totals.iter_mut())
                .enumerate()
            {
                let start = tid * chunk;
                let end = (start + chunk).min(n);
                let xc = if start < n { &x[start..end] } else { &[] };
                let yc = if start < n { &y[start..end] } else { &[] };
                scope.spawn(move || {
                    slab.fill(0);
                    let mut local_total = 0u64;
                    for (&xi, &yi) in xc.iter().zip(yc.iter()) {
                        if let Some(idx) = p.map(xi, yi) {
                            slab[idx] += 1;
                            local_total += 1;
                        }
                    }
                    *tot_slot = local_total;
                });
            }
        });
        let total_binned: u64 = totals.into_iter().sum();
        for slab in slabs.chunks_exact(p.n_cells) {
            for (dst, &src) in counts.iter_mut().zip(slab.iter()) {
                *dst += src as u64;
            }
        }
        return_slab(&COUNT_SLAB_CACHE, slabs, MAX_CACHED_U32_SLAB);
        let values = counts
            .iter()
            .map(|&c| {
                if c > 0 {
                    if is_any { 1.0 } else { c as f64 }
                } else {
                    f64::NAN
                }
            })
            .collect();
        (values, counts, total_binned)
    }

    #[cfg(target_arch = "wasm32")]
    {
        (vec![f64::NAN; p.n_cells], counts, 0)
    }
}

pub(super) fn bin_linear_sum_or_mean(
    x: &[f64],
    y: &[f64],
    vals: &[f64],
    p: LinearGridParams,
    is_mean: bool,
) -> (Vec<f64>, Vec<u64>, u64) {
    let n = x.len();
    let n_threads = if n <= u32::MAX as usize {
        worker_count(n)
    } else {
        1
    };
    let mut counts = vec![0u64; p.n_cells];
    let mut out = vec![0.0_f64; p.n_cells];

    if n_threads <= 1 {
        let mut total = 0u64;
        for ((&xi, &yi), &vi) in x.iter().zip(y.iter()).zip(vals.iter()) {
            if vi.is_finite()
                && let Some(idx) = p.map(xi, yi)
            {
                counts[idx] += 1;
                out[idx] += vi;
                total += 1;
            }
        }
        for i in 0..p.n_cells {
            let c = counts[i];
            if c == 0 {
                out[i] = f64::NAN;
            } else if is_mean {
                out[i] /= c as f64;
            }
        }
        return (out, counts, total);
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        let chunk = n.div_ceil(n_threads);
        let zero = CellAcc { val: 0.0, count: 0 };
        let mut slabs = take_slab(&ACC_SLAB_CACHE, n_threads * p.n_cells, zero);
        let mut totals = vec![0u64; n_threads];
        std::thread::scope(|scope| {
            for (tid, (slab, tot_slot)) in slabs
                .chunks_exact_mut(p.n_cells)
                .zip(totals.iter_mut())
                .enumerate()
            {
                let start = tid * chunk;
                let end = (start + chunk).min(n);
                let xc = if start < n { &x[start..end] } else { &[] };
                let yc = if start < n { &y[start..end] } else { &[] };
                let vc = if start < n { &vals[start..end] } else { &[] };
                scope.spawn(move || {
                    slab.fill(zero);
                    let mut local_total = 0u64;
                    for ((&xi, &yi), &vi) in xc.iter().zip(yc.iter()).zip(vc.iter()) {
                        if vi.is_finite()
                            && let Some(idx) = p.map(xi, yi)
                        {
                            let cell = &mut slab[idx];
                            cell.count += 1;
                            cell.val += vi;
                            local_total += 1;
                        }
                    }
                    *tot_slot = local_total;
                });
            }
        });
        let total_binned: u64 = totals.into_iter().sum();
        for slab in slabs.chunks_exact(p.n_cells) {
            for i in 0..p.n_cells {
                let c = slab[i].count;
                if c > 0 {
                    counts[i] += c as u64;
                    out[i] += slab[i].val;
                }
            }
        }
        return_slab(&ACC_SLAB_CACHE, slabs, MAX_CACHED_ACC_SLAB);
        for i in 0..p.n_cells {
            let c = counts[i];
            if c == 0 {
                out[i] = f64::NAN;
            } else if is_mean {
                out[i] /= c as f64;
            }
        }
        (out, counts, total_binned)
    }

    #[cfg(target_arch = "wasm32")]
    {
        (out, counts, 0)
    }
}

pub(super) fn bin_linear_minmax(
    x: &[f64],
    y: &[f64],
    vals: &[f64],
    p: LinearGridParams,
    is_max: bool,
) -> (Vec<f64>, Vec<u64>, u64) {
    let n = x.len();
    let n_threads = if n <= u32::MAX as usize {
        worker_count(n)
    } else {
        1
    };
    let init_v = if is_max {
        f64::NEG_INFINITY
    } else {
        f64::INFINITY
    };
    let mut counts = vec![0u64; p.n_cells];
    let mut out = vec![init_v; p.n_cells];

    if n_threads <= 1 {
        let mut total = 0u64;
        if is_max {
            for ((&xi, &yi), &vi) in x.iter().zip(y.iter()).zip(vals.iter()) {
                if vi.is_finite()
                    && let Some(idx) = p.map(xi, yi)
                {
                    counts[idx] += 1;
                    if vi > out[idx] {
                        out[idx] = vi;
                    }
                    total += 1;
                }
            }
        } else {
            for ((&xi, &yi), &vi) in x.iter().zip(y.iter()).zip(vals.iter()) {
                if vi.is_finite()
                    && let Some(idx) = p.map(xi, yi)
                {
                    counts[idx] += 1;
                    if vi < out[idx] {
                        out[idx] = vi;
                    }
                    total += 1;
                }
            }
        }
        for i in 0..p.n_cells {
            if counts[i] == 0 {
                out[i] = f64::NAN;
            }
        }
        return (out, counts, total);
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        let chunk = n.div_ceil(n_threads);
        let init_cell = CellAcc {
            val: init_v,
            count: 0,
        };
        let mut slabs = take_slab(&ACC_SLAB_CACHE, n_threads * p.n_cells, init_cell);
        let mut totals = vec![0u64; n_threads];
        std::thread::scope(|scope| {
            for (tid, (slab, tot_slot)) in slabs
                .chunks_exact_mut(p.n_cells)
                .zip(totals.iter_mut())
                .enumerate()
            {
                let start = tid * chunk;
                let end = (start + chunk).min(n);
                let xc = if start < n { &x[start..end] } else { &[] };
                let yc = if start < n { &y[start..end] } else { &[] };
                let vc = if start < n { &vals[start..end] } else { &[] };
                scope.spawn(move || {
                    slab.fill(init_cell);
                    let mut local_total = 0u64;
                    if is_max {
                        for ((&xi, &yi), &vi) in xc.iter().zip(yc.iter()).zip(vc.iter()) {
                            if vi.is_finite()
                                && let Some(idx) = p.map(xi, yi)
                            {
                                let cell = &mut slab[idx];
                                cell.count += 1;
                                if vi > cell.val {
                                    cell.val = vi;
                                }
                                local_total += 1;
                            }
                        }
                    } else {
                        for ((&xi, &yi), &vi) in xc.iter().zip(yc.iter()).zip(vc.iter()) {
                            if vi.is_finite()
                                && let Some(idx) = p.map(xi, yi)
                            {
                                let cell = &mut slab[idx];
                                cell.count += 1;
                                if vi < cell.val {
                                    cell.val = vi;
                                }
                                local_total += 1;
                            }
                        }
                    }
                    *tot_slot = local_total;
                });
            }
        });
        let total_binned: u64 = totals.into_iter().sum();
        for slab in slabs.chunks_exact(p.n_cells) {
            if is_max {
                for i in 0..p.n_cells {
                    let c = slab[i].count;
                    if c > 0 {
                        counts[i] += c as u64;
                        if slab[i].val > out[i] {
                            out[i] = slab[i].val;
                        }
                    }
                }
            } else {
                for i in 0..p.n_cells {
                    let c = slab[i].count;
                    if c > 0 {
                        counts[i] += c as u64;
                        if slab[i].val < out[i] {
                            out[i] = slab[i].val;
                        }
                    }
                }
            }
        }
        return_slab(&ACC_SLAB_CACHE, slabs, MAX_CACHED_ACC_SLAB);
        for i in 0..p.n_cells {
            if counts[i] == 0 {
                out[i] = f64::NAN;
            }
        }
        (out, counts, total_binned)
    }

    #[cfg(target_arch = "wasm32")]
    {
        (out, counts, 0)
    }
}

pub(super) fn bin_linear_std(
    x: &[f64],
    y: &[f64],
    vals: &[f64],
    p: LinearGridParams,
) -> (Vec<f64>, Vec<u64>, u64) {
    let n = x.len();
    let n_threads = worker_count(n);

    if n_threads <= 1 {
        let mut cells = vec![
            StdCell {
                mean: 0.0,
                m2: 0.0,
                count: 0,
            };
            p.n_cells
        ];
        let mut total = 0u64;
        for ((&xi, &yi), &vi) in x.iter().zip(y.iter()).zip(vals.iter()) {
            if vi.is_finite()
                && let Some(idx) = p.map(xi, yi)
            {
                let cell = &mut cells[idx];
                let c = cell.count + 1;
                cell.count = c;
                let delta = vi - cell.mean;
                let new_mean = cell.mean + delta / (c as f64);
                let delta2 = vi - new_mean;
                cell.mean = new_mean;
                cell.m2 += delta * delta2;
                total += 1;
            }
        }
        let mut counts = Vec::with_capacity(p.n_cells);
        let mut stds = Vec::with_capacity(p.n_cells);
        for cell in cells {
            counts.push(cell.count);
            if cell.count > 0 {
                stds.push((cell.m2 / (cell.count as f64)).max(0.0).sqrt());
            } else {
                stds.push(f64::NAN);
            }
        }
        return (stds, counts, total);
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        let chunk = n.div_ceil(n_threads);
        let zero_std = StdCell {
            mean: 0.0,
            m2: 0.0,
            count: 0,
        };
        let mut slabs = take_slab(&STD_SLAB_CACHE, n_threads * p.n_cells, zero_std);
        let mut totals = vec![0u64; n_threads];
        std::thread::scope(|scope| {
            for (tid, (slab, tot_slot)) in slabs
                .chunks_exact_mut(p.n_cells)
                .zip(totals.iter_mut())
                .enumerate()
            {
                let start = tid * chunk;
                let end = (start + chunk).min(n);
                let xc = if start < n { &x[start..end] } else { &[] };
                let yc = if start < n { &y[start..end] } else { &[] };
                let vc = if start < n { &vals[start..end] } else { &[] };
                scope.spawn(move || {
                    slab.fill(zero_std);
                    let mut local_total = 0u64;
                    for ((&xi, &yi), &vi) in xc.iter().zip(yc.iter()).zip(vc.iter()) {
                        if vi.is_finite()
                            && let Some(idx) = p.map(xi, yi)
                        {
                            let cell = &mut slab[idx];
                            let c = cell.count + 1;
                            cell.count = c;
                            let delta = vi - cell.mean;
                            let new_mean = cell.mean + delta / (c as f64);
                            let delta2 = vi - new_mean;
                            cell.mean = new_mean;
                            cell.m2 += delta * delta2;
                            local_total += 1;
                        }
                    }
                    *tot_slot = local_total;
                });
            }
        });
        let total_binned: u64 = totals.into_iter().sum();
        let (merged, rest) = slabs.split_at_mut(p.n_cells);
        for slab in rest.chunks_exact(p.n_cells) {
            for (a, b) in merged.iter_mut().zip(slab.iter()) {
                if b.count == 0 {
                    continue;
                }
                if a.count == 0 {
                    *a = *b;
                } else {
                    let n_ab = a.count + b.count;
                    let na_f = a.count as f64;
                    let nb_f = b.count as f64;
                    let inv_nab = 1.0 / (n_ab as f64);
                    let delta = b.mean - a.mean;
                    a.mean += delta * (nb_f * inv_nab);
                    a.m2 += b.m2 + delta * delta * (na_f * nb_f * inv_nab);
                    a.count = n_ab;
                }
            }
        }
        let mut counts = Vec::with_capacity(p.n_cells);
        let mut stds = Vec::with_capacity(p.n_cells);
        for cell in merged.iter() {
            counts.push(cell.count);
            if cell.count > 0 {
                stds.push((cell.m2 / (cell.count as f64)).max(0.0).sqrt());
            } else {
                stds.push(f64::NAN);
            }
        }
        return_slab(&STD_SLAB_CACHE, slabs, MAX_CACHED_STD_SLAB);
        (stds, counts, total_binned)
    }

    #[cfg(target_arch = "wasm32")]
    {
        (vec![f64::NAN; p.n_cells], vec![0u64; p.n_cells], 0)
    }
}
