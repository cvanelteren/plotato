use std::collections::{HashMap, VecDeque};

use plotato::Figure;
use plotato_core::FigureSpec;

/// Bounded LRU cache mapping `figure_id` handles (`"fig_1"`, `"fig_2"`, ...) to
/// validated [`Figure`] values (retaining both the [`FigureSpec`] and solved layout cache).
#[derive(Debug)]
pub struct FigureCache {
    capacity: usize,
    next_id: u64,
    entries: HashMap<String, Figure>,
    /// Recency order from least-recently-used (front) to most-recently-used (back).
    order: VecDeque<String>,
}

impl FigureCache {
    /// Create a new bounded LRU cache with at least capacity `1`.
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            capacity: cap,
            next_id: 1,
            entries: HashMap::with_capacity(cap.min(256)),
            order: VecDeque::with_capacity(cap.min(256)),
        }
    }

    /// Maximum number of retained figures.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Number of currently cached figures.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when the cache is empty.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Predict the `figure_id` that the next [`insert`](Self::insert) call will allocate,
    /// without mutating the cache.
    pub fn peek_next_id(&self) -> String {
        format!("fig_{}", self.next_id)
    }

    /// Insert a new [`FigureSpec`], evicting the least-recently-used handle if at capacity,
    /// and return its allocated `figure_id`.
    pub fn insert(&mut self, spec: FigureSpec) -> String {
        self.insert_figure(Figure::from_spec(spec))
    }

    /// Insert a [`Figure`] (preserving its warm layout cache), evicting the
    /// least-recently-used handle if at capacity, and return its allocated `figure_id`.
    pub(crate) fn insert_figure(&mut self, figure: Figure) -> String {
        let id = format!("fig_{}", self.next_id);
        self.next_id += 1;

        while self.entries.len() >= self.capacity {
            if let Some(oldest) = self.order.pop_front() {
                self.entries.remove(&oldest);
            } else {
                break;
            }
        }

        self.entries.insert(id.clone(), figure);
        self.order.push_back(id.clone());
        id
    }

    /// Promote an existing `figure_id` to most-recently-used. Returns `true` if present.
    pub fn touch(&mut self, figure_id: &str) -> bool {
        if !self.entries.contains_key(figure_id) {
            return false;
        }
        if let Some(pos) = self.order.iter().position(|id| id == figure_id)
            && let Some(id) = self.order.remove(pos)
        {
            self.order.push_back(id);
        }
        true
    }

    /// Retrieve a cached [`FigureSpec`] by `figure_id`, promoting it to most-recently-used.
    pub fn get(&mut self, figure_id: &str) -> Option<&FigureSpec> {
        if !self.touch(figure_id) {
            return None;
        }
        self.entries.get(figure_id).map(Figure::spec)
    }

    /// Peek a cached [`FigureSpec`] without mutating recency order.
    pub fn peek(&self, figure_id: &str) -> Option<&FigureSpec> {
        self.entries.get(figure_id).map(Figure::spec)
    }

    /// Peek a cached [`Figure`] (including its warm layout cache) without mutating recency order.
    pub(crate) fn peek_figure(&self, figure_id: &str) -> Option<&Figure> {
        self.entries.get(figure_id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lru_eviction_respects_recency() {
        let mut cache = FigureCache::new(2);
        let id1 = cache.insert(FigureSpec::subplots(1, 1));
        let id2 = cache.insert(FigureSpec::subplots(1, 2));
        assert_eq!(cache.len(), 2);

        // Touch id1 so id2 becomes least-recently-used.
        assert!(cache.get(&id1).is_some());

        let id3 = cache.insert(FigureSpec::subplots(2, 1));
        assert_eq!(cache.len(), 2);
        assert!(cache.peek(&id1).is_some());
        assert!(cache.peek(&id2).is_none());
        assert!(cache.peek(&id3).is_some());
    }
}
