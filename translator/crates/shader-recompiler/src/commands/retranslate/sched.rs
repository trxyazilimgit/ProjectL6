//! The memory-budget scheduler: programs largest first, each holding its estimated peak (MB) of a shared budget
//! while it runs, so the giants do not run side by side.
//!
//! A worker takes the largest waiting program that fits in what is left of the budget. When the largest waiting
//! one does not fit, only *small* programs (at most `budget / (4 * jobs)` each, so all workers together hold at
//! most a quarter of the budget) may start meanwhile; a program's reservation is capped at three quarters of the
//! budget, so the blocked one starts as soon as the big ones running finish and is not starved by small ones.
//! When nothing runs, the largest waiting program starts whatever its estimate.

use std::cmp::Reverse;
use std::collections::BTreeMap;
use std::sync::{Arc, Condvar, Mutex};

/// The shared state.
pub struct Sched {
    inner: Mutex<Inner>,
    cv: Condvar,
    budget: u64,
    small: u64,
}

struct Inner {
    /// (largest first, then input order) -> item.
    queue: BTreeMap<(Reverse<u64>, usize), usize>,
    avail: u64,
    running: usize,
    peak_reserved: u64,
}

/// One running item; dropping (the last clone of) it gives its reservation back.
pub struct Ticket {
    sched: Arc<Sched>,
    /// The item's index.
    pub item: usize,
    /// The reservation in MB.
    pub reserved: u64,
}

impl Drop for Ticket {
    fn drop(&mut self) {
        let mut g = self.sched.inner.lock().expect("sched");
        g.avail += self.reserved;
        g.running -= 1;
        drop(g);
        self.sched.cv.notify_all();
    }
}

impl Sched {
    /// A scheduler over `items` (`(index, estimated MB)`) with `budget` MB for `jobs` workers.
    pub fn new(items: impl IntoIterator<Item = (usize, u64)>, budget: u64, jobs: usize) -> Arc<Self> {
        let budget = budget.max(1);
        let queue = items
            .into_iter()
            .enumerate()
            .map(|(seq, (i, c))| ((Reverse(c), seq), i))
            .collect();
        Arc::new(Sched {
            inner: Mutex::new(Inner {
                queue,
                avail: budget,
                running: 0,
                peak_reserved: 0,
            }),
            cv: Condvar::new(),
            budget,
            small: (budget / (4 * jobs.max(1) as u64)).max(1),
        })
    }

    fn cap(&self, cost: u64) -> u64 {
        cost.min(self.budget * 3 / 4).max(1)
    }

    /// Blocks until an item may start; `None` when every item has been handed out.
    pub fn next(self: &Arc<Self>) -> Option<Ticket> {
        let mut g = self.inner.lock().expect("sched");
        loop {
            let (&(Reverse(head), _), _) = g.queue.iter().next()?;
            let avail = g.avail;
            let pick = if self.cap(head) <= avail || g.running == 0 {
                g.queue.keys().next().copied()
            } else {
                // The head waits; a small program that fits may start meanwhile.
                let lim = avail.min(self.small);
                g.queue.range((Reverse(lim), 0)..).next().map(|(k, _)| *k)
            };
            if let Some(k) = pick {
                let item = g.queue.remove(&k).expect("picked");
                let reserved = self.cap(k.0 .0);
                g.avail = g.avail.saturating_sub(reserved);
                g.running += 1;
                let held = self.budget.saturating_sub(g.avail);
                g.peak_reserved = g.peak_reserved.max(held);
                return Some(Ticket {
                    sched: Arc::clone(self),
                    item,
                    reserved,
                });
            }
            g = self.cv.wait(g).expect("sched");
        }
    }

    /// Items waiting and running.
    pub fn counts(&self) -> (usize, usize) {
        let g = self.inner.lock().expect("sched");
        (g.queue.len(), g.running)
    }

    /// The most MB ever reserved at once.
    pub fn peak_reserved(&self) -> u64 {
        self.inner.lock().expect("sched").peak_reserved
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
    use std::time::Duration;

    #[test]
    fn largest_first_when_free() {
        let s = Sched::new([(0, 5), (1, 50), (2, 20)], 1000, 1);
        let a = s.next().unwrap();
        assert_eq!(a.item, 1);
        drop(a);
        assert_eq!(s.next().unwrap().item, 2);
        assert_eq!(s.next().unwrap().item, 0);
        assert!(s.next().is_none());
    }

    #[test]
    fn a_blocked_giant_lets_only_small_ones_through() {
        // budget 100, 4 workers: small = 6, a reservation is capped at 75.
        let s = Sched::new([(0, 90), (1, 80), (2, 30), (3, 5), (4, 5)], 100, 4);
        let g0 = s.next().unwrap();
        assert_eq!((g0.item, g0.reserved), (0, 75));
        // 80 (capped 75) does not fit in 25, 30 is not small: the small ones go.
        let a = s.next().unwrap();
        assert_eq!(a.item, 3);
        let b = s.next().unwrap();
        assert_eq!(b.item, 4);
        assert_eq!(s.counts(), (2, 3));
        drop((a, b));
        // Still blocked by g0; once it ends, the next giant starts.
        drop(g0);
        let g1 = s.next().unwrap();
        assert_eq!(g1.item, 1);
        assert_eq!(s.counts(), (1, 1), "30 neither fits next to the capped 75 nor is small");
        drop(g1);
        assert_eq!(s.next().unwrap().item, 2);
        assert!(s.peak_reserved() <= 100);
    }

    #[test]
    fn giants_never_overlap_under_contention() {
        let mut items = vec![(0, 400), (1, 400), (2, 400)];
        items.extend((3..200).map(|i| (i, 3)));
        let s = Sched::new(items, 500, 8);
        let giants = AtomicUsize::new(0);
        let worst = AtomicUsize::new(0);
        let held = AtomicU64::new(0);
        std::thread::scope(|sc| {
            for _ in 0..8 {
                sc.spawn(|| {
                    while let Some(t) = s.next() {
                        let h = held.fetch_add(t.reserved, Ordering::SeqCst) + t.reserved;
                        assert!(h <= 500, "over budget: {h}");
                        if t.item < 3 {
                            let n = giants.fetch_add(1, Ordering::SeqCst) + 1;
                            worst.fetch_max(n, Ordering::SeqCst);
                            std::thread::sleep(Duration::from_millis(20));
                            giants.fetch_sub(1, Ordering::SeqCst);
                        } else {
                            std::thread::sleep(Duration::from_millis(1));
                        }
                        held.fetch_sub(t.reserved, Ordering::SeqCst);
                    }
                });
            }
        });
        assert_eq!(worst.load(Ordering::SeqCst), 1);
        assert_eq!(s.counts(), (0, 0));
    }

    #[test]
    fn an_item_larger_than_the_budget_still_runs_alone() {
        let s = Sched::new([(0, 10_000), (1, 1)], 100, 2);
        let t = s.next().unwrap();
        assert_eq!((t.item, t.reserved), (0, 75));
        drop(t);
        assert_eq!(s.next().unwrap().item, 1);
    }
}
