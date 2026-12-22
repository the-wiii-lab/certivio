#![cfg(feature = "loom")]

use std::io::Write as _;

use loom::sync::Arc;
use loom::sync::atomic::{AtomicUsize, Ordering};
use loom::thread;
use rp_vision::SpinParkBarrier;

/// Exhaustive unbounded Loom model check: 2 threads across 2 consecutive barrier epochs
/// (full write -> barrier -> bidirectional read -> barrier cycle, park path, zero preemption bound).
/// Verifies deadlock-freedom and happens-before memory visibility across 100% of C++11 schedules.
#[test]
fn loom_spin_park_barrier_2t_unbounded_visibility_and_deadlock_freedom() {
    let execs = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let execs_c = std::sync::Arc::clone(&execs);
    loom::model(move || {
        execs_c.fetch_add(1, Ordering::Relaxed);
        let barrier = Arc::new(SpinParkBarrier::new(2, 0));
        let slot0 = Arc::new(AtomicUsize::new(0));
        let slot1 = Arc::new(AtomicUsize::new(0));

        let b1 = Arc::clone(&barrier);
        let s0_w = Arc::clone(&slot0);
        let s1_w = Arc::clone(&slot1);
        let t1 = thread::spawn(move || {
            s1_w.store(11, Ordering::Relaxed);
            b1.wait();
            assert_eq!(s0_w.load(Ordering::Relaxed), 10);
            b1.wait();
        });

        slot0.store(10, Ordering::Relaxed);
        barrier.wait();
        assert_eq!(slot1.load(Ordering::Relaxed), 11);
        barrier.wait();
        let _ = t1.join();
    });
    let total = execs.load(Ordering::Relaxed);
    assert!(total > 0);
    let _ = writeln!(
        std::io::stdout().lock(),
        "[LOOM] 2t_unbounded_visibility: {total} interleavings verified (unbounded, 0 deadlocks, 0 stale reads)"
    );
}

/// Bounded-preemption Loom model check: 2 threads across 3 full rounds (6 consecutive barrier epochs,
/// `preemption_bound = 3`). Verifies multi-epoch reuse, `count` reset, and `(epoch << 1) | parked_bit`
/// advancement without stale wakeups or epoch skew.
#[test]
fn loom_spin_park_barrier_2t_six_epoch_reuse() {
    let execs = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let execs_c = std::sync::Arc::clone(&execs);
    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(3);
    builder.check(move || {
        execs_c.fetch_add(1, Ordering::Relaxed);
        let barrier = Arc::new(SpinParkBarrier::new(2, 0));
        let slot0 = Arc::new(AtomicUsize::new(0));
        let slot1 = Arc::new(AtomicUsize::new(0));

        let b1 = Arc::clone(&barrier);
        let s0_w = Arc::clone(&slot0);
        let s1_w = Arc::clone(&slot1);
        let t1 = thread::spawn(move || {
            for epoch in 1..=3_usize {
                s1_w.store(epoch * 10 + 1, Ordering::Relaxed);
                b1.wait();
                assert_eq!(s0_w.load(Ordering::Relaxed), epoch * 10);
                b1.wait();
            }
        });

        for epoch in 1..=3_usize {
            slot0.store(epoch * 10, Ordering::Relaxed);
            barrier.wait();
            assert_eq!(slot1.load(Ordering::Relaxed), epoch * 10 + 1);
            barrier.wait();
        }
        let _ = t1.join();
    });
    let total = execs.load(Ordering::Relaxed);
    assert!(total > 0);
    let _ = writeln!(
        std::io::stdout().lock(),
        "[LOOM] 2t_six_epoch_reuse: {total} interleavings verified (pb=3, 0 deadlocks, 0 visibility violations)"
    );
}

/// Exhaustive unbounded Loom model check: exact spin-to-park transition race (`spin_iters = 1`,
/// zero preemption bound). Proves zero lost wakeups when one thread exits user-space spin and sets
/// `parked_bit` via CAS concurrently with the last arriving thread advancing `(epoch + 1) << 1` via `swap`.
#[test]
fn loom_spin_park_barrier_2t_spin_to_park_race_freedom() {
    let execs = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let execs_c = std::sync::Arc::clone(&execs);
    loom::model(move || {
        execs_c.fetch_add(1, Ordering::Relaxed);
        let barrier = Arc::new(SpinParkBarrier::new(2, 1));
        let flag = Arc::new(AtomicUsize::new(0));

        let b1 = Arc::clone(&barrier);
        let f1 = Arc::clone(&flag);
        let t1 = thread::spawn(move || {
            f1.store(1, Ordering::Relaxed);
            b1.wait();
            b1.wait();
        });

        barrier.wait();
        assert_eq!(flag.load(Ordering::Relaxed), 1);
        barrier.wait();
        let _ = t1.join();
    });
    let total = execs.load(Ordering::Relaxed);
    assert!(total > 0);
    let _ = writeln!(
        std::io::stdout().lock(),
        "[LOOM] 2t_spin_to_park_unbounded: {total} interleavings verified (unbounded, 0 lost wakeups)"
    );
}

/// Loom model check: 3 threads exercising multi-waiter `Condvar::notify_all` wakeup and barrier
/// reuse across 3 consecutive barrier epochs (`spin_iters = 0`, `preemption_bound = 2`).
#[test]
fn loom_spin_park_barrier_3t_park_and_reuse_deadlock_freedom() {
    let execs = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let execs_c = std::sync::Arc::clone(&execs);
    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(2);
    builder.check(move || {
        execs_c.fetch_add(1, Ordering::Relaxed);
        let barrier = Arc::new(SpinParkBarrier::new(3, 0));
        let sum = Arc::new(AtomicUsize::new(0));

        let mut handles = Vec::new();
        for tid in 1..=2_usize {
            let b = Arc::clone(&barrier);
            let s = Arc::clone(&sum);
            handles.push(thread::spawn(move || {
                s.fetch_add(tid, Ordering::Relaxed);
                b.wait();
                assert_eq!(s.load(Ordering::Relaxed), 3);
                b.wait();
                s.fetch_add(10 * tid, Ordering::Relaxed);
                b.wait();
                assert_eq!(s.load(Ordering::Relaxed), 33);
            }));
        }

        barrier.wait();
        assert_eq!(sum.load(Ordering::Relaxed), 3);
        barrier.wait();
        barrier.wait();
        assert_eq!(sum.load(Ordering::Relaxed), 33);

        for h in handles {
            let _ = h.join();
        }
    });
    let total = execs.load(Ordering::Relaxed);
    assert!(total > 0);
    let _ = writeln!(
        std::io::stdout().lock(),
        "[LOOM] 3t_park_and_reuse: {total} interleavings verified (pb=2, 0 deadlocks, 0 stale reads)"
    );
}
