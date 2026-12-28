use super::hud::spawn_spec_watcher;
use super::*;
use std::sync::atomic::{AtomicBool, Ordering};

#[test]
fn spec_watcher_detects_updates_ignores_invalid_json_and_deduplicates() {
    let tmp = std::env::temp_dir().join(format!(
        "plotato_watch_test_{}_{}.json",
        std::process::id(),
        Instant::now().elapsed().as_nanos()
    ));

    let mut fig1 = FigureSpec::subplots(1, 1);
    fig1.add_line(0, vec![0.0, 1.0], vec![1.0, 2.0], Some("Initial"))
        .unwrap();
    let json1 = serde_json::to_string(&fig1).unwrap();
    std::fs::write(&tmp, &json1).unwrap();

    let stop = Arc::new(AtomicBool::new(false));
    let (tx, rx) = async_channel::bounded::<FigureSpec>(4);
    let handle = spawn_spec_watcher(tmp.clone(), fig1.clone(), Arc::clone(&stop), tx).unwrap();

    std::thread::sleep(Duration::from_millis(80));
    assert!(rx.try_recv().is_err());

    std::fs::write(&tmp, "{not valid json").unwrap();
    std::thread::sleep(Duration::from_millis(80));
    assert!(rx.try_recv().is_err());

    let mut fig2 = fig1.clone();
    fig2.add_line(0, vec![0.0, 2.0], vec![2.0, 4.0], Some("Added"))
        .unwrap();
    let json2 = serde_json::to_string(&fig2).unwrap();
    std::fs::write(&tmp, &json2).unwrap();

    let deadline = Instant::now() + Duration::from_secs(2);
    let received = loop {
        if let Ok(spec) = rx.try_recv() {
            break Some(spec);
        }
        if Instant::now() >= deadline {
            break None;
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    let received = received.expect("watcher should deliver updated FigureSpec");
    assert_eq!(received.axes[0].series.len(), 2);

    std::thread::sleep(Duration::from_millis(20));
    std::fs::write(&tmp, &json2).unwrap();
    std::thread::sleep(Duration::from_millis(100));
    assert!(rx.try_recv().is_err());

    stop.store(true, Ordering::Relaxed);
    handle.join().expect("watcher thread should exit cleanly");
    let _ = std::fs::remove_file(&tmp);
}
