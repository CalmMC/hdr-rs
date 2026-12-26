//! Each step is printed as it starts, with its photo. Time spent per step is added up and printed at the end when
//! HDR_TIMING is set; nested steps count in both.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};

static TOTALS: Mutex<BTreeMap<&'static str, (Duration, u32)>> = Mutex::new(BTreeMap::new());

pub struct Span(&'static str, Instant);

std::thread_local! {
    static PHOTO: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
}

/// Name the photo this thread is working on, for the lines printed from it.
pub fn photo(name: &str) {
    PHOTO.with(|p| *p.borrow_mut() = name.to_string());
}

pub fn current() -> String {
    PHOTO.with(|p| p.borrow().clone())
}

pub fn span(name: &'static str) -> Span {
    if let Some(step) = name.strip_prefix("stage ") {
        PHOTO.with(|p| println!("  {}  {step}", p.borrow()));
    }
    Span(name, Instant::now())
}

impl Drop for Span {
    fn drop(&mut self) {
        let mut totals = TOTALS.lock().expect("timing");
        let entry = totals.entry(self.0).or_default();
        entry.0 += self.1.elapsed();
        entry.1 += 1;
    }
}

pub fn report() {
    if std::env::var_os("HDR_TIMING").is_none() {
        return;
    }
    let mut rows: Vec<_> = TOTALS.lock().expect("timing").iter().map(|(&n, &v)| (n, v)).collect();
    rows.sort_by(|a, b| b.1 .0.cmp(&a.1 .0));
    for (name, (time, calls)) in rows {
        println!("{:9.2} s  {calls:5} x  {name}", time.as_secs_f32());
    }
}
