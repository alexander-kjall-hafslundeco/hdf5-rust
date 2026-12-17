use std::sync::Once;
use std::sync::atomic::{AtomicBool, Ordering};

pub(crate) use hdf5_sys::LOCK;

thread_local! {
    pub static SILENCED: AtomicBool = AtomicBool::new(false);
}

static LIBRARY_INIT: Once = Once::new();

/// Initialises the HDF5 library on the first call.
///
/// `LOCK` is always taken before the `Once` is entered. A thread that already holds
/// `LOCK` (which is public in `hdf5-sys`) can therefore not wait here for another thread
/// that runs the initialisation and in turn waits for `LOCK`.
pub(crate) fn ensure_library_init() {
    if LIBRARY_INIT.is_completed() {
        return;
    }
    let _guard = LOCK.lock();
    LIBRARY_INIT.call_once(|| unsafe {
        // Ensure hdf5 does not invalidate handles which might
        // still be live on other threads on program exit
        ::hdf5_sys::h5::H5dont_atexit();
        ::hdf5_sys::h5::H5open();
        // Ignore errors on stdout
        crate::error::silence_errors_no_sync(true);
        // Register filters lzf/blosc if available
        crate::hl::filters::register_filters();
    });
}

/// Guards the execution of the provided closure with a recursive static mutex.
pub fn sync<T, F>(func: F) -> T
where
    F: FnOnce() -> T,
{
    ensure_library_init();
    SILENCED.with(|silence| {
        let is_silenced = silence.load(Ordering::Acquire);
        if !is_silenced {
            let _guard = LOCK.lock();
            unsafe {
                crate::error::silence_errors_no_sync(true);
            }
            silence.store(true, Ordering::Release);
        }
    });
    let _guard = LOCK.lock();
    func()
}

#[cfg(test)]
mod tests {
    use parking_lot::ReentrantMutex;
    use std::sync::LazyLock;

    #[test]
    pub fn test_reentrant_mutex() {
        static LOCK: LazyLock<ReentrantMutex<()>> = LazyLock::new(|| ReentrantMutex::new(()));
        let g1 = LOCK.try_lock();
        assert!(g1.is_some());
        let g2 = LOCK.lock();
        assert_eq!(*g2, ());
        let g3 = LOCK.try_lock();
        assert!(g3.is_some());
        let g4 = LOCK.lock();
        assert_eq!(*g4, ());
    }

    // A thread that holds the public lock of hdf5-sys while it calls into this crate must
    // not deadlock with a thread that initialises the library. Only the first call in a
    // process initialises it, so this is a smoke test unless it happens to run first.
    #[test]
    pub fn call_with_sys_lock_held() {
        let barrier = std::sync::Barrier::new(2);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                barrier.wait();
                let _guard = hdf5_sys::LOCK.lock();
                unsafe { hdf5_sys::h5::H5open() };
                let _ = *crate::globals::H5P_ROOT;
                let _ = h5lock!(*crate::globals::H5P_ROOT);
            });
            scope.spawn(|| {
                barrier.wait();
                let _ = h5lock!(*crate::globals::H5P_ROOT);
            });
        });
    }

    #[test]
    // Test for locking behaviour on initialisation
    pub fn lock_part1() {
        let _ = *crate::globals::H5P_ROOT;
    }

    #[test]
    // Test for locking behaviour on initialisation
    pub fn lock_part2() {
        let _ = h5call!(*crate::globals::H5P_ROOT);
    }
}
