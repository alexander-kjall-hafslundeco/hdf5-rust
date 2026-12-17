use std::borrow::Borrow;
use std::convert::TryInto;
use std::ffi::{CStr, CString};
use std::ptr;
use std::str;

use crate::internal_prelude::*;

/// Convert a zero-terminated string (`const char *`) into a `String`.
/// # Safety
/// The memory pointed to by `string` must be valid for constructing a `CStr`
/// containing valid UTF-8.
pub unsafe fn string_from_cstr(string: *const c_char) -> String {
    unsafe { String::from_utf8_unchecked(CStr::from_ptr(string).to_bytes().to_vec()) }
}

/// Convert a `String` or a `&str` into a zero-terminated string (`const char *`).
pub fn to_cstring<S: Borrow<str>>(string: S) -> Result<CString> {
    let string = string.borrow();
    #[allow(clippy::map_err_ignore)]
    CString::new(string).map_err(|_| format!("null byte in string: {string:?}").into())
}

/// Convert a fixed-length (possibly zero-terminated) char buffer to a string.
/// # Panics
/// Panics if the bytes are not valid UTF-8.
pub fn string_from_fixed_bytes(bytes: &[c_char], len: usize) -> String {
    let len = bytes.iter().position(|&c| c == 0).unwrap_or(len);
    let bytes = &bytes[..len];
    let s = unsafe { str::from_utf8(&*(bytes as *const [c_char] as *const [u8])).unwrap() };
    s.to_owned()
}

/// Write a string into a fixed-length char buffer (possibly truncating it).
pub fn string_to_fixed_bytes(s: &str, buf: &mut [c_char]) {
    let mut s = s;
    while s.as_bytes().len() > buf.len() {
        s = &s[..(s.len() - 1)];
    }
    let bytes = s.as_bytes();
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr(), buf.as_mut_ptr().cast(), bytes.len());
    }
    for c in &mut buf[bytes.len()..] {
        *c = 0;
    }
}

/// # Safety
/// `mem` must point to memory allocated by HDF5.
#[cfg(feature = "1.8.13")]
pub unsafe fn h5_free_memory(mem: *mut c_void) {
    use hdf5_sys::h5::H5free_memory;
    unsafe { H5free_memory(mem) };
}

/// # Safety
/// `mem` must point to memory allocated by HDF5.
#[cfg(not(feature = "1.8.13"))]
pub unsafe fn h5_free_memory(mem: *mut c_void) {
    // this may fail in debug builds of HDF5
    use libc::free;
    unsafe { free(mem) };
}

/// # Safety
/// `func` must expect a pointer to a buffer and its size.
/// If the pointer is null, `func` must return the length of the message.
/// Otherwise, `func` must try to write a string into the buffer that is valid for constructing
/// a `CStr` and contain valid UTF-8. It must return the length of the whole string, also if
/// only a part of it fits in the buffer, or a negative value on failure.
#[doc(hidden)]
pub unsafe fn get_h5_str<T, F>(func: F) -> Result<String>
where
    F: Fn(*mut c_char, size_t) -> T,
    T: TryInto<isize>,
{
    let len = 1_isize + (func(ptr::null_mut(), 0)).try_into().unwrap_or(-1);
    ensure!(len > 0, "negative string length in get_h5_str()");
    if len == 1 {
        Ok(String::new())
    } else {
        let mut buf = vec![0; len as usize];
        let written: isize = func(buf.as_mut_ptr(), len as _).try_into().unwrap_or(-1);
        ensure!(written >= 0, "failed to read string in get_h5_str()");
        // the string no longer fits if it was replaced by a longer one between the two calls
        ensure!(written < len, "string was truncated in get_h5_str()");
        // SAFETY: buf contains a valid UTF-8 C string
        Ok(string_from_cstr(buf.as_ptr()))
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::ffi::c_char;
    use std::ptr;

    use libc::size_t;

    use hdf5_sys::h5e::H5Eget_msg;

    use crate::globals::H5E_CANTOPENOBJ;

    use super::{get_h5_str, string_from_cstr, to_cstring};

    /// Models a libhdf5 string getter: copies at most `size - 1` bytes of the value picked by
    /// the call counter and returns its whole length, or -1 for `None`.
    fn getter<'a>(
        values: &'a [Option<&'a str>], calls: &'a Cell<usize>,
    ) -> impl Fn(*mut c_char, size_t) -> isize + 'a {
        move |buf, size| {
            let value = values[calls.get()];
            calls.set(calls.get() + 1);
            let Some(value) = value else { return -1 };
            if !buf.is_null() && size > 0 {
                let n = value.len().min(size - 1);
                unsafe {
                    ptr::copy_nonoverlapping(value.as_ptr(), buf.cast::<u8>(), n);
                    *buf.add(n) = 0;
                }
            }
            value.len() as isize
        }
    }

    #[test]
    pub fn test_get_h5_str_checks_both_calls() {
        let get = |values: &[Option<&str>]| {
            let calls = Cell::new(0);
            unsafe { get_h5_str(getter(values, &calls)) }
        };
        assert_eq!(
            get(&[Some("/data/source.h5"), Some("/data/source.h5")]).unwrap(),
            "/data/source.h5"
        );
        assert_eq!(get(&[Some("")]).unwrap(), "");
        assert_eq!(get(&[Some("longer"), Some("short")]).unwrap(), "short");
        // the first call fails
        assert!(get(&[None]).is_err());
        // the second call fails
        assert!(get(&[Some("/data/source.h5"), None]).is_err());
        // the value grew between the calls and does not fit in the buffer
        assert!(get(&[Some("/data/a.h5"), Some("/data/a.h5.longer")]).is_err());
    }

    #[test]
    pub fn test_string_cstr() {
        let s1 = "foo".to_owned();
        let c_s1 = to_cstring(s1.clone()).unwrap();
        // SAFETY: c_s1 is a valid C string created from a String
        assert_eq!(s1, unsafe { string_from_cstr(c_s1.as_ptr()) });
        let s2 = "bar";
        let c_s2 = to_cstring(s2).unwrap();
        // SAFETY: c_s2 is a valid C string created from a String
        assert_eq!(s2, unsafe { string_from_cstr(c_s2.as_ptr()) });
    }

    #[test]
    pub fn test_get_h5_str() {
        let s = h5lock!({
            get_h5_str(|msg, size| H5Eget_msg(*H5E_CANTOPENOBJ, ptr::null_mut(), msg, size))
                .ok()
                .unwrap()
        });
        assert_eq!(s, "Can't open object");
    }
}
