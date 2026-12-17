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
///
/// A string that does not fit is cut at the last character boundary that does, so the buffer
/// never ends in a partial UTF-8 sequence.
pub fn string_to_fixed_bytes(s: &str, buf: &mut [c_char]) {
    let mut len = s.len().min(buf.len());
    while !s.is_char_boundary(len) {
        len -= 1;
    }
    let bytes = &s.as_bytes()[..len];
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
/// a `CStr` and contain valid UTF-8. It must succeed and return the length of the string if the
/// buffer is large enough, or return a negative value if it is too small.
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
        func(buf.as_mut_ptr(), len as _);
        // SAFETY: buf contains a valid UTF-8 C string
        Ok(string_from_cstr(buf.as_ptr()))
    }
}

#[cfg(test)]
mod tests {
    use std::ptr;

    use hdf5_sys::h5e::H5Eget_msg;

    use crate::globals::H5E_CANTOPENOBJ;

    use super::{
        get_h5_str, string_from_cstr, string_from_fixed_bytes, string_to_fixed_bytes, to_cstring,
    };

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
    pub fn test_string_to_fixed_bytes() {
        // (input, buffer length, expected contents)
        let cases = [
            ("", 4, ""),
            ("abc", 4, "abc"),
            ("abcd", 4, "abcd"),
            ("abcdef", 4, "abcd"),
            ("abc\u{e9}", 5, "abc\u{e9}"),
            // the truncation point falls inside a multi-byte character
            ("abc\u{e9}", 4, "abc"),
            ("ab\u{20ac}", 4, "ab"),
            ("ab\u{20ac}", 3, "ab"),
            ("\u{1f600}", 3, ""),
            ("a\u{1f600}b", 5, "a\u{1f600}"),
            ("abc", 0, ""),
        ];
        for (s, n, expected) in cases {
            let mut buf = vec![0x7f; n];
            string_to_fixed_bytes(s, &mut buf);
            assert_eq!(string_from_fixed_bytes(&buf, n), expected, "{s:?} into {n} bytes");
            assert!(buf[expected.len()..].iter().all(|&c| c == 0));
        }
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
