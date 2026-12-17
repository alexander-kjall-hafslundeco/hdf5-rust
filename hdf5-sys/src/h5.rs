//! General purpose library functions
use std::mem;

pub use self::H5_index_t::*;
pub use self::H5_iter_order_t::*;

use crate::internal_prelude::*;

pub type herr_t = c_int;
pub type htri_t = c_int;

#[cfg(hdf5_off_t_size = "4")]
/// Signed external-file offset matching the linked HDF5 library's ABI.
pub type HDoff_t = i32;
#[cfg(hdf5_off_t_size = "8")]
/// Signed external-file offset matching the linked HDF5 library's ABI.
pub type HDoff_t = i64;

#[cfg(not(feature = "1.14.0"))]
pub type hsize_t = c_ulonglong;
#[cfg(feature = "1.14.0")]
pub type hsize_t = u64;

#[cfg(not(feature = "1.14.0"))]
pub type hssize_t = c_longlong;
#[cfg(feature = "1.14.0")]
pub type hssize_t = i64;

pub type haddr_t = u64;

#[cfg(any(all(feature = "1.10.0", have_stdbool_h), feature = "1.14.0"))]
pub type hbool_t = u8;
#[cfg(not(any(all(feature = "1.10.0", have_stdbool_h), feature = "1.14.0")))]
pub type hbool_t = c_uint;

#[repr(C)]
#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Debug)]
pub enum H5_iter_order_t {
    H5_ITER_UNKNOWN = -1,
    H5_ITER_INC = 0,
    H5_ITER_DEC = 1,
    H5_ITER_NATIVE = 2,
    H5_ITER_N = 3,
}

#[repr(C)]
#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Debug)]
pub enum H5_index_t {
    H5_INDEX_UNKNOWN = -1,
    H5_INDEX_NAME = 0,
    H5_INDEX_CRT_ORDER = 1,
    H5_INDEX_N = 2,
}

pub const H5_ITER_ERROR: c_int = -1;
pub const H5_ITER_CONT: c_int = 0;
pub const H5_ITER_STOP: c_int = 1;

pub const HADDR_UNDEF: haddr_t = !0;
pub const HADDR_MAX: haddr_t = HADDR_UNDEF - 1;

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct H5_ih_info_t {
    pub index_size: hsize_t,
    pub heap_size: hsize_t,
}

impl Default for H5_ih_info_t {
    fn default() -> Self {
        unsafe { mem::zeroed() }
    }
}

unsafe extern "C" {
    pub unsafe fn H5open() -> herr_t;
    pub unsafe fn H5close() -> herr_t;
    pub unsafe fn H5dont_atexit() -> herr_t;
    pub unsafe fn H5garbage_collect() -> herr_t;
    pub unsafe fn H5set_free_list_limits(
        reg_global_lim: c_int, reg_list_lim: c_int, arr_global_lim: c_int, arr_list_lim: c_int,
        blk_global_lim: c_int, blk_list_lim: c_int,
    ) -> herr_t;
    pub unsafe fn H5get_libversion(
        majnum: *mut c_uint, minnum: *mut c_uint, relnum: *mut c_uint,
    ) -> herr_t;
    pub unsafe fn H5check_version(majnum: c_uint, minnum: c_uint, relnum: c_uint) -> herr_t;
}

#[cfg(feature = "1.8.13")]
unsafe extern "C" {
    pub unsafe fn H5free_memory(mem: *mut c_void) -> herr_t;
}

#[cfg(feature = "1.8.15")]
unsafe extern "C" {
    pub unsafe fn H5allocate_memory(size: size_t, clear: hbool_t) -> *mut c_void;
    pub unsafe fn H5resize_memory(mem: *mut c_void, size: size_t) -> *mut c_void;
}

#[cfg(feature = "1.8.16")]
unsafe extern "C" {
    pub unsafe fn H5is_library_threadsafe(is_ts: *mut hbool_t) -> herr_t;
}

#[cfg(any(all(feature = "1.10.7", not(feature = "1.12.0")), feature = "1.12.1"))]
#[repr(C)]
pub struct H5_alloc_stats_t {
    total_alloc_bytes: c_ulonglong,
    curr_alloc_bytes: size_t,
    peak_alloc_bytes: size_t,
    max_block_size: size_t,
    total_alloc_blocks_count: size_t,
    curr_alloc_blocks_count: size_t,
    peak_alloc_blocks_count: size_t,
}

#[cfg(any(all(feature = "1.10.7", not(feature = "1.12.0")), feature = "1.12.1"))]
unsafe extern "C" {
    pub unsafe fn H5get_alloc_stats(stats: *mut H5_alloc_stats_t) -> herr_t;
    pub unsafe fn H5get_free_list_sizes(
        reg_size: *mut size_t, arr_size: *mut size_t, blk_size: *mut size_t, fac_size: *mut size_t,
    ) -> herr_t;
}

#[cfg(feature = "1.14.0")]
type H5_atclose_func_t = Option<unsafe extern "C" fn(ctx: *mut c_void)>;

#[cfg(feature = "1.14.0")]
unsafe extern "C" {
    pub unsafe fn H5atclose(func: H5_atclose_func_t, ctx: *mut c_void) -> herr_t;
    pub unsafe fn H5is_library_terminating(is_terminating: *mut hbool_t) -> herr_t;
}

#[cfg(test)]
mod tests {
    use std::ffi::CStr;

    use super::*;
    use crate::h5f::{H5F_ACC_TRUNC, H5Fclose, H5Fcreate};
    use crate::h5g::{H5Gclose, H5Gcreate2};
    use crate::h5l::{H5L_info_t, H5Literate};
    use crate::h5p::{H5P_CLS_FILE_ACCESS, H5P_DEFAULT, H5Pclose, H5Pcreate, H5Pset_fapl_core};

    unsafe extern "C" fn stop_at_b(
        _group: hid_t, name: *const c_char, _info: *const H5L_info_t, op_data: *mut c_void,
    ) -> herr_t {
        let visited = unsafe { &mut *op_data.cast::<Vec<String>>() };
        let name = unsafe { CStr::from_ptr(name) }.to_string_lossy().into_owned();
        let stop = name == "b";
        visited.push(name);
        if stop { H5_ITER_STOP } else { H5_ITER_CONT }
    }

    // H5_ITER_STOP must short-circuit an iteration successfully, see H5public.h
    #[test]
    fn iter_stop_is_not_an_error() {
        let _lock = crate::LOCK.lock();
        let mut visited: Vec<String> = Vec::new();
        let mut idx: hsize_t = 0;
        unsafe {
            H5open();
            let fapl = H5Pcreate(*H5P_CLS_FILE_ACCESS);
            assert!(fapl >= 0);
            assert!(H5Pset_fapl_core(fapl, 1 << 16, 0) >= 0);
            let file = H5Fcreate(c"h5_iter_stop.h5".as_ptr(), H5F_ACC_TRUNC, H5P_DEFAULT, fapl);
            assert!(file >= 0);
            for name in [c"a", c"b", c"c"] {
                let group = H5Gcreate2(file, name.as_ptr(), H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
                assert!(group >= 0);
                assert!(H5Gclose(group) >= 0);
            }
            let ret = H5Literate(
                file,
                H5_INDEX_NAME,
                H5_ITER_INC,
                &raw mut idx,
                Some(stop_at_b),
                (&raw mut visited).cast(),
            );
            assert_eq!(ret, H5_ITER_STOP);
            assert!(H5Fclose(file) >= 0);
            assert!(H5Pclose(fapl) >= 0);
        }
        assert_ne!(H5_ITER_STOP, H5_ITER_ERROR);
        assert_eq!(visited, ["a", "b"]);
        assert_eq!(idx, 2);
    }
}
