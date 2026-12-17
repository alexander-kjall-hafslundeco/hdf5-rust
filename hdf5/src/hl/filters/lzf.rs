use std::ptr::{self, addr_of_mut};
use std::slice;
use std::sync::LazyLock;

use lzf_sys::{LZF_VERSION, lzf_compress, lzf_decompress};

use hdf5_sys::h5p::{H5Pget_chunk, H5Pget_filter_by_id2, H5Pmodify_filter};
use hdf5_sys::h5t::H5Tget_size;
use hdf5_sys::h5z::{H5Z_CLASS_T_VERS, H5Z_FLAG_REVERSE, H5Z_class2_t, H5Z_filter_t, H5Zregister};

use crate::error::H5ErrorCode;
use crate::globals::{H5E_CALLBACK, H5E_PLIST};
use crate::internal_prelude::*;

const LZF_FILTER_NAME: &[u8] = b"lzf\0";
pub const LZF_FILTER_ID: H5Z_filter_t = 32000;
const LZF_FILTER_VERSION: c_uint = 4;

const LZF_FILTER_INFO: &H5Z_class2_t = &H5Z_class2_t {
    version: H5Z_CLASS_T_VERS as _,
    id: LZF_FILTER_ID,
    encoder_present: 1,
    decoder_present: 1,
    name: LZF_FILTER_NAME.as_ptr().cast(),
    can_apply: None,
    set_local: Some(set_local_lzf),
    filter: Some(filter_lzf),
};

static LZF_INIT: LazyLock<Result<(), &'static str>> = LazyLock::new(|| {
    let ret = unsafe { H5Zregister((LZF_FILTER_INFO as *const H5Z_class2_t).cast()) };
    if H5ErrorCode::is_err_code(ret) {
        return Err("Can't register LZF filter");
    }
    Ok(())
});

pub fn register_lzf() -> Result<(), &'static str> {
    *LZF_INIT
}

extern "C" fn set_local_lzf(dcpl_id: hid_t, type_id: hid_t, _space_id: hid_t) -> herr_t {
    const MAX_NDIMS: usize = 32;
    let mut flags: c_uint = 0;
    let mut nelmts: size_t = 0;
    let mut values: Vec<c_uint> = vec![0; 8];
    let ret = unsafe {
        H5Pget_filter_by_id2(
            dcpl_id,
            LZF_FILTER_ID,
            addr_of_mut!(flags),
            addr_of_mut!(nelmts),
            values.as_mut_ptr(),
            0,
            ptr::null_mut(),
            ptr::null_mut(),
        )
    };
    if ret < 0 {
        return -1;
    }
    nelmts = nelmts.max(3);
    if values[0] == 0 {
        values[0] = LZF_FILTER_VERSION;
    }
    if values[1] == 0 {
        values[1] = LZF_VERSION;
    }
    let mut chunkdims: Vec<hsize_t> = vec![0; MAX_NDIMS];
    let ndims: c_int = unsafe { H5Pget_chunk(dcpl_id, MAX_NDIMS as _, chunkdims.as_mut_ptr()) };
    if ndims < 0 {
        return -1;
    }
    if ndims > MAX_NDIMS as _ {
        h5err!("Chunk rank exceeds limit", H5E_PLIST, H5E_CALLBACK);
        return -1;
    }
    let mut bufsize: size_t = unsafe { H5Tget_size(type_id) };
    if bufsize == 0 {
        return -1;
    }
    for &chunkdim in &chunkdims[..(ndims as usize)] {
        bufsize *= chunkdim as size_t;
    }
    values[2] = bufsize as _;
    let r = unsafe { H5Pmodify_filter(dcpl_id, LZF_FILTER_ID, flags, nelmts, values.as_ptr()) };
    if r < 0 { -1 } else { 1 }
}

unsafe extern "C" fn filter_lzf(
    flags: c_uint, cd_nelmts: size_t, cd_values: *const c_uint, nbytes: size_t,
    buf_size: *mut size_t, buf: *mut *mut c_void,
) -> size_t {
    if flags & H5Z_FLAG_REVERSE == 0 {
        unsafe { filter_lzf_compress(nbytes, buf_size, buf) }
    } else {
        unsafe { filter_lzf_decompress(cd_nelmts, cd_values, nbytes, buf_size, buf) }
    }
}

unsafe fn filter_lzf_compress(
    nbytes: size_t, buf_size: *mut size_t, buf: *mut *mut c_void,
) -> size_t {
    let outbuf_size = *buf_size;
    let outbuf = libc::malloc(outbuf_size);
    if outbuf.is_null() {
        h5err!("Can't allocate compression buffer", H5E_PLIST, H5E_CALLBACK);
        return 0;
    }
    let status = lzf_compress(*buf, nbytes as _, outbuf, outbuf_size as _);
    if status == 0 {
        libc::free(outbuf);
    } else {
        libc::free(*buf);
        *buf = outbuf;
    }
    status as _
}

unsafe fn filter_lzf_decompress(
    cd_nelmts: size_t, cd_values: *const c_uint, nbytes: size_t, buf_size: *mut size_t,
    buf: *mut *mut c_void,
) -> size_t {
    let cdata = if cd_values.is_null() || cd_nelmts < 1 {
        &[]
    } else {
        slice::from_raw_parts(cd_values, cd_nelmts as _)
    };
    let mut outbuf_size = if cd_nelmts >= 3 && cdata[2] != 0 { cdata[2] as _ } else { *buf_size };
    let mut outbuf: *mut c_void;
    let mut status: c_uint;
    // lzf_decompress takes its lengths as c_uint: a length that does not fit must not be
    // truncated, or the decompressor is told a smaller size than the one allocated.
    let Ok(in_len) = c_uint::try_from(nbytes) else {
        h5err!("LZF chunk is too large", H5E_PLIST, H5E_CALLBACK);
        return 0;
    };
    loop {
        // Once the output no longer fits no retry can succeed: fail instead of growing
        // the buffer forever.
        let Ok(out_len) = c_uint::try_from(outbuf_size) else {
            h5err!("LZF decompressed chunk is too large", H5E_PLIST, H5E_CALLBACK);
            return 0;
        };
        outbuf = libc::malloc(outbuf_size);
        if outbuf.is_null() {
            h5err!("Can't allocate decompression buffer", H5E_PLIST, H5E_CALLBACK);
            return 0;
        }
        status = lzf_decompress(*buf, in_len, outbuf, out_len);
        if status != 0 {
            break;
        }
        libc::free(outbuf);
        let e = errno::errno().0;
        if e == 7 {
            let Some(size) = outbuf_size.checked_add(*buf_size) else {
                h5err!("LZF decompressed chunk is too large", H5E_PLIST, H5E_CALLBACK);
                return 0;
            };
            outbuf_size = size;
            continue;
        } else if e == 22 {
            h5err!("Invalid data for LZF decompression", H5E_PLIST, H5E_CALLBACK);
        } else {
            h5err!("Unknown LZF decompression error", H5E_PLIST, H5E_CALLBACK);
        }
        return 0;
    }
    libc::free(*buf);
    *buf = outbuf;
    *buf_size = outbuf_size as _;
    status as _
}

#[cfg(test)]
mod tests {
    use super::*;

    const N: usize = 4096;

    /// Runs the filter on a malloc'ed copy of `chunk`, telling it that the buffer holds
    /// `buf_size` bytes, and returns the output, if any.
    fn run_filter(
        flags: c_uint, cd_values: &[c_uint], chunk: &[u8], buf_size: size_t,
    ) -> Option<Vec<u8>> {
        register_lzf().unwrap();
        h5lock!({
            let mut buf = libc::malloc(chunk.len());
            assert!(!buf.is_null());
            ptr::copy_nonoverlapping(chunk.as_ptr(), buf.cast::<u8>(), chunk.len());
            let mut buf_size = buf_size;
            let ret = filter_lzf(
                flags,
                cd_values.len(),
                cd_values.as_ptr(),
                chunk.len(),
                addr_of_mut!(buf_size),
                addr_of_mut!(buf),
            );
            let out = (ret != 0).then(|| slice::from_raw_parts(buf.cast::<u8>(), ret).to_vec());
            libc::free(buf);
            out
        })
    }

    #[test]
    fn test_lzf_filter_roundtrip() {
        let data: Vec<u8> = (0..N).map(|i| (i / 16) as u8).collect();
        let cd_values = [LZF_FILTER_VERSION, LZF_VERSION, N as c_uint];
        let compressed = run_filter(0, &cd_values, &data, N).unwrap();
        assert!(compressed.len() < N);
        let out = run_filter(H5Z_FLAG_REVERSE, &cd_values, &compressed, compressed.len());
        assert_eq!(out.unwrap(), data);
        // a size hint that is too small is grown until the output fits
        for hint in [0, 1, 100] {
            let cd_values = [LZF_FILTER_VERSION, LZF_VERSION, hint];
            let out = run_filter(H5Z_FLAG_REVERSE, &cd_values, &compressed, compressed.len());
            assert_eq!(out.unwrap(), data);
        }
    }

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn test_lzf_filter_output_size_limit() {
        let data: Vec<u8> = (0..N).map(|i| (i / 16) as u8).collect();
        let cd_values = [LZF_FILTER_VERSION, LZF_VERSION, 16];
        let compressed = run_filter(0, &cd_values, &data, N).unwrap();
        // The output does not fit in the 16 hinted bytes, and the buffer size the output is
        // grown by (only used for that when decompressing) takes it past what the c_uint
        // length of lzf_decompress can express: this must fail, not retry with ever larger
        // buffers and a truncated length.
        let buf_size = c_uint::MAX as size_t - 8;
        assert!(run_filter(H5Z_FLAG_REVERSE, &cd_values, &compressed, buf_size).is_none());
    }
}
