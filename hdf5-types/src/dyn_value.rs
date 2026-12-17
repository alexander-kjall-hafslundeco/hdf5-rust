//! Dynamically-typed values.

use std::fmt::{self, Debug, Display};
use std::mem;
use std::ptr;
use std::slice;

use crate::h5type::{CompoundType, EnumType, FloatSize, H5Type, IntSize, TypeDescriptor, hvl_t};
use crate::string::{VarLenAscii, VarLenUnicode};

fn read_raw<T: Copy>(buf: &[u8]) -> T {
    // This check guards the unsafe read below, so it must not be a `debug_assert`.
    assert_eq!(mem::size_of::<T>(), buf.len(), "buffer length does not match the value size");
    unsafe { *(buf.as_ptr().cast::<T>()) }
}

fn write_raw<T: Copy>(out: &mut [u8], value: T) {
    // This check guards the unsafe write below, so it must not be a `debug_assert`.
    assert_eq!(mem::size_of::<T>(), out.len(), "buffer length does not match the value size");
    unsafe {
        *(out.as_mut_ptr().cast()) = value;
    }
}

/// Returns `true` if the in-memory representation of the type contains a pointer, i.e. if it
/// is, or contains, a variable-length type.
fn contains_pointers(tp: &TypeDescriptor) -> bool {
    use TypeDescriptor::*;
    match tp {
        VarLenArray(_) | VarLenAscii | VarLenUnicode => true,
        Compound(compound) => compound.fields.iter().any(|field| contains_pointers(&field.ty)),
        FixedArray(tp, _) => contains_pointers(tp),
        Integer(_) | Unsigned(_) | Float(_) | Boolean | Enum(_) | FixedAscii(_)
        | FixedUnicode(_) | Reference(_) => false,
    }
}

unsafe trait DynDrop {
    fn dyn_drop(&mut self) {}
}

unsafe trait DynClone {
    fn dyn_clone(&mut self, out: &mut [u8]);
}

/// A dynamically-typed integer.
#[derive(Copy, Clone, PartialEq, Eq)]
pub enum DynInteger {
    Int8(i8),
    Int16(i16),
    Int32(i32),
    Int64(i64),
    UInt8(u8),
    UInt16(u16),
    UInt32(u32),
    UInt64(u64),
}

impl DynInteger {
    pub(self) fn read(buf: &[u8], signed: bool, size: IntSize) -> Self {
        match (signed, size) {
            (true, IntSize::U1) => Self::Int8(read_raw(buf)),
            (true, IntSize::U2) => Self::Int16(read_raw(buf)),
            (true, IntSize::U4) => Self::Int32(read_raw(buf)),
            (true, IntSize::U8) => Self::Int64(read_raw(buf)),
            (false, IntSize::U1) => Self::UInt8(read_raw(buf)),
            (false, IntSize::U2) => Self::UInt16(read_raw(buf)),
            (false, IntSize::U4) => Self::UInt32(read_raw(buf)),
            (false, IntSize::U8) => Self::UInt64(read_raw(buf)),
        }
    }

    pub(self) fn as_u64(self) -> u64 {
        match self {
            Self::Int8(x) => x as _,
            Self::Int16(x) => x as _,
            Self::Int32(x) => x as _,
            Self::Int64(x) => x as _,
            Self::UInt8(x) => x as _,
            Self::UInt16(x) => x as _,
            Self::UInt32(x) => x as _,
            Self::UInt64(x) => x as _,
        }
    }
}

unsafe impl DynClone for DynInteger {
    fn dyn_clone(&mut self, out: &mut [u8]) {
        match self {
            Self::Int8(x) => write_raw(out, *x),
            Self::Int16(x) => write_raw(out, *x),
            Self::Int32(x) => write_raw(out, *x),
            Self::Int64(x) => write_raw(out, *x),
            Self::UInt8(x) => write_raw(out, *x),
            Self::UInt16(x) => write_raw(out, *x),
            Self::UInt32(x) => write_raw(out, *x),
            Self::UInt64(x) => write_raw(out, *x),
        }
    }
}

impl Debug for DynInteger {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match *self {
            Self::Int8(x) => Debug::fmt(&x, f),
            Self::Int16(x) => Debug::fmt(&x, f),
            Self::Int32(x) => Debug::fmt(&x, f),
            Self::Int64(x) => Debug::fmt(&x, f),
            Self::UInt8(x) => Debug::fmt(&x, f),
            Self::UInt16(x) => Debug::fmt(&x, f),
            Self::UInt32(x) => Debug::fmt(&x, f),
            Self::UInt64(x) => Debug::fmt(&x, f),
        }
    }
}

impl Display for DynInteger {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        Debug::fmt(self, f)
    }
}

impl From<DynInteger> for DynScalar {
    fn from(value: DynInteger) -> Self {
        Self::Integer(value)
    }
}

impl From<DynInteger> for DynValue<'_> {
    fn from(value: DynInteger) -> Self {
        DynScalar::Integer(value).into()
    }
}

/// A dynamically-typed floating-point value.
#[derive(Copy, Clone, PartialEq)]
pub enum DynFloat {
    #[cfg(feature = "f16")]
    Float16(::half::f16),
    Float32(f32),
    Float64(f64),
}

impl DynFloat {
    pub(self) fn read(buf: &[u8], size: FloatSize) -> Self {
        match size {
            #[cfg(feature = "f16")]
            FloatSize::U2 => Self::Float16(read_raw(buf)),
            FloatSize::U4 => Self::Float32(read_raw(buf)),
            FloatSize::U8 => Self::Float64(read_raw(buf)),
        }
    }
}

unsafe impl DynClone for DynFloat {
    fn dyn_clone(&mut self, out: &mut [u8]) {
        match self {
            #[cfg(feature = "f16")]
            Self::Float16(x) => write_raw(out, *x),
            Self::Float32(x) => write_raw(out, *x),
            Self::Float64(x) => write_raw(out, *x),
        }
    }
}

impl Debug for DynFloat {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match *self {
            #[cfg(feature = "f16")]
            Self::Float16(x) => Debug::fmt(&x, f),
            Self::Float32(x) => Debug::fmt(&x, f),
            Self::Float64(x) => Debug::fmt(&x, f),
        }
    }
}

impl Display for DynFloat {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        Debug::fmt(self, f)
    }
}

impl From<DynFloat> for DynScalar {
    fn from(value: DynFloat) -> Self {
        Self::Float(value)
    }
}

impl From<DynFloat> for DynValue<'_> {
    fn from(value: DynFloat) -> Self {
        DynScalar::Float(value).into()
    }
}

/// A dynamically-typed scalar value.
#[derive(Copy, Clone, PartialEq)]
pub enum DynScalar {
    Integer(DynInteger),
    Float(DynFloat),
    Boolean(bool),
}

unsafe impl DynClone for DynScalar {
    fn dyn_clone(&mut self, out: &mut [u8]) {
        match self {
            Self::Integer(x) => x.dyn_clone(out),
            Self::Float(x) => x.dyn_clone(out),
            Self::Boolean(x) => write_raw(out, *x),
        }
    }
}

impl Debug for DynScalar {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Self::Integer(x) => Debug::fmt(&x, f),
            Self::Float(x) => Debug::fmt(&x, f),
            Self::Boolean(x) => Debug::fmt(&x, f),
        }
    }
}

impl Display for DynScalar {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        Debug::fmt(self, f)
    }
}

impl From<DynScalar> for DynValue<'static> {
    fn from(value: DynScalar) -> Self {
        DynValue::Scalar(value)
    }
}

/// A dynamically-typed enumeration value.
#[derive(Copy, Clone)]
pub struct DynEnum<'a> {
    tp: &'a EnumType,
    value: DynInteger,
}

impl<'a> DynEnum<'a> {
    pub fn new(tp: &'a EnumType, value: DynInteger) -> Self {
        Self { tp, value }
    }

    pub fn name(&self) -> Option<&str> {
        let value = self.value.as_u64();
        for member in &self.tp.members {
            if member.value == value {
                return Some(&member.name);
            }
        }
        None
    }
}

unsafe impl DynClone for DynEnum<'_> {
    fn dyn_clone(&mut self, out: &mut [u8]) {
        self.value.dyn_clone(out);
    }
}

impl PartialEq for DynEnum<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.value == other.value
    }
}

impl Eq for DynEnum<'_> {}

impl Debug for DynEnum<'_> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self.name() {
            Some(name) => f.write_str(name),
            None => Debug::fmt(&self.value, f),
        }
    }
}

impl Display for DynEnum<'_> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        Debug::fmt(self, f)
    }
}

impl<'a> From<DynEnum<'a>> for DynValue<'a> {
    fn from(value: DynEnum<'a>) -> Self {
        DynValue::Enum(value)
    }
}

/// A dynamically-typed compound value.
pub struct DynCompound<'a> {
    tp: &'a CompoundType,
    buf: &'a [u8],
}

impl<'a> DynCompound<'a> {
    /// Constructs a new `DynCompound` from a `CompoundType` and a byte slice.
    ///
    /// # Safety
    ///
    /// Every field of `tp` is read from `buf` as by [`DynValue::new`], so `buf` must satisfy
    /// the safety requirements of [`DynValue::new`] for the type descriptor of each field at
    /// the offset of that field.
    ///
    /// # Panics
    ///
    /// Panics if the length of `buf` is not equal to the size of `tp`.
    pub unsafe fn new(tp: &'a CompoundType, buf: &'a [u8]) -> Self {
        assert_eq!(tp.size, buf.len(), "buffer length does not match the compound type size");
        Self { tp, buf }
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, DynValue<'a>)> {
        self.tp.fields.iter().map(move |field| {
            (
                field.name.as_ref(),
                // SAFETY: guaranteed by the caller of `DynCompound::new`
                unsafe {
                    DynValue::new(
                        &field.ty,
                        &self.buf[field.offset..(field.offset + field.ty.size())],
                    )
                },
            )
        })
    }
}

unsafe impl DynDrop for DynCompound<'_> {
    fn dyn_drop(&mut self) {
        for (_, mut value) in self.iter() {
            value.dyn_drop();
        }
    }
}

unsafe impl DynClone for DynCompound<'_> {
    fn dyn_clone(&mut self, out: &mut [u8]) {
        assert_eq!(out.len(), self.tp.size);
        for (i, (_, mut value)) in self.iter().enumerate() {
            let field = &self.tp.fields[i];
            value.dyn_clone(&mut out[field.offset..(field.offset + field.ty.size())]);
        }
    }
}

impl PartialEq for DynCompound<'_> {
    fn eq(&self, other: &Self) -> bool {
        let (mut it1, mut it2) = (self.iter(), other.iter());
        loop {
            match (it1.next(), it2.next()) {
                (Some(v1), Some(v2)) => {
                    if v1 != v2 {
                        return false;
                    }
                }
                (None, None) => return true,
                _ => return false,
            }
        }
    }
}

struct RawStr<'a>(&'a str);

impl Debug for RawStr<'_> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(self.0)
    }
}

impl Debug for DynCompound<'_> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let mut b = f.debug_map();
        for (name, value) in self.iter() {
            b.entry(&RawStr(name), &value);
        }
        b.finish()
    }
}

impl Display for DynCompound<'_> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        Debug::fmt(self, f)
    }
}

impl<'a> From<DynCompound<'a>> for DynValue<'a> {
    fn from(value: DynCompound<'a>) -> Self {
        DynValue::Compound(value)
    }
}

/// A dynamically-typed array.
pub struct DynArray<'a> {
    tp: &'a TypeDescriptor,
    buf: &'a [u8],
    len: Option<usize>,
}

impl<'a> DynArray<'a> {
    /// Constructs a new `DynArray` of elements of type `tp`.
    ///
    /// If `len` is `Some(n)`, `buf` holds the `n` elements of a fixed-size array. If `len` is
    /// `None`, `buf` holds the `hvl_t` (length and pointer) of a variable-length array.
    ///
    /// # Safety
    ///
    /// - If `len` is `None`, the pointer stored in `buf` must either be null, or be valid for
    ///   reads of `length * tp.size()` bytes for the lifetime `'a`, where `length` is the
    ///   length stored in `buf`.
    /// - Every element (stored in `buf`, or behind the pointer stored in `buf`) must satisfy
    ///   the safety requirements of [`DynValue::new`] for the type descriptor `tp`.
    ///
    /// # Panics
    ///
    /// Panics if the length of `buf` is not equal to `n * tp.size()` (for `Some(n)`) or to the
    /// size of `hvl_t` (for `None`).
    pub unsafe fn new(tp: &'a TypeDescriptor, buf: &'a [u8], len: Option<usize>) -> Self {
        let expected = match len {
            Some(len) => len.checked_mul(tp.size()).expect("array size overflows usize"),
            None => mem::size_of::<hvl_t>(),
        };
        assert_eq!(expected, buf.len(), "buffer length does not match the array size");
        Self { tp, buf, len }
    }

    fn get_ptr(&self) -> *const u8 {
        match self.len {
            Some(_) => self.buf.as_ptr(),
            None => read_raw::<hvl_t>(self.buf).ptr as *const u8,
        }
    }

    fn get_len(&self) -> usize {
        match self.len {
            Some(len) => len,
            None => read_raw::<hvl_t>(self.buf).len,
        }
    }

    fn byte_len(&self) -> usize {
        self.get_len().checked_mul(self.tp.size()).expect("array size overflows usize")
    }

    pub fn iter(&self) -> impl Iterator<Item = DynValue<'_>> {
        let size = self.tp.size();
        let (buf, len) = match self.len {
            // The elements are stored inline: never look beyond the borrowed buffer.
            Some(len) => (&self.buf[..self.byte_len()], len),
            None => {
                let ptr = self.get_ptr();
                if ptr.is_null() {
                    ([].as_ref(), 0)
                } else {
                    (unsafe { slice::from_raw_parts(ptr, self.byte_len()) }, self.get_len())
                }
            }
        };
        // SAFETY: guaranteed by the caller of `DynArray::new`
        (0..len).map(move |i| unsafe { DynValue::new(self.tp, &buf[(i * size)..((i + 1) * size)]) })
    }
}

unsafe impl DynDrop for DynArray<'_> {
    fn dyn_drop(&mut self) {
        for mut value in self.iter() {
            value.dyn_drop();
        }
        if self.len.is_none() && !self.get_ptr().is_null() {
            unsafe {
                crate::free(self.get_ptr() as *mut _);
            }
        }
    }
}

unsafe impl DynClone for DynArray<'_> {
    fn dyn_clone(&mut self, out: &mut [u8]) {
        let (ptr, size) = (self.get_ptr(), self.tp.size());
        let out = if self.len.is_none() {
            // This check guards the unsafe write below, so it must not be a `debug_assert`.
            assert_eq!(out.len(), mem::size_of::<hvl_t>());
            if self.get_ptr().is_null() {
                return;
            }
            let nbytes = self.byte_len();
            unsafe {
                let dst = crate::malloc(nbytes).cast();
                ptr::copy_nonoverlapping(ptr, dst, nbytes);
                // Alignment is always at least usize for pointers from `hdf5-c`
                let outptr = out.as_mut_ptr().cast::<hvl_t>();
                ptr::write(ptr::addr_of_mut!((*outptr).ptr), dst.cast());
                slice::from_raw_parts_mut(dst, nbytes)
            }
        } else {
            out
        };
        assert_eq!(out.len(), self.byte_len());
        for (i, mut value) in self.iter().enumerate() {
            value.dyn_clone(&mut out[(i * size)..((i + 1) * size)]);
        }
    }
}

impl PartialEq for DynArray<'_> {
    fn eq(&self, other: &Self) -> bool {
        let (mut it1, mut it2) = (self.iter(), other.iter());
        loop {
            match (it1.next(), it2.next()) {
                (Some(v1), Some(v2)) => {
                    if v1 != v2 {
                        return false;
                    }
                }
                (None, None) => return true,
                _ => return false,
            }
        }
    }
}

impl Debug for DynArray<'_> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let mut b = f.debug_list();
        for value in self.iter() {
            b.entry(&value);
        }
        b.finish()
    }
}

impl Display for DynArray<'_> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        Debug::fmt(self, f)
    }
}

impl<'a> From<DynArray<'a>> for DynValue<'a> {
    fn from(value: DynArray<'a>) -> Self {
        DynValue::Array(value)
    }
}

/// A fixed-length string with a dynamic encoding.
pub struct DynFixedString<'a> {
    buf: &'a [u8],
    unicode: bool,
}

impl<'a> DynFixedString<'a> {
    pub fn new(buf: &'a [u8], unicode: bool) -> Self {
        Self { buf, unicode }
    }

    pub fn raw_len(&self) -> usize {
        self.buf.iter().rev().skip_while(|&c| *c == 0).count()
    }

    pub fn get_buf(&self) -> &[u8] {
        &self.buf[..self.raw_len()]
    }
}

unsafe impl DynClone for DynFixedString<'_> {
    fn dyn_clone(&mut self, out: &mut [u8]) {
        debug_assert_eq!(self.buf.len(), out.len());
        out.clone_from_slice(self.buf);
    }
}

impl PartialEq for DynFixedString<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.unicode == other.unicode && self.get_buf() == other.get_buf()
    }
}

impl Eq for DynFixedString<'_> {}

impl Debug for DynFixedString<'_> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let s = unsafe { std::str::from_utf8_unchecked(self.get_buf()) };
        Debug::fmt(&s, f)
    }
}

impl Display for DynFixedString<'_> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        Debug::fmt(self, f)
    }
}

impl<'a> From<DynFixedString<'a>> for DynString<'a> {
    fn from(value: DynFixedString<'a>) -> Self {
        DynString::Fixed(value)
    }
}

impl<'a> From<DynFixedString<'a>> for DynValue<'a> {
    fn from(value: DynFixedString<'a>) -> Self {
        DynString::Fixed(value).into()
    }
}

/// A variable-length string with a dynamic encoding.
pub struct DynVarLenString<'a> {
    buf: &'a [u8],
    unicode: bool,
}

impl<'a> DynVarLenString<'a> {
    /// Constructs a new `DynVarLenString` from a buffer holding a pointer to a C string.
    ///
    /// # Safety
    ///
    /// The pointer stored in `buf` must either be null, or point to a nul-terminated string
    /// which is valid for reads up to and including the terminating nul byte, and which is
    /// not modified, for the lifetime `'a`.
    ///
    /// # Panics
    ///
    /// Panics if `buf` is not exactly the size of a pointer.
    pub unsafe fn new(buf: &'a [u8], unicode: bool) -> Self {
        // `as_ascii()` / `as_unicode()` reinterpret the buffer as a pointer-sized struct,
        // which is only in bounds if the buffer has exactly that size.
        assert_eq!(buf.len(), mem::size_of::<*const u8>(), "buffer is not pointer-sized");
        Self { buf, unicode }
    }

    fn get_ptr(&self) -> *const u8 {
        if self.unicode { self.as_unicode().as_ptr() } else { self.as_ascii().as_ptr() }
    }

    fn raw_len(&self) -> usize {
        if self.unicode {
            self.as_unicode().as_bytes().len()
        } else {
            self.as_ascii().as_bytes().len()
        }
    }

    fn as_ascii(&self) -> &VarLenAscii {
        // Alignment is always at least usize for pointers from `hdf5-c`
        unsafe { &*(self.buf.as_ptr().cast::<VarLenAscii>()) }
    }

    fn as_unicode(&self) -> &VarLenUnicode {
        // Alignment is always at least usize for pointers from `hdf5-c`
        unsafe { &*(self.buf.as_ptr().cast::<VarLenUnicode>()) }
    }
}

unsafe impl DynDrop for DynVarLenString<'_> {
    fn dyn_drop(&mut self) {
        if !self.get_ptr().is_null() {
            unsafe {
                crate::free(self.get_ptr() as *mut _);
            }
        }
    }
}

unsafe impl DynClone for DynVarLenString<'_> {
    fn dyn_clone(&mut self, out: &mut [u8]) {
        // This check guards the unsafe write below, so it must not be a `debug_assert`.
        assert_eq!(out.len(), mem::size_of::<usize>());
        if !self.get_ptr().is_null() {
            unsafe {
                let raw_len = self.raw_len();
                let dst = crate::malloc(raw_len + 1).cast();
                ptr::copy_nonoverlapping(self.get_ptr(), dst, raw_len);
                dst.add(raw_len).write(0);
                // Alignment is always at least usize for pointers from `hdf5-c`
                let outptr = out.as_mut_ptr().cast::<*const u8>();
                ptr::write(outptr, dst.cast());
            }
        }
    }
}

impl PartialEq for DynVarLenString<'_> {
    fn eq(&self, other: &Self) -> bool {
        match (self.unicode, other.unicode) {
            (true, true) => self.as_unicode() == other.as_unicode(),
            (false, false) => self.as_ascii() == other.as_ascii(),
            _ => false,
        }
    }
}

impl Eq for DynVarLenString<'_> {}

impl Debug for DynVarLenString<'_> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        if self.unicode {
            Debug::fmt(&self.as_unicode(), f)
        } else {
            Debug::fmt(&self.as_ascii(), f)
        }
    }
}

impl Display for DynVarLenString<'_> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        Debug::fmt(self, f)
    }
}

impl<'a> From<DynVarLenString<'a>> for DynString<'a> {
    fn from(value: DynVarLenString<'a>) -> Self {
        DynString::VarLen(value)
    }
}

impl<'a> From<DynVarLenString<'a>> for DynValue<'a> {
    fn from(value: DynVarLenString<'a>) -> Self {
        DynString::VarLen(value).into()
    }
}

/// A dynamically-typed string.
#[derive(PartialEq, Eq)]
pub enum DynString<'a> {
    Fixed(DynFixedString<'a>),
    VarLen(DynVarLenString<'a>),
}

unsafe impl DynDrop for DynString<'_> {
    fn dyn_drop(&mut self) {
        if let DynString::VarLen(string) = self {
            string.dyn_drop();
        }
    }
}

unsafe impl DynClone for DynString<'_> {
    fn dyn_clone(&mut self, out: &mut [u8]) {
        match self {
            Self::Fixed(x) => x.dyn_clone(out),
            Self::VarLen(x) => x.dyn_clone(out),
        }
    }
}

impl Debug for DynString<'_> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Self::Fixed(x) => Debug::fmt(&x, f),
            Self::VarLen(x) => Debug::fmt(&x, f),
        }
    }
}

impl Display for DynString<'_> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        Debug::fmt(self, f)
    }
}

impl<'a> From<DynString<'a>> for DynValue<'a> {
    fn from(value: DynString<'a>) -> Self {
        DynValue::String(value)
    }
}

/// A borrowed value with dynamic type.
#[derive(PartialEq)]
pub enum DynValue<'a> {
    Scalar(DynScalar),
    Enum(DynEnum<'a>),
    Compound(DynCompound<'a>),
    Array(DynArray<'a>),
    String(DynString<'a>),
}

impl<'a> DynValue<'a> {
    /// Constructs a new `DynValue` from a `TypeDescriptor` and a byte slice, which holds
    /// exactly one value of type `tp` in its in-memory representation.
    ///
    /// For type descriptors which do not contain any variable-length types, the safe
    /// [`DynValue::try_new`] can be used instead.
    ///
    /// # Safety
    ///
    /// The in-memory representation of the variable-length types (`VarLenArray`, `VarLenAscii`
    /// and `VarLenUnicode`) contains a pointer, which is followed when the value is
    /// formatted, compared or iterated over. This also applies to variable-length types that
    /// are nested in compounds or arrays, including the elements of variable-length arrays.
    /// For the lifetime `'a`, the caller must guarantee that:
    ///
    /// - the pointer of every `VarLenAscii` and `VarLenUnicode` in `buf` is either null, or
    ///   points to a nul-terminated string which is valid for reads up to and including the
    ///   terminating nul byte;
    /// - the pointer of every `VarLenArray` in `buf` is either null, or valid for reads of
    ///   `length * size` bytes, where `length` is the length stored next to the pointer and
    ///   `size` is the size of the element type, and each of these elements satisfies these
    ///   requirements for the element type;
    /// - the memory behind these pointers is not modified or freed.
    ///
    /// This holds for data which has been read by the HDF5 library and has not been reclaimed
    /// yet, and for the bytes of a live value of a type whose `H5Type::type_descriptor()` is
    /// `tp`. It does not hold for arbitrary bytes.
    ///
    /// # Panics
    ///
    /// Panics if the length of `buf` is not equal to `tp.size()`.
    pub unsafe fn new(tp: &'a TypeDescriptor, buf: &'a [u8]) -> Self {
        assert_eq!(tp.size(), buf.len(), "buffer length does not match the type descriptor size");

        // SAFETY: the requirements of the constructors below are a subset of the requirements
        // of this function.
        unsafe { Self::new_unchecked(tp, buf) }
    }

    /// Constructs a new `DynValue` from a `TypeDescriptor` and a byte slice, which holds
    /// exactly one value of type `tp` in its in-memory representation.
    ///
    /// Returns `None` if the length of `buf` is not equal to `tp.size()`, or if `tp` contains
    /// a variable-length type (`VarLenArray`, `VarLenAscii` or `VarLenUnicode`, also when
    /// nested in compounds or arrays). The representation of these types contains pointers
    /// which can not be validated, use the unsafe [`DynValue::new`] for them.
    pub fn try_new(tp: &'a TypeDescriptor, buf: &'a [u8]) -> Option<Self> {
        if tp.size() != buf.len() || contains_pointers(tp) {
            return None;
        }
        // SAFETY: `buf` has the size of `tp`, and `tp` does not contain any type with a
        // pointer in its representation, so there is nothing the caller has to guarantee.
        Some(unsafe { Self::new_unchecked(tp, buf) })
    }

    /// # Safety
    ///
    /// See [`DynValue::new`]; in addition the length of `buf` must be equal to `tp.size()`.
    unsafe fn new_unchecked(tp: &'a TypeDescriptor, buf: &'a [u8]) -> Self {
        use TypeDescriptor::*;

        match tp {
            Integer(size) | Unsigned(size) => DynInteger::read(buf, true, *size).into(),
            Float(size) => DynFloat::read(buf, *size).into(),
            Boolean => DynScalar::Boolean(read_raw(buf)).into(),
            Enum(tp) => DynEnum::new(tp, DynInteger::read(buf, tp.signed, tp.size)).into(),
            Compound(tp) => unsafe { DynCompound::new(tp, buf) }.into(),
            FixedArray(tp, n) => unsafe { DynArray::new(tp, buf, Some(*n)) }.into(),
            VarLenArray(tp) => unsafe { DynArray::new(tp, buf, None) }.into(),
            FixedAscii(_) => DynFixedString::new(buf, false).into(),
            FixedUnicode(_) => DynFixedString::new(buf, true).into(),
            VarLenAscii => unsafe { DynVarLenString::new(buf, false) }.into(),
            VarLenUnicode => unsafe { DynVarLenString::new(buf, true) }.into(),
            Reference(_x) => todo!(),
        }
    }
}

unsafe impl DynDrop for DynValue<'_> {
    fn dyn_drop(&mut self) {
        match self {
            Self::Compound(x) => x.dyn_drop(),
            Self::Array(x) => x.dyn_drop(),
            Self::String(x) => x.dyn_drop(),
            _ => (),
        }
    }
}

unsafe impl DynClone for DynValue<'_> {
    fn dyn_clone(&mut self, out: &mut [u8]) {
        match self {
            Self::Scalar(x) => x.dyn_clone(out),
            Self::Enum(x) => x.dyn_clone(out),
            Self::Compound(x) => x.dyn_clone(out),
            Self::Array(x) => x.dyn_clone(out),
            Self::String(x) => x.dyn_clone(out),
        }
    }
}

impl Debug for DynValue<'_> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Self::Scalar(x) => Debug::fmt(&x, f),
            Self::Enum(x) => Debug::fmt(&x, f),
            Self::Compound(x) => Debug::fmt(&x, f),
            Self::Array(x) => Debug::fmt(&x, f),
            Self::String(x) => Debug::fmt(&x, f),
        }
    }
}

impl Display for DynValue<'_> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        Debug::fmt(self, f)
    }
}

/// An owned value with dynamic type.
pub struct OwnedDynValue {
    tp: TypeDescriptor,
    buf: Box<[u8]>,
}

impl OwnedDynValue {
    /// Constructs a new `OwnedDynValue` from the given value.
    pub fn new<T: H5Type>(value: T) -> Self {
        let ptr = (&value as *const T).cast::<u8>();
        let len = mem::size_of_val(&value);
        let buf = unsafe { std::slice::from_raw_parts(ptr, len) };
        mem::forget(value);
        Self { tp: T::type_descriptor(), buf: buf.to_owned().into_boxed_slice() }
    }

    /// Returns a borrowed version of the contained value.
    pub fn get(&self) -> DynValue<'_> {
        // SAFETY: the buffer holds a value of type `self.tp` which is owned by `self`: it was
        // either moved in by `OwnedDynValue::new()` (relying on the `H5Type` implementation),
        // cloned from such a value, or guaranteed by the caller of `from_raw()`.
        unsafe { DynValue::new(&self.tp, &self.buf) }
    }

    /// Returns the value's type descriptor.
    pub fn type_descriptor(&self) -> &TypeDescriptor {
        &self.tp
    }

    #[doc(hidden)]
    pub unsafe fn get_buf(&self) -> &[u8] {
        &self.buf
    }

    /// # Safety
    ///
    /// `buf` must hold a value of type `tp` in its in-memory representation, and satisfy the
    /// safety requirements of [`DynValue::new`] for as long as the returned value (or a
    /// borrow of it) is alive. The returned value takes ownership of the variable-length
    /// data referenced by `buf`, which must have been allocated by the HDF5 library (or with
    /// the same allocator), as it is freed when the value is dropped.
    #[doc(hidden)]
    pub unsafe fn from_raw(tp: TypeDescriptor, buf: Box<[u8]>) -> Self {
        Self { tp, buf }
    }

    /// Tries to downcast the value to a concrete type.
    ///
    /// # Errors
    ///
    /// If the type descriptors of `self` and `T` are not equal, this will fail and return a
    /// `Result::Err` containing the original value. The same happens if the size of the
    /// contained buffer is not equal to the size of `T`.
    pub fn cast<T: H5Type>(mut self) -> Result<T, Self> {
        use mem::MaybeUninit;
        // The length check guards the unsafe copy below, so it must not be a `debug_assert`.
        if self.tp != T::type_descriptor() || self.buf.len() != mem::size_of::<T>() {
            return Err(self);
        }
        let mut out = MaybeUninit::<T>::uninit();
        unsafe {
            ptr::copy_nonoverlapping(
                self.buf.as_ptr(),
                out.as_mut_ptr().cast::<u8>(),
                self.buf.len(),
            );
        }
        // For safety we must ensure any nested structures are not live at the same time,
        // as this could cause a double free in `dyn_drop`.
        // We must deallocate only the top level of Self

        // The zero-sized array has a special case to not drop ptr if len is zero,
        // so `dyn_drop` of `DynArray` is a nop
        self.tp = <[u8; 0]>::type_descriptor();
        // We must also swap out the buffer to ensure we can create the `DynValue`
        let mut b: Box<[u8]> = Box::new([]);
        mem::swap(&mut self.buf, &mut b);

        Ok(unsafe { out.assume_init() })
    }
}

impl<T: H5Type> From<T> for OwnedDynValue {
    fn from(value: T) -> Self {
        Self::new(value)
    }
}

impl Drop for OwnedDynValue {
    fn drop(&mut self) {
        // Never panic in the destructor: if the buffer does not match the type descriptor
        // (which is only possible through misuse of `from_raw`), it can not be interpreted,
        // so leak whatever it may own instead.
        if self.tp.size() == self.buf.len() {
            self.get().dyn_drop();
        }
    }
}

impl Clone for OwnedDynValue {
    fn clone(&self) -> Self {
        let mut buf = self.buf.clone();
        self.get().dyn_clone(&mut buf);
        Self { tp: self.tp.clone(), buf }
    }
}

impl PartialEq for OwnedDynValue {
    fn eq(&self, other: &Self) -> bool {
        self.get() == other.get()
    }
}

impl Debug for OwnedDynValue {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        Debug::fmt(&self.get(), f)
    }
}

impl Display for OwnedDynValue {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        Debug::fmt(self, f)
    }
}

#[cfg(test)]
mod tests {
    use std::mem::{offset_of, size_of};
    use std::str::FromStr;

    use unindent::unindent;

    use crate::array::VarLenArray;
    use crate::h5type::{TypeDescriptor as TD, *};
    use crate::string::{FixedAscii, FixedUnicode, VarLenAscii, VarLenUnicode};

    use super::*;

    #[derive(Copy, Clone, Debug, PartialEq, Eq)]
    #[repr(i16)]
    enum Color {
        Red = -10_000,
        Green = 0,
        Blue = 10_000,
    }

    #[derive(Copy, Clone, Debug, PartialEq)]
    #[repr(C)]
    pub struct Point {
        coords: [f32; 2],
        color: Color,
        nice: bool,
    }

    #[derive(Clone, Debug, PartialEq)]
    #[repr(C)]
    struct Data {
        points: VarLenArray<Point>,
        fa: FixedAscii<5>,
        fu: FixedUnicode<5>,
        va: VarLenAscii,
        vu: VarLenUnicode,
    }

    #[derive(Clone, Debug, PartialEq)]
    #[repr(C)]
    struct BigStruct {
        ints: (i8, i16, i32, i64),
        uints: (u8, u16, u32, u64),
        floats: (f32, f64),
        data: Data,
    }

    fn td_color() -> TD {
        TD::Enum(EnumType {
            size: IntSize::U2,
            signed: true,
            members: vec![
                EnumMember { name: "Red".into(), value: -10_000i16 as _ },
                EnumMember { name: "Green".into(), value: 0 },
                EnumMember { name: "Blue".into(), value: 10_000 },
            ],
        })
    }

    fn td_point() -> TD {
        let coords = TD::FixedArray(Box::new(TD::Float(FloatSize::U4)), 2);
        TD::Compound(CompoundType {
            fields: Vec::from(
                [
                    CompoundField::new("coords", coords, offset_of!(Point, coords), 0),
                    CompoundField::new("color", td_color(), offset_of!(Point, color), 1),
                    CompoundField::new("nice", TD::Boolean, offset_of!(Point, nice), 2),
                ]
                .as_ref(),
            ),
            size: size_of::<Point>(),
        })
    }

    fn td_data() -> TD {
        let points = TD::VarLenArray(Box::new(td_point()));
        TD::Compound(CompoundType {
            fields: Vec::from(
                [
                    CompoundField::new("points", points, offset_of!(Data, points), 0),
                    CompoundField::new("fa", TD::FixedAscii(5), offset_of!(Data, fa), 1),
                    CompoundField::new("fu", TD::FixedUnicode(5), offset_of!(Data, fu), 2),
                    CompoundField::new("va", TD::VarLenAscii, offset_of!(Data, va), 3),
                    CompoundField::new("vu", TD::VarLenUnicode, offset_of!(Data, vu), 4),
                ]
                .as_ref(),
            ),
            size: size_of::<Data>(),
        })
    }

    fn td_big_struct() -> TD {
        let ints = TD::Compound(CompoundType {
            fields: Vec::from(
                [
                    CompoundField::typed::<i32>("2", offset_of!((i8, i16, i32, i64), 2), 2),
                    CompoundField::typed::<i16>("1", offset_of!((i8, i16, i32, i64), 1), 1),
                    CompoundField::typed::<i8>("0", offset_of!((i8, i16, i32, i64), 0), 0),
                    CompoundField::typed::<i64>("3", offset_of!((i8, i16, i32, i64), 3), 3),
                ]
                .as_ref(),
            ),
            size: size_of::<(i8, i16, i32, i64)>(),
        });
        let uints = TD::Compound(CompoundType {
            fields: Vec::from(
                [
                    CompoundField::typed::<u32>("2", offset_of!((u8, u16, u32, u64), 2), 2),
                    CompoundField::typed::<u16>("1", offset_of!((u8, u16, u32, u64), 1), 1),
                    CompoundField::typed::<u8>("0", offset_of!((u8, u16, u32, u64), 0), 0),
                    CompoundField::typed::<u64>("3", offset_of!((u8, u16, u32, u64), 3), 3),
                ]
                .as_ref(),
            ),
            size: size_of::<(u8, u16, u32, u64)>(),
        });
        let floats = TD::Compound(CompoundType {
            fields: Vec::from(
                [
                    CompoundField::typed::<f32>("0", offset_of!((f32, f64), 0), 0),
                    CompoundField::typed::<f64>("1", offset_of!((f32, f64), 1), 1),
                ]
                .as_ref(),
            ),
            size: size_of::<(f32, f64)>(),
        });
        TD::Compound(CompoundType {
            fields: Vec::from(
                [
                    CompoundField::new("ints", ints, offset_of!(BigStruct, ints), 0),
                    CompoundField::new("uints", uints, offset_of!(BigStruct, uints), 1),
                    CompoundField::new("floats", floats, offset_of!(BigStruct, floats), 2),
                    CompoundField::new("data", td_data(), offset_of!(BigStruct, data), 3),
                ]
                .as_ref(),
            ),
            size: size_of::<BigStruct>(),
        })
    }

    fn big_struct_1() -> BigStruct {
        BigStruct {
            ints: (-10, 20, -30, 40),
            uints: (30, 40, 50, 60),
            floats: (-3.14, 2.71),
            data: Data {
                points: VarLenArray::from_slice(
                    [
                        Point { coords: [-1.0, 2.0], color: Color::Red, nice: true },
                        Point { coords: [0.1, 0.], color: Color::Green, nice: false },
                        Point { coords: [10., 0.], color: Color::Blue, nice: true },
                    ]
                    .as_ref(),
                ),
                fa: FixedAscii::from_ascii(b"12345").unwrap(),
                fu: FixedUnicode::from_str("∀").unwrap(),
                va: VarLenAscii::from_ascii(b"wat").unwrap(),
                vu: VarLenUnicode::from_str("⨁∀").unwrap(),
            },
        }
    }

    fn big_struct_2() -> BigStruct {
        BigStruct {
            ints: (1, 2, 3, 4),
            uints: (3, 4, 5, 6),
            floats: (-1., 2.),
            data: Data {
                points: VarLenArray::from_slice([].as_ref()),
                fa: FixedAscii::from_ascii(b"").unwrap(),
                fu: FixedUnicode::from_str("").unwrap(),
                va: VarLenAscii::from_ascii(b"").unwrap(),
                vu: VarLenUnicode::from_str("").unwrap(),
            },
        }
    }

    unsafe impl crate::h5type::H5Type for BigStruct {
        fn type_descriptor() -> TypeDescriptor {
            td_big_struct()
        }
    }

    #[test]
    fn test_dyn_value_from() {
        assert_eq!(OwnedDynValue::from(-42i16), OwnedDynValue::new(-42i16));
        let s = big_struct_2();
        assert_eq!(OwnedDynValue::from(s.clone()), OwnedDynValue::new(s.clone()));
    }

    #[test]
    fn test_dyn_value_clone_drop() {
        let val1 = OwnedDynValue::new(big_struct_1());
        let val2 = OwnedDynValue::new(big_struct_2());

        assert_eq!(val1, val1);
        assert_eq!(val1.clone(), val1);
        assert_eq!(val1.clone(), val1.clone().clone());

        assert_eq!(val2, val2);
        assert_eq!(val2.clone(), val2);
        assert_eq!(val2.clone(), val2.clone().clone());

        assert_ne!(val1, val2);
        assert_ne!(val2, val1);
    }

    #[test]
    #[should_panic(expected = "does not match")]
    fn test_dyn_value_new_short_integer() {
        let _ = unsafe { DynValue::new(&TD::Integer(IntSize::U8), &[0u8; 1]) };
    }

    #[test]
    #[should_panic(expected = "does not match")]
    fn test_dyn_value_new_short_fixed_array() {
        let tp = TD::FixedArray(Box::new(TD::Unsigned(IntSize::U1)), 64);
        let _ = format!("{:?}", unsafe { DynValue::new(&tp, &[0u8; 1]) });
    }

    #[test]
    #[should_panic(expected = "does not match")]
    fn test_dyn_array_short_fixed_array() {
        let tp = TD::Unsigned(IntSize::U1);
        let _ = format!("{:?}", unsafe { DynArray::new(&tp, &[0u8; 1], Some(64)) });
    }

    #[test]
    #[should_panic(expected = "does not match")]
    fn test_dyn_array_short_varlen_array() {
        let tp = TD::Unsigned(IntSize::U1);
        let _ = format!("{:?}", unsafe { DynArray::new(&tp, &[0u8; 8], None) });
    }

    #[test]
    #[should_panic(expected = "does not match")]
    fn test_dyn_value_new_short_varlen_string() {
        let _ = unsafe { DynValue::new(&TD::VarLenAscii, &[0u8; 1]) };
    }

    #[test]
    #[should_panic(expected = "not pointer-sized")]
    fn test_dyn_varlen_string_short() {
        let _ = unsafe { DynVarLenString::new(&[0u8; 1], true) };
    }

    #[test]
    #[should_panic(expected = "does not match")]
    fn test_dyn_compound_short() {
        let TD::Compound(tp) = td_point() else { unreachable!() };
        let _ = format!("{:?}", unsafe { DynCompound::new(&tp, &[0u8; 1]) });
    }

    #[test]
    fn test_dyn_value_try_new() {
        // plain data can be viewed without `unsafe`
        let tp = TD::Integer(IntSize::U4);
        let buf = 7i32.to_ne_bytes();
        assert_eq!(format!("{}", DynValue::try_new(&tp, &buf).unwrap()), "7");
        let tp = TD::FixedArray(Box::new(TD::Integer(IntSize::U2)), 2);
        let buf = [1i16.to_ne_bytes(), 2i16.to_ne_bytes()].concat();
        assert_eq!(format!("{}", DynValue::try_new(&tp, &buf).unwrap()), "[1, 2]");
        let tp = TD::Compound(CompoundType {
            fields: vec![
                CompoundField::typed::<i8>("a", 0, 0),
                CompoundField::new("s", TD::FixedAscii(3), 1, 1),
            ],
            size: 4,
        });
        assert_eq!(
            format!("{}", DynValue::try_new(&tp, b"\x05abc").unwrap()),
            "{a: 5, s: \"abc\"}"
        );

        // a buffer of the wrong size is rejected
        assert!(DynValue::try_new(&TD::Integer(IntSize::U8), &[0u8; 1]).is_none());
        assert!(DynValue::try_new(&TD::Integer(IntSize::U1), &[0u8; 2]).is_none());
        assert!(DynValue::try_new(&TD::FixedAscii(3), &[0u8; 2]).is_none());

        // types with pointers are rejected, even if the buffer has the right size and the
        // pointers are null
        let varlen = [
            TD::VarLenAscii,
            TD::VarLenUnicode,
            TD::VarLenArray(Box::new(TD::Unsigned(IntSize::U1))),
        ];
        for inner in varlen {
            let nested = [
                inner.clone(),
                TD::FixedArray(Box::new(inner.clone()), 2),
                TD::FixedArray(Box::new(TD::FixedArray(Box::new(inner.clone()), 1)), 1),
                TD::Compound(CompoundType {
                    fields: vec![
                        CompoundField::typed::<u64>("a", 0, 0),
                        CompoundField::new("b", inner.clone(), 8, 1),
                    ],
                    size: 8 + inner.size(),
                }),
            ];
            for tp in nested {
                assert!(contains_pointers(&tp));
                let buf = vec![0u8; tp.size()];
                assert!(DynValue::try_new(&tp, &buf).is_none(), "{tp:?}");
                // the unsafe constructor accepts them
                let _ = format!("{:?}", unsafe { DynValue::new(&tp, &buf) });
            }
        }
    }

    #[test]
    fn test_dyn_value_null_varlen() {
        // a null pointer with a non-zero length must not be dereferenced
        let mut buf = [0u8; size_of::<hvl_t>()];
        buf[offset_of!(hvl_t, len)..][..size_of::<usize>()].copy_from_slice(&3usize.to_ne_bytes());
        let tp = TD::VarLenArray(Box::new(TD::Integer(IntSize::U4)));
        assert_eq!(format!("{:?}", unsafe { DynValue::new(&tp, &buf) }), "[]");
        buf[offset_of!(hvl_t, len)..][..size_of::<usize>()]
            .copy_from_slice(&usize::MAX.to_ne_bytes());
        assert_eq!(format!("{:?}", unsafe { DynValue::new(&tp, &buf) }), "[]");
    }

    #[test]
    fn test_owned_dyn_value_size_mismatch() {
        use std::panic::{AssertUnwindSafe, catch_unwind};

        // too long: must not be copied into a `u64`
        let val =
            unsafe { OwnedDynValue::from_raw(TD::Unsigned(IntSize::U8), Box::new([1u8; 64])) };
        let val = val.cast::<u64>().unwrap_err();
        // must not panic (or abort) when dropped
        drop(val);

        // too short: must not be written to (or read from) out of bounds
        for tp in [
            TD::Unsigned(IntSize::U8),
            TD::VarLenUnicode,
            TD::VarLenArray(Box::new(TD::Unsigned(IntSize::U1))),
        ] {
            let val = unsafe { OwnedDynValue::from_raw(tp, Box::new([0u8; 1])) };
            assert!(catch_unwind(AssertUnwindSafe(|| val.clone())).is_err());
            assert!(catch_unwind(AssertUnwindSafe(|| format!("{val:?}"))).is_err());
            drop(val);
        }
    }

    #[test]
    fn test_dyn_value_display() {
        let val1 = OwnedDynValue::new(big_struct_1());
        let val2 = OwnedDynValue::new(big_struct_2());

        let val1_flat = unindent(
            "\
             {ints: {2: -30, 1: 20, 0: -10, 3: 40}, \
             uints: {2: 50, 1: 40, 0: 30, 3: 60}, \
             floats: {0: -3.14, 1: 2.71}, \
             data: {points: [{coords: [-1.0, 2.0], color: Red, nice: true}, \
             {coords: [0.1, 0.0], color: Green, nice: false}, \
             {coords: [10.0, 0.0], color: Blue, nice: true}], \
             fa: \"12345\", fu: \"∀\", va: \"wat\", vu: \"⨁∀\"}}",
        );

        let val1_nice = unindent(
            r#"
        {
            ints: {
                2: -30,
                1: 20,
                0: -10,
                3: 40,
            },
            uints: {
                2: 50,
                1: 40,
                0: 30,
                3: 60,
            },
            floats: {
                0: -3.14,
                1: 2.71,
            },
            data: {
                points: [
                    {
                        coords: [
                            -1.0,
                            2.0,
                        ],
                        color: Red,
                        nice: true,
                    },
                    {
                        coords: [
                            0.1,
                            0.0,
                        ],
                        color: Green,
                        nice: false,
                    },
                    {
                        coords: [
                            10.0,
                            0.0,
                        ],
                        color: Blue,
                        nice: true,
                    },
                ],
                fa: "12345",
                fu: "∀",
                va: "wat",
                vu: "⨁∀",
            },
        }"#,
        );

        let val2_flat = unindent(
            "\
             {ints: {2: 3, 1: 2, 0: 1, 3: 4}, \
             uints: {2: 5, 1: 4, 0: 3, 3: 6}, \
             floats: {0: -1.0, 1: 2.0}, \
             data: {points: [], fa: \"\", fu: \"\", va: \"\", vu: \"\"}}",
        );

        let val2_nice = unindent(
            r#"
            {
                ints: {
                    2: 3,
                    1: 2,
                    0: 1,
                    3: 4,
                },
                uints: {
                    2: 5,
                    1: 4,
                    0: 3,
                    3: 6,
                },
                floats: {
                    0: -1.0,
                    1: 2.0,
                },
                data: {
                    points: [],
                    fa: "",
                    fu: "",
                    va: "",
                    vu: "",
                },
            }"#,
        );

        assert_eq!(format!("{}", val1), val1_flat);
        assert_eq!(format!("{:?}", val1), val1_flat);
        assert_eq!(format!("{:#?}", val1.clone()), val1_nice);

        assert_eq!(format!("{}", val2), val2_flat);
        assert_eq!(format!("{:?}", val2), val2_flat);
        assert_eq!(format!("{:#?}", val2.clone()), val2_nice);
    }
}
