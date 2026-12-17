/// A scalar integer type used by `Dimension` trait for indexing.
pub type Ix = usize;

/// A trait for the shape and index types.
pub trait Dimension {
    fn ndim(&self) -> usize;

    fn dims(&self) -> Vec<Ix>;

    fn size(&self) -> Ix {
        let dims = self.dims();
        if dims.is_empty() { 1 } else { dims.iter().product() }
    }
}

impl<'a, T: Dimension + ?Sized> Dimension for &'a T {
    fn ndim(&self) -> usize {
        Dimension::ndim(*self)
    }

    fn dims(&self) -> Vec<Ix> {
        Dimension::dims(*self)
    }
}

impl Dimension for [Ix] {
    fn ndim(&self) -> usize {
        self.len()
    }

    fn dims(&self) -> Vec<Ix> {
        self.to_vec()
    }
}

impl Dimension for Vec<Ix> {
    fn ndim(&self) -> usize {
        self.len()
    }

    fn dims(&self) -> Vec<Ix> {
        self.clone()
    }
}

macro_rules! count_ty {
    () => { 0 };
    ($_i:ty, $($rest:ty,)*) => { 1 + count_ty!($($rest,)*) }
}

macro_rules! impl_tuple {
    () => (
        impl Dimension for () {
            fn ndim(&self) -> usize { 0 }
            fn dims(&self) -> Vec<Ix> { vec![] }
        }
    );

    ($head:ident: $head_ty:ty, $($tail:ident: $tail_ty:ty,)*) => (
        impl Dimension for ($head_ty, $($tail_ty,)*) {
            #[inline]
            fn ndim(&self) -> usize {
                count_ty!($head_ty, $($tail_ty,)*)
            }

            #[inline]
            fn dims(&self) -> Vec<Ix> {
                let &($head, $($tail,)*) = self;
                vec![$head, $($tail,)*]
            }
        }

        impl Dimension for [Ix; count_ty!($head_ty, $($tail_ty,)*)] {
            #[inline]
            fn ndim(&self) -> usize {
                count_ty!($head_ty, $($tail_ty,)*)
            }

            #[inline]
            fn dims(&self) -> Vec<Ix> {
                self.to_vec()
            }
        }

        impl_tuple! { $($tail: $tail_ty,)* }
    );
}

impl_tuple! {
    d0: Ix, d1: Ix, d2: Ix, d3: Ix, d4: Ix, d5: Ix, d6: Ix, d7: Ix, d8: Ix, d9: Ix, d10: Ix, d11: Ix,
}

impl Dimension for Ix {
    fn ndim(&self) -> usize {
        1
    }

    fn dims(&self) -> Vec<Ix> {
        vec![*self]
    }
}

#[cfg(test)]
pub mod tests {
    use super::{Dimension, Ix};

    #[test]
    fn test_tuple_and_array_dims() {
        assert_eq!(().ndim(), 0);
        assert_eq!(().dims(), Vec::<Ix>::new());
        assert_eq!(().size(), 1);
        assert_eq!((7,).ndim(), 1);
        assert_eq!((7,).dims(), vec![7]);
        assert_eq!((2, 1000).ndim(), 2);
        assert_eq!((2, 1000).dims(), vec![2, 1000]);
        assert_eq!((2, 3, 5).dims(), vec![2, 3, 5]);
        assert_eq!((2, 3, 5).size(), 30);
        let t = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12);
        assert_eq!(t.ndim(), 12);
        assert_eq!(t.dims(), (1..=12).collect::<Vec<Ix>>());
        assert_eq!((&t).dims(), t.dims());

        assert_eq!([7].ndim(), 1);
        assert_eq!([7].dims(), vec![7]);
        assert_eq!([2, 1000].dims(), vec![2, 1000]);
        let a = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        assert_eq!(a.ndim(), 12);
        assert_eq!(a.dims(), a.to_vec());
        assert_eq!(a.size(), 479_001_600);
    }

    // compile-time test
    #[allow(dead_code)]
    pub fn slice_as_shape(shape: &[usize]) {
        let file = crate::File::create("foo.h5").unwrap();
        file.new_dataset::<u8>().shape(shape).create("Test").unwrap();
    }
}
