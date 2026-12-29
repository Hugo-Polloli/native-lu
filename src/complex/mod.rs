//! Native double precision complex sparse LU.
mod matrix;
mod numeric;
mod solve;
pub use matrix::ComplexCscMatrix;
pub use numeric::ComplexLuSolver;
use std::ops::*;

#[repr(C)]
#[derive(Default, Debug, Clone, Copy, PartialEq)]
pub struct Complex64 {
    pub re: f64,
    pub im: f64,
}
pub type Complex128 = Complex64;
pub type C64 = Complex64;
const _: () = assert!(size_of::<C64>() == 16 && align_of::<C64>() == align_of::<f64>());

impl C64 {
    pub const ZERO: Self = Self::new(0., 0.);
    pub const ONE: Self = Self::new(1., 0.);
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }
    pub fn conj(self) -> Self {
        Self::new(self.re, -self.im)
    }
    pub fn norm(self) -> f64 {
        if self.im == 0. {
            self.re.abs()
        } else if self.re == 0. {
            self.im.abs()
        } else {
            self.re.hypot(self.im)
        }
    }
    pub fn abs1(self) -> f64 {
        self.re.abs() + self.im.abs()
    }
    pub fn is_finite(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }
    pub fn recip(self) -> Self {
        Self::ONE / self
    }
    pub(crate) fn maxabs(self) -> f64 {
        self.re.abs().max(self.im.abs())
    }
    pub(crate) fn scale(self, r: f64, c: f64) -> Self {
        fn one(x: f64, r: f64, c: f64) -> f64 {
            if x == 0. {
                return x;
            }
            let t = x * r;
            if t.is_normal() {
                return t * c;
            }
            let u = x * c;
            if u.is_normal() {
                return u * r;
            }
            x * (r * c)
        }
        Self::new(one(self.re, r, c), one(self.im, r, c))
    }
    /// Baudin-Smith division. Keep ratios in range even when the ratio itself
    /// rounds to zero but its product with a large numerator is representable.
    #[inline]
    pub fn div_safe(self, z: Self) -> Self {
        // Restrict the fast path to moderate components. A tiny secondary
        // component can still require the underflow-safe product below.
        let safe = |x: f64| x == 0. || (1e-70..=1e70).contains(&x.abs());
        if safe(self.re) && safe(self.im) && safe(z.re) && safe(z.im) {
            if z.re.abs() >= z.im.abs() {
                let r = z.im / z.re;
                let t = 1. / (z.re + z.im * r);
                return Self::new((self.re + self.im * r) * t, (self.im - self.re * r) * t);
            }
            let r = z.re / z.im;
            let t = 1. / (z.im + z.re * r);
            return Self::new((self.im + self.re * r) * t, (self.im * r - self.re) * t);
        }
        self.divide_extreme(z)
    }

    fn divide_extreme(self, z: Self) -> Self {
        fn adjust(x: C64) -> (C64, f64) {
            let m = x.maxabs();
            let f = if m >= f64::MAX * 0.5 {
                0.5
            } else if m <= 2. * f64::MIN_POSITIVE / (0.5 * f64::EPSILON) {
                2f64.powi(108)
            } else {
                1.
            };
            (x * f, f)
        }
        fn component(a: f64, b: f64, c: f64, d: f64, r: f64, t: f64) -> f64 {
            if r == 0. && d != 0. {
                (a + d * (b / c)) * t
            } else if b * r == 0. {
                a * t + (b * t) * r
            } else {
                (a + b * r) * t
            }
        }
        let (x, s) = adjust(self);
        let (y, u) = adjust(z);
        let flip = y.im.abs() > y.re.abs();
        let (a, b, c, d) = if flip {
            (x.im, x.re, y.im, y.re)
        } else {
            (x.re, x.im, y.re, y.im)
        };
        let r = d / c;
        let t = 1. / (c + d * r);
        let v = component(b, -a, c, d, r, t);
        Self::new(component(a, b, c, d, r, t), if flip { -v } else { v }) * (u / s)
    }
}
impl From<f64> for C64 {
    fn from(x: f64) -> Self {
        Self::new(x, 0.)
    }
}
impl Add for C64 {
    type Output = Self;
    fn add(self, b: Self) -> Self {
        Self::new(self.re + b.re, self.im + b.im)
    }
}
impl Sub for C64 {
    type Output = Self;
    fn sub(self, b: Self) -> Self {
        Self::new(self.re - b.re, self.im - b.im)
    }
}
impl Neg for C64 {
    type Output = Self;
    fn neg(self) -> Self {
        Self::new(-self.re, -self.im)
    }
}
impl Mul for C64 {
    type Output = Self;
    fn mul(self, b: Self) -> Self {
        Self::new(
            self.re * b.re - self.im * b.im,
            self.re * b.im + self.im * b.re,
        )
    }
}
impl Mul<f64> for C64 {
    type Output = Self;
    fn mul(self, b: f64) -> Self {
        Self::new(self.re * b, self.im * b)
    }
}
impl Div for C64 {
    type Output = Self;
    fn div(self, b: Self) -> Self {
        self.div_safe(b)
    }
}
impl AddAssign for C64 {
    fn add_assign(&mut self, b: Self) {
        *self = *self + b
    }
}
impl SubAssign for C64 {
    fn sub_assign(&mut self, b: Self) {
        *self = *self - b
    }
}
impl MulAssign for C64 {
    fn mul_assign(&mut self, b: Self) {
        *self = *self * b
    }
}
impl DivAssign for C64 {
    fn div_assign(&mut self, b: Self) {
        *self = *self / b
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComplexOp {
    N,
    T,
    H,
}
