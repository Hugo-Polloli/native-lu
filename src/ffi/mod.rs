//! Safe, zero-overhead C-ABI FFI layer for `native-lu`.
//!
//! Exposes opaque handles (`NativeLuHandle`), `catch_unwind` panic guards at every entry point,
//! thread-local error diagnostics, and zero-alloc `native_lu_refactor` / `native_lu_solve` fast
//! paths suitable for C/C++, Python (`ctypes`), Julia (`ccall`), and `native-spice`.

pub mod c_api;

pub use c_api::*;
