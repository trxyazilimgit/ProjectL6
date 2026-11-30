//! Reads the pipeline library stored in the title's shader archive (port of `tools/shader_library.py`).
//!
//! Only the library's own layout is parsed here; nothing is decrypted.

pub mod library;

pub use library::{Compute, Graphics, Header, Layout, Library, StageRef};

/// A library that does not parse.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LibraryError(String);

impl LibraryError {
    pub(crate) fn new(msg: impl Into<String>) -> Self {
        Self(msg.into())
    }
}

impl std::fmt::Display for LibraryError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for LibraryError {}
