//! What a primitive refuses.
//!
//! Narrow, and deliberately: a primitive has no configuration and no I/O. It is
//! handed numbers, and it either works on them or says why it cannot. Mapping
//! these to a richer error type happens at the API boundary, not here.
//!
//! Math undefined on its domain returns `Option`. A describable misuse returns
//! this [`Error`]. A module whose failure needs structured data defines its
//! own, as [`crate::estimation::smoother`] does.

use alloc::string::String;
use core::fmt;

/// The result of a primitive.
pub type Result<T> = core::result::Result<T, Error>;

/// What a primitive refuses.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// A parameter is outside the range the operation is defined on.
    Domain(String),

    /// A matrix or vector has a shape the operation cannot use.
    Dimension(String),

    /// An index or range outside the operand. Unlike [`Self::Dimension`], the
    /// shapes agree but the position is invalid.
    OutOfRange(String),

    /// A matrix has no inverse or no factorisation. The shapes agree and the
    /// operation is defined; these particular numbers have no answer.
    Singular(String),

    /// Text handed to a parser does not have the form the parser reads.
    Parse(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (Self::Domain(why)
        | Self::Dimension(why)
        | Self::OutOfRange(why)
        | Self::Singular(why)
        | Self::Parse(why)) = self;
        f.write_str(why)
    }
}

impl core::error::Error for Error {}
