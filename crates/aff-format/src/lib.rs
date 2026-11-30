pub mod reader;
pub mod writer;

use std::io;
use thiserror::Error;

pub use reader::{ExpertView, MatrixView, AffReader};
pub use writer::{AffWriter, ExpertData, LayerDecl, MatrixData, TensorDecl};

#[derive(Debug, Error)]
pub enum FormatError {
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
    #[error("{0}")]
    Invalid(String),
}
