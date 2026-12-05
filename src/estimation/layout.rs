//! Typed column layout for a filter's state vector.

use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::fmt;
use core::marker::PhantomData;

use crate::estimation::{Matrix, MatrixView, MatrixViewMut, MeasurementModel, Vector, VectorView};
use crate::{Error, Result};

/// A named set of states with a fixed width. The labels are instance-level and
/// live in [`BoundComposition`].
pub trait StateGroup: 'static {
    /// The number of columns.
    const WIDTH: usize;

    /// A diagnostic name for the kind of states.
    const NAME: &'static str;
}

/// The `I`th `G` in one composition. Required when a composition repeats a
/// group: two bare `G`s make [`Contains`] ambiguous (E0283).
///
/// ```
/// use pnt_primitives::composition;
/// use pnt_primitives::estimation::{Composition, Nth, StateGroup};
///
/// struct Pinson15;
/// impl StateGroup for Pinson15 {
///     const WIDTH: usize = 15;
///     const NAME: &'static str = "pinson15";
/// }
/// struct Fogm;
/// impl StateGroup for Fogm {
///     const WIDTH: usize = 1;
///     const NAME: &'static str = "fogm";
/// }
///
/// // Two independent FOGM nuisance states beside one Pinson block.
/// type Blocks = composition!(Pinson15, Nth<Fogm, 0>, Nth<Fogm, 1>);
///
/// assert_eq!(Blocks::WIDTH, 17);
/// assert_eq!(Blocks::name_list(), ["pinson15", "fogm", "fogm"]);
/// assert_eq!(Blocks::width_list(), [15, 1, 1]);
/// ```
pub struct Nth<G, const I: usize>(PhantomData<fn() -> G>);

impl<G: StateGroup, const I: usize> StateGroup for Nth<G, I> {
    const WIDTH: usize = G::WIDTH;
    const NAME: &'static str = G::NAME;
}

/// The arity, column sequence, slot widths, and column offsets of a composition,
/// as a cons list `(A, (B, (C, ())))` built by [`composition!`](crate::composition).
pub trait Composition: 'static {
    /// The number of slots: the length of the label array.
    const ARITY: usize;

    /// The total states across all the slots: the column count of the Jacobian.
    const WIDTH: usize;

    /// Add the [`StateGroup::NAME`] of each slot, in column sequence.
    fn names(out: &mut Vec<&'static str>);

    /// Add the [`StateGroup::WIDTH`] of each slot, in column sequence.
    fn widths(out: &mut Vec<usize>);

    /// The group names, in column sequence.
    fn name_list() -> Vec<&'static str>;

    /// The width of each slot, in column sequence.
    fn width_list() -> Vec<usize>;
}

impl Composition for () {
    const ARITY: usize = 0;
    const WIDTH: usize = 0;
    fn names(_: &mut Vec<&'static str>) {}
    fn widths(_: &mut Vec<usize>) {}
    fn name_list() -> Vec<&'static str> {
        Vec::new()
    }
    fn width_list() -> Vec<usize> {
        Vec::new()
    }
}

impl<Head: StateGroup, Tail: Composition> Composition for (Head, Tail) {
    const ARITY: usize = 1 + Tail::ARITY;
    const WIDTH: usize = Head::WIDTH + Tail::WIDTH;
    fn names(out: &mut Vec<&'static str>) {
        out.push(Head::NAME);
        Tail::names(out);
    }
    fn widths(out: &mut Vec<usize>) {
        out.push(Head::WIDTH);
        Tail::widths(out);
    }
    fn name_list() -> Vec<&'static str> {
        let mut v = Vec::with_capacity(Self::ARITY);
        Self::names(&mut v);
        v
    }
    fn width_list() -> Vec<usize> {
        let mut v = Vec::with_capacity(Self::ARITY);
        Self::widths(&mut v);
        v
    }
}

/// The group is at the head of the list.
pub struct Here;

/// The group is after the head. Inference gives these.
pub struct There<Next>(PhantomData<Next>);

/// `Self` contains `G`: its columns start at [`Contains::OFFSET`], its label at
/// [`Contains::SLOT`]. `Index` disambiguates repeated types and is inferred,
/// which is why `jacobian.block::<ClockBias, _>()` has the `, _`.
///
/// ```
/// use pnt_primitives::composition;
/// use pnt_primitives::estimation::{Composition, Contains, Here, StateGroup, There};
///
/// struct NedPositionError;
/// impl StateGroup for NedPositionError {
///     const WIDTH: usize = 3;
///     const NAME: &'static str = "ned_position_error";
/// }
/// struct ClockBias;
/// impl StateGroup for ClockBias {
///     const WIDTH: usize = 2;
///     const NAME: &'static str = "clock_bias";
/// }
///
/// type Blocks = composition!(NedPositionError, ClockBias);
///
/// // The index is written by hand only for a const context; calls infer it.
/// const _: () = assert!(<Blocks as Contains<ClockBias, There<Here>>>::OFFSET == 3);
/// const _: () = assert!(<Blocks as Contains<ClockBias, There<Here>>>::SLOT == 1);
/// const _: () = assert!(<Blocks as Contains<NedPositionError, Here>>::OFFSET == 0);
/// assert_eq!(Blocks::WIDTH, 5);
/// ```
pub trait Contains<G: StateGroup, Index>: Composition {
    /// The first column of `G`.
    const OFFSET: usize;

    /// The slot of `G`; its own label.
    const SLOT: usize;
}

impl<G: StateGroup, Tail: Composition> Contains<G, Here> for (G, Tail) {
    const OFFSET: usize = 0;
    const SLOT: usize = 0;
}

impl<G, Head, Tail, Index> Contains<G, There<Index>> for (Head, Tail)
where
    G: StateGroup,
    Head: StateGroup,
    Tail: Contains<G, Index>,
{
    const OFFSET: usize = Head::WIDTH + <Tail as Contains<G, Index>>::OFFSET;
    const SLOT: usize = 1 + <Tail as Contains<G, Index>>::SLOT;
}

/// `composition!(A, B, C)` expands to `(A, (B, (C, ())))`.
///
/// ```
/// use pnt_primitives::composition;
/// use pnt_primitives::estimation::{Composition, StateGroup};
///
/// struct A;
/// impl StateGroup for A {
///     const WIDTH: usize = 2;
///     const NAME: &'static str = "a";
/// }
///
/// type One = composition!(A);
/// type None_ = composition!();
/// assert_eq!(One::ARITY, 1);
/// assert_eq!(<None_ as Composition>::WIDTH, 0);
/// ```
#[macro_export]
macro_rules! composition {
    () => { () };
    ($head:ty $(, $rest:ty)* $(,)?) => { ($head, $crate::composition!($($rest),*)) };
}

/// A composition with the instance labels from the configuration. The
/// composition owns the sequence, the arity, the widths and the offsets. The
/// configuration owns the labels.
pub struct BoundComposition<C: Composition> {
    labels: Box<[String]>,
    _composition: PhantomData<fn() -> C>,
}

impl<C: Composition> BoundComposition<C> {
    /// [`Error::Dimension`] if `labels.len() != C::ARITY`.
    pub fn bind<S: AsRef<str>>(labels: &[S]) -> Result<Self> {
        if labels.len() != C::ARITY {
            return Err(Error::Dimension(format!(
                "{:?} needs {} state block labels, got {}",
                C::name_list(),
                C::ARITY,
                labels.len()
            )));
        }
        let labels = labels
            .iter()
            .map(|s| String::from(s.as_ref()))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Ok(Self {
            labels,
            _composition: PhantomData,
        })
    }

    /// The labels in column sequence. This is `state_block_labels`, and the
    /// sequence of the estimate.
    pub fn labels(&self) -> Vec<&str> {
        self.labels.iter().map(String::as_str).collect()
    }

    /// The label at the slot of `G`. It is always in range, because
    /// [`Contains::SLOT`] is less than [`Composition::ARITY`].
    pub fn label<G: StateGroup, Idx>(&self) -> &str
    where
        C: Contains<G, Idx>,
    {
        &self.labels[<C as Contains<G, Idx>>::SLOT]
    }

    /// The total column count.
    pub fn width(&self) -> usize {
        C::WIDTH
    }

    /// The number of groups.
    pub fn arity(&self) -> usize {
        C::ARITY
    }
}

impl<C: Composition> Clone for BoundComposition<C> {
    fn clone(&self) -> Self {
        Self {
            labels: self.labels.clone(),
            _composition: PhantomData,
        }
    }
}

impl<C: Composition> fmt::Debug for BoundComposition<C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BoundComposition")
            .field("groups", &C::name_list())
            .field("labels", &self.labels)
            .finish()
    }
}

/// A Jacobian with columns that a caller reads by state group, and not by
/// index. The column count is [`Composition::WIDTH`], and a caller cannot set
/// it.
pub struct Jacobian<C: Composition> {
    matrix: Matrix,
    _composition: PhantomData<fn() -> C>,
}

impl<C: Composition> Jacobian<C> {
    /// A Jacobian of zeros for `rows` measurements. Thus the measurement does
    /// not move a state that it does not name.
    pub fn zeros(rows: usize) -> Self {
        Self {
            matrix: Matrix::zeros(rows, C::WIDTH),
            _composition: PhantomData,
        }
    }

    /// The number of rows.
    pub fn rows(&self) -> usize {
        self.matrix.nrows()
    }

    /// The columns of `G`, mutably.
    pub fn block<G: StateGroup, Idx>(&mut self) -> MatrixViewMut<'_>
    where
        C: Contains<G, Idx>,
    {
        let rows = self.matrix.nrows();
        self.matrix
            .view_mut((0, <C as Contains<G, Idx>>::OFFSET), (rows, G::WIDTH))
    }

    /// Copy a full block. Use this and not [`Jacobian::block`] for a write of
    /// two blocks, because each view of [`Jacobian::block`] borrows the full
    /// Jacobian mutably.
    ///
    /// [`Error::Dimension`] unless `value` is `rows` by `G::WIDTH`.
    pub fn set_block<G: StateGroup, Idx>(&mut self, value: &Matrix) -> Result<()>
    where
        C: Contains<G, Idx>,
    {
        let rows = self.matrix.nrows();
        if value.nrows() != rows || value.ncols() != G::WIDTH {
            return Err(Error::Dimension(format!(
                "block `{}` needs {}x{}, got {}x{}",
                G::NAME,
                rows,
                G::WIDTH,
                value.nrows(),
                value.ncols()
            )));
        }
        self.block::<G, Idx>().copy_from(value);
        Ok(())
    }

    /// The underlying matrix.
    pub fn as_matrix(&self) -> &Matrix {
        &self.matrix
    }

    /// Drop the column types. A caller does this one time, at the boundary with
    /// runtime-dimensioned code.
    pub fn into_matrix(self) -> Matrix {
        self.matrix
    }
}

/// An estimate for one composition, by state group. The constructor examines
/// the width.
pub struct EstimateView<'a, C: Composition> {
    x: &'a Vector,
    _composition: PhantomData<fn() -> C>,
}

impl<'a, C: Composition> EstimateView<'a, C> {
    /// `None` when `x.len() != C::WIDTH`.
    pub fn new(x: &'a Vector) -> Option<Self> {
        (x.len() == C::WIDTH).then_some(Self {
            x,
            _composition: PhantomData,
        })
    }

    /// The states of `G`.
    pub fn block<G: StateGroup, Idx>(&self) -> VectorView<'a>
    where
        C: Contains<G, Idx>,
    {
        self.x.rows(<C as Contains<G, Idx>>::OFFSET, G::WIDTH)
    }

    /// The underlying vector.
    pub fn as_vector(&self) -> &'a Vector {
        self.x
    }
}

impl<C: Composition> Clone for EstimateView<'_, C> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<C: Composition> Copy for EstimateView<'_, C> {}

/// The estimate and the joint covariance for one composition.
pub struct StateView<'a, C: Composition> {
    x: &'a Vector,
    p: &'a Matrix,
    _composition: PhantomData<fn() -> C>,
}

impl<'a, C: Composition> StateView<'a, C> {
    /// `None` unless `x` is `C::WIDTH` long and `p` is `C::WIDTH` square.
    pub fn new(x: &'a Vector, p: &'a Matrix) -> Option<Self> {
        (x.len() == C::WIDTH && p.nrows() == C::WIDTH && p.ncols() == C::WIDTH).then_some(Self {
            x,
            p,
            _composition: PhantomData,
        })
    }

    /// A typed view of the state vector.
    pub fn estimate(&self) -> EstimateView<'a, C> {
        EstimateView {
            x: self.x,
            _composition: PhantomData,
        }
    }

    /// The covariance matrix.
    pub fn covariance(&self) -> &'a Matrix {
        self.p
    }

    /// The states of `G`.
    pub fn block<G: StateGroup, Idx>(&self) -> VectorView<'a>
    where
        C: Contains<G, Idx>,
    {
        self.x.rows(<C as Contains<G, Idx>>::OFFSET, G::WIDTH)
    }

    /// The covariance of `G` with itself: the diagonal block.
    pub fn block_covariance<G: StateGroup, Idx>(&self) -> MatrixView<'a>
    where
        C: Contains<G, Idx>,
    {
        let offset = <C as Contains<G, Idx>>::OFFSET;
        self.p.view((offset, offset), (G::WIDTH, G::WIDTH))
    }

    /// The rows are the states of `A`, and the columns are the states of `B`.
    pub fn cross_covariance<A: StateGroup, Ia, B: StateGroup, Ib>(&self) -> MatrixView<'a>
    where
        C: Contains<A, Ia> + Contains<B, Ib>,
    {
        let row = <C as Contains<A, Ia>>::OFFSET;
        let col = <C as Contains<B, Ib>>::OFFSET;
        self.p.view((row, col), (A::WIDTH, B::WIDTH))
    }
}

/// A measurement model with a Jacobian and a prediction against one
/// composition. `h` takes an [`EstimateView`], thus the prediction reads the
/// estimate at the same offsets as the Jacobian.
pub struct TypedMeasurementModel<C: Composition> {
    z: Vector,
    jacobian: Jacobian<C>,
    r: Matrix,
    h: Box<TypedPrediction<C>>,
}

/// The boxed prediction function of a [`TypedMeasurementModel`]. It is
/// higher-ranked, so a stored `h` accepts a view of any estimate.
type TypedPrediction<C> = dyn for<'a> Fn(EstimateView<'a, C>) -> Vector + Send + Sync;

impl<C: Composition> TypedMeasurementModel<C> {
    /// [`Error::Dimension`] unless the Jacobian has one row for each
    /// measurement, and `r` is square at the measurement count.
    pub fn new(
        z: Vector,
        jacobian: Jacobian<C>,
        r: Matrix,
        h: impl for<'a> Fn(EstimateView<'a, C>) -> Vector + Send + Sync + 'static,
    ) -> Result<Self> {
        let m = z.len();
        if jacobian.rows() != m {
            return Err(Error::Dimension(format!(
                "H needs one row per measurement ({m}), got {}",
                jacobian.rows()
            )));
        }
        if r.nrows() != m || r.ncols() != m {
            return Err(Error::Dimension(format!(
                "R must be {m}x{m}, got {}x{}",
                r.nrows(),
                r.ncols()
            )));
        }
        Ok(Self {
            z,
            jacobian,
            r,
            h: Box::new(h),
        })
    }

    /// `h(x) = H x`, for a linear measurement.
    pub fn linear(z: Vector, jacobian: Jacobian<C>, r: Matrix) -> Result<Self> {
        let observation = jacobian.as_matrix().clone();
        Self::new(z, jacobian, r, move |x| &observation * x.as_vector())
    }

    /// Drop to a model with runtime dimensions.
    ///
    /// For a vector that is not `C::WIDTH` long, the wrapper returns an empty
    /// vector, which the dimension check then rejects. It must not panic.
    pub fn into_dynamic(self) -> MeasurementModel {
        let Self { z, jacobian, r, h } = self;
        MeasurementModel::new_unchecked(
            z,
            jacobian.into_matrix(),
            r,
            Arc::new(move |x: &Vector| match EstimateView::<C>::new(x) {
                Some(view) => h(view),
                None => Vector::zeros(0),
            }),
        )
    }
}
