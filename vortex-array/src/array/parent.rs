// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Stack-allocatable parent representation used by the `reduce_parent` dispatch chain.
//!
//! [`ParentRef`] either borrows an existing heap-allocated [`ArrayRef`], or borrows
//! stack-allocated construction state. The construction-side optimizer can borrow
//! `ArrayParts` before materializing an `ArrayInner`, so matchers and parent-reduce
//! rules can attempt reduction without first allocating an `Arc<ArrayInner<_>>`.
//!
//! Stack-backed parents lazily materialize an `ArrayRef` into an internal [`OnceLock`]
//! when a downstream consumer asks for one through [`ArrayBacking::array_ref`], so
//! [`ParentRef`] can stand in anywhere an [`ArrayView`] is needed.

use std::any::Any;
use std::fmt::Debug;
use std::fmt::Formatter;
use std::sync::OnceLock;

use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_session::SessionExt;
use vortex_session::VortexSession;

use crate::ArrayRef;
use crate::array::ArrayData;
use crate::array::ArrayId;
use crate::array::ArrayParts;
use crate::array::ArraySlots;
use crate::array::ArrayView;
use crate::array::VTable;
use crate::dtype::DType;
use crate::matcher::Matcher;
use crate::optimizer::ArrayOptimizer;
use crate::optimizer::kernels::ArrayKernels;

/// A parent array, possibly stack-allocated, used by the `reduce_parent` dispatch chain.
///
/// Carries the metadata needed to dispatch parent-reduce rules (encoding id, dtype,
/// length, encoding-specific data, slots) regardless of whether the parent is backed
/// by an existing [`ArrayRef`] or by borrowed [`ArrayParts`]. Stack-backed parents
/// materialize an [`ArrayRef`] into an internal cache on first call to
/// [`ArrayBacking::array_ref`].
pub struct ParentRef<'a> {
    encoding_id: ArrayId,
    dtype: &'a DType,
    len: usize,
    slots: &'a [Option<ArrayRef>],
    data: ParentData<'a>,
    /// Lazily-populated materialization slot used by stack-backed parents.
    /// Heap-backed parents return their borrowed [`ArrayRef`] directly and never
    /// touch this cache.
    cache: OnceLock<ArrayRef>,
}

/// Type-erased payload for [`ParentRef`].
///
/// Carries `&dyn Any` rather than `&V`/`&V::TypedArrayData` so [`ParentRef`] is not
/// itself generic over `V`. The `+ Send + Sync` bound mirrors the bounds on
/// [`VTable`](crate::array::VTable) and `V::TypedArrayData`, keeping [`ParentRef`]
/// and the [`ArrayView`] built on top of it `Send + Sync`.
type AnyRef<'a> = &'a (dyn Any + Send + Sync);

enum ParentData<'a> {
    Heap {
        array: &'a ArrayRef,
        data: AnyRef<'a>,
    },
    Parts {
        vtable: AnyRef<'a>,
        data: AnyRef<'a>,
        materialize: MaterializeFn,
    },
}

/// Function pointer that materializes stack-borrowed parts into an owned [`ArrayRef`].
///
/// The `vtable` and `data` arguments are the borrowed `&V` and `&V::TypedArrayData`
/// previously stashed as `&dyn Any` in [`ParentData::Parts`]. The implementation
/// downcasts them, clones into owned values, and produces an `ArrayRef`.
type MaterializeFn = fn(
    vtable: &(dyn Any + Send + Sync),
    data: &(dyn Any + Send + Sync),
    dtype: &DType,
    len: usize,
    slots: &[Option<ArrayRef>],
) -> ArrayRef;

impl<'a> ParentRef<'a> {
    /// Build a [`ParentRef`] borrowing a heap-allocated [`ArrayRef`].
    #[inline]
    pub fn from_array_ref(array: &'a ArrayRef) -> Self {
        let inner = array.inner();
        Self {
            encoding_id: inner.encoding_id,
            dtype: &inner.dtype,
            len: inner.len,
            slots: &inner.slots,
            data: ParentData::Heap {
                array,
                data: inner.data.as_any(),
            },
            cache: OnceLock::new(),
        }
    }

    /// Build a [`ParentRef`] borrowing construction parts before materialization.
    ///
    /// The returned [`ParentRef`] owns the cache slot for the lazily materialized
    /// [`ArrayRef`], so callers don't need to thread an external scratch through.
    #[inline]
    pub(crate) fn from_parts<V: VTable>(parts: &'a ArrayParts<V>) -> Self {
        Self {
            encoding_id: parts.vtable.id(),
            dtype: &parts.dtype,
            len: parts.len,
            slots: &parts.slots,
            data: ParentData::Parts {
                vtable: &parts.vtable,
                data: &parts.data,
                materialize: materialize_parts::<V>,
            },
            cache: OnceLock::new(),
        }
    }

    /// Optimize this parent, materializing the parts if no stack reduction fires.
    ///
    /// Tries `reduce_parent` on each child slot first, which can match against the
    /// stack-borrowed parent without ever allocating an `Arc<ArrayInner<_>>`. If
    /// nothing matches, the parent is materialized into a real [`ArrayRef`] and the
    /// full optimizer is run on it so legacy rules whose matchers still require an
    /// [`ArrayView`] also get a chance to fire.
    pub fn optimize(self) -> VortexResult<ArrayRef> {
        match self.try_reduce_parent(None)? {
            Some(reduced) => Ok(reduced),
            None => self.into_array_ref().optimize(),
        }
    }

    /// Same as [`Self::optimize`] but also consults [`ArrayKernels`] from `session`.
    pub fn optimize_ctx(self, session: &VortexSession) -> VortexResult<ArrayRef> {
        match self.try_reduce_parent(Some(session))? {
            Some(reduced) => Ok(reduced),
            None => self.into_array_ref().optimize_ctx(session),
        }
    }

    fn try_reduce_parent(&self, session: Option<&VortexSession>) -> VortexResult<Option<ArrayRef>> {
        let kernels = session.and_then(|s| s.get_opt::<ArrayKernels>());

        for (slot_idx, slot) in self.slots.iter().enumerate() {
            let Some(child) = slot else { continue };

            // Session kernels take precedence over static `PARENT_RULES`, matching
            // the existing optimizer's ordering.
            if let Some(kernels) = &kernels
                && let Some(plugins) =
                    kernels.find_reduce_parent(self.encoding_id, child.encoding_id())
            {
                for plugin in plugins.as_ref() {
                    if let Some(reduced) = plugin(child, self, slot_idx)? {
                        return match session {
                            Some(s) => reduced.optimize_ctx(s),
                            None => reduced.optimize(),
                        }
                        .map(Some);
                    }
                }
            }

            if let Some(reduced) = child.reduce_parent(self, slot_idx)? {
                return match session {
                    Some(s) => reduced.optimize_ctx(s),
                    None => reduced.optimize(),
                }
                .map(Some);
            }
        }

        Ok(None)
    }

    /// Returns the encoding id of the parent.
    #[inline]
    pub fn encoding_id(&self) -> ArrayId {
        self.encoding_id
    }

    /// Returns the dtype of the parent.
    #[inline]
    pub fn dtype(&self) -> &'a DType {
        self.dtype
    }

    /// Returns the length of the parent.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns whether the parent is empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the slots of the parent.
    #[inline]
    pub fn slots(&self) -> &'a [Option<ArrayRef>] {
        self.slots
    }

    /// Consume this `ParentRef` and return an owned [`ArrayRef`].
    ///
    /// Cheap for heap-backed parents (clones the existing `Arc`); for stack-backed
    /// parents this materializes the borrowed parts into a fresh
    /// `Arc<ArrayInner<_>>`, reusing the cached materialization if one was already
    /// produced by [`ArrayBacking::array_ref`].
    pub fn into_array_ref(self) -> ArrayRef {
        if let Some(cached) = self.cache.into_inner() {
            return cached;
        }
        match self.data {
            ParentData::Heap { array, .. } => array.clone(),
            ParentData::Parts {
                vtable,
                data,
                materialize,
            } => materialize(vtable, data, self.dtype, self.len, self.slots),
        }
    }

    /// Returns `true` if this parent's encoding matches `V`.
    ///
    /// Cheap encoding-id check that works for both heap- and stack-backed parents
    /// without forcing materialization.
    #[inline]
    pub(crate) fn is_encoding<V: VTable>(&self) -> bool {
        match self.data {
            ParentData::Heap { data, .. } => data.is::<ArrayData<V>>(),
            ParentData::Parts { vtable, .. } => vtable.is::<V>(),
        }
    }

    #[inline]
    pub(crate) fn typed_data<V: VTable>(&self) -> Option<&'a V::TypedArrayData> {
        match self.data {
            ParentData::Heap { data, .. } => data
                .downcast_ref::<ArrayData<V>>()
                .map(|array_data| &array_data.data),
            ParentData::Parts { data, .. } => data.downcast_ref::<V::TypedArrayData>(),
        }
    }

    /// Try to extract an [`ArrayView`] for the parent's encoding `V`.
    ///
    /// Returns `None` if the parent's encoding is not `V`. The returned view is
    /// stack-backed when the parent is stack-backed — no materialization happens
    /// up front. Materialization is deferred to [`ArrayView::array`], which goes
    /// through [`ArrayBacking::array_ref`] on the parent's internal cache.
    ///
    /// This is the low-level entry point used by the blanket `VTable` matcher
    /// implementation. Prefer [`Self::as_opt`] for matcher-based downcasts.
    pub fn as_view<V: VTable>(&self) -> Option<ArrayView<'_, V>> {
        let data = self.typed_data::<V>()?;
        // SAFETY: `typed_data::<V>()` returned Some, so the parent's encoding is
        // `V` and `data` is the `V::TypedArrayData` reachable through `self`.
        Some(unsafe { ArrayView::new_from_parent(self, data) })
    }

    /// Does the parent match the given matcher.
    ///
    /// Mirrors [`ArrayRef::is`](crate::ArrayRef::is) for the parent-side dispatch
    /// chain. Routes through [`Matcher::matches`] so matchers that can answer with
    /// a cheap encoding-id check don't force a downcast.
    pub fn is<M: Matcher>(&self) -> bool {
        M::matches(self)
    }

    /// Returns the parent downcast by the given matcher, or `None` if it doesn't match.
    ///
    /// Mirrors [`ArrayRef::as_opt`](crate::ArrayRef::as_opt) for the parent-side
    /// dispatch chain. The returned `Match` borrows from `self`, so stack-backed
    /// parents stay on the stack until a consumer reaches for
    /// [`ArrayView::array`].
    pub fn as_opt<M: Matcher>(&self) -> Option<M::Match<'_>> {
        M::try_match(self)
    }

    /// Returns the parent downcast by the given matcher, panicking if it doesn't match.
    ///
    /// Mirrors [`ArrayRef::as_`](crate::ArrayRef::as_).
    pub fn as_<M: Matcher>(&self) -> M::Match<'_> {
        self.as_opt::<M>().vortex_expect("Failed to downcast")
    }
}

impl Debug for ParentRef<'_> {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        let heap_backed = matches!(self.data, ParentData::Heap { .. });
        f.debug_struct("ParentRef")
            .field("encoding", &self.encoding_id())
            .field("dtype", self.dtype())
            .field("len", &self.len())
            .field("heap_backed", &heap_backed)
            .finish()
    }
}

impl<'a> From<&'a ArrayRef> for ParentRef<'a> {
    fn from(array: &'a ArrayRef) -> Self {
        Self::from_array_ref(array)
    }
}

/// Trait providing an [`ArrayRef`] view of an array-like backing, materializing on
/// demand for stack-allocated parents.
///
/// Implemented for [`ArrayRef`] (returns `self`) and [`ParentRef`] (returns the
/// borrowed `ArrayRef` for heap parents or the lazily-materialized cache for stack
/// parents). [`ArrayView`] stores `&dyn ArrayBacking` so its hot accessors stay
/// branch-free while the cold [`ArrayView::array`] path can still produce an
/// `ArrayRef` whichever way the view was constructed.
pub trait ArrayBacking: Send + Sync {
    /// Returns an [`ArrayRef`] borrowing the array-like data.
    ///
    /// For heap-backed views this is a cheap reference return. For stack-backed
    /// views this triggers materialization on first call, caching the result in
    /// the parent so subsequent calls reuse it.
    fn array_ref(&self) -> &ArrayRef;
}

impl ArrayBacking for ArrayRef {
    #[inline]
    fn array_ref(&self) -> &ArrayRef {
        self
    }
}

impl ArrayBacking for ParentRef<'_> {
    #[inline]
    fn array_ref(&self) -> &ArrayRef {
        match self.data {
            ParentData::Heap { array, .. } => array,
            ParentData::Parts {
                vtable,
                data,
                materialize,
            } => self
                .cache
                .get_or_init(|| materialize(vtable, data, self.dtype, self.len, self.slots)),
        }
    }
}

/// Materializes stack-borrowed parts of encoding `V` into an owned [`ArrayRef`].
///
/// Used as the function pointer stored inside [`ParentData::Parts`]. The
/// `vtable`/`data` arguments are `&V` and `&V::TypedArrayData` erased to `&dyn Any`;
/// they are downcast and cloned into a fresh `ArrayParts<V>` which is then turned
/// into an `ArrayRef`. Validation is skipped: stack-borrowed parts were validated
/// when the originating `ArrayParts<V>` was constructed.
fn materialize_parts<V: VTable>(
    vtable: &(dyn Any + Send + Sync),
    data: &(dyn Any + Send + Sync),
    dtype: &DType,
    len: usize,
    slots: &[Option<ArrayRef>],
) -> ArrayRef {
    let vtable = vtable
        .downcast_ref::<V>()
        .vortex_expect("ParentRef materialize: vtable type mismatch");
    let data = data
        .downcast_ref::<V::TypedArrayData>()
        .vortex_expect("ParentRef materialize: data type mismatch");
    let slots: ArraySlots = slots.iter().cloned().collect();
    ArrayParts::new(vtable.clone(), dtype.clone(), len, data.clone())
        .with_slots(slots)
        .into_array()
}

#[cfg(test)]
mod tests {
    use vortex_error::VortexResult;

    use super::ParentRef;
    use crate::IntoArray;
    use crate::arrays::BoolArray;
    use crate::arrays::Slice;
    use crate::arrays::SliceArray;

    #[test]
    fn parts_parent_ref_exposes_array_view() -> VortexResult<()> {
        let child = BoolArray::from_iter([true, false, true]).into_array();
        let parts = SliceArray::try_new_parts(child, 1..3)?;
        let parent = ParentRef::from_parts(&parts);

        let view = parent
            .as_opt::<Slice>()
            .expect("Slice parts should match a Slice array view");

        assert_eq!(view.slice_range(), &(1..3));
        assert_eq!(view.len(), 2);

        Ok(())
    }

    #[test]
    fn parts_parent_ref_array_method_materializes() -> VortexResult<()> {
        let child = BoolArray::from_iter([true, false, true]).into_array();
        let parts = SliceArray::try_new_parts(child, 1..3)?;
        let parent = ParentRef::from_parts(&parts);

        let view = parent
            .as_opt::<Slice>()
            .expect("Slice parts should match a Slice array view");

        // Reading metadata through the view does NOT force materialization.
        assert_eq!(view.slice_range(), &(1..3));
        assert_eq!(view.len(), 2);

        // But calling array() DOES materialize.
        let array_ref = view.array();
        assert_eq!(array_ref.len(), 2);

        Ok(())
    }
}
