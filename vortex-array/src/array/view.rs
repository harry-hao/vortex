// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::fmt::Debug;
use std::fmt::Formatter;
use std::ops::Deref;

use vortex_error::VortexResult;

use crate::ArrayRef;
use crate::array::Array;
use crate::array::ArrayBacking;
use crate::array::ArrayId;
use crate::array::ParentRef;
use crate::array::VTable;
use crate::dtype::DType;
use crate::stats::StatsSetRef;
use crate::validity::Validity;

/// A lightweight, `Copy`-able typed view of an array.
///
/// The view can be either *heap-backed* (sourced from an existing [`ArrayRef`]) or
/// *stack-backed* (sourced from borrowed [`ArrayParts`](crate::array::ArrayParts)
/// reachable through a [`ParentRef`]). Either way the hot accessors (`dtype`, `len`,
/// `slots`, `encoding_id`, `data`) are direct field reads — the cached metadata is
/// flattened into the view at construction.
///
/// The cold [`Self::array`] path is the only place the heap/stack split surfaces;
/// it goes through a [`ArrayBacking`] trait object so stack-backed views can defer
/// materializing an `Arc<ArrayInner<_>>` until a downstream consumer actually needs
/// an [`ArrayRef`].
pub struct ArrayView<'a, V: VTable> {
    data: &'a V::TypedArrayData,
    dtype: &'a DType,
    len: usize,
    slots: &'a [Option<ArrayRef>],
    encoding_id: ArrayId,
    backing: &'a dyn ArrayBacking,
}

impl<V: VTable> Copy for ArrayView<'_, V> {}

impl<V: VTable> Clone for ArrayView<'_, V> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<'a, V: VTable> ArrayView<'a, V> {
    /// Construct a heap-backed view.
    ///
    /// # Safety
    /// Caller must ensure `data` is the `V::TypedArrayData` stored inside `array`.
    pub(crate) unsafe fn new_unchecked(array: &'a ArrayRef, data: &'a V::TypedArrayData) -> Self {
        debug_assert!(array.is::<V>());
        let inner = array.inner();
        Self {
            data,
            dtype: &inner.dtype,
            len: inner.len,
            slots: &inner.slots,
            encoding_id: inner.encoding_id,
            backing: array,
        }
    }

    /// Construct a stack-backed view borrowing parts through `parent`.
    ///
    /// # Safety
    /// Caller must ensure `parent.is_encoding::<V>()` and that `data` is the
    /// `V::TypedArrayData` borrowed inside `parent`.
    pub(crate) unsafe fn new_from_parent(
        parent: &'a ParentRef<'a>,
        data: &'a V::TypedArrayData,
    ) -> Self {
        debug_assert!(parent.is_encoding::<V>());
        Self {
            data,
            dtype: parent.dtype(),
            len: parent.len(),
            slots: parent.slots(),
            encoding_id: parent.encoding_id(),
            backing: parent,
        }
    }

    /// Returns the underlying [`ArrayRef`], materializing stack parts on first call.
    ///
    /// For heap-backed views this is a cheap reference return. Stack-backed views
    /// build an `Arc<ArrayInner<_>>` and cache it on the parent.
    #[inline]
    pub fn array(&self) -> &'a ArrayRef {
        self.backing.array_ref()
    }

    #[inline]
    pub fn data(&self) -> &'a V::TypedArrayData {
        self.data
    }

    #[inline]
    pub fn slots(&self) -> &'a [Option<ArrayRef>] {
        self.slots
    }

    #[inline]
    pub fn dtype(&self) -> &'a DType {
        self.dtype
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn encoding_id(&self) -> ArrayId {
        self.encoding_id
    }

    /// Returns the array's statistics. Forces stack-backed views to materialize.
    pub fn statistics(&self) -> StatsSetRef<'_> {
        self.array().statistics()
    }

    /// Returns the array's validity. Forces stack-backed views to materialize.
    pub fn validity(&self) -> VortexResult<Validity> {
        self.array().validity()
    }

    /// Returns an owned typed handle. Forces stack-backed views to materialize.
    pub fn into_owned(self) -> Array<V> {
        // SAFETY: we are ourselves type checked as 'V'
        unsafe { Array::<V>::from_array_ref_unchecked(self.array().clone()) }
    }
}

impl<V: VTable> AsRef<ArrayRef> for ArrayView<'_, V> {
    fn as_ref(&self) -> &ArrayRef {
        // For heap-backed views this returns the borrowed `ArrayRef` directly. For
        // stack-backed views, materialization runs once and the cached `ArrayRef`
        // lives as long as the parent.
        self.array()
    }
}

impl<V: VTable> Deref for ArrayView<'_, V> {
    type Target = V::TypedArrayData;

    fn deref(&self) -> &V::TypedArrayData {
        self.data
    }
}

impl<V: VTable> Debug for ArrayView<'_, V> {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ArrayView")
            .field("encoding", &self.encoding_id())
            .field("dtype", self.dtype())
            .field("len", &self.len())
            .finish()
    }
}
