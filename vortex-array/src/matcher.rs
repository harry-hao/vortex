// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use crate::ArrayRef;
use crate::array::ParentRef;

/// Trait for matching array types.
pub trait Matcher {
    type Match<'a>;

    /// Check if the given array matches this matcher type.
    ///
    /// The default implementation delegates through `try_match`, but matchers that
    /// can answer cheaply (encoding-id checks, no view construction) should override
    /// this directly so hot callers like `ArrayRef::is::<M>()` don't pay the
    /// `try_match` cost.
    fn matches(array: &ArrayRef) -> bool {
        Self::try_match(array).is_some()
    }

    /// Try to match the given array, returning the matched view type if successful.
    ///
    /// Both heap-array entry points (`matches`, `try_match`) and parent entry points
    /// (`matches_parent`, `try_match_parent`) are required because they borrow from
    /// different things: heap entries borrow from `&ArrayRef`, parent entries borrow
    /// from `&ParentRef`. Most stack-friendly matchers should return the matched
    /// view without forcing a materialization — defer the heap allocation to
    /// [`ArrayView::array`](crate::array::ArrayView::array) on the cold path.
    fn try_match(array: &ArrayRef) -> Option<Self::Match<'_>>;

    /// Check if the given parent matches this matcher type.
    ///
    /// The default implementation delegates through `try_match_parent`. Override
    /// when a cheaper check (e.g. an encoding-id comparison) suffices.
    fn matches_parent(parent: &ParentRef<'_>) -> bool {
        Self::try_match_parent(parent).is_some()
    }

    /// Try to match a [`ParentRef`].
    ///
    /// The returned `Match` borrows from `parent`, so matchers can return a
    /// stack-backed [`ArrayView`](crate::array::ArrayView) without forcing the
    /// parent to materialize. Implementations typically delegate to
    /// [`ParentRef::as_opt`].
    fn try_match_parent<'a>(parent: &'a ParentRef<'_>) -> Option<Self::Match<'a>>;
}
