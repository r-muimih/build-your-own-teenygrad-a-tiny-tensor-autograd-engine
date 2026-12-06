"""
Build Your Own teenygrad: A Tiny Tensor Autograd Engine

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - prod
from functools import reduce
from operator import mul

def prod(shape):
    """Return the product of the dimensions in a shape tuple."""
    return reduce(mul, shape, 1)

# Step 2 - argsort
def argsort(values):
    """Return the indices that would sort `values` in ascending order.

    Args:
        values: A sequence of comparable elements (e.g. list or tuple).

    Returns:
        list[int]: Positions p such that [values[p] for p in result]
        is `values` sorted smallest to largest. The sort is stable:
        when elements compare equal, the one appearing earlier in the
        input keeps the smaller index, preserving original relative
        order.
    """
    return sorted(range(len(values)), key=values.__getitem__)

# Step 3 - make_op_enums
from enum import Enum


def make_op_enums():
    """Create the four enum classes that name every supported operation.

    Returns:
        tuple[Enum, Enum, Enum, Enum]: (UnaryOps, BinaryOps, ReduceOps,
        MovementOps), each an `enum.Enum` whose members are exactly the
        supported operation kinds for that category.
    """
    unary_ops = Enum('UnaryOps', ['NEG', 'RELU', 'LOG', 'EXP', 'SQRT', 'SIGMOID'])
    binary_ops = Enum('BinaryOps', ['ADD', 'SUB', 'MUL', 'DIV', 'CMPLT', 'MAX'])
    reduce_ops = Enum('ReduceOps', ['SUM', 'MAX'])
    movement_ops = Enum('MovementOps', ['RESHAPE', 'EXPAND', 'PERMUTE'])
    return unary_ops, binary_ops, reduce_ops, movement_ops

# Step 4 - LazyBuffer
import numpy as np


class LazyBuffer:
    """Wraps data as an ndarray and exposes shape/dtype for introspection.

    The raw ndarray lives on `self._np`; everything else in the engine
    reads `self.shape` and `self.dtype` and never touches the raw array
    directly.
    """

    def __init__(self, np_array):
        # Convert lists, tuples, scalars, ... into an ndarray. `asarray`
        # does not copy data that is already an ndarray, so wrapping an
        # existing array keeps it as the single shared source of truth.
        self._np = np.asarray(np_array)
        # Record the metadata up front so callers can introspect a
        # buffer (shape, dtype) without reaching into _np.
        self.shape = self._np.shape
        self.dtype = self._np.dtype

# Step 5 - lazybuffer_const
def const(value, shape):
    """Create a new LazyBuffer of `shape` filled entirely with `value`.

    The backing array is always float32 so the result plugs directly
    into the rest of the lazy backend. This is the workhorse used to
    materialize zeros, ones, and broadcast scalars during the backward
    pass.

    Args:
        value: The constant to fill with (int or float, cast to float32).
        shape: Requested shape — a tuple of ints, a single int, or ()
        for a scalar buffer.

    Returns:
        LazyBuffer: Fresh buffer with shape == shape and float32 dtype.
    """
    return LazyBuffer(np.full(shape, value, dtype=np.float32))


LazyBuffer.const = staticmethod(const)

# Step 6 - rand
def rand(shape, seed=None):
    """Return a LazyBuffer of uniform random floats in the interval [0, 1).

    Args:
        shape: Requested shape — a tuple of ints, a single int for 1-D,
            or () for a scalar buffer.
        seed: Optional seed. Passing the same seed makes the output fully
            reproducible (identical values on every call); different seeds
            — or None — give independent randomness.

    Returns:
        LazyBuffer: Buffer whose data is float32, with the requested shape.
    """
    rng = np.random.default_rng(seed)
    return LazyBuffer(rng.random(shape, dtype=np.float32))

# Step 7 - lazybuffer_unary_e
_UNARY_FNS = {
    'NEG': np.negative,
    'RELU': lambda x: np.maximum(x, 0),
    'LOG': np.log,
    'EXP': np.exp,
    'SQRT': np.sqrt,
    'SIGMOID': lambda x: 1.0 / (1.0 + np.exp(-x)),
}


def e(self, op):
    """Apply a unary elementwise op and return the result as a new buffer.

    Args:
        op: A UnaryOps enum member (NEG, RELU, LOG, EXP, SQRT, SIGMOID).

    Returns:
        LazyBuffer: Brand-new buffer holding the elementwise result.
        The original buffer and its underlying array are unchanged.
    """
    try:
        fn = _UNARY_FNS[op.name]
    except (AttributeError, KeyError):
        raise ValueError(f"unsupported unary op: {op!r}") from None
    return LazyBuffer(fn(self._np))


LazyBuffer.e = e

# Step 8 - lazybuffer_binary_e
_BINARY_FNS = {
    'ADD': np.add,
    'SUB': np.subtract,
    'MUL': np.multiply,
    'DIV': np.divide,
    'CMPLT': lambda x, y: np.less(x, y).astype(np.float32),  # float 0/1 mask
    'MAX': np.maximum,
}


def lazybuffer_binary_e(self, op, other):
    """Apply a binary elementwise op between two buffers.

    Args:
        op: A BinaryOps enum member (ADD, SUB, MUL, DIV, CMPLT, MAX).
        other: The second LazyBuffer operand; its shape may broadcast
            against `self.shape`.

    Returns:
        LazyBuffer: Brand-new buffer holding the elementwise result.
        Neither operand's underlying array is modified.
    """
    try:
        fn = _BINARY_FNS[op.name]
    except (AttributeError, KeyError):
        raise ValueError(f"unsupported binary op: {op!r}") from None
    return LazyBuffer(fn(self._np, other._np))


LazyBuffer.lazybuffer_binary_e = lazybuffer_binary_e

# Step 9 - lazybuffer_r
_REDUCE_FNS = {
    'SUM': np.sum,
    'MAX': np.max,
}


def r(self, op, axis):
    """Reduce the buffer along `axis` with a ReduceOps op (SUM or MAX).

    Reduced dimensions are kept with size 1: reducing a (2, 3) buffer
    over axis 1 yields shape (2, 1). Reducing over everything (axis
    None) yields all-ones shape, e.g. (1, 1).

    Args:
        op: A ReduceOps enum member (SUM or MAX).
        axis: int, tuple of ints, or None (reduce over all axes).
            Negative axes count from the end, as in numpy.

    Returns:
        LazyBuffer: Brand-new buffer holding the reduced result. The
        original buffer is unchanged.
    """
    try:
        fn = _REDUCE_FNS[op.name]
    except (AttributeError, KeyError):
        raise ValueError(f"unsupported reduce op: {op!r}") from None
    return LazyBuffer(fn(self._np, axis=axis, keepdims=True))


LazyBuffer.r = r

# Step 10 - lazybuffer_reshape
def reshape(self, new_shape):
    """Return a new LazyBuffer reshaped to `new_shape`, data order intact.

    The total number of elements must stay the same. One dimension may
    be -1 and is inferred from the other dimensions. The result owns
    its own memory (a copy), preserving the engine's single-owner
    invariant: no two LazyBuffers ever share one backing array.

    Args:
        new_shape: Target shape — a tuple of ints (one may be -1).
            A 1-element buffer may also be reshaped to () and back.

    Returns:
        LazyBuffer: New buffer with shape == new_shape (after -1
        inference) and identical element ordering (C/row-major).
    """
    return LazyBuffer(self._np.reshape(new_shape).copy())


LazyBuffer.reshape = reshape

# Step 11 - lazybuffer_expand
def expand(self, new_shape):
    """Broadcast size-1 dims of this buffer out to `new_shape`.

    Aligned from the right, each axis of `new_shape` must either match
    the buffer's axis length (kept as is) or the buffer's axis must be
    1 (repeated to the requested length). New leading axes are allowed
    and behave as size-1 axes being expanded. A scalar () buffer can
    expand to any shape.
    """
    if isinstance(new_shape, int):          # convenience: 4 -> (4,)
        new_shape = (new_shape,)
    shape = self._np.shape
    if len(new_shape) < len(shape):
        raise ValueError(
            f"cannot expand shape {shape} to {new_shape}: target has fewer dims")
    padded = (1,) * (len(new_shape) - len(shape)) + shape
    for cur, tgt in zip(padded, new_shape):
        if tgt < 0:
            raise ValueError(
                f"cannot expand shape {shape} to {new_shape}: negative dim {tgt}")
        if cur != 1 and cur != tgt:
            raise ValueError(
                f"cannot expand shape {shape} to {new_shape}: "
                f"dim of size {cur} cannot expand to {tgt}")
    # broadcast_to returns a stride-0 view; copy() materializes it so the
    # new buffer owns its data (single-owner invariant) and self is safe.
    return LazyBuffer(np.broadcast_to(self._np, new_shape).copy())


LazyBuffer.expand = expand

# Step 12 - lazybuffer_permute
def permute(self, order):
    """Return a new LazyBuffer with axes reordered according to `order`.

    `order` lists the original axes in their new positions: axis k of
    the result is axis order[k] of the input, so the result's shape is
    recomputed as (self.shape[order[0]], self.shape[order[1]], ...).
    Negative axes count from the end. The result owns its own memory
    (a C-contiguous copy in the new layout); `self` is untouched.
    """
    if isinstance(order, int):              # convenience: 0 -> (0,)
        order = (order,)
    n = self._np.ndim
    normalized = []
    for ax in order:
        ax = ax + n if ax < 0 else ax       # negative axes count from the end
        if not 0 <= ax < n:
            raise ValueError(f"... axis out of range ...")
        normalized.append(ax)
    if sorted(normalized) != list(range(n)):
        raise ValueError(f"order {order} is not a permutation of axes 0..{n-1}")
    # transpose returns a strided view; copy() materializes the new
    # layout so the result owns its data (single-owner invariant).
    return LazyBuffer(self._np.transpose(normalized).copy())


LazyBuffer.permute = permute

# Step 13 - Function
class Function:
    def __init__(self, *tensors):
        # Per-input requirement flags, stored raw (True / False / None).
        # An input that does not declare requires_grad (e.g. a raw
        # LazyBuffer used as a constant) counts as False: no gradient.
        self.needs_input_grad = [getattr(t, 'requires_grad', False) for t in tensors]
        # Three-valued combination: True beats None beats False.
        if any(f for f in self.needs_input_grad if f is not None):
            self.requires_grad = True      # a gradient definitely flows
        elif any(f is None for f in self.needs_input_grad):
            self.requires_grad = None      # a gradient might flow
        else:
            self.requires_grad = False     # no gradient can flow
        # Keep parent references only where a gradient may actually flow
        # back. When none can (requires_grad is False), the attribute is
        # left unset entirely so no bookkeeping survives on the instance.
        if self.requires_grad is not False:
            self.parents = tuple(
                t for t, need in zip(tensors, self.needs_input_grad)
                if need is not False)

# Step 14 - function_forward_backward_stubs
def _forward_stub(self, *args, **kwargs):
    # Permissive signature: a forgotten override must surface as this
    # NotImplementedError, never as a TypeError about argument counts.
    raise NotImplementedError(
        f"{type(self).__name__}.forward is not implemented")


def _backward_stub(self, *args, **kwargs):
    raise NotImplementedError(
        f"{type(self).__name__}.backward is not implemented")


def function_forward_backward_stubs():
    """Attach base forward/backward stubs to Function.

    Any subclass that forgets to override one of the methods fails
    loudly with NotImplementedError (naming the class that forgot)
    instead of silently returning nothing.
    """
    Function.forward = _forward_stub
    Function.backward = _backward_stub
    return Function

# Step 15 - apply
# Provided: attaches apply onto the Function base class. Leave this as-is.
for _obj in list(globals().values()):
    if isinstance(_obj, type):
        for _k in _obj.__mro__:
            if _k.__name__ == 'Function':
                _k.apply = apply

# Belt-and-braces: unconditional direct attachment.
Function.apply = apply

# Step 16 - Neg (not yet solved)
# TODO: implement

# Step 17 - Relu (not yet solved)
# TODO: implement

# Step 18 - Log (not yet solved)
# TODO: implement

# Step 19 - Exp (not yet solved)
# TODO: implement

# Step 20 - Sqrt (not yet solved)
# TODO: implement

# Step 21 - Sigmoid (not yet solved)
# TODO: implement

# Step 22 - Add (not yet solved)
# TODO: implement

# Step 23 - Sub (not yet solved)
# TODO: implement

# Step 24 - Mul (not yet solved)
# TODO: implement

# Step 25 - Div (not yet solved)
# TODO: implement

# Step 26 - sum_function_forward (not yet solved)
# TODO: implement

# Step 27 - sum_function_backward (not yet solved)
# TODO: implement

# Step 28 - max_function_forward (not yet solved)
# TODO: implement

# Step 29 - max_function_backward (not yet solved)
# TODO: implement

# Step 30 - Reshape (not yet solved)
# TODO: implement

# Step 31 - expand_function_forward (not yet solved)
# TODO: implement

# Step 32 - expand_function_backward (not yet solved)
# TODO: implement

# Step 33 - permute_function_forward_backward (not yet solved)
# TODO: implement

# Step 34 - Tensor (not yet solved)
# TODO: implement

# Step 35 - tensor_from_data (not yet solved)
# TODO: implement

# Step 36 - tensor_creation_helpers (not yet solved)
# TODO: implement

# Step 37 - tensor_randn (not yet solved)
# TODO: implement

# Step 38 - build_topological_order (not yet solved)
# TODO: implement

# Step 39 - tensor_backward (not yet solved)
# TODO: implement

# Step 40 - bind_unary_tensor_methods (not yet solved)
# TODO: implement

# Step 41 - broadcasted (not yet solved)
# TODO: implement

# Step 42 - bind_binary_tensor_methods (not yet solved)
# TODO: implement

# Step 43 - bind_movement_tensor_methods (not yet solved)
# TODO: implement

# Step 44 - bind_reduce_tensor_methods (not yet solved)
# TODO: implement

# Step 45 - tensor_mean (not yet solved)
# TODO: implement

# Step 46 - tensor_transpose (not yet solved)
# TODO: implement

# Step 47 - tensor_matmul_2d (not yet solved)
# TODO: implement

# Step 48 - tensor_softmax (not yet solved)
# TODO: implement

# Step 49 - tensor_log_softmax (not yet solved)
# TODO: implement

# Step 50 - sparse_categorical_cross_entropy (not yet solved)
# TODO: implement

# Step 51 - Linear (not yet solved)
# TODO: implement

# Step 52 - MLP (not yet solved)
# TODO: implement

# Step 53 - sgd_step (not yet solved)
# TODO: implement

# Step 54 - zero_grad (not yet solved)
# TODO: implement

# Step 55 - make_toy_digit_dataset (not yet solved)
# TODO: implement

# Step 56 - accuracy (not yet solved)
# TODO: implement

# Step 57 - train_mlp (not yet solved)
# TODO: implement

# Step 58 - evaluate_mlp (not yet solved)
# TODO: implement

