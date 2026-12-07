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
    """Return the indices that would sort values in ascending order."""
    return sorted(range(len(values)), key=lambda i: values[i])

# Step 3 - make_op_enums
from enum import Enum, auto

def make_op_enums():
    """Create enum classes for each kind of supported operation."""

    class UnaryOps(Enum):
        NEG = auto()
        RELU = auto()
        LOG = auto()
        EXP = auto()
        SQRT = auto()
        SIGMOID = auto()

    class BinaryOps(Enum):
        ADD = auto()
        SUB = auto()
        MUL = auto()
        DIV = auto()
        CMPLT = auto()
        MAX = auto()

    class ReduceOps(Enum):
        SUM = auto()
        MAX = auto()

    class MovementOps(Enum):
        RESHAPE = auto()
        EXPAND = auto()
        PERMUTE = auto()

    return UnaryOps, BinaryOps, ReduceOps, MovementOps

# Step 4 - LazyBuffer
import numpy as np

class LazyBuffer:
    def __init__(self, np_array):
        self._np = np.asarray(np_array)

    @property
    def shape(self):
        return self._np.shape

    @property
    def dtype(self):
        return self._np.dtype

# Step 5 - lazybuffer_const
import numpy as np

def const(value, shape):
    """Create a new LazyBuffer of the given shape filled with a constant value."""
    return LazyBuffer(np.full(shape, value, dtype=np.float32))

LazyBuffer.const = staticmethod(const)

# Step 6 - rand
import numpy as np

def rand(shape, seed=None):
    """Return a LazyBuffer of uniform random floats in [0, 1) with the given shape."""
    rng = np.random.default_rng(seed)
    return LazyBuffer(rng.random(shape, dtype=np.float32))

LazyBuffer.rand = staticmethod(rand)

# Step 7 - lazybuffer_unary_e
import numpy as np

def e(self, op):
    """Apply a unary elementwise op (NEG, RELU, LOG, EXP, SQRT, SIGMOID)."""
    x = self._np
    if op is UnaryOps.NEG:
        out = -x
    elif op is UnaryOps.RELU:
        out = np.maximum(x, 0)
    elif op is UnaryOps.LOG:
        out = np.log(x)
    elif op is UnaryOps.EXP:
        out = np.exp(x)
    elif op is UnaryOps.SQRT:
        out = np.sqrt(x)
    elif op is UnaryOps.SIGMOID:
        out = 1 / (1 + np.exp(-x))
    else:
        raise ValueError(f"Unsupported unary op: {op}")
    return LazyBuffer(out)

LazyBuffer.e = e

# Step 8 - lazybuffer_binary_e
import numpy as np
from enum import Enum, auto

class UnaryOps(Enum):
    NEG = auto()
    RELU = auto()
    LOG = auto()
    EXP = auto()
    SQRT = auto()
    SIGMOID = auto()

class BinaryOps(Enum):
    ADD = auto()
    SUB = auto()
    MUL = auto()
    DIV = auto()
    CMPLT = auto()
    MAX = auto()

def lazybuffer_binary_e(self, op, other):
    """Apply a binary elementwise op between two LazyBuffers, returning a new LazyBuffer."""
    a, b = self._np, other._np
    if op is BinaryOps.ADD:
        out = a + b
    elif op is BinaryOps.SUB:
        out = a - b
    elif op is BinaryOps.MUL:
        out = a * b
    elif op is BinaryOps.DIV:
        out = a / b
    elif op is BinaryOps.CMPLT:
        out = (a < b).astype(a.dtype)
    elif op is BinaryOps.MAX:
        out = np.maximum(a, b)
    else:
        raise ValueError(f"Unsupported binary op: {op}")
    return LazyBuffer(out)

LazyBuffer.e = lazybuffer_binary_e

# Step 9 - lazybuffer_r
import numpy as np
from enum import Enum, auto

class ReduceOps(Enum):
    SUM = auto()
    MAX = auto()

def r(self, op, axis):
    """Reduce the underlying array along axis (SUM or MAX), keeping reduced dims as size 1."""
    x = self._np
    if op is ReduceOps.SUM:
        out = np.sum(x, axis=axis, keepdims=True)
    elif op is ReduceOps.MAX:
        out = np.max(x, axis=axis, keepdims=True)
    else:
        raise ValueError(f"Unsupported reduce op: {op}")
    return LazyBuffer(out)

LazyBuffer.r = r

# Step 10 - lazybuffer_reshape
import numpy as np

def reshape(self, new_shape):
    """Return a new LazyBuffer with the array reshaped to new_shape."""
    return LazyBuffer(self._np.reshape(new_shape))

LazyBuffer.reshape = reshape

# Step 11 - lazybuffer_expand
import numpy as np

def expand(self, new_shape):
    """Broadcast this buffer's size-1 dims out to new_shape."""
    return LazyBuffer(np.broadcast_to(self._np, new_shape).copy())

LazyBuffer.expand = expand

# Step 12 - lazybuffer_permute
import numpy as np

def permute(self, order):
    """Return a new LazyBuffer with axes reordered according to order."""
    return LazyBuffer(np.transpose(self._np, order))

LazyBuffer.permute = permute

# Step 13 - Function
class Function:
    def __init__(self, *tensors):
        self.needs_input_grad = [t.requires_grad for t in tensors]
        if any(flag is True for flag in self.needs_input_grad):
            self.requires_grad = True
        elif any(flag is None for flag in self.needs_input_grad):
            self.requires_grad = None
        else:
            self.requires_grad = False
        if self.requires_grad:
            self.parents = tensors

# Step 14 - function_forward_backward_stubs
def function_forward_backward_stubs():
    """Attach forward and backward stubs to Function that raise NotImplementedError."""

    def forward(self, *args, **kwargs):
        raise NotImplementedError

    def backward(self, *args, **kwargs):
        raise NotImplementedError

    Function.forward = forward
    Function.backward = backward

# Step 15 - apply
@classmethod
def apply(cls, *tensors, **kwargs):
    ctx = cls(*tensors)
    buf = ctx.forward(*[t.lazydata for t in tensors], **kwargs)
    out = Tensor(buf, requires_grad=ctx.requires_grad)
    if ctx.requires_grad:
        out._ctx = ctx
    return out

# Provided: attaches apply onto the Function base class. Leave this as-is.
for _obj in list(globals().values()):
    if isinstance(_obj, type):
        for _k in _obj.__mro__:
            if _k.__name__ == 'Function':
                _k.apply = apply

# Belt-and-braces: unconditional direct attachment.
Function.apply = apply

# Step 16 - Neg
import numpy as np

class Neg(Function):
    def forward(self, x):
        return x.e(UnaryOps.NEG)

    def backward(self, grad_output):
        return grad_output.e(UnaryOps.NEG)





def e(self, op, other=None):
    """Apply a unary op (one argument) or binary op (with other) elementwise."""
    x = self._np
    if isinstance(op, UnaryOps):
        if op is UnaryOps.NEG:
            out = -x
        elif op is UnaryOps.RELU:
            out = np.maximum(x, 0)
        elif op is UnaryOps.LOG:
            out = np.log(x)
        elif op is UnaryOps.EXP:
            out = np.exp(x)
        elif op is UnaryOps.SQRT:
            out = np.sqrt(x)
        elif op is UnaryOps.SIGMOID:
            out = 1 / (1 + np.exp(-x))
        else:
            raise ValueError(f"Unsupported unary op: {op}")
    elif isinstance(op, BinaryOps):
        if other is None:
            raise TypeError(f"{op} needs a second LazyBuffer")
        y = other._np
        if op is BinaryOps.ADD:
            out = x + y
        elif op is BinaryOps.SUB:
            out = x - y
        elif op is BinaryOps.MUL:
            out = x * y
        elif op is BinaryOps.DIV:
            out = x / y
        elif op is BinaryOps.CMPLT:
            out = (x < y).astype(x.dtype)
        elif op is BinaryOps.MAX:
            out = np.maximum(x, y)
        else:
            raise ValueError(f"Unsupported binary op: {op}")
    else:
        raise ValueError(f"Unsupported op: {op}")
    return LazyBuffer(out)

LazyBuffer.e = e

# Step 17 - Relu
class Relu(Function):
    def forward(self, x):
        self.x = x
        return x.e(UnaryOps.RELU)

    def backward(self, grad_output):
        # Mask is 1.0 where x > 0, else 0.0, built from CMPLT: (0 < x)
        zero = LazyBuffer.const(0.0, self.x.shape)
        mask = zero.e(BinaryOps.CMPLT, self.x)
        return grad_output.e(BinaryOps.MUL, mask)

# Step 18 - Log
class Log(Function):
    def forward(self, x):
        self.x = x
        return x.e(UnaryOps.LOG)

    def backward(self, grad_output):
        return grad_output.e(BinaryOps.DIV, self.x)

# Step 19 - Exp
class Exp(Function):
    def forward(self, x):
        self.out = x.e(UnaryOps.EXP)
        return self.out

    def backward(self, grad_output):
        return grad_output.e(BinaryOps.MUL, self.out)

# Step 20 - Sqrt
class Sqrt(Function):
    def forward(self, x):
        self.out = x.e(UnaryOps.SQRT)
        return self.out

    def backward(self, grad_output):
        denom = self.out.e(BinaryOps.MUL, LazyBuffer.const(2.0, self.out.shape))
        return grad_output.e(BinaryOps.DIV, denom)

# Step 21 - Sigmoid
class Sigmoid(Function):
    def forward(self, x):
        self.out = x.e(UnaryOps.SIGMOID)
        return self.out

    def backward(self, grad_output):
        one = LazyBuffer.const(1.0, self.out.shape)
        one_minus_out = one.e(BinaryOps.SUB, self.out)
        deriv = self.out.e(BinaryOps.MUL, one_minus_out)
        return grad_output.e(BinaryOps.MUL, deriv)

# Step 22 - Add
class Add(Function):
    def forward(self, x, y):
        return x.e(BinaryOps.ADD, y)

    def backward(self, grad_output):
        grad_x = grad_output if self.needs_input_grad[0] else None
        grad_y = grad_output if self.needs_input_grad[1] else None
        return grad_x, grad_y

# Step 23 - Sub
class Sub(Function):
    def forward(self, x, y):
        return x.e(BinaryOps.SUB, y)

    def backward(self, grad_output):
        grad_x = grad_output if self.needs_input_grad[0] else None
        grad_y = grad_output.e(UnaryOps.NEG) if self.needs_input_grad[1] else None
        return grad_x, grad_y

# Step 24 - Mul
class Mul(Function):
    def forward(self, x, y):
        self.x = x
        self.y = y
        return x.e(BinaryOps.MUL, y)

    def backward(self, grad_output):
        grad_x = grad_output.e(BinaryOps.MUL, self.y) if self.needs_input_grad[0] else None
        grad_y = grad_output.e(BinaryOps.MUL, self.x) if self.needs_input_grad[1] else None
        return grad_x, grad_y

# Step 25 - Div
class Div(Function):
    def forward(self, x, y):
        self.x = x
        self.y = y
        return x.e(BinaryOps.DIV, y)

    def backward(self, grad_output):
        grad_x = None
        grad_y = None
        if self.needs_input_grad[0]:
            grad_x = grad_output.e(BinaryOps.DIV, self.y)
        if self.needs_input_grad[1]:
            # d(x/y)/dy = -x / y^2
            y_sq = self.y.e(BinaryOps.MUL, self.y)
            neg_x = self.x.e(UnaryOps.NEG)
            grad_y = grad_output.e(BinaryOps.MUL, neg_x.e(BinaryOps.DIV, y_sq))
        return grad_x, grad_y

# Step 26 - sum_function_forward
class Sum(Function):
    def forward(self, x, axis):
        self.input_shape = x.shape
        self.axis = axis
        return x.r(ReduceOps.SUM, axis)

# Step 27 - sum_function_backward
def backward(self, grad_output):
    return grad_output.expand(self.input_shape)

# Step 28 - max_function_forward
class Max(Function):
    def forward(self, x, axis):
        self.x = x
        self.axis = axis
        self.out = x.r(ReduceOps.MAX, axis)
        return self.out

# Step 29 - max_function_backward
def backward(self, grad_output):
    max_b = self.out.expand(self.x.shape)
    # 1.0 where x is strictly below the max, 0.0 where x equals it
    below = self.x.e(BinaryOps.CMPLT, max_b)
    eq = LazyBuffer.const(1.0, self.x.shape).e(BinaryOps.SUB, below)

    # Number of max positions in each reduced bucket, expanded back to input shape
    count = eq.r(ReduceOps.SUM, self.axis).expand(self.x.shape)

    # Split the gradient evenly across ties
    share = grad_output.expand(self.x.shape).e(BinaryOps.DIV, count)
    return share.e(BinaryOps.MUL, eq)

Max.backward = backward

# Step 30 - Reshape
class Reshape(Function):
    def forward(self, x, shape):
        self.input_shape = x.shape
        return x.reshape(shape)

    def backward(self, grad_output):
        return grad_output.reshape(self.input_shape)

# Step 31 - expand_function_forward
def expand_function_forward(ctx, x, shape):
    ctx.input_shape = x.shape
    return x.expand(shape)

# Step 32 - expand_function_backward
def expand_function_backward(ctx, grad_output):
    in_shape = tuple(ctx.input_shape)
    out_shape = grad_output.shape
    # Pad the input shape with leading 1s so it lines up with the output dims
    padded = (1,) * (len(out_shape) - len(in_shape)) + in_shape

    g = grad_output
    for axis in range(len(out_shape)):
        # Sum over every axis that was stretched from size 1
        if padded[axis] == 1 and out_shape[axis] != 1:
            g = g.r(ReduceOps.SUM, axis)
    return g.reshape(in_shape)

# Step 33 - permute_function_forward_backward
def permute_function_forward_backward():
    def forward(ctx, x, order):
        ctx.order = tuple(order)
        return x.permute(ctx.order)

    def backward(ctx, grad_output):
        inverse = tuple(argsort(ctx.order))
        return grad_output.permute(inverse)

    return forward, backward

# Step 34 - Tensor
import numpy as np

class Tensor:
    def __init__(self, data, requires_grad=False):
        if isinstance(data, LazyBuffer):
            # Reuse an existing buffer instead of wrapping it again
            self.lazydata = data
        else:
            # Treat all numeric input as float32
            self.lazydata = LazyBuffer(np.asarray(data, dtype=np.float32))
        self.requires_grad = requires_grad
        self.grad = None
        self._ctx = None

    @property
    def data(self):
        return self.lazydata

    @data.setter
    def data(self, value):
        self.lazydata = value

    @property
    def shape(self):
        return self.lazydata.shape

    @property
    def dtype(self):
        return self.lazydata.dtype

    def numpy(self):
        return self.lazydata._np

# Step 35 - tensor_from_data
import numpy as np

def tensor_from_data(data, requires_grad=False):
    if isinstance(data, LazyBuffer):
        # Reuse the existing buffer without copying
        return Tensor(data, requires_grad=requires_grad)
    # Scalars, nested lists, and numpy arrays all go through asarray as float32
    return Tensor(LazyBuffer(np.asarray(data, dtype=np.float32)), requires_grad=requires_grad)

# Step 36 - tensor_creation_helpers
def tensor_creation_helpers():
    def full_fn(shape, value):
        return Tensor(LazyBuffer.const(value, shape))

    def zeros_fn(shape):
        return full_fn(shape, 0.0)

    def ones_fn(shape):
        return full_fn(shape, 1.0)

    return zeros_fn, ones_fn, full_fn

# Step 37 - tensor_randn
import numpy as np

def tensor_randn(shape, seed=None, requires_grad=False):
    """Return a Tensor of standard-normal samples with the given shape."""
    n = int(np.prod(shape)) if len(shape) > 0 else 1
    # Box-Muller needs two uniforms per pair of normals; draw an even count
    m = n + (n % 2)
    u = LazyBuffer.rand((m,), seed=seed)._np.astype(np.float64)
    u1 = np.clip(u[0::2], np.finfo(np.float64).tiny, 1.0)  # avoid log(0)
    u2 = u[1::2]
    r = np.sqrt(-2.0 * np.log(u1))
    theta = 2.0 * np.pi * u2
    z = np.empty(m, dtype=np.float64)
    z[0::2] = r * np.cos(theta)
    z[1::2] = r * np.sin(theta)
    samples = z[:n].reshape(shape).astype(np.float32)
    return Tensor(LazyBuffer(samples), requires_grad=requires_grad)

# Step 38 - build_topological_order
class Tensor:
    def __init__(self, data, requires_grad=False, _ctx=None):
        if isinstance(data, LazyBuffer):
            # Reuse an existing buffer instead of wrapping it again
            self.lazydata = data
        else:
            # Treat all numeric input as float32
            self.lazydata = LazyBuffer(np.asarray(data, dtype=np.float32))
        self.requires_grad = requires_grad
        self.grad = None
        self._ctx = _ctx



def build_topological_order(tensor):
    """Return every Tensor reachable from tensor, parents before children."""
    order = []
    visited = set()

    def visit(node):
        if id(node) in visited:
            return
        visited.add(id(node))
        if node._ctx is not None:
            for parent in node._ctx.parents:
                visit(parent)
        order.append(node)

    visit(tensor)
    return order

# Step 39 - tensor_backward
class Tensor:
    def __init__(self, data, requires_grad=False, _ctx=None):
        if isinstance(data, LazyBuffer):
            self.lazydata = data
        else:
            self.lazydata = LazyBuffer(np.asarray(data, dtype=np.float32))
        self.requires_grad = requires_grad
        self.grad = None
        self._ctx = _ctx

    @property
    def data(self):
        return self.lazydata

    @data.setter
    def data(self, value):
        self.lazydata = value

    @property
    def shape(self):
        return self.lazydata.shape

    @property
    def dtype(self):
        return self.lazydata.dtype

    def numpy(self):
        return self.lazydata._np





def tensor_backward(tensor):
    """Seed the root gradient with ones and propagate gradients to every requires_grad node."""
    tensor.grad = Tensor(LazyBuffer.const(1.0, tensor.lazydata.shape))

    for node in reversed(build_topological_order(tensor)):
        ctx = node._ctx
        if ctx is None or node.grad is None:
            continue

        grads = ctx.backward(node.grad.lazydata)
        if not isinstance(grads, tuple):
            grads = (grads,)

        for parent, g in zip(ctx.parents, grads):
            if g is None or not parent.requires_grad:
                continue
            if parent.grad is None:
                parent.grad = Tensor(g)
            else:
                # Several children can feed one parent, so their gradients add up
                summed = parent.grad.lazydata.e(BinaryOps.ADD, g)
                parent.grad = Tensor(summed)

# Step 40 - bind_unary_tensor_methods
def bind_unary_tensor_methods():
    """Map unary op names to callables that apply the matching Function to a Tensor."""
    unary_functions = {
        'neg': Neg,
        'relu': Relu,
        'log': Log,
        'exp': Exp,
        'sqrt': Sqrt,
        'sigmoid': Sigmoid,
    }
    return {
        name: (lambda fn: lambda t: fn.apply(t))(fn_cls)
        for name, fn_cls in unary_functions.items()
    }

# Step 41 - broadcasted
class Expand(Function):
    def forward(self, x, shape):
        return expand_function_forward(self, x, shape)

    def backward(self, grad_output):
        return expand_function_backward(self, grad_output)


def broadcasted(x, y):
    """Return (x, y) expanded to one common shape using numpy broadcasting rules."""
    common = tuple(np.broadcast_shapes(x.shape, y.shape))

    def to_shape(t):
        if t.shape == common:
            return t
        return Expand.apply(t, shape=common)

    return to_shape(x), to_shape(y)

# Step 42 - bind_binary_tensor_methods
def bind_binary_tensor_methods():
    """Attach broadcasting add/sub/mul/div methods and operator hooks onto Tensor."""

    def make_method(fn_cls):
        def method(self, other):
            if not isinstance(other, Tensor):
                other = tensor_from_data(other)
            a, b = broadcasted(self, other)
            return fn_cls.apply(a, b)
        return method

    Tensor.add = make_method(Add)
    Tensor.sub = make_method(Sub)
    Tensor.mul = make_method(Mul)
    Tensor.div = make_method(Div)

    Tensor.__add__ = Tensor.add
    Tensor.__sub__ = Tensor.sub
    Tensor.__mul__ = Tensor.mul
    Tensor.__truediv__ = Tensor.div

# Step 43 - bind_movement_tensor_methods
def bind_movement_tensor_methods():
    """Return reshape/expand/permute methods that route through movement Functions."""

    forward_fn, backward_fn = permute_function_forward_backward()

    class Permute(Function):
        def forward(self, x, order):
            return forward_fn(self, x, order)

        def backward(self, grad_output):
            return backward_fn(self, grad_output)

    class ExpandFn(Function):
        def forward(self, x, shape):
            return expand_function_forward(self, x, shape)

        def backward(self, grad_output):
            return expand_function_backward(self, grad_output)

    def _normalize(args):
        # Accept both t.reshape((2, 3)) and t.reshape(2, 3)
        if len(args) == 1 and isinstance(args[0], (tuple, list)):
            return tuple(args[0])
        return tuple(args)

    def reshape(self, *args):
        return Reshape.apply(self, shape=_normalize(args))

    def expand(self, *args):
        return ExpandFn.apply(self, shape=_normalize(args))

    def permute(self, *args):
        return Permute.apply(self, order=_normalize(args))

    return {'reshape': reshape, 'expand': expand, 'permute': permute}

# Step 44 - bind_reduce_tensor_methods
import numpy as np

def bind_reduce_tensor_methods():
    """Attach sum and max reduction methods (with axis and keepdim) onto Tensor."""

    def _normalize_axes(axis, ndim):
        # None reduces over every axis; an int becomes a one-element tuple
        if axis is None:
            return tuple(range(ndim))
        if isinstance(axis, (int, np.integer)):
            axis = (axis,)
        axes = set()
        for a in axis:
            if not -ndim <= a < ndim:
                raise IndexError(f"axis {a} is out of bounds for {ndim}-dimensional tensor")
            axes.add(a % ndim)  # normalize negative axes
        return tuple(sorted(axes))

    def _reduce(fn_cls, self, axis, keepdim):
        axes = _normalize_axes(axis, len(self.shape))
        out = self
        # Reduce one axis at a time; forward keeps the reduced dim as size 1,
        # so the remaining axis indices stay valid
        for ax in axes:
            out = fn_cls.apply(out, axis=ax)
        if not keepdim and axes:
            new_shape = tuple(d for i, d in enumerate(self.shape) if i not in axes)
            out = Reshape.apply(out, shape=new_shape)
        return out

    def sum(self, axis=None, keepdim=False):
        return _reduce(Sum, self, axis, keepdim)

    def max(self, axis=None, keepdim=False):
        return _reduce(Max, self, axis, keepdim)

    Tensor.sum = sum
    Tensor.max = max

# Step 45 - tensor_mean
bind_binary_tensor_methods()
bind_reduce_tensor_methods()

def tensor_mean(x, axis=None, keepdim=False):
    """Return the arithmetic mean of x over axis (or all elements when axis is None)."""
    ndim = len(x.shape)
    if axis is None:
        axes = tuple(range(ndim))
    elif isinstance(axis, int):
        axes = (axis % ndim,)
    else:
        axes = tuple(a % ndim for a in axis)

    count = 1
    for ax in axes:
        count *= x.shape[ax]

    total = x
    for ax in axes:
        total = Sum.apply(total, axis=ax)
    if not keepdim and axes:
        new_shape = tuple(d for i, d in enumerate(x.shape) if i not in axes)
        total = Reshape.apply(total, shape=new_shape)

    return total.div(tensor_from_data(float(count)))

# Step 46 - tensor_transpose
def tensor_transpose(x, ax1=-2, ax2=-1):
    """Return x with axes ax1 and ax2 swapped, keeping it on the autograd graph."""
    ndim = len(x.shape)
    a1 = ax1 % ndim
    a2 = ax2 % ndim
    order = list(range(ndim))
    order[a1], order[a2] = order[a2], order[a1]
    return x.permute(tuple(order))

# Step 47 - tensor_matmul_2d
def tensor_matmul_2d(a, b):
    """Compute the 2D matrix product of a (m, k) and b (k, n) without a matmul primitive."""
    m, k = a.shape
    k2, n = b.shape
    if k != k2:
        raise ValueError(f"inner dimensions must match: {a.shape} and {b.shape}")

    a3 = Reshape.apply(a, shape=(m, k, 1))
    b3 = Reshape.apply(b, shape=(1, k, n))
    a3, b3 = broadcasted(a3, b3)  # both become (m, k, n)
    prod = Mul.apply(a3, b3)
    summed = Sum.apply(prod, axis=1)  # (m, 1, n)
    out = Reshape.apply(summed, shape=(m, n))
    assert out.shape == (m, n), f"final reshape returned {out.shape}, expected {(m, n)}"
    return out

# Step 48 - tensor_softmax
def tensor_softmax(x, axis=-1):
    """Return softmax of x along axis, computed stably by subtracting the slice max."""
    ndim = len(x.shape)
    ax = axis % ndim

    # Per-slice max, kept as size-1 so it broadcasts back over the slice.
    # Softmax is invariant to this shift, so detach it from the graph.
    m = Max.apply(x, axis=ax)
    m = Tensor(m.lazydata)

    xs, ms = broadcasted(x, m)
    shifted = Sub.apply(xs, ms)

    e = Exp.apply(shifted)

    s = Sum.apply(e, axis=ax)
    es, ss = broadcasted(e, s)
    return Div.apply(es, ss)

# Step 49 - tensor_log_softmax
import numpy as np
from enum import Enum, auto


# ---------- Enums ----------

class UnaryOps(Enum):
    NEG = auto()
    RELU = auto()
    LOG = auto()
    EXP = auto()
    SQRT = auto()
    SIGMOID = auto()

class BinaryOps(Enum):
    ADD = auto()
    SUB = auto()
    MUL = auto()
    DIV = auto()
    CMPLT = auto()
    MAX = auto()

class ReduceOps(Enum):
    SUM = auto()
    MAX = auto()


# ---------- LazyBuffer ----------

class LazyBuffer:
    def __init__(self, np_array):
        self._np = np.asarray(np_array, dtype=np.float32)

    @property
    def shape(self):
        return self._np.shape

    @property
    def dtype(self):
        return self._np.dtype

    @staticmethod
    def const(value, shape):
        return LazyBuffer(np.full(shape, value, dtype=np.float32))

    @staticmethod
    def rand(shape, seed=None):
        rng = np.random.default_rng(seed)
        return LazyBuffer(rng.random(shape, dtype=np.float32))

    def e(self, op, other=None):
        x = self._np
        if isinstance(op, UnaryOps):
            if op is UnaryOps.NEG:
                out = -x
            elif op is UnaryOps.RELU:
                out = np.maximum(x, 0)
            elif op is UnaryOps.LOG:
                out = np.log(x)
            elif op is UnaryOps.EXP:
                out = np.exp(x)
            elif op is UnaryOps.SQRT:
                out = np.sqrt(x)
            elif op is UnaryOps.SIGMOID:
                out = 1 / (1 + np.exp(-x))
            else:
                raise ValueError(f"Unsupported unary op: {op}")
        elif isinstance(op, BinaryOps):
            if other is None:
                raise TypeError(f"{op} needs a second LazyBuffer")
            y = other._np
            if op is BinaryOps.ADD:
                out = x + y
            elif op is BinaryOps.SUB:
                out = x - y
            elif op is BinaryOps.MUL:
                out = x * y
            elif op is BinaryOps.DIV:
                out = x / y
            elif op is BinaryOps.CMPLT:
                out = (x < y).astype(x.dtype)
            elif op is BinaryOps.MAX:
                out = np.maximum(x, y)
            else:
                raise ValueError(f"Unsupported binary op: {op}")
        else:
            raise ValueError(f"Unsupported op: {op}")
        return LazyBuffer(out)

    def r(self, op, axis):
        x = self._np
        if op is ReduceOps.SUM:
            out = np.sum(x, axis=axis, keepdims=True)
        elif op is ReduceOps.MAX:
            out = np.max(x, axis=axis, keepdims=True)
        else:
            raise ValueError(f"Unsupported reduce op: {op}")
        return LazyBuffer(out)

    def reshape(self, new_shape):
        return LazyBuffer(self._np.reshape(new_shape))

    def expand(self, new_shape):
        return LazyBuffer(np.broadcast_to(self._np, new_shape).copy())

    def permute(self, order):
        return LazyBuffer(np.transpose(self._np, order))


# ---------- Function base ----------

class Function:
    def __init__(self, *tensors):
        self.parents = tensors
        self.needs_input_grad = [t.requires_grad for t in tensors]
        if any(flag is True for flag in self.needs_input_grad):
            self.requires_grad = True
        elif any(flag is None for flag in self.needs_input_grad):
            self.requires_grad = None
        else:
            self.requires_grad = False

    @classmethod
    def apply(cls, *tensors, **kwargs):
        ctx = cls(*tensors)
        buf = ctx.forward(*[t.lazydata for t in tensors], **kwargs)
        out = Tensor(buf, requires_grad=ctx.requires_grad)
        if ctx.requires_grad:
            out._ctx = ctx
        return out


# ---------- Tensor ----------

class Tensor:
    def __init__(self, data, requires_grad=False, _ctx=None):
        if isinstance(data, LazyBuffer):
            self.lazydata = data
        else:
            self.lazydata = LazyBuffer(np.asarray(data, dtype=np.float32))
        self.requires_grad = requires_grad
        self.grad = None
        self._ctx = _ctx

    @property
    def data(self):
        return self.lazydata

    @data.setter
    def data(self, value):
        self.lazydata = value

    @property
    def shape(self):
        return self.lazydata.shape

    @property
    def dtype(self):
        return self.lazydata.dtype

    def numpy(self):
        # float64 so rounding and printing behave as expected
        return np.array(self.lazydata._np, dtype=np.float64)


def tensor_from_data(data, requires_grad=False):
    if isinstance(data, LazyBuffer):
        return Tensor(data, requires_grad=requires_grad)
    return Tensor(LazyBuffer(np.asarray(data, dtype=np.float32)), requires_grad=requires_grad)


# ---------- Differentiable ops ----------

class Neg(Function):
    def forward(self, x):
        return x.e(UnaryOps.NEG)
    def backward(self, grad_output):
        return grad_output.e(UnaryOps.NEG)

class Exp(Function):
    def forward(self, x):
        self.out = x.e(UnaryOps.EXP)
        return self.out
    def backward(self, grad_output):
        return grad_output.e(BinaryOps.MUL, self.out)

class Log(Function):
    def forward(self, x):
        self.x = x
        return x.e(UnaryOps.LOG)
    def backward(self, grad_output):
        return grad_output.e(BinaryOps.DIV, self.x)

class Add(Function):
    def forward(self, x, y):
        return x.e(BinaryOps.ADD, y)
    def backward(self, grad_output):
        grad_x = grad_output if self.needs_input_grad[0] else None
        grad_y = grad_output if self.needs_input_grad[1] else None
        return grad_x, grad_y

class Sub(Function):
    def forward(self, x, y):
        return x.e(BinaryOps.SUB, y)
    def backward(self, grad_output):
        grad_x = grad_output if self.needs_input_grad[0] else None
        grad_y = grad_output.e(UnaryOps.NEG) if self.needs_input_grad[1] else None
        return grad_x, grad_y

class Sum(Function):
    def forward(self, x, axis):
        self.input_shape = x.shape
        self.axis = axis
        return x.r(ReduceOps.SUM, axis)
    def backward(self, grad_output):
        return grad_output.expand(self.input_shape)

class Max(Function):
    def forward(self, x, axis):
        self.x = x
        self.axis = axis
        self.out = x.r(ReduceOps.MAX, axis)
        return self.out
    def backward(self, grad_output):
        max_b = self.out.expand(self.x.shape)
        below = self.x.e(BinaryOps.CMPLT, max_b)
        eq = LazyBuffer.const(1.0, self.x.shape).e(BinaryOps.SUB, below)
        count = eq.r(ReduceOps.SUM, self.axis).expand(self.x.shape)
        share = grad_output.expand(self.x.shape).e(BinaryOps.DIV, count)
        return share.e(BinaryOps.MUL, eq)

class Reshape(Function):
    def forward(self, x, shape):
        self.input_shape = x.shape
        return x.reshape(shape)
    def backward(self, grad_output):
        return grad_output.reshape(self.input_shape)

class Mul(Function):
    def forward(self, x, y):
        self.x = x
        self.y = y
        return x.e(BinaryOps.MUL, y)
    def backward(self, grad_output):
        grad_x = grad_output.e(BinaryOps.MUL, self.y) if self.needs_input_grad[0] else None
        grad_y = grad_output.e(BinaryOps.MUL, self.x) if self.needs_input_grad[1] else None
        return grad_x, grad_y

class Div(Function):
    def forward(self, x, y):
        self.x = x
        self.y = y
        return x.e(BinaryOps.DIV, y)
    def backward(self, grad_output):
        grad_x = None
        grad_y = None
        if self.needs_input_grad[0]:
            grad_x = grad_output.e(BinaryOps.DIV, self.y)
        if self.needs_input_grad[1]:
            y_sq = self.y.e(BinaryOps.MUL, self.y)
            neg_x = self.x.e(UnaryOps.NEG)
            grad_y = grad_output.e(BinaryOps.MUL, neg_x.e(BinaryOps.DIV, y_sq))
        return grad_x, grad_y


# ---------- Shape helpers ----------

def broadcasted(x, y):
    common = tuple(np.broadcast_shapes(x.shape, y.shape))
    def to_shape(t):
        if t.shape == common:
            return t
        return Expand.apply(t, shape=common)
    return to_shape(x), to_shape(y)

class Expand(Function):
    def forward(self, x, shape):
        self.input_shape = x.shape
        return x.expand(shape)
    def backward(self, grad_output):
        in_shape = tuple(self.input_shape)
        out_shape = grad_output.shape
        padded = (1,) * (len(out_shape) - len(in_shape)) + in_shape
        g = grad_output
        for axis in range(len(out_shape)):
            if padded[axis] == 1 and out_shape[axis] != 1:
                g = g.r(ReduceOps.SUM, axis)
        return g.reshape(in_shape)


# ---------- Softmax family ----------

def tensor_log_softmax(x, axis=-1):
    """Return log(softmax(x)) along axis, computed stably via the log-sum-exp shift."""
    ndim = len(x.shape)
    ax = axis % ndim

    m = Tensor(Max.apply(x, axis=ax).lazydata)
    xs, ms = broadcasted(x, m)
    shifted = Sub.apply(xs, ms)

    lse = Log.apply(Sum.apply(Exp.apply(shifted), axis=ax))
    ls, lses = broadcasted(shifted, lse)
    return Sub.apply(ls, lses)

# Step 50 - sparse_categorical_cross_entropy
def sparse_categorical_cross_entropy(logits, labels):
    """Mean negative log-probability of each sample's correct class."""
    if not isinstance(logits, Tensor):
        logits = tensor_from_data(logits)
    n, c = logits.shape
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    if labels.shape[0] != n:
        raise ValueError(f"expected {n} labels, got {labels.shape[0]}")
    if labels.min() < 0 or labels.max() >= c:
        raise ValueError("labels out of range for the number of classes")

    logp = tensor_log_softmax(logits, axis=-1)

    # One-hot mask selects the correct class for each sample
    mask_np = np.zeros((n, c), dtype=np.float32)
    mask_np[np.arange(n), labels] = 1.0
    mask = tensor_from_data(mask_np)

    picked = Mul.apply(logp, mask)              # (N, C), zero except correct class
    per_row = Sum.apply(picked, axis=1)         # (N, 1)
    total = Sum.apply(per_row, axis=0)          # (1, 1)
    total = Reshape.apply(total, shape=())      # scalar

    scale = tensor_from_data(-1.0 / n)
    total, scale = broadcasted(total, scale)
    return Mul.apply(total, scale)

# Step 51 - Linear
class Linear:
    def __init__(self, in_features, out_features, seed=None):
        self.in_features = in_features
        self.out_features = out_features
        # Weight of shape (in, out) drawn from a standard normal, trainable
        self.weight = tensor_randn((in_features, out_features), seed=seed, requires_grad=True)
        # Bias of shape (out,), starting at zero, trainable
        self.bias = Tensor(LazyBuffer.const(0.0, (out_features,)), requires_grad=True)

    def __call__(self, x):
        if not isinstance(x, Tensor):
            x = tensor_from_data(x)
        xw = tensor_matmul_2d(x, self.weight)          # (n, out)
        xw, b = broadcasted(xw, self.bias)             # bias stretched to (n, out)
        return Add.apply(xw, b)

    def parameters(self):
        return [self.weight, self.bias]

# Step 52 - MLP
class MLP:
    """Two-layer MLP: Linear -> relu -> Linear."""
    def __init__(self, in_features, hidden, out_features, seed=None):
        self.fc1 = Linear(in_features, hidden, seed=seed)
        # Offset the second seed so the two layers don't get identical weights
        seed2 = None if seed is None else seed + 1
        self.fc2 = Linear(hidden, out_features, seed=seed2)
        self._relu = bind_unary_tensor_methods()['relu']

    def __call__(self, x):
        if not isinstance(x, Tensor):
            x = tensor_from_data(x)
        h = self._relu(self.fc1(x))
        return self.fc2(h)

    def parameters(self):
        return self.fc1.parameters() + self.fc2.parameters()

# Step 53 - sgd_step
def sgd_step(parameters, learning_rate):
    """Update each parameter in place: param -= learning_rate * grad."""
    for p in parameters:
        if p.grad is None:
            continue
        # Scale the gradient buffer by the learning rate, then subtract it from the parameter
        scaled = p.grad.lazydata.e(BinaryOps.MUL, LazyBuffer.const(learning_rate, p.grad.shape))
        p.data = p.data.e(BinaryOps.SUB, scaled)

# Step 54 - zero_grad
def zero_grad(parameters):
    """Reset each parameter's gradient to None so the next backward pass starts fresh."""
    for p in parameters:
        p.grad = None

# Step 55 - make_toy_digit_dataset
import numpy as np

def make_toy_digit_dataset(num_samples, seed=0):
    """Return noisy samples around three flattened 3x3 digit prototypes."""
    prototypes = np.array([
        [0, 1, 0, 1, 0, 1, 0, 1, 0],  # class 0
        [1, 1, 1, 0, 1, 0, 1, 1, 1],  # class 1
        [1, 0, 1, 1, 1, 1, 1, 0, 1],  # class 2
    ], dtype=np.float32)

    rng = np.random.RandomState(seed)
    # Labels are drawn first so the noise draw below stays reproducible
    y = rng.randint(0, 3, size=num_samples).astype(np.int64)
    noise = rng.randn(num_samples, 9) * 0.1
    X = (prototypes[y] + noise).astype(np.float32)
    return X, y

# Step 56 - accuracy
def accuracy(logits, labels):
    """Return the fraction of rows whose argmax over classes equals the label."""
    if isinstance(logits, Tensor):
        logits = logits.numpy()
    logits = np.asarray(logits)
    labels = np.asarray(labels).reshape(-1)
    preds = np.argmax(logits, axis=1)
    return float(np.mean(preds == labels))

# Step 57 - train_mlp
def train_mlp(X, y, epochs=50, learning_rate=0.1, hidden=16, seed=0):
    """Train an MLP on (X, y) with full-batch gradient descent; return (model, loss_history)."""
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64).reshape(-1)
    in_features = X.shape[1]
    out_features = int(y.max()) + 1

    model = MLP(in_features, hidden, out_features, seed=seed)
    inputs = tensor_from_data(X)

    loss_history = []
    for _ in range(epochs):
        params = model.parameters()
        zero_grad(params)

        logits = model(inputs)
        loss = sparse_categorical_cross_entropy(logits, y)
        tensor_backward(loss)
        sgd_step(params, learning_rate)

        loss_history.append(float(loss.numpy()))

    return model, loss_history

# Step 58 - evaluate_mlp
def evaluate_mlp(model, X_test, y_test):
    """Return the classification accuracy of model on the held-out features and labels."""
    X_test = np.asarray(X_test, dtype=np.float32)
    logits = model(tensor_from_data(X_test))
    return accuracy(logits, np.asarray(y_test, dtype=np.int64).reshape(-1))

