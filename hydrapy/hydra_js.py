"""A small JavaScript evaluator, enough of the language to run a Hydra sketch without a browser.

Sketches are programs, not lists of chains: they keep numbers and chains in variables, write helper
functions (``pattern = () => osc(200).kaleid(200)``), loop, and read ``time`` or ``mouse`` inside arrow
functions. This module lexes, parses and evaluates that; it knows nothing about Hydra. The names a
sketch can see (``osc``, ``o0``, ``time``...) come from a host object: ``hydra_import.HydraHost``.

It covers variables, functions and arrows (defaults, destructuring, rest), objects, arrays, template
strings, ``if``/``for``/``while`` and the usual ``Math``/array/number methods. Classes, ``try`` and
``switch`` are syntax errors. Nothing here can reach Python objects or the file system.
"""
from __future__ import annotations

import math
import random
import re

MAX_STEPS = 2_000_000      # loop turns and calls in one program run or one frame of a function: stops `while (true)`


class JSError(ValueError):
    """A syntax or run-time error in a sketch; the message ends with the line."""


class _Undefined:
    __slots__ = ()

    def __repr__(self):
        return "undefined"

    def __bool__(self):
        return False


UNDEF = _Undefined()

# ---------------------------------------------------------------------------
# Lexer
# ---------------------------------------------------------------------------

_SPACE = re.compile(r"(?:[\s\ufeff]+|//[^\n]*|/\*.*?\*/)+", re.S)
_NUM = re.compile(r"0[xX][0-9a-fA-F]+|0[bB][01]+|(?:\d[\d_]*\.?[\d_]*|\.\d[\d_]*)(?:[eE][+-]?\d+)?")
_ID = re.compile(r"[^\W\d][\w$]*|\$[\w$]*", re.U)
_OPS = sorted("""=== !== **= ... <<= >>= && || ?? => == != <= >= ++ -- += -= *= /= %= ** ?. << >>
{ } ( ) [ ] ; , < > + - * / % & | ^ ! ~ ? : = .""".split(), key=len, reverse=True)
_REGEX = re.compile(r"/(?:\\.|\[(?:\\.|[^\]\\\n])*\]|[^/\\\n\[])+/[a-z]*")
_ESC = {"n": "\n", "t": "\t", "r": "\r", "b": "\b", "f": "\f", "v": "\v", "0": "\0", "\n": ""}


class Tok:
    __slots__ = ("kind", "value", "pos", "end", "nl")

    def __init__(self, kind, value, pos, end, nl):
        self.kind, self.value, self.pos, self.end, self.nl = kind, value, pos, end, nl


def _string(src, i, quote):
    """(text, end) of the quoted string starting at ``i``; None if it isn't closed."""
    out, j = [], i + 1
    while j < len(src):
        c = src[j]
        if c == quote:
            return "".join(out), j + 1
        if c == "\\" and j + 1 < len(src):
            out.append(_ESC.get(src[j + 1], src[j + 1]))
            j += 2
            continue
        if c == "\n":
            return None
        out.append(c)
        j += 1
    return None


def _template(src, i):
    """([text or (expression source, position), ...], end) of the template literal at ``i``."""
    parts, text, j = [], [], i + 1
    while j < len(src):
        c = src[j]
        if c == "`":
            parts.append("".join(text))
            return parts, j + 1
        if c == "\\" and j + 1 < len(src):
            text.append(_ESC.get(src[j + 1], src[j + 1]))
            j += 2
            continue
        if src.startswith("${", j):
            parts.append("".join(text))
            text, depth, k = [], 1, j + 2
            while k < len(src) and depth:
                depth += {"{": 1, "}": -1}.get(src[k], 0)
                k += 1
            parts.append((src[j + 2:k - 1], j + 2))
            j = k
            continue
        text.append(c)
        j += 1
    return None


def tokenize(src: str) -> list:
    toks, i, n = [], 0, len(src)
    while True:
        m = _SPACE.match(src, i)
        nl = not toks
        if m:
            nl = nl or "\n" in m.group(0)
            i = m.end()
        if i >= n:
            toks.append(Tok("eof", "end of sketch", n, n, True))
            return toks
        c, prev = src[i], toks[-1] if toks else None
        kind, value, end = "bad", c, i + 1            # the parser reports it, or a lenient import skips it
        if c in "\"'":
            s = _string(src, i, c)
            if s:
                kind, value, end = "str", s[0], s[1]
        elif c == "`":
            s = _template(src, i)
            if s:
                kind, value, end = "tmpl", s[0], s[1]
        elif c.isdigit() or (c == "." and src[i + 1:i + 2].isdigit()):
            m = _NUM.match(src, i)
            text = m.group(0).replace("_", "")
            value = float(int(text, 0)) if text[:2].lower() in ("0x", "0b") else float(text)
            kind, end = "num", m.end()
        elif _ID.match(src, i):
            m = _ID.match(src, i)
            kind, value, end = "id", m.group(0), m.end()
        else:
            after_value = prev is not None and (prev.kind in ("num", "str", "tmpl") or prev.value in (")", "]", "}")
                                                or (prev.kind == "id" and prev.value not in ("return", "typeof")))
            m = _REGEX.match(src, i) if c == "/" and not after_value else None
            if m:
                kind, value, end = "str", m.group(0), m.end()        # patterns are opaque text here
            else:
                for op in _OPS:
                    if src.startswith(op, i):
                        kind, value, end = "op", op, i + len(op)
                        break
        toks.append(Tok(kind, value, i, end, nl))
        i = end


# ---------------------------------------------------------------------------
# Parser: nodes are tuples, the kind first
# ---------------------------------------------------------------------------

_BINARY = {"??": 1, "||": 2, "&&": 3, "|": 4, "^": 5, "&": 6, "==": 7, "!=": 7, "===": 7, "!==": 7,
           "<": 8, ">": 8, "<=": 8, ">=": 8, "<<": 9, ">>": 9, "+": 10, "-": 10, "*": 11, "/": 11, "%": 11, "**": 12}
_ASSIGN = ("=", "+=", "-=", "*=", "/=", "%=", "**=")
_CONST = {"true": True, "false": False, "null": None, "undefined": UNDEF, "NaN": math.nan, "Infinity": math.inf}
_UNSUPPORTED = ("class", "try", "switch", "throw", "import", "export", "with", "do", "yield")


class Parser:
    def __init__(self, src: str):
        self.src, self.toks, self.i = src, tokenize(src), 0

    # -- helpers ---------------------------------------------------------
    @property
    def tok(self) -> Tok:
        return self.toks[self.i]

    def line(self, pos=None) -> int:
        return self.src.count("\n", 0, self.tok.pos if pos is None else pos) + 1

    def fail(self, message: str):
        raise JSError(f"{message} (line {self.line()})")

    def at(self, *values) -> bool:
        t = self.tok
        return t.kind in ("op", "id") and t.value in values

    def take(self, *values) -> bool:
        if self.at(*values):
            self.i += 1
            return True
        return False

    def expect(self, value: str):
        if not self.take(value):
            self.fail(f"expected {value!r}, found {self.tok.value!r}")

    def name(self) -> str:
        if self.tok.kind != "id":
            self.fail(f"expected a name, found {self.tok.value!r}")
        self.i += 1
        return self.toks[self.i - 1].value

    def end_statement(self):
        if self.take(";") or self.at("}") or self.tok.nl:
            return
        self.fail(f"unexpected {self.tok.value!r}")

    # -- statements ------------------------------------------------------
    def program(self) -> list:
        out = []
        while self.tok.kind != "eof":
            if not self.take(";"):
                out.append(self.statement())
        return out

    def program_lenient(self) -> list:
        """[(node or None, error or None, source text)]: a statement that doesn't parse is stepped over."""
        out = []
        while self.tok.kind != "eof":
            if self.take(";"):
                continue
            start = self.i
            try:
                node, error = self.statement(), None
            except JSError as e:
                node, error, depth, self.i = None, e, 0, start
                while self.tok.kind != "eof":
                    t = self.tok
                    if t.kind == "op":
                        depth += (t.value in ("(", "[", "{")) - (t.value in (")", "]", "}"))
                    self.i += 1
                    if depth <= 0 and self.tok.nl and not self.at(".", ")", "]", "}", ","):
                        break
            out.append((node, error, self.src[self.toks[start].pos:self.toks[self.i - 1].end]))
        return out

    def block(self) -> tuple:
        self.expect("{")
        body = []
        while not self.at("}"):
            if self.tok.kind == "eof":
                self.fail("a '{' is never closed")
            if not self.take(";"):
                body.append(self.statement())
        self.i += 1
        return ("block", body)

    def statement(self) -> tuple:
        t, after = self.tok, self.toks[min(self.i + 1, len(self.toks) - 1)]
        if t.kind == "op" and t.value == "{":
            return self.block()
        if t.kind == "id":
            word = t.value
            if word in _UNSUPPORTED and not (after.kind == "op" and after.value in ("=", ".", "=>")):
                self.fail(f"`{word}` is not supported in imported sketches")
            if word in ("const", "var") or (word == "let" and (after.kind == "id" or after.value in ("{", "["))):
                node = self.declaration()
                self.end_statement()
                return node
            if word == "async" and after.value == "function":
                self.i += 1
                return self.statement()
            if word == "function" and after.kind == "id":
                self.i += 1
                name = self.name()
                return ("function", name, self.function_rest(t.pos, name))
            if word == "return":
                self.i += 1
                value = None if self.tok.nl or self.at(";", "}") else self.expression()
                self.end_statement()
                return ("return", value)
            if word in ("break", "continue"):
                self.i += 1
                self.end_statement()
                return (word,)
            if word == "if":
                self.i += 1
                self.expect("(")
                test = self.expression()
                self.expect(")")
                then = self.statement()
                self.take(";")
                other = self.statement() if self.take("else") else None
                return ("if", test, then, other)
            if word == "while":
                self.i += 1
                self.expect("(")
                test = self.expression()
                self.expect(")")
                return ("for", None, test, None, self.body())
            if word == "for":
                return self.for_statement()
        node = ("expr", self.expression(), t.pos)
        self.end_statement()
        return node

    def body(self) -> tuple:
        return ("block", []) if self.take(";") else self.statement()

    def for_statement(self) -> tuple:
        self.i += 1
        self.expect("(")
        init = None
        if not self.at(";"):
            if self.at("let", "const", "var"):
                k = self.i
                self.i += 1
                target = self.pattern()
                if self.at("of", "in"):
                    kind = self.name()
                    seq = self.expression()
                    self.expect(")")
                    return ("forof", kind, target, seq, self.body())
                self.i = k
                init = self.declaration()
            else:
                init = ("expr", self.expression(), self.tok.pos)
        self.expect(";")
        test = None if self.at(";") else self.expression()
        self.expect(";")
        step = None if self.at(")") else self.expression()
        self.expect(")")
        return ("for", init, test, step, self.body())

    def declaration(self) -> tuple:
        self.i += 1
        pairs = []
        while True:
            target = self.pattern()
            pairs.append((target, self.assignment() if self.take("=") else None))
            if not self.take(","):
                return ("declare", pairs)

    def pattern(self) -> tuple:
        """A binding target: ``x``, ``{time, a: b}`` or ``[x, y]``, before any default."""
        if self.take("{"):
            fields = []
            while not self.take("}"):
                if self.take("..."):
                    fields.append((None, ("name", self.name()), None))
                else:
                    key = self.name()
                    target = self.pattern() if self.take(":") else ("name", key)
                    fields.append((key, target, self.assignment() if self.take("=") else None))
                if not self.at("}"):
                    self.expect(",")
            return ("object", fields)
        if self.take("["):
            items = []
            while not self.take("]"):
                if self.at(","):
                    items.append(None)
                elif self.take("..."):
                    items.append(("rest", self.pattern(), None))
                else:
                    target = self.pattern()
                    items.append(("item", target, self.assignment() if self.take("=") else None))
                if not self.at("]"):
                    self.expect(",")
            return ("array", items)
        return ("name", self.name())

    # -- functions -------------------------------------------------------
    def params(self) -> list:
        self.expect("(")
        out = []
        while not self.take(")"):
            rest = self.take("...")
            target = self.pattern()
            out.append(("rest" if rest else "item", target, self.assignment() if self.take("=") else None))
            if not self.at(")"):
                self.expect(",")
        return out

    def function_rest(self, start, name="") -> tuple:
        params = self.params()
        body = self.block()
        return ("lambda", params, body, name, (start, self.toks[self.i - 1].end))

    def is_arrow(self) -> bool:
        """Is the '(' here the start of an arrow function's parameters?"""
        depth, k = 0, self.i
        while self.toks[k].kind != "eof":
            t = self.toks[k]
            if t.kind == "op":
                depth += (t.value in ("(", "[", "{")) - (t.value in (")", "]", "}"))
                if depth == 0:
                    after = self.toks[k + 1]
                    return after.kind == "op" and after.value == "=>"
            k += 1
        return False

    def arrow(self) -> tuple:
        start = self.tok.pos
        params = self.params() if self.at("(") else [("item", ("name", self.name()), None)]
        self.expect("=>")
        if self.at("{"):
            body = self.block()
        else:
            first = self.i
            body = ("return", self.assignment(), (self.toks[first].pos, self.toks[self.i - 1].end))
        return ("lambda", params, body, "", (start, self.toks[self.i - 1].end))

    # -- expressions -----------------------------------------------------
    def expression(self) -> tuple:
        node = self.assignment()
        while self.take(","):
            node = ("comma", node, self.assignment())
        return node

    def assignment(self) -> tuple:
        t, after = self.tok, self.toks[min(self.i + 1, len(self.toks) - 1)]
        if t.kind == "id" and t.value == "async" and not after.nl and (after.value == "(" or after.kind == "id"):
            self.i += 1
            t, after = self.tok, self.toks[min(self.i + 1, len(self.toks) - 1)]
        if (t.kind == "id" and after.kind == "op" and after.value == "=>") or (self.at("(") and self.is_arrow()):
            return self.arrow()
        left = self.binary(0)
        if self.take("?"):
            yes = self.assignment()
            self.expect(":")
            return ("cond", left, yes, self.assignment())
        if self.tok.kind == "op" and self.tok.value in _ASSIGN:
            if left[0] not in ("id", "member", "index"):
                self.fail("cannot assign to this")
            op = self.tok.value[:-1]
            self.i += 1
            value = self.assignment()
            return ("assign", left, ("binary", op, left, value) if op else value)
        return left

    def binary(self, floor: int) -> tuple:
        left = self.unary()
        while self.tok.kind == "op" and self.tok.value in _BINARY:
            op = self.tok.value
            level = _BINARY[op]
            if level <= floor:
                break
            self.i += 1
            left = ("binary", op, left, self.binary(level - 1 if op == "**" else level))
        return left

    def unary(self) -> tuple:
        if self.tok.kind == "op" and self.tok.value in ("-", "+", "!", "~"):
            op = self.tok.value
            self.i += 1
            return ("unary", op, self.unary())
        if self.at("typeof", "void"):
            op = self.name()
            return ("unary", op, self.unary())
        if self.at("await"):
            self.i += 1
            return self.unary()
        if self.at("++", "--"):
            op = self.tok.value[0]
            self.i += 1
            target = self.unary()
            return ("assign", target, ("binary", op, target, ("const", 1.0)))
        node = self.postfix(self.primary())
        if self.at("++", "--") and not self.tok.nl:
            op = self.tok.value[0]
            self.i += 1
            return ("post", node, ("binary", op, node, ("const", 1.0)))
        return node

    def postfix(self, node: tuple) -> tuple:
        start = self.toks[self.i - 1].pos
        while True:
            pos = self.tok.pos
            if self.take(".", "?."):
                optional = self.toks[self.i - 1].value == "?."
                if optional and self.at("(", "["):
                    continue
                node = ("member", node, self.name(), pos, optional)
            elif self.take("["):
                node = ("index", node, self.expression(), pos)
                self.expect("]")
            elif self.at("("):
                args = self.arguments()
                node = ("call", node, args, pos, (start, self.toks[self.i - 1].end))
            else:
                return node

    def arguments(self) -> list:
        self.expect("(")
        args = []
        while not self.take(")"):
            args.append(("spread", self.assignment()) if self.take("...") else self.assignment())
            if not self.at(")"):
                self.expect(",")
        return args

    def primary(self) -> tuple:
        t = self.tok
        if t.kind in ("num", "str"):
            self.i += 1
            return ("const", t.value)
        if t.kind == "tmpl":
            self.i += 1
            parts = []
            for p in t.value:
                if isinstance(p, str):
                    parts.append(("const", p))
                else:
                    parts.append(Parser(p[0]).expression())
            return ("template", parts)
        if t.kind == "id":
            if t.value in _CONST:
                self.i += 1
                return ("const", _CONST[t.value])
            if t.value == "function":
                self.i += 1
                name = self.name() if self.tok.kind == "id" else ""
                return self.function_rest(t.pos, name)
            if t.value == "new":
                self.i += 1
                target = ("id", self.name(), t.pos)
                while self.take("."):
                    target = ("member", target, self.name(), t.pos, False)
                args = self.arguments() if self.at("(") else []
                return ("call", target, args, t.pos, (t.pos, self.toks[self.i - 1].end))
            if t.value in _UNSUPPORTED:
                self.fail(f"`{t.value}` is not supported in imported sketches")
            self.i += 1
            return ("id", t.value, t.pos)
        if self.take("("):
            node = self.expression()
            self.expect(")")
            return node
        if self.take("["):
            items = []
            while not self.take("]"):
                if self.at(","):
                    items.append(("const", UNDEF))
                else:
                    items.append(("spread", self.assignment()) if self.take("...") else self.assignment())
                if not self.at("]"):
                    self.expect(",")
            return ("arraylit", items)
        if self.take("{"):
            fields = []
            while not self.take("}"):
                fields.append(self.field())
                if not self.at("}"):
                    self.expect(",")
            return ("objectlit", fields)
        self.fail("the sketch ends in the middle of an expression" if t.kind == "eof" else f"unexpected {t.value!r}")

    def field(self) -> tuple:
        if self.take("..."):
            return (None, self.assignment())
        t = self.tok
        if self.take("["):
            key = self.expression()
            self.expect("]")
        elif t.kind in ("id", "str", "num"):
            self.i += 1
            key = ("const", t.value)
            if t.kind == "id" and self.at(",", "}"):
                return (key, ("id", t.value, t.pos))
        else:
            self.fail(f"unexpected {t.value!r}")
        if self.at("("):
            return (key, self.function_rest(t.pos))
        self.expect(":")
        return (key, self.assignment())


def names_in(node, found=None) -> set:
    """Every identifier an expression mentions."""
    found = set() if found is None else found
    if isinstance(node, (tuple, list)):
        if len(node) == 3 and node[0] == "id":
            found.add(node[1])
        else:
            for x in node:
                names_in(x, found)
    return found


def _pattern_names(p) -> set:
    if p is None:
        return set()
    if p[0] == "name":
        return {p[1]}
    if p[0] in ("item", "rest"):
        return _pattern_names(p[1])
    return set().union(*[_pattern_names(f[1] if p[0] == "object" else f) for f in p[1]])


def assigned_in_functions(node, local=None, out=None) -> set:
    """Names of outer variables that some function changes when it runs: their value isn't fixed."""
    out = set() if out is None else out
    if isinstance(node, list):
        for x in node:
            assigned_in_functions(x, local, out)
        return out
    if not isinstance(node, tuple):
        return out
    kind = node[0] if node else None
    if kind == "lambda":
        local = (local or set()) | set().union(*[_pattern_names(p) for p in node[1]])
    elif local is not None:
        if kind == "declare":
            local |= set().union(*[_pattern_names(p) for p, _ in node[1]])
        elif kind in ("assign", "post"):
            base = node[1]
            while base[0] in ("member", "index"):
                base = base[1]
            if base[0] == "id" and base[1] not in local:
                out.add(base[1])
    for x in node[1:]:
        assigned_in_functions(x, local, out)
    return out


# ---------------------------------------------------------------------------
# Values and evaluation
# ---------------------------------------------------------------------------

class JSArray(list):
    """A list that also carries what Hydra's ``.fast()``, ``.smooth()``... leave on an array."""
    speed, smoothing, shift, easing = 1.0, 0.0, 0.0, "linear"

    __hash__ = object.__hash__

    def __eq__(self, other):
        return self is other

    def like(self, values) -> "JSArray":
        out = JSArray(values)
        out.speed, out.smoothing, out.easing = self.speed, self.smoothing, self.easing
        return out


class Scope:
    __slots__ = ("vars", "parent")

    def __init__(self, parent=None, vars=None):
        self.parent, self.vars = parent, {} if vars is None else vars

    def find(self, name):
        s = self
        while s is not None:
            if name in s.vars:
                return s
            s = s.parent
        return None


class JSFunction:
    def __init__(self, node, scope, interp):
        self.params, self.body, self.name, self.span = node[1], node[2], node[3], node[4]
        self.scope, self.interp = scope, interp

    def __call__(self, *args):
        interp = self.interp
        interp.count()
        scope = Scope(self.scope)
        interp.bind_all(self.params, args, scope)
        try:
            if self.body[0] == "return":
                return interp.eval(self.body[1], scope)
            interp.run_block(self.body[1], scope)
        except _Return as r:
            return r.value
        except RecursionError:
            raise JSError("too much recursion") from None
        return UNDEF


class _Return(Exception):
    def __init__(self, value):
        self.value = value


class _Break(Exception):
    pass


class _Continue(Exception):
    pass


def is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def number(v) -> float:
    if isinstance(v, (int, float)):
        return float(v)
    if v is None:
        return 0.0
    if isinstance(v, str):
        try:
            return float(v.strip() or 0)
        except ValueError:
            return math.nan
    if isinstance(v, JSArray) and len(v) < 2:
        return number(v[0]) if v else 0.0
    return math.nan


def truthy(v) -> bool:
    if isinstance(v, float):
        return v != 0 and v == v
    if isinstance(v, (bool, int, str)):
        return bool(v)
    return v is not None and v is not UNDEF


def text(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if v is None:
        return "null"
    if is_number(v):
        if v != v or v in (math.inf, -math.inf):
            return "NaN" if v != v else ("Infinity" if v > 0 else "-Infinity")
        return str(int(v)) if v == int(v) and abs(v) < 1e21 else repr(float(v))
    if isinstance(v, JSArray):
        return ",".join("" if x is None or x is UNDEF else text(x) for x in v)
    return str(v)


def _divide(a, b):
    if b:
        return a / b
    return math.nan if a == 0 or a != a else math.copysign(math.inf, a) * math.copysign(1, b)


def _power(a, b):
    try:
        return math.pow(a, b)
    except ValueError:
        return math.inf if a == 0 else math.nan
    except OverflowError:
        return math.inf


def _int32(v):
    v = number(v)
    if not math.isfinite(v):
        return 0
    n = int(v) & 0xFFFFFFFF
    return n - (1 << 32) if n >= 1 << 31 else n


def _equal(a, b, strict):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b and (not strict or isinstance(a, bool) == isinstance(b, bool))
    if (a is None or a is UNDEF) and (b is None or b is UNDEF):
        return a is b or not strict
    if type(a) is type(b):
        return a == b if isinstance(a, str) else a is b
    if not strict and isinstance(a, (int, float, str)) and isinstance(b, (int, float, str)):
        return number(a) == number(b)
    return a is b


def binary(op, a, b):
    if op == "+":
        if isinstance(a, (str, JSArray, dict)) or isinstance(b, (str, JSArray, dict)):
            return text(a) + text(b)
        return number(a) + number(b)
    if op == "*":
        return number(a) * number(b)
    if op == "-":
        return number(a) - number(b)
    if op == "/":
        return _divide(number(a), number(b))
    if op == "%":
        a, b = number(a), number(b)
        return math.fmod(a, b) if b and math.isfinite(a) and b == b else math.nan
    if op == "**":
        return _power(number(a), number(b))
    if op in ("<", ">", "<=", ">="):
        if not (isinstance(a, str) and isinstance(b, str)):
            a, b = number(a), number(b)
        return {"<": a < b, ">": a > b, "<=": a <= b, ">=": a >= b}[op]
    if op in ("==", "!=", "===", "!=="):
        same = _equal(a, b, len(op) == 3)
        return same if op[0] == "=" else not same
    x, y = _int32(a), _int32(b)
    return float(_int32({"&": lambda: x & y, "|": lambda: x | y, "^": lambda: x ^ y,
                         "<<": lambda: x << (y & 31), ">>": lambda: x >> (y & 31)}[op]()))


def _guard(f):
    """A Math function that answers NaN where Python raises."""
    def g(*args):
        try:
            return float(f(*[number(a) for a in args]))
        except (ValueError, OverflowError, TypeError):
            return math.nan
    return g


def _whole(f):
    return lambda x: float(f(x)) if math.isfinite(x) else x


def _js_max(*a):
    return math.nan if any(x != x for x in a) else max(a, default=-math.inf)


def _js_min(*a):
    return math.nan if any(x != x for x in a) else min(a, default=math.inf)


MATH = {name: _guard(getattr(math, name)) for name in
        "sin cos tan asin acos atan atan2 sinh cosh tanh exp sqrt hypot log2 log10 log1p expm1".split()}
MATH.update({
    "abs": _guard(abs), "pow": _guard(_power), "log": _guard(lambda x: math.log(x) if x else -math.inf),
    "floor": _guard(_whole(math.floor)), "ceil": _guard(_whole(math.ceil)), "trunc": _guard(_whole(math.trunc)),
    "round": _guard(_whole(lambda x: math.floor(x + 0.5))), "sign": _guard(lambda x: (x > 0) - (x < 0)),
    "cbrt": _guard(lambda x: math.copysign(abs(x) ** (1 / 3), x)), "fround": _guard(float),
    "max": _guard(_js_max), "min": _guard(_js_min), "random": lambda *a: random.random(),
})
MATH_CONST = {"PI": math.pi, "E": math.e, "LN2": math.log(2), "LN10": math.log(10), "SQRT2": math.sqrt(2),
              "SQRT1_2": math.sqrt(0.5), "LOG2E": 1 / math.log(2), "LOG10E": 1 / math.log(10)}
MATH_OBJECT = {**MATH, **MATH_CONST}


def _slice(seq, start=0.0, end=UNDEF, *_):
    return seq[int(number(start)):None if end is UNDEF else int(number(end))]


def _array_member(arr: JSArray, name: str, interp):
    call = interp.call

    def each(f):
        return [call(f, x, float(i), arr) for i, x in enumerate(list(arr))]

    def splice(start=0.0, count=UNDEF, *items):
        i = int(number(start))
        i = max(0, len(arr) + i) if i < 0 else min(i, len(arr))
        j = len(arr) if count is UNDEF else min(len(arr), i + max(0, int(number(count))))
        cut = JSArray(arr[i:j])
        arr[i:j] = items
        return cut

    def reduce(f, *start):
        items = list(enumerate(arr))
        if start:
            value = start[0]
        elif items:
            value = items.pop(0)[1]
        else:
            raise JSError("reduce of an empty array needs a starting value")
        for i, x in items:
            value = call(f, value, x, float(i), arr)
        return value

    def sort(f=UNDEF, *_):
        import functools
        if f is UNDEF:
            arr.sort(key=text)
        else:
            def order(a, b):
                v = number(call(f, a, b))
                return (v > 0) - (v < 0)
            arr.sort(key=functools.cmp_to_key(order))
        return arr

    def fill(value=UNDEF, start=0.0, end=UNDEF, *_):
        for i in range(len(arr))[int(number(start)):None if end is UNDEF else int(number(end))]:
            arr[i] = value
        return arr

    def push(*items):
        interp.count(len(items))
        arr.extend(items)
        return float(len(arr))

    def reverse():
        arr.reverse()
        return arr

    def flat(*_):
        return JSArray([y for x in arr for y in (x if isinstance(x, JSArray) else [x])])

    def find(f, *_):
        return next((x for x, ok in zip(list(arr), each(f)) if truthy(ok)), UNDEF)

    def index_of(v, *_):
        return float(next((i for i, x in enumerate(arr) if _equal(x, v, True)), -1))

    methods = {
        "map": lambda f, *_: arr.like(each(f)),
        "filter": lambda f, *_: JSArray([x for x, ok in zip(list(arr), each(f)) if truthy(ok)]),
        "forEach": lambda f, *_: (each(f), UNDEF)[1], "flatMap": lambda f, *_: _array_member(JSArray(each(f)), "flat", interp)(),
        "some": lambda f, *_: any(map(truthy, each(f))), "every": lambda f, *_: all(map(truthy, each(f))),
        "reduce": reduce, "sort": sort, "fill": fill, "push": push, "splice": splice, "find": find, "flat": flat,
        "pop": lambda *_: arr.pop() if arr else UNDEF, "shift": lambda *_: arr.pop(0) if arr else UNDEF,
        "reverse": reverse, "slice": lambda *a: JSArray(_slice(arr, *a)),
        "concat": lambda *a: JSArray(sum([list(x) if isinstance(x, JSArray) else [x] for x in a], list(arr))),
        "join": lambda sep=",", *_: text(sep).join(text(x) for x in arr),
        "includes": lambda v, *_: index_of(v) >= 0, "indexOf": index_of,
        "keys": lambda *_: JSArray([float(i) for i in range(len(arr))]),
        "entries": lambda *_: JSArray([JSArray([float(i), x]) for i, x in enumerate(arr)]),
    }
    return methods.get(name)


def _string_member(s: str, name: str):
    methods = {
        "toUpperCase": lambda *_: s.upper(), "toLowerCase": lambda *_: s.lower(), "trim": lambda *_: s.strip(),
        "slice": lambda *a: _slice(s, *a), "substring": lambda *a: _slice(s, *a),
        "charAt": lambda i=0.0, *_: s[int(i):int(i) + 1],
        "charCodeAt": lambda i=0.0, *_: float(ord(s[int(i)])) if 0 <= int(i) < len(s) else math.nan,
        "split": lambda sep=UNDEF, *_: JSArray([s] if sep is UNDEF else s.split(sep) if sep else list(s)),
        "includes": lambda x, *_: text(x) in s, "indexOf": lambda x, *_: float(s.find(text(x))),
        "startsWith": lambda x, *_: s.startswith(text(x)), "endsWith": lambda x, *_: s.endswith(text(x)),
        "repeat": lambda n=0.0, *_: s * min(int(n), 10000), "toString": lambda *_: s,
        "replace": lambda a, b="", *_: s.replace(a, b, 1) if isinstance(b, str) else s,
    }
    return methods.get(name)


class Interpreter:
    """Runs parsed statements. ``host`` supplies what a sketch doesn't define itself:
    ``lookup(name)`` (UNDEF if unknown), ``assign(name, value) -> bool`` (True when it took it),
    ``get(obj, name)`` and ``set(obj, name, value) -> bool`` for the host's own objects, and ``call_args(fn, nodes, scope)`` to see
    arguments before they are evaluated (None: evaluate them as usual)."""

    def __init__(self, src: str, host):
        self.src, self.host = src, host
        self.globals = Scope()
        self.steps = 0

    def count(self, n=1):
        self.steps += n
        if self.steps > MAX_STEPS:
            raise JSError("the sketch runs for too long (an endless loop?)")

    def line(self, pos) -> int:
        return self.src.count("\n", 0, pos) + 1

    # -- statements ------------------------------------------------------
    def run(self, body):
        self.steps = 0
        self.run_block(body, self.globals)

    def run_block(self, body, scope):
        for node in body:                       # function declarations are visible from the top
            if node[0] == "function":
                fn = JSFunction(node[2], scope, self)
                if scope is not self.globals or not self.host.assign(node[1], fn):
                    scope.vars[node[1]] = fn
        for node in body:
            self.execute(node, scope)

    def execute(self, node, scope):
        kind = node[0]
        if kind == "expr":
            self.eval(node[1], scope)
        elif kind == "declare":
            for target, init in node[1]:
                self.bind(target, UNDEF if init is None else self.eval(init, scope), scope)
        elif kind == "return":
            raise _Return(UNDEF if node[1] is None else self.eval(node[1], scope))
        elif kind == "block":
            self.run_block(node[1], Scope(scope))
        elif kind == "if":
            if truthy(self.eval(node[1], scope)):
                self.execute(node[2], scope)
            elif node[3] is not None:
                self.execute(node[3], scope)
        elif kind == "for":
            self.loop(node, scope)
        elif kind == "forof":
            seq = self.eval(node[3], scope)
            if node[1] == "in":
                seq = [str(i) for i in range(len(seq))] if isinstance(seq, JSArray) else list(seq)
            elif not isinstance(seq, (JSArray, str)):
                raise JSError("`for ... of` needs an array")
            for item in list(seq):
                inner = Scope(scope)
                self.bind(node[2], item, inner)
                if not self.turn(node[4], inner):
                    break
        elif kind == "break":
            raise _Break()
        elif kind == "continue":
            raise _Continue()

    def turn(self, body, scope) -> bool:
        self.count()
        try:
            self.execute(body, scope)
        except _Continue:
            pass
        except _Break:
            return False
        return True

    def loop(self, node, scope):
        _, init, test, step, body = node
        inner = Scope(scope)
        if init is not None:
            self.execute(init, inner)
        while test is None or truthy(self.eval(test, inner)):
            if not self.turn(body, inner):
                break
            inner = Scope(scope, dict(inner.vars))     # each turn has its own `let i`, as closures expect
            if step is not None:
                self.eval(step, inner)

    # -- binding ---------------------------------------------------------
    def bind(self, target, value, scope):
        kind = target[0]
        if kind == "name":
            scope.vars[target[1]] = value
        elif kind == "object":
            used = set()
            for key, sub, default in target[1]:
                if key is None:
                    v = {k: x for k, x in value.items() if k not in used} if isinstance(value, dict) else {}
                else:
                    used.add(key)
                    v = self.get(value, key)
                    if v is UNDEF and default is not None:
                        v = self.eval(default, scope)
                self.bind(sub, v, scope)
        else:
            self.bind_all(target[1], value if isinstance(value, (JSArray, str)) else [], scope)

    def bind_all(self, targets, values, scope):
        for i, item in enumerate(targets):
            if item is None:
                continue
            kind, target, default = item
            if kind == "rest":
                self.bind(target, JSArray(values[i:]), scope)
                return
            v = values[i] if i < len(values) else UNDEF
            if v is UNDEF and default is not None:
                v = self.eval(default, scope)
            self.bind(target, v, scope)

    def assign(self, target, value, scope):
        if target[0] == "id":
            name, owner = target[1], scope.find(target[1])
            if owner is None or owner is self.globals:
                if self.host.assign(name, value):
                    return
                owner = self.globals
            owner.vars[name] = value
            return
        obj = self.eval(target[1], scope)
        key = target[2] if target[0] == "member" else self.eval(target[2], scope)
        if isinstance(obj, JSArray):
            if key == "length":
                del obj[int(number(value)):]
                return
            i = number(key)
            if not (i >= 0 and i == int(i)):
                raise JSError(f"cannot set {text(key)!r} on an array")
            self.count(max(0, int(i) - len(obj)))
            obj.extend([UNDEF] * (int(i) + 1 - len(obj)))
            obj[int(i)] = value
        elif isinstance(obj, dict) and obj is not MATH_OBJECT:
            obj[text(key)] = value
        elif not self.host.set(obj, text(key), value):
            raise JSError(f"cannot set .{text(key)} (line {self.line(target[3])})")

    # -- expressions -----------------------------------------------------
    def eval(self, node, scope):
        kind = node[0]
        if kind == "const":
            return node[1]
        if kind == "id":
            owner = scope.find(node[1])
            if owner is not None:
                return owner.vars[node[1]]
            v = self.host.lookup(node[1])
            if v is UNDEF:
                v = GLOBALS.get(node[1], UNDEF)
            if v is UNDEF:
                raise JSError(f"{node[1]} is not defined (line {self.line(node[2])})")
            return v
        if kind == "binary":
            op = node[1]
            if op in ("&&", "||", "??"):
                a = self.eval(node[2], scope)
                stop = a is not None and a is not UNDEF if op == "??" else truthy(a) == (op == "||")
                return a if stop else self.eval(node[3], scope)
            return binary(op, self.eval(node[2], scope), self.eval(node[3], scope))
        if kind == "call":
            return self.eval_call(node, scope)
        if kind == "member":
            obj = self.eval(node[1], scope)
            if node[4] and (obj is None or obj is UNDEF):
                return UNDEF
            return self.get(obj, node[2], node[3])
        if kind == "index":
            obj, key = self.eval(node[1], scope), self.eval(node[2], scope)
            return self.get(obj, key, node[3])
        if kind == "unary":
            op = node[1]
            if op == "typeof":
                if node[2][0] == "id" and scope.find(node[2][1]) is None and self.host.lookup(node[2][1]) is UNDEF:
                    return "undefined"
                v = self.eval(node[2], scope)
                return ("boolean" if isinstance(v, bool) else "number" if is_number(v) else "string" if isinstance(v, str)
                        else "undefined" if v is UNDEF else "function" if callable(v) else "object")
            v = self.eval(node[2], scope)
            if op == "!":
                return not truthy(v)
            if op == "void":
                return UNDEF
            return -number(v) if op == "-" else number(v) if op == "+" else float(~_int32(v))
        if kind == "cond":
            return self.eval(node[2] if truthy(self.eval(node[1], scope)) else node[3], scope)
        if kind == "lambda":
            return JSFunction(node, scope, self)
        if kind == "arraylit":
            return JSArray(self.spread(node[1], scope))
        if kind == "objectlit":
            out = {}
            for key, value in node[1]:
                v = self.eval(value, scope)
                if key is None:
                    out.update(v if isinstance(v, dict) else {})
                else:
                    out[text(self.eval(key, scope))] = v
            return out
        if kind == "assign":
            v = self.eval(node[2], scope)
            self.assign(node[1], v, scope)
            return v
        if kind == "post":
            old = number(self.eval(node[1], scope))
            self.assign(node[1], self.eval(node[2], scope), scope)
            return old
        if kind == "comma":
            self.eval(node[1], scope)
            return self.eval(node[2], scope)
        if kind == "template":
            return "".join(text(self.eval(p, scope)) for p in node[1])
        raise JSError(f"cannot evaluate {kind}")

    def spread(self, nodes, scope) -> list:
        out = []
        for n in nodes:
            if n[0] == "spread":
                v = self.eval(n[1], scope)
                if not isinstance(v, (JSArray, str)):
                    raise JSError("`...` needs an array")
                out.extend(v)
            else:
                out.append(self.eval(n, scope))
        return out

    def eval_call(self, node, scope):
        _, target, arg_nodes, pos, span = node
        fn = self.eval(target, scope)
        if not callable(fn):
            if target[0] == "member" and target[4] and fn is UNDEF:
                return UNDEF
            name = target[1] if target[0] == "id" else f".{target[2]}" if target[0] == "member" else "this"
            raise JSError(f"unknown function {name}() (line {self.line(pos)})")
        args = self.host.call_args(fn, arg_nodes, scope, span)
        if args is None:
            args = self.spread(arg_nodes, scope)
        try:
            return self.call(fn, *args)
        except JSError as e:
            if "(line " in str(e):
                raise
            raise JSError(f"{e} (line {self.line(pos)})") from None

    def call(self, fn, *args):
        if not callable(fn):
            raise JSError(f"{text(fn)} is not a function")
        if isinstance(fn, JSFunction):
            return fn(*args)
        try:
            return fn(*args)
        except (JSError, _Return, _Break, _Continue):
            raise
        except (TypeError, ValueError, IndexError, KeyError, OverflowError) as e:
            raise JSError(str(e)) from None

    def get(self, obj, key, pos=0):
        if isinstance(obj, JSArray):
            if is_number(key) or (isinstance(key, str) and key.isdigit()):
                i = number(key)
                return obj[int(i)] if 0 <= i < len(obj) and i == int(i) else UNDEF
            if key == "length":
                return float(len(obj))
            v = self.host.get(obj, key)
            return v if v is not UNDEF else _array_member(obj, key, self) or UNDEF
        if isinstance(obj, dict):
            v = obj.get(text(key), UNDEF)
            return v
        if isinstance(obj, str):
            if key == "length":
                return float(len(obj))
            if is_number(key):
                return obj[int(key)] if 0 <= key < len(obj) else UNDEF
            return _string_member(obj, key) or UNDEF
        if is_number(obj):
            if key == "toFixed":
                return lambda n=0.0, *_: f"{obj:.{int(n)}f}"
            return (lambda *_: text(obj)) if key == "toString" else UNDEF
        if obj is None or obj is UNDEF:
            raise JSError(f"cannot read .{text(key)} of {text(obj)} (line {self.line(pos)})")
        return self.host.get(obj, text(key))


def _array_from(source=UNDEF, f=UNDEF, *_):
    if isinstance(source, dict):
        n = min(int(number(source.get("length", 0.0))), 100000)
        items = [UNDEF] * n
    else:
        items = list(source) if isinstance(source, (JSArray, str)) else []
    return JSArray(items if f is UNDEF else [f(x, float(i)) for i, x in enumerate(items)])


class _ArrayType:
    def __call__(self, *a):
        if len(a) == 1 and is_number(a[0]):
            if not 0 <= a[0] <= 100000:
                raise JSError("invalid array length")
            return JSArray([UNDEF] * int(a[0]))
        return JSArray(a)


def _parse_float(s="", *_):
    m = re.match(r"\s*[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?", text(s))
    return float(m.group(0)) if m else math.nan


def _parse_int(s="", base=10.0, *_):
    m = re.match(r"\s*[-+]?\d+", text(s)) if base in (10, 0) else None
    if m:
        return float(int(m.group(0)))
    try:
        return float(int(text(s), int(base)))
    except ValueError:
        return math.nan


ARRAY_TYPE = _ArrayType()
GLOBALS = {
    "Math": MATH_OBJECT, "Array": ARRAY_TYPE, "parseFloat": _parse_float, "parseInt": _parse_int,
    "Number": lambda v=0.0, *_: number(v), "String": lambda v="", *_: text(v), "Boolean": lambda v=False, *_: truthy(v),
    "isNaN": lambda v=UNDEF, *_: number(v) != number(v),
    "Object": {"keys": lambda o, *_: JSArray(o), "values": lambda o, *_: JSArray(o.values()),
               "entries": lambda o, *_: JSArray([JSArray(kv) for kv in o.items()]),
               "assign": lambda o, *more: (o.update({k: v for m in more for k, v in m.items()}), o)[1]},
    "console": {k: (lambda *_: UNDEF) for k in ("log", "warn", "error", "info", "clear")},
}
ARRAY_STATICS = {"from": _array_from, "of": lambda *a: JSArray(a), "isArray": lambda v=UNDEF, *_: isinstance(v, JSArray)}


# ---------------------------------------------------------------------------
# A function as one closed expression, for exports
# ---------------------------------------------------------------------------

class NotClosed(Exception):
    """The function keeps state, or does something an expression can't."""


_PY_MATH = {"abs": "abs({})", "floor": "math.floor({})", "ceil": "math.ceil({})", "trunc": "math.trunc({})",
            "round": "math.floor({} + 0.5)", "max": "max({})", "min": "min({})", "random": "random.random()",
            "sign": "(({0} > 0) - ({0} < 0))"}
_PY_DIRECT = "sin cos tan atan atan2 sinh cosh tanh exp hypot".split()


def close(fn: JSFunction, props, host) -> tuple:
    """``fn`` (called with the frame's ``props``) as an expression in time, bpm, width, height, the mouse and
    the audio bands only: captured numbers become literals and helper functions are written in place.
    Raises NotClosed where that would change its meaning."""
    return _close_call(fn, [("value", props)], host, 0)


def _lift(v) -> tuple:
    if isinstance(v, bool) or is_number(v):
        if not math.isfinite(v):
            raise NotClosed
        return ("const", float(v))
    return ("value", v)


def _close_call(fn, args, host, depth):
    if depth > 24:
        raise NotClosed
    names = {}

    def bind(target, value):
        if target[0] == "name":
            names[target[1]] = value
        elif target[0] == "object":
            for key, sub, default in target[1]:
                if key is None or default is not None:
                    raise NotClosed
                bind(sub, _close_member(value, key, host))
        else:
            raise NotClosed

    for i, (kind, target, default) in enumerate(fn.params):
        if kind == "rest":
            raise NotClosed
        value = args[i] if i < len(args) else ("value", UNDEF)
        if value == ("value", UNDEF) and default is not None:
            value = _close(default, names, fn.scope, host, depth)
        bind(target, value)
    if fn.body[0] == "return":
        return _close(fn.body[1], names, fn.scope, host, depth)
    for node in fn.body[1]:
        if node[0] == "declare":
            for target, init in node[1]:
                if init is None:
                    raise NotClosed
                bind(target, _close(init, names, fn.scope, host, depth))
        elif node[0] == "return" and node[1] is not None:
            return _close(node[1], names, fn.scope, host, depth)
        else:
            raise NotClosed
    raise NotClosed


def _close_member(obj, key, host):
    if obj[0] != "value":
        raise NotClosed
    o = obj[1]
    live = host.live_member(o, key)
    if live is not None:
        return live
    if o is MATH_OBJECT:
        return ("const", MATH_CONST[key]) if key in MATH_CONST else ("value", ("Math", key))
    if isinstance(o, JSArray) and is_number(key) and 0 <= key < len(o):
        return _lift(o[int(key)])
    if isinstance(o, JSArray) and key == "length":
        return ("const", float(len(o)))
    if isinstance(o, dict) and text(key) in o:
        return _lift(o[text(key)])
    raise NotClosed


def _close(node, names, scope, host, depth):
    kind = node[0]
    if kind == "const":
        return _lift(node[1])
    if kind == "id":
        name = node[1]
        if name in names:
            return names[name]
        owner = scope.find(name)
        if owner is not None:
            if name in host.mutated:
                raise NotClosed
            return _lift(owner.vars[name])
        live = host.live_name(name)
        if live is not None:
            return live
        v = host.lookup(name)
        return _lift(GLOBALS.get(name, UNDEF) if v is UNDEF else v)
    sub = lambda n: _close(n, names, scope, host, depth)
    if kind in ("member", "index"):
        key = ("const", node[2]) if kind == "member" else sub(node[2])
        if key[0] != "const":
            raise NotClosed
        return _close_member(sub(node[1]), key[1], host)
    if kind == "binary":
        a, b = sub(node[2]), sub(node[3])
        if "value" in (a[0], b[0]) or node[1] in ("&", "|", "^", "<<", ">>", "??"):
            raise NotClosed
        if a[0] == b[0] == "const" and node[1] in ("+", "-", "*", "/"):
            return _lift(binary(node[1], a[1], b[1]))
        return ("binary", node[1], a, b)
    if kind == "unary" and node[1] in ("-", "+", "!"):
        a = sub(node[2])
        if a[0] == "const" and node[1] != "!":
            return ("const", -a[1] if node[1] == "-" else a[1])
        if a[0] == "value":
            raise NotClosed
        return ("unary", node[1], a)
    if kind == "cond":
        parts = [sub(n) for n in node[1:4]]
        if "value" in [p[0] for p in parts]:
            raise NotClosed
        return ("cond", *parts)
    if kind == "call":
        fn = sub(node[1])
        if any(n[0] == "spread" for n in node[2]):
            raise NotClosed
        args = [sub(n) for n in node[2]]
        if fn[0] == "value" and isinstance(fn[1], JSFunction):
            return _close_call(fn[1], args, host, depth + 1)
        if fn[0] == "value" and isinstance(fn[1], tuple) and fn[1][0] == "Math" and all(a[0] != "value" for a in args):
            if fn[1][1] not in MATH:
                raise NotClosed
            return ("math", fn[1][1], args)
    raise NotClosed


def _literal(v: float) -> str:
    s = text(v)
    return f"({s})" if s.startswith("-") else s


def to_js(node, live) -> str:
    """The closed expression as JavaScript; ``live``: what to write for time, mouse.x and so on."""
    kind = node[0]
    if kind == "const":
        return _literal(node[1])
    if kind == "live":
        return live[node[1]] if len(node) == 2 else live[node[1]].format(node[2])
    if kind == "binary":
        a, b = to_js(node[2], live), to_js(node[3], live)
        return f"Math.pow({a}, {b})" if node[1] == "**" else f"({a} {node[1]} {b})"
    if kind == "unary":
        return f"({node[1]}{to_js(node[2], live)})"
    if kind == "cond":
        return "({} ? {} : {})".format(*[to_js(n, live) for n in node[1:]])
    if kind == "math":
        return f"Math.{node[1]}({', '.join(to_js(n, live) for n in node[2])})"
    raise NotClosed


def to_python(node, live) -> str:
    """The closed expression as Python, for ``hydrapy import``."""
    kind = node[0]
    if kind == "const":
        return _literal(node[1])
    if kind == "live":
        return live[node[1]] if len(node) == 2 else live[node[1]].format(node[2])
    if kind == "binary":
        op, a, b = node[1], to_python(node[2], live), to_python(node[3], live)
        if op in ("/", "%") and not (node[3][0] == "const" and node[3][1]):
            b = f"({b} or 1e-9)"                        # JavaScript divides by zero; Python stops
        if op == "%":
            return f"math.fmod({a}, {b})"
        op = {"&&": "and", "||": "or", "===": "==", "!==": "!="}.get(op, op)
        return f"({a} {op} {b})"
    if kind == "unary":
        return f"({'not ' if node[1] == '!' else node[1]}{to_python(node[2], live)})"
    if kind == "cond":
        c, a, b = [to_python(n, live) for n in node[1:]]
        return f"({a} if {c} else {b})"
    if kind == "math":
        name, args = node[1], [to_python(n, live) for n in node[2]]
        if name in _PY_MATH:
            return _PY_MATH[name].format(", ".join(args))
        if name in _PY_DIRECT:
            return f"math.{name}({', '.join(args)})"
        if name == "sqrt":
            return f"math.sqrt(max({args[0]}, 0))"
        if name == "pow":
            return f"({args[0]} ** {args[1]})"
    raise NotClosed
