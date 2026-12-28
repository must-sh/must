# Must

[![CI](https://github.com/must-sh/must/actions/workflows/rust.yml/badge.svg)](https://github.com/must-sh/must/actions)

A low-level, C-like systems programming language compiler built for speed, transparency, and explicit control.

> ⚠️ **Status: Experimental / Early Alpha (v0.2.0)**
> `must` is in active early development. Syntax rules, internal IR, and compiler flags are subject to breaking changes between releases. You may encounter missing error diagnostics, codegen edge cases, or compiler panics. Bug reports and contributions are welcome via [GitHub Issues](https://github.com/must-sh/must/issues)!

---

## Quick Start

### Installation

Install the latest toolchain release directly via Cargo:

```bash
cargo install must-toolchain
```

This installs the `must` binary.

### Usage

Compile a `must` source file into a native binary:

```bash
must compile main.must
cc main.o -o main # for linking with system libraries and startup code
./main
```

Type-check a source file without emitting code:

```bash
must check main.must
```

Dump an intermediate representation instead of emitting an object file:

```bash
must compile main.must --emit-ir bytecode
must compile main.must --emit-ir cranelift
```

Start the language server on stdin/stdout (work in progress):

```bash
must lsp
```

---

## Examples

See [`examples/showcase.must`](https://github.com/must-sh/examples/blob/master/showcase.must)
in the [`examples`](https://github.com/must-sh/examples) repository for a
showcase of implicit parameters and typeclasses, a bare-metal bump allocator,
generic sorting, and a simple sorted set.

---

## License

Dual-licensed under either of:

* **Apache License, Version 2.0** ([LICENSE-APACHE](http://www.apache.org/licenses/LICENSE-2.0))
* **MIT License** ([LICENSE-MIT](http://opensource.org/licenses/MIT))

at your option.
