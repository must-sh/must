# Must

[![CI](https://github.com/must-sh/must/actions/workflows/rust.yml/badge.svg)](https://github.com/must-sh/must/actions)

A low-level, C-like systems programming language compiler built for speed, transparency, and explicit control.

> ⚠️ **Status: Experimental / Early Alpha (v0.3.2)**
> `must` is in active early development. Syntax rules, internal IR, and compiler flags are subject to breaking changes between releases. You may encounter missing error diagnostics, codegen edge cases, or compiler panics. Bug reports and contributions are welcome via [GitHub Issues](https://github.com/must-sh/must/issues)!

---

## Quick Start

### Installation

Install the latest release directly via Cargo:

```bash
cargo install must-cli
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

Start the language server on stdin/stdout:

```bash
must lsp
```

The server provides diagnostics, hover, go-to-definition, document symbols,
completion, and inlay hints for implicit arguments. It finds the crate root
for an open file by walking up the module tree (`module` declarations), so
`super::` and `crate::` paths resolve relative to the real crate root.

### Packages

A package is a directory with a `must.toml` manifest:

```toml
[package]
name = "myapp"
version = "0.1.0"

[[bin]]
name = "myapp"
path = "src/main.must"

[dependencies]
std = { git = "https://github.com/must-sh/std", tag = "v0.4.0" }
util = { path = "../util" }
```

Dependencies are local paths or git repositories (with an optional `rev`,
`tag`, or `branch`). Git dependencies are cached under `~/.cache/must` and
pinned in `must.lock`.

```bash
must build          # build the package and its dependencies
must run            # build and run the binary
must fetch          # fetch git dependencies and write must.lock
must update         # re-resolve git refs and update must.lock
```

`must build --locked` fails if `must.lock` is missing or out of date;
`must build --offline` uses only cached git dependencies. Cross-crate paths
are written `dep::module::item`; only `pub` items in exported modules of
direct dependencies are visible. `must check` and `must compile` still
operate on a single source file.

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
