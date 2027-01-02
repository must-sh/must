# AGENTS.md

Guidance for AI agents working in the `must` compiler repository.

## Workspace

The `must-sh` organization has several related repositories:

- `must-sh/must` — the compiler (`must-cli` package, `must` binary).
- `must-sh/examples` — example programs.
- `must-sh/tree-sitter-must` — the tree-sitter grammar.
- `must-sh/must-zed` — the Zed extension.
- `must-sh/MustCert` — Lean formalization.

Each repository is its own git repository; run git commands with
`git -C <repo>` or from inside that directory. The parent directory is not
a git repository.

## Architecture

Pipeline: source → parse (LALRPOP, salsa-memoized) → module loader → type
check (salsa accumulator diagnostics) → typed HIR → LIR → bytecode IR →
Cranelift object.

Key files:

- `src/ast.rs`, `src/parser.lalrpop` — AST and parser.
- `src/input.rs` — source files and salsa inputs.
- `src/module.rs` — module loader (`module name`; paths relative to the
  current module: `self::`, `super::`, `crate::`; no imports). Also holds
  the multi-crate `ModuleLoader` tables (crate roots, names, dependencies).
- `src/manifest.rs` — `must.toml` manifests and `must.lock` lockfiles.
- `src/package.rs` — package resolution: path/git dependencies, git cache,
  lockfile, crate graph.
- `src/resolve.rs` — name resolution.
- `src/tp/` — type checker:
  - `mod.rs` — type representation (`TypeId`, `TypeData`, `Subst`,
    `expand_type`, `check_type`), `Env` core (unification, coercion,
    resolution).
  - `infer.rs` — `infer_expr`, variant selection.
  - `call.rs` — call checking, TDNR, implicit resolution.
  - `diagnostic.rs` — type-checker diagnostics.
  - `pat.rs` — pattern checking and binding scopes.
  - `zonk.rs` — zonking HIR and types.
- `src/hir.rs` — typed HIR (the boundary between front end and back end).
- `src/lir.rs` — simplified typed LIR. Both the bytecode lowerer and the
  static evaluator consume LIR, never HIR. Types are concrete and structural
  (`Prim`, `Unit`, `Struct`, `Array`, `Variant`, `Slice`, `Ref`, `Fn`);
  patterns are desugared into `Let` and `Switch`; `Cast` only converts
  between primitive types.
- `src/eval.rs` — compile-time evaluator for `static` initializers (over LIR).
- `src/serialize.rs` — static value → bytes and relocations.
- `src/lowerer.rs` — LIR → bytecode IR (no HIR dependency).
- `src/bytecode.rs` — bytecode IR and layouts.
- `src/codegen.rs` — Cranelift object emission.
- `src/escape.rs` — pointer-to-local escape analysis (runs on function
  bodies and static initializers).
- `src/driver.rs` — compiler driver and type-check entry points.
- `src/lsp.rs` — `must lsp` language server.
- `src/main.rs` — CLI (`check`, `compile`, `build`, `run`, `fetch`,
  `update`, `lsp`).

Tests:

- `tests/ok/*.must` — must check, compile, link, and run.
- `tests/err/*.must` — must fail type checking.
- `tests/ok/*/main.must` — multi-module tests.
- `tests/ok/common/mod.must` — shared test module (`typeinfo`, `len`,
  `slice_len`).
- `tests/snapshots/` — `insta` snapshots (bytecode IR and CLI output).
- `tests/package.rs` — multi-crate package tests (path/git deps, visibility,
  implicit resolution, lockfile, caching).

## Build and validation

Run all of these before pushing:

```sh
cargo test
cargo clippy --all-targets -- -D warnings
cargo fmt -- --check
```

Update snapshots with:

```sh
INSTA_UPDATE=always cargo test --test run
```

Then remove any stray `*.snap.new` files. Use `cargo run -- check <file>` or
`cargo run -- compile <file>` to try the compiler.

## Design principles

The project's mission is a clean compiler with simple, auditable semantics and
a new kernel/OS with a cleaner memory model (CHERI-inspired capabilities,
possibly a custom architecture). C and Linux are secondary compatibility
targets, not design constraints.

- No dirty hacks, no hidden runtime parameters, no builtin functions, no
  C-only special types.
- Slices are capability types: `start`, `end` (byte bounds), `valid: bool`
  (constant `true` on Linux; CHERI tag). `len` is a normal generic function
  taking `~ti: typeinfo[T]`.
- No pointer arithmetic; no `slice.ptr`; no `[N]T`/`&[N]T` → `[]T` cast
  (use `arr[]`).
- Narrowing slice bounds requires a known element size; generic element types
  are rejected.
- LIR must stay genuinely simpler than HIR: no patterns, no `match` (patterns
  are desugared to `Let` + `Switch`), no named/generic types.
- Static initializers: no function calls, no assigning to a static, no
  address of a temporary, no cyclic statics, no escaping local pointers.
  Pointers to locals are allowed within the initializer (simulated stack).
- Escape analysis (`src/escape.rs`) rejects values containing a pointer to a
  local in function bodies and static initializers.

## Git and PR workflow

- Use the `must-agent-identity` skill for bot-authored commits, pushes, and
  PRs. Commit author/committer: `must-agent <agent@must.sh>`, signed with the
  SSH signing key. Push with the SSH auth key, and use the skill's GitHub
  wrapper for API calls.
- **Never force-push.** Push new commits to the same branch so the reviewer
  can see only the new changes.
- **Always reply to every review comment** after addressing it, explaining
  what changed and referencing the commit.
- Never merge or approve PRs; the user merges in the UI. The bot cannot
  approve its own PRs.
- `master` is protected: PR + approving review, signed commits, no
  force-push.
- Do not commit or create PRs unless the user asks.
- Commit messages: concise imperative subject, body explaining what and why.
- When the user says "Merged": switch to `master`, fetch, and fast-forward
  (`git merge --ff-only origin/master`). Never force-push. If local and
  remote diverged after a squash merge, verify the trees match and reset
  `master` to `origin/master`.
- Keep the working tree clean; do not leave build artifacts (`.o`, `.out`,
  `extension.wasm`) in the repo.

## Release process

1. Bump the version in `must/Cargo.toml` (and `Cargo.lock`), in
   `tree-sitter-must` (all version files), and in `must-zed`
   (`extension.toml`, `Cargo.toml`, `Cargo.lock`, and `[grammars.must].rev`
   to the new grammar commit).
2. Commit and push. For the grammar and extension, create signed annotated
   tags `vX.Y.Z` and GitHub releases (`--prerelease --generate-notes`).
3. For the compiler, wait for the release PR to be merged, then tag `vX.Y.Z`
   on `master`, create the GitHub release, and `cargo publish` (`must-cli`).

## Pitfalls

- Keep LALRPOP `TypePath`, `ExprPath`, and `TypeApp` separate — merging them
  causes conflicts.
- Salsa `#[salsa::tracked]` fields need `#[returns(clone)]` for non-Copy
  fields; `#[salsa::input]` has no `'db` lifetime.
- TDNR trial rollback must restore `type_map`, `call_args`, `resolved_vars`,
  and the unification table.
- `eval.rs` static eval must stay in sync with type/lowering APIs.
- `TypeData::Var`/`App` are gone — use `Param`/`Named`/`NamedApp`.
- `eval.rs` uses `unreachable!()`/`panic!()` for type errors by design (eval
  only runs on type-checked programs).
- Range parsing: `a..b + c` parses as `(a..b) + c` — parenthesize
  `a..(b + c)`.
- A local binding shadows a function name: `let len = ...` shadows `len`.
- `tree-sitter generate` needs `--js-runtime native` (no node).
- `tests/err/` files must fail `must check`; `tests/ok/` files must check,
  compile, and run.
