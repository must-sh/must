//! Lowering from typed HIR to the bytecode IR ([`crate::bytecode`]).
//!
//! [`Builder`] walks one function's typed HIR and emits stack-machine
//! instructions into basic blocks. Every expression is lowered into a
//! [`Place`] (a stack slot, optionally through a pointer), and types/layouts
//! come from the HIR nodes themselves — every expression carries its zonked
//! type, and every name, call argument, and field reference is already
//! resolved.

use std::collections::HashMap;

use salsa::Database;

use crate::{
    ast::Ident,
    bytecode::{self, Block, Func, FuncSig, Inst, Terminator},
    common::Binop,
    eval::{self, IntValue, Pointer, Value},
    hir,
    module::ModuleLoader,
    resolve::{self, ValueItem},
    tp::{self, TypeData, TypeId, VarRef, struct_fields},
};

/// A storage location in the generated code.
#[derive(Debug, Clone, Copy)]
pub enum Place {
    /// A direct stack slot: variable `id` at byte `offset`.
    Local { id: usize, offset: u32 },
    /// A location behind a pointer: `id` is a local variable containing the
    /// base pointer, and the target sits at byte `offset` from it.
    Ref { local_id: usize, offset: u32 },
}

impl Place {
    /// Returns this place shifted by `x` additional bytes.
    pub fn add_offset(self, x: u32) -> Self {
        match self {
            Place::Local { id, offset } => Place::Local {
                id,
                offset: offset + x,
            },
            Place::Ref { local_id, offset } => Place::Ref {
                local_id,
                offset: offset + x,
            },
        }
    }

    /// Emits instructions that push the value stored at this place onto the
    /// virtual stack, loaded as primitive type `tp`.
    pub fn load(self, b: &mut Builder, tp: bytecode::Type) {
        match self {
            Place::Local { id, offset } => {
                b.push_inst(Inst::Get { id, offset, tp });
            }
            Place::Ref { local_id, offset } => {
                b.push_inst(Inst::Get {
                    id: local_id,
                    offset: 0,
                    tp: bytecode::Type::UInt64,
                });
                b.push_inst(Inst::Load { offset, tp });
            }
        }
    }

    /// Emits instructions that pop the value on top of the virtual stack and
    /// store it at this place.
    pub fn store(self, b: &mut Builder) {
        match self {
            Place::Local { id, offset } => {
                b.push_inst(Inst::Set { id, offset });
            }
            Place::Ref { local_id, offset } => {
                b.push_inst(Inst::Get {
                    id: local_id,
                    offset: 0,
                    tp: bytecode::Type::UInt64,
                });
                b.push_inst(Inst::Store { offset });
            }
        }
    }

    /// Emits instructions that push the *address* of this place onto the
    /// virtual stack.
    pub fn leave_addr(self, b: &mut Builder) {
        match self {
            Place::Local { id, offset } => b.push_inst(Inst::LocalAddr { id, offset }),
            Place::Ref { local_id, offset } => {
                b.push_inst(Inst::Get {
                    id: local_id,
                    offset: 0,
                    tp: bytecode::Type::UInt64,
                });
                b.push_inst(Inst::PushInt(offset as u64, bytecode::Type::Int64));
                b.push_inst(Inst::CapOffset)
            }
        };
    }

    /// Emits instructions that push the pointer *value* stored at this
    /// place — the inverse of [`Place::leave_addr`], which pushes the
    /// place's address. A direct slot is simply loaded from; a location
    /// behind a capability is addressed and then dereferenced. Used when
    /// calling through an `fn`-typed value, where the callee must end up
    /// on the stack as a pointer rather than as an address of a slot
    /// holding one (issue #29).
    pub fn load_ptr(self, b: &mut Builder) {
        match self {
            Place::Local { id, offset } => {
                b.push_inst(Inst::Get {
                    id,
                    offset,
                    tp: bytecode::Type::UInt64,
                });
            }
            Place::Ref { .. } => {
                self.leave_addr(b);
                b.push_inst(Inst::Load {
                    offset: 0,
                    tp: bytecode::Type::UInt64,
                });
            }
        }
    }

    /// Emits instructions copying `layout`-sized data from `self` into
    /// `dest` via an address + memcpy pair.
    pub fn copy_to(self, b: &mut Builder, dest: Self, layout: &bytecode::Layout) {
        dest.leave_addr(b);
        self.leave_addr(b);

        let size = layout.size();
        let align = layout.align();
        b.push_inst(Inst::MemCopy { size, align });
    }

    fn as_local_id(self) -> Option<usize> {
        match self {
            Place::Local { id, .. } => Some(id),
            Place::Ref { .. } => None,
        }
    }
}

/// Lowering state for a single function.
pub struct Builder<'a> {
    blocks: Vec<Block>,
    current_block: usize,
    variable_map: HashMap<Ident<'a>, Place>,
    variables: Vec<bytecode::Layout>,
    db: &'a dyn Database,
    loader: ModuleLoader,
}

impl<'a> Builder<'a> {
    pub fn new(db: &'a dyn Database, loader: ModuleLoader) -> Self {
        Self {
            variable_map: HashMap::new(),
            variables: vec![],
            blocks: vec![Block::empty()],
            current_block: 0,
            db,
            loader,
        }
    }

    /// Appends an instruction to the current block.
    pub fn push_inst(&mut self, inst: Inst) {
        self.blocks[self.current_block].insts.push(inst);
    }

    /// The memory layout of an expression's type.
    pub fn get_layout_of_expr(&self, e: &hir::Expr<'a>) -> bytecode::Layout {
        e.tp.layout(self.db, self.loader)
    }

    /// Lowers `e` into a fresh stack slot and returns that slot.
    pub fn lower_into_tmp(&mut self, e: &hir::Expr<'a>) -> Place {
        let tp = e.tp;
        let x = self.new_tmp_var(tp);
        self.lower(e, x);
        x
    }

    /// Lowers `e` to the storage location it denotes, without copying the
    /// value: variables, field accesses, and indexing resolve to a [`Place`]
    /// the value already lives at (or can be addressed through).
    pub fn lower_place(&mut self, e: &hir::Expr<'a>) -> Place {
        match &e.kind {
            hir::ExprKind::Error => panic!(),
            hir::ExprKind::Var(var_ref) => self.place_for_var_ref(*var_ref),
            hir::ExprKind::Field { base, field } => {
                let tp_struct = base.tp;
                let offset = self.get_offset(tp_struct, *field);
                let place = self.lower_place(base);
                place.add_offset(offset)
            }
            hir::ExprKind::Let(pat, e1, e2) => {
                let place = self.lower_into_tmp(e1);
                self.lower_pat(pat, place);
                self.lower_place(e2)
            }
            hir::ExprKind::Seq(e1, e2) => {
                self.lower_into_tmp(e1);
                self.lower_place(e2)
            }
            hir::ExprKind::Deref(expr) => {
                let id = self.lower_into_tmp(expr).as_local_id().unwrap();
                Place::Ref {
                    local_id: id,
                    offset: 0,
                }
            }
            hir::ExprKind::Index(e1, e2) => match e2.tp.data(self.db) {
                TypeData::Primitive(_) => {
                    let elem_layout = self.get_layout_of_expr(e);
                    match e1.tp.data(self.db) {
                        TypeData::Slice(..) => {
                            self.lower_into_tmp(e1).load(self, bytecode::Type::UInt64);
                        }
                        TypeData::Array(..) => {
                            self.lower_place(e1).leave_addr(self);
                        }
                        _ => panic!(),
                    }

                    let idx_place = self.lower_into_tmp(e2);

                    idx_place.load(self, bytecode::Type::UInt64); // start
                    self.push_inst(Inst::PushInt(
                        elem_layout.size() as u64,
                        bytecode::Type::UInt64,
                    ));
                    self.push_inst(Inst::Binop(Binop::Mul, bytecode::Type::UInt64));

                    self.push_inst(Inst::CapOffset);

                    self.store_ptr()
                }
                TypeData::Range => self.lower_into_tmp(e),
                _ => panic!(),
            },
            _ => self.lower_into_tmp(e),
        }
    }

    /// Lowers `e`, storing its value into `dest`.
    pub fn lower(&mut self, e: &hir::Expr<'a>, dest: Place) {
        match &e.kind {
            hir::ExprKind::Int(n) => {
                let tp = self.get_layout_of_expr(e).as_primitive().unwrap();
                self.push_inst(Inst::PushInt(*n, tp));
                dest.store(self);
            }
            hir::ExprKind::Float(n) => {
                let tp = self.get_layout_of_expr(e).as_primitive().unwrap();
                let fnum = n.text(self.db).parse().unwrap(); // TODO: this fails if user float is improper
                self.push_inst(Inst::PushFloat(fnum, tp));
                dest.store(self);
            }
            hir::ExprKind::Char(c) => {
                self.push_inst(Inst::PushInt(*c as u64, bytecode::Type::UInt8));
                dest.store(self);
            }
            hir::ExprKind::Str(s) => {
                let bytes = s.text(self.db).as_bytes();
                for (i, b) in bytes.iter().enumerate() {
                    self.push_inst(Inst::PushInt(*b as u64, bytecode::Type::UInt8));
                    dest.add_offset(i as u32).store(self);
                }
                self.push_inst(Inst::PushInt(0, bytecode::Type::UInt8));
                dest.add_offset(bytes.len() as u32).store(self);
            }
            hir::ExprKind::Binop(op, e1, e2) => {
                let x = self.lower_into_tmp(e1);
                let y = self.lower_into_tmp(e2);

                let tp = self.get_layout_of_expr(e1).as_primitive().unwrap();

                x.load(self, tp);
                y.load(self, tp);

                self.push_inst(Inst::Binop(*op, tp));
                dest.store(self);
            }
            hir::ExprKind::Unop(op, e1) => {
                let x = self.lower_into_tmp(e1);

                let tp = self.get_layout_of_expr(e1).as_primitive().unwrap();

                x.load(self, tp);
                self.push_inst(Inst::Unop(*op, tp));
                dest.store(self);
            }
            hir::ExprKind::Let(pat, e1, e2) => {
                let place = self.lower_into_tmp(e1);
                self.lower_pat(pat, place);
                self.lower(e2, dest)
            }
            hir::ExprKind::Var(var_ref) => {
                // A top-level function is a value, not a place: its pointer
                // is materialized directly. Copying it like an ordinary
                // variable would memcpy through the `FnAddr` result, i.e.
                // read the function's code as data (issue #29).
                match *var_ref {
                    VarRef::Global(id) => match resolve::value_by_id(self.db, self.loader, id)
                        .expect("global item was not resolved during type checking")
                    {
                        ValueItem::Function { symbol, .. } => {
                            self.push_inst(Inst::FnAddr(symbol));
                            dest.store(self);
                        }
                        ValueItem::Static { .. } => {
                            let layout = self.get_layout_of_expr(e);
                            let src = self.place_for_var_ref(*var_ref);
                            src.copy_to(self, dest, &layout);
                        }
                    },
                    VarRef::Local(x) => {
                        let layout = self.get_layout_of_expr(e);
                        let src = self.get_var(x);
                        src.copy_to(self, dest, &layout);
                    }
                }
            }
            hir::ExprKind::Call {
                callee,
                type_args: _,
                args,
            } => {
                // Type arguments are erased: a generic function is compiled
                // once, so the call is emitted exactly like a call to a
                // non-generic function (the type checker has already
                // instantiated the signature for checking).
                match self.get_layout_of_expr(e).abi() {
                    bytecode::Abi::Unit | bytecode::Abi::Scalar(_) => (),
                    bytecode::Abi::Struct => {
                        dest.leave_addr(self);
                    }
                };

                // The type checker resolved implicit arguments (issue #45)
                // and recorded the full argument list in parameter order.
                for arg in args {
                    let (place, layout) = self.lower_call_arg(arg);
                    match layout.abi() {
                        bytecode::Abi::Unit => (),
                        bytecode::Abi::Scalar(tp) => {
                            place.load(self, tp);
                        }
                        bytecode::Abi::Struct => {
                            place.leave_addr(self);
                        }
                    }
                }

                // A statically known callee (a top-level function) is
                // called directly. Everything else (parameters, local
                // bindings, struct fields, array elements) stores its
                // function pointer in memory, so the pointer *value* is
                // pushed and called through: `CallDynamic` pops the
                // pointer itself off the stack (above the args), not the
                // address of a slot holding it (issue #29).
                if let Some(name) = self.direct_callee(callee) {
                    self.push_inst(Inst::Call(name));
                } else {
                    self.lower_place(callee).load_ptr(self);
                    let sig = match callee.tp.data(self.db) {
                        TypeData::Fn(sig) => FuncSig::from_ast_sig(self.db, self.loader, sig),
                        _ => panic!(),
                    };

                    self.push_inst(Inst::CallDynamic(sig));
                }

                match self.get_layout_of_expr(e).abi() {
                    bytecode::Abi::Unit => (),
                    bytecode::Abi::Scalar(_) => dest.store(self),
                    bytecode::Abi::Struct => (),
                };
            }
            hir::ExprKind::Error => panic!("no errors allowed here"),
            hir::ExprKind::If(cond, th, el) => {
                let th_block = self.new_block();
                let el_block = self.new_block();
                let next_block = self.new_block();

                self.lower_into_tmp(cond).load(self, bytecode::Type::Bool);
                self.terminate_current_block(Terminator::Br(th_block, el_block));

                self.switch_to_block(th_block);
                self.lower(th, dest);
                self.terminate_current_block(Terminator::Jmp(next_block));

                self.switch_to_block(el_block);
                if let Some(el) = el {
                    self.lower(el, dest);
                }
                self.terminate_current_block(Terminator::Jmp(next_block));

                self.switch_to_block(next_block);
            }
            hir::ExprKind::While(cond, body) => {
                let cond_block = self.new_block();
                let body_block = self.new_block();
                let next_block = self.new_block();

                self.terminate_current_block(Terminator::Jmp(cond_block));

                self.switch_to_block(cond_block);
                self.lower_into_tmp(cond).load(self, bytecode::Type::Bool);
                self.terminate_current_block(Terminator::Br(body_block, next_block));

                self.switch_to_block(body_block);

                // both body and whole loop expression evaluate to unit,
                // and the load will be skipped anyways
                self.lower(body, dest);

                self.terminate_current_block(Terminator::Jmp(cond_block));

                self.switch_to_block(next_block);
            }
            hir::ExprKind::Assign(e1, e2) => {
                let dest = self.lower_place(e1);
                self.lower(e2, dest);
            }
            hir::ExprKind::AddressOf(e) => {
                // `&e` takes the address of `e`, yielding a plain pointer:
                // `&T` / `&mut T` (including `&[]T` for a slice and `&[N]T`
                // for a whole array, which can be cast to `[]T` with `as`).
                self.lower_place(e).leave_addr(self);
                dest.store(self);
            }
            hir::ExprKind::Deref(_) => {
                let layout = self.get_layout_of_expr(e);
                let src = self.lower_place(e);
                src.copy_to(self, dest, &layout);
            }
            hir::ExprKind::Tuple(exprs) => {
                let fields = match self.get_layout_of_expr(e).fields {
                    bytecode::Fields::Struct { fields } => fields,
                    _ => panic!(),
                };
                for (i, e) in exprs.iter().enumerate() {
                    self.lower(e, dest.add_offset(fields[i].0));
                }
            }
            hir::ExprKind::Bool(b) => {
                self.push_inst(Inst::PushBool(*b));
                dest.store(self);
            }
            hir::ExprKind::Seq(e1, e2) => {
                self.lower_into_tmp(e1);
                self.lower(e2, dest)
            }
            hir::ExprKind::Struct(fields) => {
                // HIR struct fields are in declaration order, matching the
                // layout's field offsets.
                let offsets = match self.get_layout_of_expr(e).fields {
                    bytecode::Fields::Struct { fields } => fields,
                    _ => panic!(),
                };
                for (i, (_, expr)) in fields.iter().enumerate() {
                    self.lower(expr, dest.add_offset(offsets[i].0));
                }
            }
            hir::ExprKind::Variant { tag_index, payload } => {
                // A variant value is a single field selecting the
                // alternative; the field's value is the payload. The layout
                // is `{ tag: u64, payload: <union> }`: store the discriminant
                // at offset 0, then the payload.
                let offsets = match self.get_layout_of_expr(e).fields {
                    bytecode::Fields::Struct { fields } => fields,
                    _ => panic!(),
                };
                self.push_inst(Inst::PushInt(*tag_index as u64, bytecode::Type::UInt64));
                dest.store(self);
                self.lower(payload, dest.add_offset(offsets[1].0));
            }
            hir::ExprKind::Field { .. } => {
                let layout = self.get_layout_of_expr(e);
                let src = self.lower_place(e);
                src.copy_to(self, dest, &layout);
            }
            hir::ExprKind::Array(exprs) => {
                let mut x = 0;
                let elem_size = match self.get_layout_of_expr(e).fields {
                    bytecode::Fields::Array { stride, .. } => stride.size(),
                    _ => panic!(),
                };
                for e in exprs {
                    self.lower(e, dest.add_offset(x));
                    x += elem_size as u32;
                }
            }
            hir::ExprKind::ArrayRepeat(elem, n) => {
                let elem_layout = match self.get_layout_of_expr(e).fields {
                    bytecode::Fields::Array { stride } => *stride,
                    _ => panic!(),
                };
                let elem_size = elem_layout.size();
                let src = self.lower_into_tmp(elem);
                let mut x = 0;
                for _ in 0..*n {
                    src.copy_to(self, dest.add_offset(x), &elem_layout);
                    x += elem_size as u32;
                }
            }
            hir::ExprKind::Index(e1, e2) => {
                let is_range = matches!(e2.tp.data(self.db), TypeData::Range);
                let zero_start = matches!(
                    &e2.kind,
                    hir::ExprKind::Range(start, _)
                        if matches!(&start.kind, hir::ExprKind::Int(0))
                );
                // Push the base pointer: a slice header's `ptr` or the
                // address of an array.
                let elem_tp = match e1.tp.data(self.db) {
                    TypeData::Slice(tp, _) => {
                        self.lower_into_tmp(e1).load(self, bytecode::Type::UInt64);
                        tp
                    }
                    TypeData::Array(_, tp) => {
                        self.lower_place(e1).leave_addr(self);
                        tp
                    }
                    _ => panic!(),
                };

                let idx_place = self.lower_into_tmp(e2);

                if zero_start {
                    // `base[0..end]`: the base pointer is already the start,
                    // so no element size is needed (works for generic types).
                    dest.store(self);
                    idx_place.add_offset(8).load(self, bytecode::Type::UInt64); // end
                    dest.add_offset(8).store(self);
                } else {
                    let elem_layout = elem_tp.layout(self.db, self.loader);

                    idx_place.load(self, bytecode::Type::UInt64); // start
                    self.push_inst(Inst::PushInt(
                        elem_layout.size() as u64,
                        bytecode::Type::UInt64,
                    ));
                    self.push_inst(Inst::Binop(Binop::Mul, bytecode::Type::UInt64));

                    self.push_inst(Inst::CapOffset);

                    if is_range {
                        dest.store(self);
                        idx_place.add_offset(8).load(self, bytecode::Type::UInt64); // end
                        idx_place.load(self, bytecode::Type::UInt64); // start
                        self.push_inst(Inst::Binop(Binop::Sub, bytecode::Type::UInt64));
                        dest.add_offset(8).store(self);
                    } else {
                        let place = self.store_ptr();
                        place.copy_to(self, dest, &elem_layout);
                    }
                }
            }
            hir::ExprKind::Range(e1, e2) => {
                self.lower(e1, dest);
                self.lower(e2, dest.add_offset(8));
            }
            hir::ExprKind::Cast { expr, to: _ } => {
                let from = expr.tp;
                let to = e.tp;
                // Named types are nominal, but a cast is the explicit escape
                // hatch across that boundary: expand both sides so the cast
                // sees the underlying structure (the type checker validated
                // the names already).
                let from = tp::expand_type(self.db, self.loader, from).unwrap_or(from);
                let to = tp::expand_type(self.db, self.loader, to).unwrap_or(to);
                match (from.data(self.db), to.data(self.db)) {
                    (TypeData::Primitive(f), TypeData::Primitive(t)) if f == t => {
                        self.lower(expr, dest);
                    }
                    (TypeData::Primitive(f), TypeData::Primitive(t)) => {
                        let src = self.lower_into_tmp(expr);
                        src.load(self, f);
                        self.push_inst(Inst::Cast { from: f, to: t });
                        dest.store(self);
                    }
                    // Slice-to-slice casts copy the value unchanged:
                    // slices share their layout.
                    (TypeData::Slice(..), TypeData::Slice(..)) => {
                        self.lower(expr, dest);
                    }
                    // Pointer-to-pointer casts copy the value unchanged:
                    // all one-element pointers are plain 64-bit pointers.
                    (TypeData::Ref(..), TypeData::Ref(..)) => {
                        self.lower(expr, dest);
                    }
                    // A reference to a whole array casts to a slice: keep the
                    // pointer and take the length from the array type.
                    (TypeData::Ref(inner, _), TypeData::Slice(..)) => {
                        let n = match inner.data(self.db) {
                            TypeData::Array(n, _) => n,
                            _ => unreachable!("type checker rejected this cast"),
                        };
                        let src = self.lower_into_tmp(expr);
                        src.load(self, bytecode::Type::UInt64);
                        dest.store(self);
                        self.push_inst(Inst::PushInt(n as u64, bytecode::Type::UInt64));
                        dest.add_offset(8).store(self);
                    }
                    // An array smart-casts to a slice: a pointer to its
                    // first element plus its length.
                    (TypeData::Array(n, _), TypeData::Slice(..)) => {
                        self.lower_place(expr).leave_addr(self);
                        dest.store(self);
                        self.push_inst(Inst::PushInt(n as u64, bytecode::Type::UInt64));
                        dest.add_offset(8).store(self);
                    }
                    // A `{ ptr, len }` struct casts to a slice: the struct's
                    // layout already matches the slice header.
                    (TypeData::Struct(..), TypeData::Slice(..)) => {
                        self.lower(expr, dest);
                    }
                    _ => unreachable!("type checker rejected this cast"),
                }
            }
            hir::ExprKind::Match { scrutinee, arms } => {
                // Evaluate the scrutinee once into a temporary slot. Its
                // layout is `{ tag: u64, payload: <union of alternatives> }`,
                // so the discriminant sits at offset 0 and the payload region
                // begins right after it.
                let scrut_place = self.lower_into_tmp(scrutinee);
                let offsets = match self.get_layout_of_expr(scrutinee).fields {
                    bytecode::Fields::Struct { fields } => fields,
                    _ => panic!(),
                };
                let payload_offset = offsets[1].0;

                // The block every arm jumps to after running its body.
                let next_block = self.new_block();

                // Emit a chain of two-way branches, one per arm: load the tag,
                // compare it against this arm's alternative index, and branch
                // to the arm's body or on to the next comparison. The final
                // arm's "no match" target is the join block; the type checker
                // guarantees the match is exhaustive, so that path is never
                // taken at runtime. Each arm's body is lowered in its own
                // block as we go, because the dispatch chain itself is emitted
                // into the flowing current block.
                for (i, arm) in arms.iter().enumerate() {
                    let arm_block = self.new_block();
                    let no_block = if i + 1 < arms.len() {
                        self.new_block()
                    } else {
                        next_block
                    };

                    match &arm.pat.kind {
                        hir::PatternKind::Variant { tag_index, payload } => {
                            // Compare the scrutinee's tag against this arm's
                            // index.
                            scrut_place.load(self, bytecode::Type::UInt64);
                            self.push_inst(Inst::PushInt(
                                *tag_index as u64,
                                bytecode::Type::UInt64,
                            ));
                            self.push_inst(Inst::Binop(Binop::Eq, bytecode::Type::UInt64));
                            self.terminate_current_block(Terminator::Br(arm_block, no_block));

                            // Lower this arm's body: bind the sub-pattern's
                            // variables from the payload region, evaluate the
                            // body into `dest`, and jump to the join.
                            self.switch_to_block(arm_block);
                            if let Some(sub) = payload {
                                self.lower_pat(sub, scrut_place.add_offset(payload_offset));
                            }
                            self.lower(&arm.body, dest);
                            self.terminate_current_block(Terminator::Jmp(next_block));
                        }
                        _ => {
                            // Catch-all arm (wildcard or variable): matches
                            // every alternative the preceding arms did not.
                            // Jump to the body unconditionally; any later arms
                            // are unreachable but still lowered (the type
                            // checker accepted them). A variable arm binds the
                            // whole scrutinee value.
                            self.terminate_current_block(Terminator::Jmp(arm_block));
                            self.switch_to_block(arm_block);
                            self.lower_pat(&arm.pat, scrut_place);
                            self.lower(&arm.body, dest);
                            self.terminate_current_block(Terminator::Jmp(next_block));
                        }
                    }

                    // Continue the dispatch chain in the next check block.
                    self.switch_to_block(no_block);
                }

                self.switch_to_block(next_block);
            }
        }
    }

    /// Lowers one resolved call argument into a temporary slot, returning
    /// the slot and its layout.
    fn lower_call_arg(&mut self, arg: &hir::CallArg<'a>) -> (Place, bytecode::Layout) {
        let layout = arg.tp.layout(self.db, self.loader);
        let place = self.new_tmp_var(arg.tp);
        self.lower(&arg.expr, place);
        (place, layout)
    }

    /// The byte offset of a field within values of type `tp`. Only struct
    /// types and the synthetic `len` field of slices are supported.
    ///
    /// # Panics
    ///
    /// Panics if `tp` is not a struct or slice, or lacks the field.
    pub fn get_offset(&mut self, tp: TypeId<'a>, field_name: Ident<'a>) -> u32 {
        match tp.data(self.db) {
            TypeData::Slice(_, _) => match field_name.text(self.db).as_str() {
                "ptr" => 0,
                "len" => 8,
                _ => panic!("slice has no field '{}'", field_name.text(self.db)),
            },
            TypeData::Struct(fields) => {
                let field_id = fields
                    .iter()
                    .position(|(name, _)| *name == field_name)
                    .expect("field was not resolved during type checking");
                let layout = tp.layout(self.db, self.loader);
                match layout.fields {
                    bytecode::Fields::Struct { fields } => fields[field_id].0,
                    _ => panic!(),
                }
            }
            TypeData::Named(id) => {
                let fields = struct_fields(self.db, self.loader, id)
                    .expect("struct was not resolved during type checking");
                let field_id = fields.get(&field_name).unwrap().0;
                let layout = tp.layout(self.db, self.loader);
                match layout.fields {
                    bytecode::Fields::Struct { fields } => fields[field_id].0,
                    _ => panic!(),
                }
            }
            TypeData::NamedApp(..) => {
                // Instantiations expand to their substituted definition;
                // type checking resolved every field access through it.
                let expanded = tp::expand_type(self.db, self.loader, tp)
                    .expect("generic instantiation was not resolved during type checking");
                let fields = match expanded.data(self.db) {
                    TypeData::Struct(fields) => fields,
                    _ => panic!("generic type is not a struct type"),
                };
                let field_id = fields
                    .iter()
                    .position(|(name, _)| *name == field_name)
                    .expect("field was not resolved during type checking");
                let layout = tp.layout(self.db, self.loader);
                match layout.fields {
                    bytecode::Fields::Struct { fields } => fields[field_id].0,
                    _ => panic!(),
                }
            }
            _ => panic!(),
        }
    }

    /// Binds a pattern's variables to storage: allocates a slot for each
    /// variable and copies the corresponding part of `place` into it.
    pub fn lower_pat(&mut self, pat: &hir::Pattern<'a>, place: Place) {
        match &pat.kind {
            hir::PatternKind::Wildcard => (),
            hir::PatternKind::Var(name, _) => {
                let layout = pat.tp.layout(self.db, self.loader);
                let id = self.new_var(*name, pat.tp);
                place.copy_to(self, id, &layout);
            }
            hir::PatternKind::Tuple(pats) => {
                let layout = pat.tp.layout(self.db, self.loader);
                let offsets = match layout.fields {
                    bytecode::Fields::Struct { fields } => fields,
                    _ => panic!(),
                };
                for (i, pat) in pats.iter().enumerate() {
                    self.lower_pat(pat, place.add_offset(offsets[i].0));
                }
            }
            hir::PatternKind::Variant { .. } => {
                // Variant patterns are destructured by `match`'s lowering,
                // which extracts the payload region and binds the sub-pattern
                // against the selected alternative's payload type. The type
                // checker rejects a variant pattern anywhere but the top level
                // of a match arm, so one never reaches `lower_pat`; this arm
                // guards that internal invariant.
                unreachable!("variant patterns are handled by match lowering")
            }
            hir::PatternKind::Error => panic!("error pattern reached lowering"),
        }
    }

    /// Creates a new empty basic block and returns its id.
    pub fn new_block(&mut self) -> usize {
        let id = self.blocks.len();
        self.blocks.push(Block::empty());
        id
    }

    /// Makes the block with id `id` the target for subsequent instructions.
    pub fn switch_to_block(&mut self, id: usize) {
        self.current_block = id;
    }

    /// Resets the builder so it can lower another function, reusing its
    /// allocations.
    fn reset(&mut self) {
        self.blocks.clear();
        self.blocks.push(Block::empty());
        self.current_block = 0;
        self.variable_map.clear();
        self.variables.clear();
    }

    /// Lowers the function's parameters and body, producing either a
    /// [`LoweringResult::Function`] or, for bodyless `extern` declarations,
    /// a [`LoweringResult::Extern`]. The builder is reset afterwards and can
    /// be reused for another function.
    pub fn compile(&mut self, func: &'a hir::FnDef<'a>) -> LoweringResult {
        self.reset();
        let mut args = vec![];

        let ret_tp = func.ret;
        for (index, param) in func.params.iter().enumerate().rev() {
            let tp = param.pat.tp;
            let layout = tp.layout(self.db, self.loader);
            let unnamed = matches!(&param.pat.kind, hir::PatternKind::Wildcard);
            // if its extern, we can lower but whatever, they will be freed anyways
            match layout.abi() {
                bytecode::Abi::Unit => (),
                bytecode::Abi::Scalar(_) => {
                    let tmp = self.new_tmp_var(tp);
                    tmp.store(self);
                    self.lower_pat(&param.pat, tmp);
                    if unnamed {
                        let name = tp::unnamed_param_name(self.db, index);
                        self.variable_map.insert(name, tmp);
                    }
                }
                bytecode::Abi::Struct => {
                    let place = self.store_ptr();
                    self.lower_pat(&param.pat, place);
                    if unnamed {
                        let name = tp::unnamed_param_name(self.db, index);
                        self.variable_map.insert(name, place);
                    }
                }
            }
            args.push(layout);
        }

        let ret = ret_tp.layout(self.db, self.loader);

        args.reverse();
        let sig = FuncSig {
            args,
            ret: ret.clone(),
        };

        if let Some(body) = &func.body {
            match ret.abi() {
                bytecode::Abi::Unit => {
                    self.lower_into_tmp(body);
                }
                bytecode::Abi::Scalar(tp) => {
                    self.lower_into_tmp(body).load(self, tp);
                }
                bytecode::Abi::Struct => {
                    let place = self.store_ptr();
                    self.lower(body, place);
                }
            };

            LoweringResult::Function(Func {
                blocks: std::mem::take(&mut self.blocks),
                variables: std::mem::take(&mut self.variables),
                sig,
                linkage: bytecode::Linkage::Export,
            })
        } else {
            LoweringResult::Extern(sig)
        }
    }

    /// Pops a pointer off the virtual stack into a fresh slot and returns a
    /// [`Place::Ref`] addressing through it.
    fn store_ptr(&mut self) -> Place {
        let tmp = self.new_tmp_var_layout(bytecode::Layout::ptr());
        tmp.store(self);

        Place::Ref {
            local_id: tmp.as_local_id().unwrap(),
            offset: 0,
        }
    }

    /// Allocates a slot for the named variable and records it in the
    /// variable map.
    pub fn new_var(&mut self, x: Ident<'a>, tp: TypeId<'a>) -> Place {
        let id = self.new_tmp_var(tp);
        self.variable_map.insert(x, id);
        id
    }

    /// Allocates an anonymous stack slot for a value of type `tp`.
    pub fn new_tmp_var(&mut self, tp: TypeId<'a>) -> Place {
        let id = self.variables.len();
        let layout = tp.layout(self.db, self.loader);
        self.variables.push(layout);
        Place::Local { id, offset: 0 }
    }

    /// Allocates an anonymous stack slot with an explicit layout.
    pub fn new_tmp_var_layout(&mut self, layout: bytecode::Layout) -> Place {
        let id = self.variables.len();
        self.variables.push(layout);
        Place::Local { id, offset: 0 }
    }

    /// The symbol of a direct call to a top-level function, if `expr` is a
    /// variable resolved to one.
    fn direct_callee(&self, expr: &hir::Expr<'a>) -> Option<String> {
        match &expr.kind {
            hir::ExprKind::Var(VarRef::Global(id)) => {
                match resolve::value_by_id(self.db, self.loader, *id) {
                    Some(ValueItem::Function { symbol, .. }) => Some(symbol),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// Materializes the address of a resolved variable reference as a
    /// [`Place`]. Local bindings live in stack slots; globals and functions
    /// are addressed through `Inst::Global` / `Inst::FnAddr`.
    fn place_for_var_ref(&mut self, var_ref: VarRef<'a>) -> Place {
        match var_ref {
            VarRef::Local(x) => self.get_var(x),
            VarRef::Global(id) => match resolve::value_by_id(self.db, self.loader, id)
                .expect("global item was not resolved during type checking")
            {
                ValueItem::Function { symbol, .. } => {
                    self.push_inst(Inst::FnAddr(symbol));
                    self.store_ptr()
                }
                ValueItem::Static { symbol, .. } => {
                    self.push_inst(Inst::Global(symbol));
                    self.store_ptr()
                }
            },
        }
    }

    /// Looks up a local variable's [`Place`].
    ///
    /// # Panics
    ///
    /// Panics if the name is unbound; type checking must rule that out.
    pub fn get_var(&mut self, x: Ident<'a>) -> Place {
        *self
            .variable_map
            .get(&x)
            .expect("local variable was not bound")
    }

    fn terminate_current_block(&mut self, term: Terminator) {
        self.blocks[self.current_block].terminator = term;
    }
}

/// The result of lowering one function definition.
#[derive(Debug, Clone)]
pub enum LoweringResult {
    /// A function with a body.
    Function(Func),
    /// A bodyless `extern` declaration: only its signature matters.
    Extern(FuncSig),
}

/// Serializes a typed static value into bytes and relocations.
///
/// This is the only place where static values are turned into raw bytes. The
/// main value is laid out first, followed by any promoted temporaries (extra
/// data) aligned to their own alignment.
pub fn serialize_static<'a>(
    db: &'a dyn Database,
    loader: ModuleLoader,
    symbol: &str,
    sv: &eval::StaticValue<'a>,
) -> Result<bytecode::StaticData, String> {
    let main_layout = sv.tp.layout(db, loader);
    let mut align = main_layout.align();
    let mut offset = main_layout.size();
    let mut extra_offsets = Vec::with_capacity(sv.extra.len());
    for (_, extra_tp) in &sv.extra {
        let layout = extra_tp.layout(db, loader);
        align = align.max(layout.align());
        offset = offset.next_multiple_of(layout.align() as usize);
        extra_offsets.push(offset);
        offset += layout.size();
    }
    let mut serializer = Serializer {
        db,
        loader,
        symbol: symbol.to_string(),
        extra_offsets,
        bytes: vec![0u8; offset],
        relocs: Vec::new(),
    };
    serializer.write(&sv.value, sv.tp, 0)?;
    for (i, (value, tp)) in sv.extra.iter().enumerate() {
        let offset = serializer.extra_offsets[i];
        serializer.write(value, *tp, offset)?;
    }
    let display = eval::display_value(db, loader, &sv.value, sv.tp);
    Ok(bytecode::StaticData {
        bytes: serializer.bytes,
        relocs: serializer.relocs,
        align,
        display,
    })
}

struct Serializer<'a> {
    db: &'a dyn Database,
    loader: ModuleLoader,
    symbol: String,
    extra_offsets: Vec<usize>,
    bytes: Vec<u8>,
    relocs: Vec<bytecode::Reloc>,
}

impl<'a> Serializer<'a> {
    fn write(&mut self, value: &Value, tp: TypeId<'a>, offset: usize) -> Result<(), String> {
        let tp = tp::expand_type(self.db, self.loader, tp).unwrap_or(tp);
        match (value, tp.data(self.db)) {
            (
                Value::Int {
                    value: IntValue::Bits(bits),
                    tp: vtp,
                },
                TypeData::Primitive(prim),
            ) => {
                if *vtp != prim {
                    return Err(format!(
                        "integer type mismatch: value is {:?}, expected {:?}",
                        vtp, prim
                    ));
                }
                self.write_int(*bits, prim.size() as usize, offset);
                Ok(())
            }
            (
                Value::Int {
                    value: IntValue::Ptr(ptr),
                    ..
                },
                TypeData::Primitive(prim),
            ) => {
                if prim.size() != 8 {
                    return Err("pointer stored in a non-64-bit integer type".into());
                }
                self.write_pointer(ptr, offset)
            }
            (Value::Float { value, tp: vtp }, TypeData::Primitive(prim)) => {
                if *vtp != prim {
                    return Err(format!(
                        "float type mismatch: value is {:?}, expected {:?}",
                        vtp, prim
                    ));
                }
                self.write_float(*value, prim, offset);
                Ok(())
            }
            (Value::Bool(b), TypeData::Primitive(bytecode::Type::Bool)) => {
                self.bytes[offset] = *b as u8;
                Ok(())
            }
            (Value::Unit, TypeData::Tuple(tps)) if tps.is_empty() => Ok(()),
            (Value::Unit, TypeData::Struct(fields)) if fields.is_empty() => Ok(()),
            (Value::Struct(values), TypeData::Struct(fields)) => {
                if values.len() != fields.len() {
                    return Err("struct field count mismatch".into());
                }
                let offsets = match tp.layout(self.db, self.loader).fields {
                    bytecode::Fields::Struct { fields } => fields,
                    _ => return Err("struct layout is not a struct".into()),
                };
                for (i, (value, (_, field_tp))) in values.iter().zip(fields.iter()).enumerate() {
                    self.write(value, *field_tp, offset + offsets[i].0 as usize)?;
                }
                Ok(())
            }
            (Value::Struct(values), TypeData::Tuple(tps)) => {
                if values.len() != tps.len() {
                    return Err("tuple element count mismatch".into());
                }
                let offsets = match tp.layout(self.db, self.loader).fields {
                    bytecode::Fields::Struct { fields } => fields,
                    _ => return Err("tuple layout is not a struct".into()),
                };
                for (i, (value, elem_tp)) in values.iter().zip(tps.iter()).enumerate() {
                    self.write(value, *elem_tp, offset + offsets[i].0 as usize)?;
                }
                Ok(())
            }
            (Value::Array(values), TypeData::Array(n, elem_tp)) => {
                if values.len() != n {
                    return Err("array length mismatch".into());
                }
                let stride = match tp.layout(self.db, self.loader).fields {
                    bytecode::Fields::Array { stride } => stride,
                    _ => return Err("array layout is not an array".into()),
                };
                for (i, value) in values.iter().enumerate() {
                    self.write(value, elem_tp, offset + i * stride.size())?;
                }
                Ok(())
            }
            (Value::Variant { tag, payload }, TypeData::Variant(alts)) => {
                let payload_tp = alts
                    .get(*tag)
                    .map(|(_, tp)| *tp)
                    .ok_or_else(|| "invalid variant tag".to_string())?;
                self.write_u64(*tag as u64, offset);
                let payload_offset = match tp.layout(self.db, self.loader).fields {
                    bytecode::Fields::Struct { fields } => {
                        fields.get(1).map(|(off, _)| *off as usize).unwrap_or(8)
                    }
                    _ => return Err("variant layout is not a struct".into()),
                };
                self.write(payload, payload_tp, offset + payload_offset)
            }
            (Value::Slice { ptr, len }, TypeData::Slice(..)) => {
                self.write_pointer(ptr, offset)?;
                self.write_u64(*len, offset + 8);
                Ok(())
            }
            (Value::Ref(ptr), TypeData::Ref(..)) => self.write_pointer(ptr, offset),
            (Value::Fn(symbol), TypeData::Fn(_)) => {
                self.relocs.push(bytecode::Reloc {
                    offset,
                    symbol: symbol.clone(),
                    addend: 0,
                });
                Ok(())
            }
            (Value::Range { start, end }, TypeData::Range) => {
                self.write_u64(*start, offset);
                self.write_u64(*end, offset + 8);
                Ok(())
            }
            _ => Err(format!(
                "cannot serialize value of type `{}` in static initializer",
                tp.to_string(self.db)
            )),
        }
    }

    fn write_int(&mut self, bits: u128, size: usize, offset: usize) {
        let bytes = bits.to_le_bytes();
        self.bytes[offset..offset + size].copy_from_slice(&bytes[..size]);
    }

    fn write_u64(&mut self, value: u64, offset: usize) {
        self.bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
    }

    fn write_float(&mut self, value: f64, tp: bytecode::Type, offset: usize) {
        match tp {
            bytecode::Type::Float32 => {
                self.bytes[offset..offset + 4].copy_from_slice(&(value as f32).to_le_bytes());
            }
            bytecode::Type::Float64 => {
                self.bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
            }
            _ => unreachable!("unsupported float type"),
        }
    }

    fn write_pointer(&mut self, ptr: &Pointer, offset: usize) -> Result<(), String> {
        match ptr {
            Pointer::Static {
                symbol,
                offset: ptr_offset,
            } => {
                self.relocs.push(bytecode::Reloc {
                    offset,
                    symbol: symbol.clone(),
                    addend: *ptr_offset as i64,
                });
                Ok(())
            }
            Pointer::Extra {
                index,
                offset: ptr_offset,
            } => {
                let addend = self.extra_offsets[*index] + *ptr_offset;
                self.relocs.push(bytecode::Reloc {
                    offset,
                    symbol: self.symbol.clone(),
                    addend: addend as i64,
                });
                Ok(())
            }
            Pointer::Local { .. } => {
                Err("pointer to a local variable escapes the static initializer".into())
            }
            Pointer::Int(addr) => {
                self.write_u64(*addr, offset);
                Ok(())
            }
        }
    }
}
