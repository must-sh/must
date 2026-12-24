//! Lowering from type-checked AST to the bytecode IR ([`crate::bytecode`]).
//!
//! [`Builder`] walks one function's AST and emits stack-machine instructions
//! into basic blocks. Every expression is lowered into a [`Place`] (a stack
//! slot, optionally through a pointer), and types/layouts are taken from the
//! inference result produced by [`crate::driver::type_check_func`].

use std::collections::HashMap;

use salsa::Database;

use crate::{
    ast::{self, ExprData, ExprId, Ident, PatternData, PatternId},
    bytecode::{self, Block, Func, FuncSig, Inst, Terminator},
    common::Binop,
    driver::type_check_func,
    input::Source,
    resolve::{self, Item},
    tp::{self, CoercionKind, ImplicitKind, ResolvedCallArg, TypeData, TypeId, struct_fields},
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
    func: ast::FnDef<'a>,
    source: Source,
    /// Inferred type of every expression in this function, computed once up
    /// front (the type checker is salsa-memoized, so this is cheap).
    type_map: HashMap<ExprId<'a>, TypeId<'a>>,
    /// Expressions coerced to a different type at a use site (e.g. `&[N]T`
    /// implicitly cast to `[]T`), mapped to the coercion target type and the
    /// conversion to apply.
    coercions: HashMap<ExprId<'a>, (TypeId<'a>, CoercionKind)>,
    /// Resolved call arguments, in parameter order (issue #45).
    call_args: HashMap<ExprId<'a>, Vec<ResolvedCallArg<'a>>>,
}

impl<'a> Builder<'a> {
    pub fn new(db: &'a dyn Database, func: ast::FnDef<'a>) -> Self {
        let result = type_check_func(db, func);
        let type_map = result.type_map.clone();
        let coercions = result.coercions.clone();
        let call_args = result.call_args.clone();
        Self {
            variable_map: HashMap::new(),
            variables: vec![],
            blocks: vec![Block::empty()],
            current_block: 0,
            db,
            func,
            source: func.sf(db),
            type_map,
            coercions,
            call_args,
        }
    }

    /// Appends an instruction to the current block.
    pub fn push_inst(&mut self, inst: Inst) {
        self.blocks[self.current_block].insts.push(inst);
    }

    /// Looks up the inferred type of an expression.
    ///
    /// # Panics
    ///
    /// Panics if the expression has no recorded type, which means type
    /// checking was skipped or incomplete.
    pub fn get_tp(&self, e: ExprId<'a>) -> TypeId<'a> {
        *self
            .type_map
            .get(&e)
            .expect("expression was not type-checked")
    }

    /// The memory layout of an expression's type.
    pub fn get_layout_of_expr(&self, e: ExprId<'a>) -> bytecode::Layout {
        self.get_tp(e).layout(self.db, self.source)
    }

    /// The type an expression is lowered as: its coercion target if it was
    /// coerced at a use site, otherwise its inferred type.
    pub fn get_coerced_tp(&self, e: ExprId<'a>) -> TypeId<'a> {
        self.coercions
            .get(&e)
            .map(|(to, _)| *to)
            .unwrap_or_else(|| self.get_tp(e))
    }

    /// The memory layout of the type an expression is lowered as.
    pub fn get_coerced_layout_of_expr(&self, e: ExprId<'a>) -> bytecode::Layout {
        self.get_coerced_tp(e).layout(self.db, self.source)
    }

    /// Lowers `e` into a fresh stack slot and returns that slot.
    pub fn lower_into_tmp(&mut self, e: ExprId<'a>) -> Place {
        let tp = self.get_coerced_tp(e);
        let x = self.new_tmp_var(tp);
        self.lower(e, x);
        x
    }

    /// Lowers `e` to the storage location it denotes, without copying the
    /// value: variables, field accesses, and indexing resolve to a [`Place`]
    /// the value already lives at (or can be addressed through).
    pub fn lower_place(&mut self, e: ExprId<'a>) -> Place {
        if let Some((to, _)) = self.coercions.get(&e).cloned() {
            let tmp = self.new_tmp_var(to);
            self.lower(e, tmp);
            return tmp;
        }
        self.lower_place_raw(e)
    }

    /// The raw place lowering behind [`Builder::lower_place`], ignoring any
    /// coercion recorded on `e` itself.
    fn lower_place_raw(&mut self, e: ExprId<'a>) -> Place {
        match e.data(self.db) {
            ExprData::Error => panic!(),
            ExprData::Var(x) => self.get_var(x),
            ExprData::Field(expr, name) => {
                let tp_struct = self.get_tp(expr);
                let offset = self.get_offset(tp_struct, name);
                let place = self.lower_place(expr);
                place.add_offset(offset)
            }
            ExprData::Let(pat, e1, e2) => {
                let place = self.lower_into_tmp(e1);
                let tp = self.get_tp(e1);
                self.lower_pat(pat, tp, place);
                self.lower_place(e2)
            }
            ExprData::Seq(e1, e2) => {
                self.lower_into_tmp(e1);
                self.lower_place(e2)
            }
            ExprData::Deref(expr) => {
                let id = self.lower_into_tmp(expr).as_local_id().unwrap();
                Place::Ref {
                    local_id: id,
                    offset: 0,
                }
            }
            ExprData::Index(e1, e2) => match self.get_tp(e2).data(self.db) {
                TypeData::Primitive(_) => {
                    let elem_layout = self.get_tp(e).layout(self.db, self.source);
                    match self.get_tp(e1).data(self.db) {
                        TypeData::Slice(..) | TypeData::Ref(..) => {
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

    /// Lowers `e`, storing its value into `dest`, applying any coercion
    /// recorded on `e` first.
    pub fn lower(&mut self, e: ExprId<'a>, dest: Place) {
        if let Some((_, CoercionKind::RefToSlice(n))) = self.coercions.get(&e).cloned() {
            // `&[N]T` -> `[]T`: keep the pointer and append the length.
            let from = self.get_tp(e);
            let tmp = self.new_tmp_var(from);
            self.lower_raw(e, tmp);
            tmp.load(self, bytecode::Type::UInt64);
            dest.store(self);
            self.push_inst(Inst::PushInt(n, bytecode::Type::UInt64));
            dest.add_offset(8).store(self);
            return;
        }
        self.lower_raw(e, dest);
    }

    /// Lowers `e`, storing its value into `dest`, without applying any
    /// coercion recorded on `e` itself.
    fn lower_raw(&mut self, e: ExprId<'a>, dest: Place) {
        match e.data(self.db) {
            ExprData::Int(n) => {
                let tp = self.get_layout_of_expr(e).as_primitive().unwrap();
                self.push_inst(Inst::PushInt(n, tp));
                dest.store(self);
            }
            ExprData::Float(n) => {
                let tp = self.get_layout_of_expr(e).as_primitive().unwrap();
                let fnum = n.text(self.db).parse().unwrap(); // TODO: this fails if user float is improper
                self.push_inst(Inst::PushFloat(fnum, tp));
                dest.store(self);
            }
            ExprData::Char(c) => {
                self.push_inst(Inst::PushInt(c as u64, bytecode::Type::UInt8));
                dest.store(self);
            }
            ExprData::Str(s) => {
                let bytes = s.text(self.db).as_bytes();
                for (i, b) in bytes.iter().enumerate() {
                    self.push_inst(Inst::PushInt(*b as u64, bytecode::Type::UInt8));
                    dest.add_offset(i as u32).store(self);
                }
                self.push_inst(Inst::PushInt(0, bytecode::Type::UInt8));
                dest.add_offset(bytes.len() as u32).store(self);
            }
            ExprData::Binop(op, e1, e2) => {
                let x = self.lower_into_tmp(e1);
                let y = self.lower_into_tmp(e2);

                let tp = self.get_coerced_layout_of_expr(e1).as_primitive().unwrap();

                x.load(self, tp);
                y.load(self, tp);

                self.push_inst(Inst::Binop(op, tp));
                dest.store(self);
            }
            ExprData::Unop(op, e1) => {
                let x = self.lower_into_tmp(e1);

                let tp = self.get_coerced_layout_of_expr(e1).as_primitive().unwrap();

                x.load(self, tp);
                self.push_inst(Inst::Unop(op, tp));
                dest.store(self);
            }
            ExprData::Let(pat, e1, e2) => {
                let place = self.lower_into_tmp(e1);
                let tp = self.get_tp(e1);
                self.lower_pat(pat, tp, place);
                self.lower(e2, dest)
            }
            ExprData::Var(x) => {
                // A top-level function is a value, not a place: its pointer
                // is materialized directly. Copying it like an ordinary
                // variable would memcpy through the `FnAddr` result, i.e.
                // read the function's code as data (issue #29).
                if let Some(name) = self.top_level_fn(x) {
                    self.push_inst(Inst::FnAddr(name));
                    dest.store(self);
                } else {
                    let layout = self.get_layout_of_expr(e);
                    let src = self.get_var(x);
                    src.copy_to(self, dest, &layout);
                }
            }
            ExprData::FnCall(expr, _type_args, args) => {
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
                let resolved_args: Vec<ResolvedCallArg> = match self.call_args.get(&e) {
                    Some(resolved) => resolved.clone(),
                    None => args
                        .into_iter()
                        .map(|arg| ResolvedCallArg::Expr(arg.expr))
                        .collect(),
                };
                for arg in resolved_args {
                    let (place, layout) = self.lower_resolved_arg(&arg);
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
                match expr.data(self.db) {
                    ExprData::Var(x) if let Some(name) = self.top_level_fn(x) => {
                        self.push_inst(Inst::Call(name));
                    }
                    _ => {
                        self.lower_place(expr).load_ptr(self);
                        let sig = match self.get_tp(expr).data(self.db) {
                            TypeData::Fn(sig) => FuncSig::from_ast_sig(self.db, sig, self.source),
                            _ => panic!(),
                        };

                        self.push_inst(Inst::CallDynamic(sig));
                    }
                }

                match self.get_layout_of_expr(e).abi() {
                    bytecode::Abi::Unit => (),
                    bytecode::Abi::Scalar(_) => dest.store(self),
                    bytecode::Abi::Struct => (),
                };
            }
            ExprData::Error => panic!("no errors allowed here"),
            ExprData::If(cond, th, el) => {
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
            ExprData::While(cond, body) => {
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
            ExprData::Assign(e1, e2) => {
                let dest = self.lower_place(e1);
                self.lower(e2, dest);
            }
            ExprData::AddressOf(e) => {
                // `&e` takes the address of `e`, yielding a plain pointer:
                // `&T` / `&mut T` (including `&[]T` for a slice and `&[N]T`
                // for a whole array, which the coercion machinery turns into
                // `[]T` when needed).
                self.lower_place(e).leave_addr(self);
                dest.store(self);
            }
            ExprData::Deref(_) => {
                let layout = self.get_layout_of_expr(e);
                let src = self.lower_place_raw(e);
                src.copy_to(self, dest, &layout);
            }
            ExprData::Tuple(exprs) => {
                let fields = match self.get_layout_of_expr(e).fields {
                    bytecode::Fields::Struct { fields } => fields,
                    _ => panic!(),
                };
                for (i, e) in exprs.into_iter().enumerate() {
                    self.lower(e, dest.add_offset(fields[i].0));
                }
            }
            ExprData::Bool(b) => {
                self.push_inst(Inst::PushBool(b));
                dest.store(self);
            }
            ExprData::Seq(e1, e2) => {
                self.lower_into_tmp(e1);
                self.lower(e2, dest)
            }
            ExprData::Struct(_, exprs) => {
                // The type checker records the literal's type: a named type
                // (zonked to its definition), an anonymous struct, or — for a
                // variant value (issue #36) — a variant. Dispatch on it.
                match self.get_tp(e).data(self.db) {
                    TypeData::Struct(fields) => {
                        let fields = fields.clone();
                        let offsets = match self.get_layout_of_expr(e).fields {
                            bytecode::Fields::Struct { fields } => fields,
                            _ => panic!(),
                        };
                        let mut exprs_map: HashMap<_, _> = exprs.into_iter().collect();
                        for (i, (name, _)) in fields.iter().enumerate() {
                            let e = exprs_map
                                .remove(name)
                                .expect("field was not resolved during type checking");
                            self.lower(e, dest.add_offset(offsets[i].0));
                        }
                    }
                    TypeData::Variant(alts) => {
                        let alts = alts.clone();
                        // A variant value is a single field selecting the
                        // alternative; the field's value is the payload.
                        let mut exprs = exprs.into_iter();
                        let (tag, payload) =
                            exprs.next().expect("variant value selects one alternative");
                        debug_assert!(
                            exprs.next().is_none(),
                            "variant value selects one alternative"
                        );
                        let tag_index = alts
                            .iter()
                            .position(|(n, _)| *n == tag)
                            .expect("variant tag was not resolved during type checking");
                        // The layout is `{ tag: u64, payload: <union> }`: store
                        // the discriminant at offset 0, then the payload.
                        let offsets = match self.get_layout_of_expr(e).fields {
                            bytecode::Fields::Struct { fields } => fields,
                            _ => panic!(),
                        };
                        self.push_inst(Inst::PushInt(tag_index as u64, bytecode::Type::UInt64));
                        dest.store(self);
                        self.lower(payload, dest.add_offset(offsets[1].0));
                    }
                    _ => panic!("struct literal was not resolved during type checking"),
                }
            }
            ExprData::Field(_, _) => {
                let layout = &self.get_layout_of_expr(e);
                let src = self.lower_place_raw(e);
                src.copy_to(self, dest, layout);
            }
            ExprData::Array(exprs) => {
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
            ExprData::ArrayRepeat(elem, n) => {
                let elem_layout = match self.get_layout_of_expr(e).fields {
                    bytecode::Fields::Array { stride } => *stride,
                    _ => panic!(),
                };
                let elem_size = elem_layout.size();
                let src = self.lower_into_tmp(elem);
                let mut x = 0;
                for _ in 0..n {
                    src.copy_to(self, dest.add_offset(x), &elem_layout);
                    x += elem_size as u32;
                }
            }
            ExprData::Index(e1, e2) => {
                let is_range = matches!(self.get_tp(e2).data(self.db), TypeData::Range);
                let zero_start = is_range
                    && match e2.data(self.db) {
                        ExprData::Range(start, _) => {
                            matches!(start.data(self.db), ExprData::Int(0))
                        }
                        _ => false,
                    };
                // Push the base pointer: a slice header's `ptr`, a pointer
                // value, or the address of an array.
                match self.get_tp(e1).data(self.db) {
                    TypeData::Slice(..) | TypeData::Ref(..) => {
                        self.lower_into_tmp(e1).load(self, bytecode::Type::UInt64);
                    }
                    TypeData::Array(..) => {
                        self.lower_place(e1).leave_addr(self);
                    }
                    _ => panic!(),
                }

                let idx_place = self.lower_into_tmp(e2);

                if zero_start {
                    // `base[0..end]`: the base pointer is already the start,
                    // so no element size is needed (works for generic types).
                    dest.store(self);
                    idx_place.add_offset(8).load(self, bytecode::Type::UInt64); // end
                    dest.add_offset(8).store(self);
                } else {
                    let elem_tp = if is_range {
                        match self.get_tp(e).data(self.db) {
                            TypeData::Slice(elem, _) => elem,
                            _ => panic!(),
                        }
                    } else {
                        self.get_tp(e)
                    };
                    let elem_layout = elem_tp.layout(self.db, self.source);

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
            ExprData::Range(e1, e2) => {
                self.lower(e1, dest);
                self.lower(e2, dest.add_offset(8));
            }
            ExprData::Cast(expr, tp) => {
                let from = self.get_tp(expr);
                // Named types are nominal, but a cast is the explicit escape
                // hatch across that boundary: expand both sides so the cast
                // sees the underlying structure (the type checker validated
                // the names already).
                let from = tp::expand_type(self.db, self.source, from).unwrap_or(from);
                let to = tp::expand_type(self.db, self.source, tp).unwrap_or(tp);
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
                    _ => unreachable!("type checker rejected this cast"),
                }
            }
            ExprData::Match(scrutinee, arms) => {
                // Evaluate the scrutinee once into a temporary slot. Its
                // layout is `{ tag: u64, payload: <union of alternatives> }`,
                // so the discriminant sits at offset 0 and the payload region
                // begins right after it.
                let scrut_place = self.lower_into_tmp(scrutinee);
                let scrut_tp = self.get_tp(scrutinee);
                let offsets = match self.get_layout_of_expr(scrutinee).fields {
                    bytecode::Fields::Struct { fields } => fields,
                    _ => panic!(),
                };
                let payload_offset = offsets[1].0;
                let alts = match scrut_tp.data(self.db) {
                    TypeData::Variant(alts) => alts.clone(),
                    _ => panic!("match scrutinee was not a variant during type checking"),
                };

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
                for (i, (pat, body)) in arms.iter().enumerate() {
                    let arm_block = self.new_block();
                    let no_block = if i + 1 < arms.len() {
                        self.new_block()
                    } else {
                        next_block
                    };

                    match pat.data(self.db) {
                        PatternData::Variant(tag, sub) => {
                            let alt_idx = alts
                                .iter()
                                .position(|(n, _)| *n == tag)
                                .expect("variant tag was not resolved during type checking");
                            let payload_tp = alts[alt_idx].1;

                            // Compare the scrutinee's tag against this arm's
                            // index.
                            scrut_place.load(self, bytecode::Type::UInt64);
                            self.push_inst(Inst::PushInt(alt_idx as u64, bytecode::Type::UInt64));
                            self.push_inst(Inst::Binop(Binop::Eq, bytecode::Type::UInt64));
                            self.terminate_current_block(Terminator::Br(arm_block, no_block));

                            // Lower this arm's body: bind the sub-pattern's
                            // variables from the payload region, evaluate the
                            // body into `dest`, and jump to the join.
                            self.switch_to_block(arm_block);
                            if let Some(sub) = sub {
                                self.lower_pat(
                                    sub,
                                    payload_tp,
                                    scrut_place.add_offset(payload_offset),
                                );
                            }
                            self.lower(*body, dest);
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
                            self.lower_pat(*pat, scrut_tp, scrut_place);
                            self.lower(*body, dest);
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
    /// the slot and its layout. Explicit arguments go through the ordinary
    /// expression lowering (including any recorded coercion); implicit
    /// arguments are loaded from the variable or field the type checker
    /// resolved them to, applying the coercion to the parameter type.
    fn lower_resolved_arg(&mut self, arg: &ResolvedCallArg<'a>) -> (Place, bytecode::Layout) {
        match arg {
            ResolvedCallArg::Expr(e) => {
                let layout = self.get_coerced_layout_of_expr(*e);
                let place = self.lower_into_tmp(*e);
                (place, layout)
            }
            ResolvedCallArg::Implicit { kind, tp, coercion } => {
                let layout = tp.layout(self.db, self.source);
                let place = self.new_tmp_var(*tp);
                if matches!(layout.abi(), bytecode::Abi::Unit) {
                    return (place, layout);
                }
                let src = match kind {
                    ImplicitKind::Var(x) => {
                        // A top-level function is a value, not a place: its
                        // pointer is materialized directly (mirroring
                        // `ExprData::Var` lowering).
                        if let Some(name) = self.top_level_fn(*x) {
                            self.push_inst(Inst::FnAddr(name));
                            place.store(self);
                            return (place, layout);
                        }
                        self.get_var(*x)
                    }
                    ImplicitKind::Field {
                        base,
                        base_tp,
                        field,
                    } => {
                        let base_place = self.get_var(*base);
                        let offset = self.get_offset(*base_tp, *field);
                        base_place.add_offset(offset)
                    }
                };
                match coercion {
                    CoercionKind::Identity => {
                        src.copy_to(self, place, &layout);
                    }
                    CoercionKind::RefToSlice(n) => {
                        // `&[N]T` -> `[]T`: keep the pointer and append the
                        // length.
                        src.load(self, bytecode::Type::UInt64);
                        place.store(self);
                        self.push_inst(Inst::PushInt(*n, bytecode::Type::UInt64));
                        place.add_offset(8).store(self);
                    }
                }
                (place, layout)
            }
        }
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
                let layout = tp.layout(self.db, self.source);
                match layout.fields {
                    bytecode::Fields::Struct { fields } => fields[field_id].0,
                    _ => panic!(),
                }
            }
            TypeData::Var(id) => {
                let fields = struct_fields(self.db, self.func.sf(self.db), id)
                    .expect("struct was not resolved during type checking");
                let field_id = fields.get(&field_name).unwrap().0;
                let layout = tp.layout(self.db, self.source);
                match layout.fields {
                    bytecode::Fields::Struct { fields } => fields[field_id].0,
                    _ => panic!(),
                }
            }
            TypeData::App(..) => {
                // Instantiations expand to their substituted definition;
                // type checking resolved every field access through it.
                let expanded = tp::expand_type(self.db, self.func.sf(self.db), tp)
                    .expect("generic instantiation was not resolved during type checking");
                let fields = match expanded.data(self.db) {
                    TypeData::Struct(fields) => fields,
                    _ => panic!("generic type is not a struct type"),
                };
                let field_id = fields
                    .iter()
                    .position(|(name, _)| *name == field_name)
                    .expect("field was not resolved during type checking");
                let layout = tp.layout(self.db, self.source);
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
    pub fn lower_pat(&mut self, pat: PatternId<'a>, tp: TypeId<'a>, place: Place) {
        match pat.data(self.db) {
            PatternData::Wildcard => (),
            PatternData::Var(name, _) => {
                let layout = {
                    let this = &self;
                    tp.layout(this.db, self.source)
                };
                let id = self.new_var(name, tp);
                place.copy_to(self, id, &layout);
            }
            PatternData::Tuple(pats) => {
                if let TypeData::Tuple(tps) = tp.data(self.db) {
                    let layout = tp.layout(self.db, self.source);
                    let offsets = match layout.fields {
                        bytecode::Fields::Struct { fields } => fields,
                        _ => panic!(),
                    };
                    for (i, (pat, tp)) in pats.into_iter().zip(tps).enumerate() {
                        let offset = offsets[i].0;
                        self.lower_pat(pat, tp, place.add_offset(offset));
                    }
                } else {
                    panic!()
                }
            }
            PatternData::Variant(_, _) => {
                // Variant patterns are destructured by `match`'s lowering,
                // which extracts the payload region and binds the sub-pattern
                // against the selected alternative's payload type. The type
                // checker rejects a variant pattern anywhere but the top level
                // of a match arm, so one never reaches `lower_pat`; this arm
                // guards that internal invariant.
                unreachable!("variant patterns are handled by match lowering")
            }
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

    /// Lowers the function's parameters and body, producing either a
    /// [`LoweringResult::Function`] or, for bodyless `extern` declarations,
    /// a [`LoweringResult::Extern`].
    pub fn compile(mut self) -> LoweringResult {
        let mut args = vec![];

        for param in self.func.args(self.db).into_iter().rev() {
            let tp = param.tp;
            let layout = {
                let this = &self;
                tp.layout(this.db, self.source)
            };
            // if its extern, we can lower but whatever, they will be freed anyways
            match layout.abi() {
                bytecode::Abi::Unit => (),
                bytecode::Abi::Scalar(_) => {
                    let tmp = self.new_tmp_var(tp);
                    tmp.store(&mut self);
                    self.lower_pat(param.pat, tp, tmp)
                }
                bytecode::Abi::Struct => {
                    let place = self.store_ptr();
                    self.lower_pat(param.pat, tp, place)
                }
            }
            args.push(layout);
        }

        let ret = if let Some(tp) = self.func.ret(self.db) {
            tp.layout(self.db, self.source)
        } else {
            bytecode::Layout::unit()
        };

        args.reverse();
        let sig = FuncSig {
            args,
            ret: ret.clone(),
        };

        if let Some(body) = self.func.body(self.db) {
            match ret.abi() {
                bytecode::Abi::Unit => {
                    self.lower_into_tmp(body);
                }
                bytecode::Abi::Scalar(tp) => {
                    self.lower_into_tmp(body).load(&mut self, tp);
                }
                bytecode::Abi::Struct => {
                    let place = self.store_ptr();
                    self.lower(body, place);
                }
            };

            LoweringResult::Function(Func {
                blocks: self.blocks,
                variables: self.variables,
                sig,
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
        let layout = {
            let this = &self;
            tp.layout(this.db, self.source)
        };
        self.variables.push(layout);
        Place::Local { id, offset: 0 }
    }

    /// Allocates an anonymous stack slot with an explicit layout.
    pub fn new_tmp_var_layout(&mut self, layout: bytecode::Layout) -> Place {
        let id = self.variables.len();
        self.variables.push(layout);
        Place::Local { id, offset: 0 }
    }

    /// The fully qualified name of top-level function `x`, if `x` names a
    /// top-level function rather than a local binding or another kind of
    /// item. Local bindings shadow top-level names.
    fn top_level_fn(&self, x: Ident<'a>) -> Option<String> {
        if self.variable_map.contains_key(&x) {
            return None;
        }
        match resolve::get_item(self.db, self.func.sf(self.db), x) {
            Some(Item::Function { full_name, .. }) => Some(full_name.clone()),
            _ => None,
        }
    }

    /// Resolves a variable name to its [`Place`]. Local bindings win; names
    /// that refer to top-level items emit an instruction that materializes
    /// their address (a function pointer or a global's address).
    ///
    /// # Panics
    ///
    /// Panics if the name is unbound; type checking must rule that out.
    pub fn get_var(&mut self, x: Ident<'a>) -> Place {
        if let Some(place) = self.variable_map.get(&x) {
            *place
        } else {
            match resolve::get_item(self.db, self.func.sf(self.db), x) {
                Some(Item::Function { full_name, .. }) => {
                    self.push_inst(Inst::FnAddr(full_name.clone()));
                    self.store_ptr()
                }
                Some(Item::Static { is_mut: _, tp: _ }) => {
                    self.push_inst(Inst::Global(x.text(self.db).clone()));
                    self.store_ptr()
                }
                _ => panic!(),
            }
        }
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
