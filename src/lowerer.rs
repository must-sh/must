//! Lowering from typed LIR to the bytecode IR ([`crate::bytecode`]).
//!
//! [`Builder`] walks one function's LIR and emits stack-machine
//! instructions into basic blocks. Every expression is lowered into a
//! [`Place`] (a stack slot, optionally through a pointer), and types/layouts
//! come from the LIR nodes themselves — every expression carries its concrete
//! type, and every name, call argument, and field reference is already
//! resolved.

use crate::{
    bytecode::{self, Block, Func, FuncSig, Inst, Terminator},
    common::Binop,
    lir::{LirExpr, LirExprKind, LirFn, LirType, LirVar},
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
pub struct Builder {
    blocks: Vec<Block>,
    current_block: usize,
    locals: Vec<Option<Place>>,
    variables: Vec<bytecode::Layout>,
}

impl Default for Builder {
    fn default() -> Self {
        Self::new()
    }
}

impl Builder {
    pub fn new() -> Self {
        Self {
            locals: vec![],
            variables: vec![],
            blocks: vec![Block::empty()],
            current_block: 0,
        }
    }

    /// Appends an instruction to the current block.
    pub fn push_inst(&mut self, inst: Inst) {
        self.blocks[self.current_block].insts.push(inst);
    }

    /// Lowers `e` into a fresh stack slot and returns that slot.
    pub fn lower_into_tmp(&mut self, e: &LirExpr) -> Place {
        let x = self.new_tmp_var_layout(e.tp.layout());
        self.lower(e, x);
        x
    }

    /// Lowers `e` to the storage location it denotes, without copying the
    /// value: variables, field accesses, and indexing resolve to a [`Place`]
    /// the value already lives at (or can be addressed through).
    pub fn lower_place(&mut self, e: &LirExpr) -> Place {
        match &e.kind {
            LirExprKind::Var(var) => self.place_for_var(var),
            LirExprKind::Field { base, index } => {
                if matches!(base.tp, LirType::Slice(_)) && *index == 2 {
                    return self.lower_into_tmp(e);
                }
                let offset = field_offset(&base.tp, *index);
                let place = self.lower_place(base);
                place.add_offset(offset)
            }
            LirExprKind::Let(index, init, body) => {
                let place = self.new_local(*index, &init.tp);
                self.lower(init, place);
                self.lower_place(body)
            }
            LirExprKind::Seq(e1, e2) => {
                self.lower_into_tmp(e1);
                self.lower_place(e2)
            }
            LirExprKind::Deref(expr) => {
                let id = self.lower_into_tmp(expr).as_local_id().unwrap();
                Place::Ref {
                    local_id: id,
                    offset: 0,
                }
            }
            LirExprKind::Index(base, idx) if !matches!(idx.tp, LirType::Struct(_)) => {
                let elem_layout = e.tp.layout();
                match &base.tp {
                    LirType::Slice(_) => {
                        self.lower_into_tmp(base).load(self, bytecode::Type::UInt64)
                    }
                    LirType::Array(..) => self.lower_place(base).leave_addr(self),
                    _ => panic!(),
                }
                let idx_place = self.lower_into_tmp(idx);
                idx_place.load(self, bytecode::Type::UInt64);
                self.push_inst(Inst::PushInt(
                    elem_layout.size() as u64,
                    bytecode::Type::UInt64,
                ));
                self.push_inst(Inst::Binop(Binop::Mul, bytecode::Type::UInt64));
                self.push_inst(Inst::CapOffset);
                self.store_ptr()
            }
            _ => self.lower_into_tmp(e),
        }
    }

    /// Lowers `e`, storing its value into `dest`.
    pub fn lower(&mut self, e: &LirExpr, dest: Place) {
        match &e.kind {
            LirExprKind::Int(n) => {
                let tp = primitive_type(&e.tp);
                self.push_inst(Inst::PushInt(*n as u64, tp));
                dest.store(self);
            }
            LirExprKind::Float(n) => {
                let tp = primitive_type(&e.tp);
                self.push_inst(Inst::PushFloat(*n, tp));
                dest.store(self);
            }
            LirExprKind::Bool(b) => {
                self.push_inst(Inst::PushBool(*b));
                dest.store(self);
            }
            LirExprKind::Null => {
                self.push_inst(Inst::PushInt(0, bytecode::Type::UInt64));
                dest.store(self);
            }
            LirExprKind::IsNull(inner) => {
                let place = self.lower_into_tmp(inner);
                place.load(self, bytecode::Type::UInt64);
                self.push_inst(Inst::PushInt(0, bytecode::Type::UInt64));
                self.push_inst(Inst::Binop(Binop::Eq, bytecode::Type::UInt64));
                dest.store(self);
            }
            LirExprKind::Str(s) => {
                let bytes = s.as_bytes();
                for (i, b) in bytes.iter().enumerate() {
                    self.push_inst(Inst::PushInt(*b as u64, bytecode::Type::UInt8));
                    dest.add_offset(i as u32).store(self);
                }
                self.push_inst(Inst::PushInt(0, bytecode::Type::UInt8));
                dest.add_offset(bytes.len() as u32).store(self);
            }
            LirExprKind::Binop(op, e1, e2) => {
                let x = self.lower_into_tmp(e1);
                let y = self.lower_into_tmp(e2);
                let tp = primitive_type(&e1.tp);
                x.load(self, tp);
                y.load(self, tp);
                self.push_inst(Inst::Binop(*op, tp));
                dest.store(self);
            }
            LirExprKind::Unop(op, e1) => {
                let x = self.lower_into_tmp(e1);
                let tp = primitive_type(&e1.tp);
                x.load(self, tp);
                self.push_inst(Inst::Unop(*op, tp));
                dest.store(self);
            }
            LirExprKind::Let(index, init, body) => {
                let place = self.new_local(*index, &init.tp);
                self.lower(init, place);
                self.lower(body, dest);
            }
            LirExprKind::Var(var) => match var {
                LirVar::Local(index) => {
                    let layout = e.tp.layout();
                    let src = self.locals[*index].expect("local was bound");
                    src.copy_to(self, dest, &layout);
                }
                LirVar::Static(_) => {
                    let layout = e.tp.layout();
                    let src = self.place_for_var(var);
                    src.copy_to(self, dest, &layout);
                }
                LirVar::Fn(symbol) => {
                    self.push_inst(Inst::FnAddr(symbol.clone()));
                    dest.store(self);
                }
            },
            LirExprKind::Call { callee, args } => {
                self.lower_call_args(e, args, dest);
                self.push_inst(Inst::Call(callee.clone()));
                self.store_call_result(e, dest);
            }
            LirExprKind::CallDynamic { callee, args } => {
                self.lower_call_args(e, args, dest);
                self.lower_place(callee).load_ptr(self);
                let sig = match &callee.tp {
                    LirType::Fn(args, ret) => FuncSig {
                        args: args.iter().map(|tp| tp.layout()).collect(),
                        ret: ret.layout(),
                    },
                    _ => panic!("call through a non-function value"),
                };
                self.push_inst(Inst::CallDynamic(sig));
                self.store_call_result(e, dest);
            }
            LirExprKind::If(cond, th, el) => {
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
            LirExprKind::While(cond, body) => {
                let cond_block = self.new_block();
                let body_block = self.new_block();
                let next_block = self.new_block();

                self.terminate_current_block(Terminator::Jmp(cond_block));

                self.switch_to_block(cond_block);
                self.lower_into_tmp(cond).load(self, bytecode::Type::Bool);
                self.terminate_current_block(Terminator::Br(body_block, next_block));

                self.switch_to_block(body_block);
                self.lower(body, dest);
                self.terminate_current_block(Terminator::Jmp(cond_block));

                self.switch_to_block(next_block);
            }
            LirExprKind::Assign(lhs, rhs) => {
                let dest = self.lower_place(lhs);
                self.lower(rhs, dest);
            }
            LirExprKind::AddressOf(inner) => {
                self.lower_place(inner).leave_addr(self);
                dest.store(self);
            }
            LirExprKind::Deref(_) => {
                let layout = e.tp.layout();
                let src = self.lower_place(e);
                src.copy_to(self, dest, &layout);
            }
            LirExprKind::Seq(e1, e2) => {
                self.lower_into_tmp(e1);
                self.lower(e2, dest);
            }
            LirExprKind::Struct(exprs) => {
                let offsets = match e.tp.layout().fields {
                    bytecode::Fields::Struct { fields } => fields,
                    _ => panic!(),
                };
                for (i, expr) in exprs.iter().enumerate() {
                    self.lower(expr, dest.add_offset(offsets[i].0));
                }
            }
            LirExprKind::Field { base, index } => {
                if matches!(base.tp, LirType::Slice(_)) && *index == 2 {
                    self.push_inst(Inst::PushBool(true));
                    dest.store(self);
                    return;
                }
                let layout = e.tp.layout();
                let src = self.lower_place(e);
                src.copy_to(self, dest, &layout);
            }
            LirExprKind::Array(exprs) => {
                let elem_size = match e.tp.layout().fields {
                    bytecode::Fields::Array { stride } => stride.size(),
                    _ => panic!(),
                };
                let mut x = 0;
                for expr in exprs {
                    self.lower(expr, dest.add_offset(x));
                    x += elem_size as u32;
                }
            }
            LirExprKind::ArrayRepeat(expr, n) => {
                let elem_layout = match e.tp.layout().fields {
                    bytecode::Fields::Array { stride } => *stride,
                    _ => panic!(),
                };
                let elem_size = elem_layout.size();
                let src = self.lower_into_tmp(expr);
                let mut x = 0;
                for _ in 0..*n {
                    src.copy_to(self, dest.add_offset(x), &elem_layout);
                    x += elem_size as u32;
                }
            }
            LirExprKind::Index(base, idx) => {
                let is_range = matches!(idx.tp, LirType::Struct(_));
                let zero_start = matches!(
                    &idx.kind,
                    LirExprKind::Struct(fields)
                        if matches!(fields.first().map(|f| &f.kind), Some(LirExprKind::Int(0)))
                );
                let is_slice = matches!(base.tp, LirType::Slice(_));
                let (elem_tp, base_place) = match &base.tp {
                    LirType::Slice(elem) => (elem.as_ref(), self.lower_into_tmp(base)),
                    LirType::Array(_, elem) => (elem.as_ref(), self.lower_place(base)),
                    _ => panic!(),
                };
                let elem_layout = elem_tp.layout();
                let elem_size = elem_layout.size() as u64;
                let idx_place = self.lower_into_tmp(idx);

                if is_range {
                    if zero_start {
                        // new_start = base_start
                        if is_slice {
                            base_place.load(self, bytecode::Type::UInt64);
                        } else {
                            base_place.leave_addr(self);
                        }
                        dest.store(self);
                        // new_end = base_start + end * elem_size
                        if is_slice {
                            base_place.load(self, bytecode::Type::UInt64);
                        } else {
                            base_place.leave_addr(self);
                        }
                        idx_place.add_offset(8).load(self, bytecode::Type::UInt64);
                        self.push_inst(Inst::PushInt(elem_size, bytecode::Type::UInt64));
                        self.push_inst(Inst::Binop(Binop::Mul, bytecode::Type::UInt64));
                        self.push_inst(Inst::CapOffset);
                        dest.add_offset(8).store(self);
                    } else {
                        // new_start = base_start + start * elem_size
                        if is_slice {
                            base_place.load(self, bytecode::Type::UInt64);
                        } else {
                            base_place.leave_addr(self);
                        }
                        idx_place.load(self, bytecode::Type::UInt64);
                        self.push_inst(Inst::PushInt(elem_size, bytecode::Type::UInt64));
                        self.push_inst(Inst::Binop(Binop::Mul, bytecode::Type::UInt64));
                        self.push_inst(Inst::CapOffset);
                        dest.store(self);
                        // new_end = base_start + end * elem_size
                        if is_slice {
                            base_place.load(self, bytecode::Type::UInt64);
                        } else {
                            base_place.leave_addr(self);
                        }
                        idx_place.add_offset(8).load(self, bytecode::Type::UInt64);
                        self.push_inst(Inst::PushInt(elem_size, bytecode::Type::UInt64));
                        self.push_inst(Inst::Binop(Binop::Mul, bytecode::Type::UInt64));
                        self.push_inst(Inst::CapOffset);
                        dest.add_offset(8).store(self);
                    }
                } else {
                    if is_slice {
                        base_place.load(self, bytecode::Type::UInt64);
                    } else {
                        base_place.leave_addr(self);
                    }
                    idx_place.load(self, bytecode::Type::UInt64);
                    self.push_inst(Inst::PushInt(elem_size, bytecode::Type::UInt64));
                    self.push_inst(Inst::Binop(Binop::Mul, bytecode::Type::UInt64));
                    self.push_inst(Inst::CapOffset);
                    let place = self.store_ptr();
                    place.copy_to(self, dest, &elem_layout);
                }
            }
            LirExprKind::IndexAll(base) => match &base.tp {
                LirType::Array(n, elem) => {
                    let elem_size = elem.layout().size() as u64;
                    let base_place = self.lower_place(base);
                    base_place.leave_addr(self);
                    dest.store(self);
                    base_place.leave_addr(self);
                    self.push_inst(Inst::PushInt(*n as u64 * elem_size, bytecode::Type::UInt64));
                    self.push_inst(Inst::CapOffset);
                    dest.add_offset(8).store(self);
                }
                LirType::Slice(_) => self.lower(base, dest),
                LirType::Ref(inner) => match inner.as_ref() {
                    LirType::Array(n, elem) => {
                        let elem_size = elem.layout().size() as u64;
                        self.lower(base, dest);
                        dest.load(self, bytecode::Type::UInt64);
                        self.push_inst(Inst::PushInt(
                            *n as u64 * elem_size,
                            bytecode::Type::UInt64,
                        ));
                        self.push_inst(Inst::CapOffset);
                        dest.add_offset(8).store(self);
                    }
                    _ => panic!(),
                },
                _ => panic!(),
            },
            LirExprKind::Cast(expr) => {
                let from = primitive_type(&expr.tp);
                let to = primitive_type(&e.tp);
                let src = self.lower_into_tmp(expr);
                src.load(self, from);
                self.push_inst(Inst::Cast { from, to });
                dest.store(self);
            }
            LirExprKind::Switch {
                scrutinee,
                arms,
                default,
            } => {
                let scrut_place = self.lower_into_tmp(scrutinee);
                let next_block = self.new_block();
                for (i, (tag, body)) in arms.iter().enumerate() {
                    let arm_block = self.new_block();
                    let no_block = if i + 1 < arms.len() || default.is_some() {
                        self.new_block()
                    } else {
                        next_block
                    };
                    scrut_place.load(self, bytecode::Type::UInt64);
                    self.push_inst(Inst::PushInt(*tag as u64, bytecode::Type::UInt64));
                    self.push_inst(Inst::Binop(Binop::Eq, bytecode::Type::UInt64));
                    self.terminate_current_block(Terminator::Br(arm_block, no_block));

                    self.switch_to_block(arm_block);
                    self.lower(body, dest);
                    self.terminate_current_block(Terminator::Jmp(next_block));

                    self.switch_to_block(no_block);
                }
                if let Some(default) = default {
                    self.lower(default, dest);
                    self.terminate_current_block(Terminator::Jmp(next_block));
                }
                self.switch_to_block(next_block);
            }
        }
    }

    /// Lowers a call's arguments onto the stack, reserving the return slot
    /// for struct-returning calls.
    fn lower_call_args(&mut self, e: &LirExpr, args: &[LirExpr], dest: Place) {
        match e.tp.layout().abi() {
            bytecode::Abi::Unit | bytecode::Abi::Scalar(_) => (),
            bytecode::Abi::Struct => dest.leave_addr(self),
        };
        for arg in args {
            let layout = arg.tp.layout();
            let place = self.new_tmp_var_layout(layout.clone());
            self.lower(arg, place);
            match layout.abi() {
                bytecode::Abi::Unit => (),
                bytecode::Abi::Scalar(tp) => place.load(self, tp),
                bytecode::Abi::Struct => place.leave_addr(self),
            }
        }
    }

    /// Stores a call's return value into `dest` according to its ABI.
    fn store_call_result(&mut self, e: &LirExpr, dest: Place) {
        match e.tp.layout().abi() {
            bytecode::Abi::Unit => (),
            bytecode::Abi::Scalar(_) => dest.store(self),
            bytecode::Abi::Struct => (),
        };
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
        self.locals.clear();
        self.variables.clear();
    }

    /// Lowers the function's parameters and body, producing either a
    /// [`LoweringResult::Function`] or, for bodyless `extern` declarations,
    /// a [`LoweringResult::Extern`]. The builder is reset afterwards and can
    /// be reused for another function.
    pub fn compile(&mut self, func: &LirFn) -> LoweringResult {
        self.reset();
        let args: Vec<_> = func.params.iter().map(|p| p.tp.layout()).collect();
        let ret = func.ret.layout();
        let sig = FuncSig {
            args,
            ret: ret.clone(),
        };
        let Some(body) = &func.body else {
            return LoweringResult::Extern(sig);
        };

        for param in func.params.iter().rev() {
            let layout = param.tp.layout();
            match layout.abi() {
                bytecode::Abi::Unit => {
                    self.new_local(param.local, &param.tp);
                }
                bytecode::Abi::Scalar(_) => {
                    let place = self.new_local(param.local, &param.tp);
                    place.store(self);
                }
                bytecode::Abi::Struct => {
                    let place = self.store_ptr();
                    self.set_local(param.local, place);
                }
            }
        }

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
        }

        LoweringResult::Function(Func {
            blocks: std::mem::take(&mut self.blocks),
            variables: std::mem::take(&mut self.variables),
            sig,
            linkage: bytecode::Linkage::Export,
        })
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

    /// Allocates a slot for local `index` and records it.
    fn new_local(&mut self, index: usize, tp: &LirType) -> Place {
        let place = self.new_tmp_var_layout(tp.layout());
        self.set_local(index, place);
        place
    }

    fn set_local(&mut self, index: usize, place: Place) {
        if self.locals.len() <= index {
            self.locals.resize(index + 1, None);
        }
        self.locals[index] = Some(place);
    }

    /// Allocates an anonymous stack slot with an explicit layout.
    pub fn new_tmp_var_layout(&mut self, layout: bytecode::Layout) -> Place {
        let id = self.variables.len();
        self.variables.push(layout);
        Place::Local { id, offset: 0 }
    }

    /// Materializes the address of a resolved variable reference as a
    /// [`Place`]. Local bindings live in stack slots; globals and functions
    /// are addressed through `Inst::Global` / `Inst::FnAddr`.
    fn place_for_var(&mut self, var: &LirVar) -> Place {
        match var {
            LirVar::Local(index) => self.locals[*index].expect("local was bound"),
            LirVar::Static(symbol) => {
                self.push_inst(Inst::Global(symbol.clone()));
                self.store_ptr()
            }
            LirVar::Fn(symbol) => {
                self.push_inst(Inst::FnAddr(symbol.clone()));
                self.store_ptr()
            }
        }
    }

    fn terminate_current_block(&mut self, term: Terminator) {
        self.blocks[self.current_block].terminator = term;
    }
}

/// The byte offset of field `index` within values of type `tp`.
fn field_offset(tp: &LirType, index: usize) -> u32 {
    match tp.layout().fields {
        bytecode::Fields::Struct { fields } => fields[index].0,
        _ => panic!("field access on non-struct type"),
    }
}

/// The primitive machine type of a scalar LIR type.
fn primitive_type(tp: &LirType) -> bytecode::Type {
    match tp.layout().fields {
        bytecode::Fields::Primitive(tp) => tp,
        _ => panic!("expected a primitive type"),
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
