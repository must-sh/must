//! Native code generation via Cranelift.
//!
//! [`compile`] turns a [`bytecode::Prog`] into a Cranelift object file for
//! x86_64 Linux. The [`Lowerer`] maintains a shadow value stack that mirrors
//! the one implied by the bytecode instructions, maps function names to
//! [`FuncId`]s, and emits one Cranelift function per bytecode function.

use std::collections::HashMap;

use cranelift_codegen::{
    ir::{
        self, AbiParam, ArgumentPurpose, InstBuilder, MemFlags, Signature, StackSlotData,
        condcodes::{FloatCC, IntCC},
        types,
    },
    isa,
    settings::{self, Configurable},
};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift_module::{DataId, FuncId, Linkage, Module};
use cranelift_object::{ObjectModule, ObjectProduct};

use crate::{bytecode, eval};

impl bytecode::Type {
    /// Maps a bytecode primitive type to its Cranelift IR type.
    pub fn as_cranelift_tp(self) -> ir::Type {
        match self {
            bytecode::Type::Bool => types::I8,

            bytecode::Type::Int128 => types::I128,
            bytecode::Type::Int64 => types::I64,
            bytecode::Type::Int32 => types::I32,
            bytecode::Type::Int16 => types::I16,
            bytecode::Type::Int8 => types::I8,

            bytecode::Type::UInt128 => types::I128,
            bytecode::Type::UInt64 => types::I64,
            bytecode::Type::UInt32 => types::I32,
            bytecode::Type::UInt16 => types::I16,
            bytecode::Type::UInt8 => types::I8,

            bytecode::Type::Float16 => types::F16,
            bytecode::Type::Float32 => types::F32,
            bytecode::Type::Float64 => types::F64,
            bytecode::Type::Float128 => types::F128,
        }
    }
}

/// Compiles a lowered program into a relocatable object file.
///
/// When `print` is set, the Cranelift IR of each function is dumped to stdout
/// (useful for debugging codegen).
pub fn compile(prog: bytecode::Prog, print: bool) -> ObjectProduct {
    let mut settings_builder = settings::builder();
    settings_builder.set("opt_level", "speed").unwrap();
    settings_builder
        .set("enable_llvm_abi_extensions", "true")
        .unwrap();
    let flags = settings::Flags::new(settings_builder);
    let isa = isa::lookup_by_name("x86_64-linux-elf")
        .unwrap()
        .finish(flags)
        .unwrap();

    let module_builder = cranelift_object::ObjectBuilder::new(
        isa,
        "output",
        cranelift_module::default_libcall_names(),
    )
    .unwrap();

    let module = ObjectModule::new(module_builder);

    let mut lowerer = Lowerer::new(module, print);

    for (name, f) in &prog.funcs {
        lowerer.declare_fn(name.clone(), &f.sig, Linkage::Export);
    }

    for (name, sig) in &prog.externs {
        lowerer.declare_fn(name.clone(), sig, Linkage::Import);
    }

    for (name, (val, is_mut)) in &prog.statics {
        lowerer.define_global(name.clone(), *is_mut, val, Linkage::Export);
    }

    for (name, f) in prog.funcs {
        lowerer.define_fn(name, f);
    }

    lowerer.finish()
}

/// State for emitting one object file: the module under construction plus
/// name-to-id maps for functions and globals.
struct Lowerer {
    m: ObjectModule,
    fn_map: HashMap<String, FuncId>,
    fn_sigs: HashMap<FuncId, Signature>,
    print: bool,
    global_map: HashMap<String, DataId>,
}

impl Lowerer {
    fn new(m: ObjectModule, print: bool) -> Self {
        Self {
            m,
            fn_map: HashMap::new(),
            fn_sigs: HashMap::new(),
            global_map: HashMap::new(),
            print,
        }
    }

    fn finish(self) -> ObjectProduct {
        self.m.finish()
    }

    /// Declares a function (exported if defined here, imported if `extern`)
    /// and remembers its id and signature.
    fn declare_fn(&mut self, name: String, f: &bytecode::FuncSig, linkage: Linkage) {
        let sig = self.make_sig(f);
        let id = self.m.declare_function(&name, linkage, &sig).unwrap();
        self.fn_map.insert(name, id);
        self.fn_sigs.insert(id, sig);
    }

    /// Defines a global variable with statically evaluated contents.
    fn define_global(&mut self, name: String, is_mut: bool, val: &eval::Value, linkage: Linkage) {
        let id = self.m.declare_data(&name, linkage, is_mut, false).unwrap();
        self.global_map.insert(name, id);
        let mut data_desc = cranelift_module::DataDescription::new();
        data_desc.define(val.as_bytes());
        self.m.define_data(id, &data_desc).unwrap();
    }

    /// Builds a Cranelift signature from a bytecode [`bytecode::FuncSig`],
    /// following the SysV-style rules encoded in [`bytecode::Abi`]: scalar
    /// args/returns go in registers, large struct returns via a hidden
    /// sret pointer parameter.
    fn make_sig(&mut self, f: &bytecode::FuncSig) -> Signature {
        let mut sig = self.m.make_signature();

        match f.ret.abi() {
            bytecode::Abi::Scalar(tp) => sig.returns.push(AbiParam::new(tp.as_cranelift_tp())),
            bytecode::Abi::Struct => sig.params.push(AbiParam::special(
                bytecode::Type::UInt64.as_cranelift_tp(),
                ArgumentPurpose::StructReturn,
            )),
            bytecode::Abi::Unit => (),
        };

        for arg in &f.args {
            match arg.abi() {
                bytecode::Abi::Scalar(tp) => sig.params.push(AbiParam::new(tp.as_cranelift_tp())),
                bytecode::Abi::Struct => sig
                    .params
                    .push(AbiParam::new(bytecode::Type::UInt64.as_cranelift_tp())),
                bytecode::Abi::Unit => (),
            };
        }
        sig
    }

    /// Emits the body of one function: creates a stack slot per bytecode
    /// variable, then interprets the bytecode instructions into Cranelift IR,
    /// block by block.
    fn define_fn(&mut self, name: String, f: bytecode::Func) {
        let func = self.get_func_id(&name);

        let mut ctx = self.m.make_context();
        let mut fn_ctx = FunctionBuilderContext::new();

        ctx.func.signature = self
            .m
            .declarations()
            .get_function_decl(func)
            .signature
            .clone();

        let mut b = FunctionBuilder::new(&mut ctx.func, &mut fn_ctx);

        let blocks: HashMap<_, _> = (0..f.blocks.len())
            .map(|id| (id, b.create_block()))
            .collect();

        let entry_block = *blocks.get(&0).unwrap();
        b.append_block_params_for_function_params(entry_block);

        let mut variable_map = HashMap::new();

        for (id, lt) in f.variables.iter().enumerate() {
            let ss = b.create_sized_stack_slot(StackSlotData::new(
                cranelift_codegen::ir::StackSlotKind::ExplicitSlot,
                lt.size() as u32,
                lt.align().ilog2() as u8,
            ));
            variable_map.insert(id, ss);
        }

        // Shadow of the bytecode virtual stack; values live for the whole
        // function and terminators only ever pop what they need.
        let mut stack = vec![];
        let fn_args = b.block_params(entry_block);

        for arg in fn_args {
            stack.push(*arg);
        }

        for (id, blk) in f.blocks.into_iter().enumerate() {
            let block = *blocks.get(&id).unwrap();
            b.switch_to_block(block);
            for inst in blk.insts {
                match inst {
                    bytecode::Inst::PushInt(n, tp) => {
                        let v = match tp {
                            bytecode::Type::Int128 | bytecode::Type::UInt128 => {
                                b.ins().iconst(types::I128, n as i64)
                            }
                            bytecode::Type::Int64 | bytecode::Type::UInt64 => {
                                b.ins().iconst(types::I64, n as i64)
                            }
                            bytecode::Type::Int32 | bytecode::Type::UInt32 => {
                                b.ins().iconst(types::I32, n as i64)
                            }
                            bytecode::Type::Int16 | bytecode::Type::UInt16 => {
                                b.ins().iconst(types::I16, n as i64)
                            }
                            bytecode::Type::Bool | bytecode::Type::Int8 | bytecode::Type::UInt8 => {
                                b.ins().iconst(types::I8, n as i64)
                            }
                            bytecode::Type::Float16 => unimplemented!(),
                            bytecode::Type::Float32 => b.ins().f32const(n as f32),
                            bytecode::Type::Float64 => b.ins().f64const(n as f64),
                            bytecode::Type::Float128 => unimplemented!(),
                        };
                        stack.push(v);
                    }
                    bytecode::Inst::PushFloat(n, tp) => {
                        let v = match tp {
                            bytecode::Type::Float16 => unimplemented!(),
                            bytecode::Type::Float32 => b.ins().f32const(n as f32),
                            bytecode::Type::Float64 => b.ins().f64const(n),
                            bytecode::Type::Float128 => unimplemented!(),
                            _ => unreachable!("{:?}", tp),
                        };
                        stack.push(v);
                    }
                    bytecode::Inst::PushBool(n) => {
                        let v = b.ins().iconst(types::I8, n as i64);
                        stack.push(v);
                    }
                    bytecode::Inst::Binop(binop, tp) => {
                        use crate::common::Binop::*;
                        let v2 = stack.pop().unwrap();
                        let v1 = stack.pop().unwrap();
                        let val = match tp {
                            bytecode::Type::Int128
                            | bytecode::Type::Int64
                            | bytecode::Type::Int32
                            | bytecode::Type::Int16
                            | bytecode::Type::Int8
                            | bytecode::Type::Bool => match binop {
                                Add => b.ins().iadd(v1, v2),
                                Sub => b.ins().isub(v1, v2),
                                Mul => b.ins().imul(v1, v2),
                                Div => b.ins().sdiv(v1, v2),
                                Mod => b.ins().srem(v1, v2),
                                Eq => b.ins().icmp(IntCC::Equal, v1, v2),
                                Lt => b.ins().icmp(IntCC::SignedLessThan, v1, v2),
                                Gt => b.ins().icmp(IntCC::SignedGreaterThan, v1, v2),
                                Le => b.ins().icmp(IntCC::SignedLessThanOrEqual, v1, v2),
                                Ge => b.ins().icmp(IntCC::SignedGreaterThanOrEqual, v1, v2),
                                NEq => b.ins().icmp(IntCC::NotEqual, v1, v2),
                                And => b.ins().band(v1, v2),
                                Or => b.ins().bor(v1, v2),
                            },
                            bytecode::Type::UInt128
                            | bytecode::Type::UInt64
                            | bytecode::Type::UInt32
                            | bytecode::Type::UInt16
                            | bytecode::Type::UInt8 => match binop {
                                Add => b.ins().iadd(v1, v2),
                                Sub => b.ins().isub(v1, v2),
                                Mul => b.ins().imul(v1, v2),
                                Div => b.ins().udiv(v1, v2),
                                Mod => b.ins().urem(v1, v2),
                                Eq => b.ins().icmp(IntCC::Equal, v1, v2),
                                Lt => b.ins().icmp(IntCC::UnsignedLessThan, v1, v2),
                                Gt => b.ins().icmp(IntCC::UnsignedGreaterThan, v1, v2),
                                Le => b.ins().icmp(IntCC::UnsignedLessThanOrEqual, v1, v2),
                                Ge => b.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, v1, v2),
                                NEq => b.ins().icmp(IntCC::NotEqual, v1, v2),
                                And => b.ins().band(v1, v2),
                                Or => b.ins().bor(v1, v2),
                            },
                            bytecode::Type::Float16
                            | bytecode::Type::Float32
                            | bytecode::Type::Float64
                            | bytecode::Type::Float128 => match binop {
                                Add => b.ins().fadd(v1, v2),
                                Sub => b.ins().fsub(v1, v2),
                                Mul => b.ins().fmul(v1, v2),
                                Div => b.ins().fdiv(v1, v2),
                                Mod => panic!(),
                                Eq => b.ins().fcmp(FloatCC::Equal, v1, v2),
                                Lt => b.ins().fcmp(FloatCC::LessThan, v1, v2),
                                Gt => b.ins().fcmp(FloatCC::GreaterThan, v1, v2),
                                Le => b.ins().fcmp(FloatCC::LessThanOrEqual, v1, v2),
                                Ge => b.ins().fcmp(FloatCC::GreaterThanOrEqual, v1, v2),
                                NEq => b.ins().fcmp(FloatCC::NotEqual, v1, v2),
                                And => b.ins().band(v1, v2),
                                Or => b.ins().bor(v1, v2),
                            },
                        };
                        stack.push(val)
                    }
                    bytecode::Inst::Unop(unop, tp) => {
                        use crate::common::Unop::*;
                        let v1 = stack.pop().unwrap();
                        let val = match (unop, tp) {
                            (Not, _) => b.ins().bnot(v1),
                            (
                                Neg,
                                bytecode::Type::Float16
                                | bytecode::Type::Float32
                                | bytecode::Type::Float64
                                | bytecode::Type::Float128,
                            ) => b.ins().fneg(v1),
                            (Neg, _) => b.ins().ineg(v1),
                        };
                        stack.push(val)
                    }
                    bytecode::Inst::Set { id, offset } => {
                        let ss = variable_map.get(&id).unwrap();
                        let val = stack.pop().unwrap();
                        b.ins().stack_store(val, *ss, offset as i32);
                    }
                    bytecode::Inst::Get { id, offset, tp } => {
                        let ss = variable_map.get(&id).unwrap();
                        let val = b.ins().stack_load(tp.as_cranelift_tp(), *ss, offset as i32);
                        stack.push(val);
                    }
                    bytecode::Inst::LocalAddr { id, offset } => {
                        let ss = variable_map.get(&id).unwrap();
                        let v = b.ins().stack_addr(types::I64, *ss, offset as i32);
                        stack.push(v);
                    }
                    bytecode::Inst::Load { offset, tp } => {
                        let ptr = stack.pop().unwrap();
                        let val =
                            b.ins()
                                .load(tp.as_cranelift_tp(), MemFlags::new(), ptr, offset as i32);
                        stack.push(val);
                    }
                    bytecode::Inst::Store { offset } => {
                        let ptr = stack.pop().unwrap();
                        let val = stack.pop().unwrap();
                        b.ins().store(MemFlags::new(), val, ptr, offset as i32);
                    }
                    bytecode::Inst::CapOffset => {
                        let ptr = stack.pop().unwrap();
                        let val = stack.pop().unwrap();
                        let res = b.ins().iadd(ptr, val);
                        stack.push(res);
                    }
                    bytecode::Inst::Drop => {
                        stack.pop().unwrap();
                    }
                    bytecode::Inst::Call(name) => {
                        let func_id = self.get_func_id(&name);
                        let f = self.m.declare_func_in_func(func_id, b.func);
                        let n = self.get_func_sig(func_id).params.len();
                        let mut args = vec![];
                        for _ in 0..n {
                            let val = stack.pop().unwrap();
                            args.push(val);
                        }

                        args.reverse();

                        let res = b.ins().call(f, &args);
                        for v in b.inst_results(res) {
                            stack.push(*v)
                        }
                    }
                    bytecode::Inst::MemCopy { size, align } => {
                        let src = stack.pop().unwrap();
                        let dest = stack.pop().unwrap();
                        let config = self.m.target_config();
                        let align = align.ilog2() as u8;
                        b.emit_small_memory_copy(
                            config,
                            dest,
                            src,
                            size as u64,
                            align,
                            align,
                            true,
                            MemFlags::new(),
                        );
                    }
                    bytecode::Inst::Dup => {
                        let v = stack.last().unwrap();
                        stack.push(*v);
                    }
                    bytecode::Inst::CallDynamic(sig) => {
                        let sig = self.make_sig(&sig);
                        let f = stack.pop().unwrap();
                        let n = sig.params.len();
                        let sig_ref = b.import_signature(sig);
                        let mut args = vec![];
                        for _ in 0..n {
                            let val = stack.pop().unwrap();
                            args.push(val);
                        }

                        args.reverse();

                        let res = b.ins().call_indirect(sig_ref, f, &args);
                        for v in b.inst_results(res) {
                            stack.push(*v)
                        }
                    }
                    bytecode::Inst::FnAddr(name) => {
                        let func_id = self.get_func_id(&name);
                        let f = self.m.declare_func_in_func(func_id, b.func);
                        let v = b.ins().func_addr(types::I64, f);
                        stack.push(v)
                    }
                    bytecode::Inst::Global(name) => {
                        let global_id = self.get_global_id(&name);
                        let gv = self.m.declare_data_in_func(global_id, b.func);
                        let v = b.ins().global_value(types::I64, gv);
                        stack.push(v);
                    }
                };
            }

            match blk.terminator {
                bytecode::Terminator::Jmp(n) => {
                    let blk = *blocks.get(&n).unwrap();
                    b.ins().jump(blk, &[]);
                }
                bytecode::Terminator::Br(th, el) => {
                    let blk_th = *blocks.get(&th).unwrap();
                    let blk_el = *blocks.get(&el).unwrap();
                    let cond = stack.pop().unwrap();
                    b.ins().brif(cond, blk_th, &[], blk_el, &[]);
                }
                bytecode::Terminator::Ret => {
                    let n = self.get_func_sig(func).returns.len();
                    let mut rets = vec![];
                    for _ in 0..n {
                        let val = stack.pop().unwrap();
                        rets.push(val);
                    }
                    rets.reverse();
                    b.ins().return_(&rets);
                }
            };
        }
        b.seal_all_blocks();
        b.finalize();

        self.m.define_function(func, &mut ctx).unwrap();

        if self.print {
            println!("{:?}", name);
            println!("{}", ctx.func);
        }
    }

    /// Looks up a declared function by name.
    ///
    /// # Panics
    ///
    /// Panics if the name was never declared.
    fn get_func_id(&self, name: &str) -> FuncId {
        match self.fn_map.get(name) {
            Some(f) => *f,
            None => panic!("{name}"),
        }
    }

    /// The Cranelift signature of a declared function.
    fn get_func_sig(&self, id: FuncId) -> &Signature {
        self.fn_sigs.get(&id).unwrap()
    }

    /// Looks up a defined global by name.
    ///
    /// # Panics
    ///
    /// Panics if the name was never defined.
    fn get_global_id(&self, name: &str) -> cranelift_module::DataId {
        match self.global_map.get(name) {
            Some(f) => *f,
            None => panic!("{name}"),
        }
    }
}
