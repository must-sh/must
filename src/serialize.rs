//! Serialization of evaluated static values into bytes and relocations.
//!
//! This is the only place where static values are turned into raw bytes.

use crate::{bytecode, eval, lir};

/// Serializes a typed static value into bytes and relocations.
pub fn serialize_static(value: &eval::Value) -> bytecode::StaticData {
    let mut serializer = Serializer {
        bytes: vec![0u8; value.tp.size()],
        relocs: Vec::new(),
    };
    serializer.write_value(value, 0);
    bytecode::StaticData {
        bytes: serializer.bytes,
        relocs: serializer.relocs,
        align: value.tp.align(),
        display: value.to_string(),
    }
}

struct Serializer {
    bytes: Vec<u8>,
    relocs: Vec<bytecode::Reloc>,
}

impl Serializer {
    fn write_value(&mut self, value: &eval::Value, offset: usize) {
        match &value.kind {
            eval::ValueKind::Int(v) => self.write_int(*v as u128, value.tp.size(), offset),
            eval::ValueKind::UInt(v) => self.write_int(*v, value.tp.size(), offset),
            eval::ValueKind::Float(v) => self.write_float(*v, &value.tp, offset),
            eval::ValueKind::Bool(b) => self.bytes[offset] = *b as u8,
            eval::ValueKind::Unit => {}
            eval::ValueKind::Struct(values) => {
                let offsets = match value.tp.layout().fields {
                    bytecode::Fields::Struct { fields } => fields,
                    _ => unreachable!("struct layout is not a struct"),
                };
                for (i, value) in values.iter().enumerate() {
                    self.write_value(value, offset + offsets[i].0 as usize);
                }
            }
            eval::ValueKind::Array(values) => {
                let lir::LirType::Array(_, elem_tp) = &value.tp else {
                    unreachable!("array value with non-array type")
                };
                let stride = elem_tp.size();
                for (i, value) in values.iter().enumerate() {
                    self.write_value(value, offset + i * stride);
                }
            }
            eval::ValueKind::Slice { ptr, byte_len } => {
                self.write_pointer(ptr, offset);
                let end = eval::pointer_add_bytes(ptr, *byte_len);
                self.write_pointer(&end, offset + 8);
            }
            eval::ValueKind::Ptr(ptr) => self.write_pointer(ptr, offset),
            eval::ValueKind::Fn(symbol) => {
                self.relocs.push(bytecode::Reloc {
                    offset,
                    symbol: symbol.clone(),
                    addend: 0,
                });
            }
        }
    }

    fn write_pointer(&mut self, ptr: &eval::Pointer, offset: usize) {
        match ptr {
            eval::Pointer::Null => {}
            eval::Pointer::Static {
                symbol,
                offset: ptr_offset,
                ..
            } => {
                self.relocs.push(bytecode::Reloc {
                    offset,
                    symbol: symbol.clone(),
                    addend: *ptr_offset as i64,
                });
            }
            eval::Pointer::Local { .. } => {
                unreachable!("type checker rejected an escaping local pointer")
            }
        }
    }

    fn write_int(&mut self, bits: u128, size: usize, offset: usize) {
        let bytes = bits.to_le_bytes();
        self.bytes[offset..offset + size].copy_from_slice(&bytes[..size]);
    }

    fn write_float(&mut self, value: f64, tp: &lir::LirType, offset: usize) {
        match tp {
            lir::LirType::Prim(bytecode::Type::Float32) => {
                self.bytes[offset..offset + 4].copy_from_slice(&(value as f32).to_le_bytes());
            }
            lir::LirType::Prim(bytecode::Type::Float64) => {
                self.bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
            }
            _ => unreachable!("float value with non-float type"),
        }
    }
}
