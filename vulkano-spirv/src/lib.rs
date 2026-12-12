#![feature(proc_macro_quote)]
use vulkano::shader::spirv::{Decoration, Spirv, Id, Instruction::{Constant, Decorate, MemberDecorate, Name, MemberName, TypeArray, TypeBool, TypeFloat, TypeInt, TypeVector, TypeMatrix, TypeStruct}};

fn name_from_id(spirv: &Spirv, id: Id) -> Option<&str> {
	spirv.id(id).names().iter().find_map(|instruction| if let Name{name, .. } = instruction { Some(name.as_str()) } else { None }) 
}

type Result<T,E=Box<dyn std::error::Error>> = std::result::Result<T, E>;

fn r#type(spirv: &Spirv, id: Id) -> Result<TokenStream> {
	Ok(match spirv.id(id).instruction() {
		TypeFloat{width: 16, ..} => quote!(f16),
		TypeFloat{width: 32, ..} => quote!(f32),
		TypeInt{width: 32, ..} => quote!(u32),
		TypeBool{..} => quote!(u32),
		&TypeVector{component_count, component_type, ..} => {
			let component_type = r#type(spirv, component_type)?;
			let component_count = TokenTree::Literal(Literal::usize_unsuffixed(component_count as usize));
			quote!([$component_type; $component_count])
		},
		&TypeMatrix{column_count, column_type, ..} => {
			let &TypeVector{component_count: row_count, component_type, ..} = spirv.id(column_type).instruction() else {unimplemented!("column type")};
			let row_count = match row_count { 3=>4, 4=>4, _=>unimplemented!("row count") };
			let [row_count, column_count] = [row_count, column_count].map(|v| TokenTree::Literal(Literal::usize_unsuffixed(v as usize)));
			let component_type = r#type(spirv, component_type)?;
			quote!([[$component_type; $row_count]; $column_count])
		},
		TypeStruct{..} => TokenTree::Ident(Ident::new(name_from_id(spirv, id).unwrap(), Span::call_site())).into(),
		_ => unimplemented!("Unimplemented type conversion (SPIR-V => Rust)")
	})
}

fn format(spirv: &Spirv, r#type: Id) -> TokenStream {
	fn format(spirv: &Spirv, r#type: Id, component_count: u32) -> TokenStream {
		fn format(r#type: &str, width: u32, component_count: u32) -> TokenStream {
			fn format(format: impl AsRef<str>) -> TokenStream {
				let format = TokenTree::Ident(Ident::new(format.as_ref(), Span::call_site()));
				quote!(#[format($format)])
			}
			let width = width.to_string();
			format(["R","G","B","A"][..component_count as usize].iter().map(|component| [component, width.as_str()].into_iter()).flatten().collect::<String>()+"_"+r#type)
		}
		let (r#type, width) = match spirv.id(r#type).instruction() { 
			&TypeInt{width, ..} => ("UINT", width), 
			&TypeFloat{width, ..} => ("SFLOAT", width), 
			_ => unimplemented!("type")
		};
		format(r#type, width, component_count)
	}
	if let &TypeVector{component_count, component_type, ..} = spirv.id(r#type).instruction() { format(spirv, component_type, component_count) } 
	else { format(spirv, r#type, 1) }
}

/// Byte offset of struct member `index` from its `Offset` decoration, if present.
fn member_offset(spirv: &Spirv, struct_id: Id, index: usize) -> Option<u32> {
	let member = spirv.id(struct_id).members().get(index)?;
	member.decorations().iter().find_map(|i| match i {
		MemberDecorate { decoration: Decoration::Offset { byte_offset }, .. } => Some(*byte_offset),
		_ => None,
	})
}

fn type_decoration_u32(spirv: &Spirv, id: Id, pick: impl Fn(&Decoration) -> Option<u32>) -> Option<u32> {
	spirv.id(id).decorations().iter().find_map(|i| match i {
		Decorate { decoration, .. } => pick(decoration),
		_ => None,
	})
}

fn align_up(value: usize, align: usize) -> usize {
	value.div_ceil(align.max(1)) * align.max(1)
}

/// `(size, align)` of a SPIR-V type under WGSL uniform/storage layout rules,
/// honouring `ArrayStride`/`MatrixStride` decorations when present.
fn type_size_align(spirv: &Spirv, id: Id) -> Result<(usize, usize)> {
	Ok(match spirv.id(id).instruction() {
		TypeFloat { width, .. } | TypeInt { width, .. } => {
			let s = (*width / 8) as usize;
			(s, s)
		},
		TypeBool { .. } => (4, 4),
		&TypeVector { component_count, component_type, .. } => {
			let (s, _) = type_size_align(spirv, component_type)?;
			let n = component_count as usize;
			(n * s, if n == 2 { 2 * s } else { 4 * s })
		},
		&TypeMatrix { column_count, column_type, .. } => {
			let (col_size, col_align) = type_size_align(spirv, column_type)?;
			let stride = type_decoration_u32(spirv, id, |d| match d {
				Decoration::MatrixStride { matrix_stride } => Some(*matrix_stride),
				_ => None,
			}).map(|s| s as usize).unwrap_or_else(|| align_up(col_size, col_align));
			let cols = column_count as usize;
			(stride * (cols - 1) + col_size, col_align)
		},
		&TypeArray { element_type, length, .. } => {
			let (elem_size, elem_align) = type_size_align(spirv, element_type)?;
			let stride = type_decoration_u32(spirv, id, |d| match d {
				Decoration::ArrayStride { array_stride } => Some(*array_stride),
				_ => None,
			}).map(|s| s as usize).unwrap_or_else(|| align_up(elem_size, elem_align));
			let count = match spirv.id(length).instruction() {
				Constant { value, .. } => value.first().copied().unwrap_or(0) as usize,
				other => return Err(format!("array length is not a constant: {other:?}").into()),
			};
			(stride * (count - 1) + elem_size, stride.max(elem_align))
		},
		TypeStruct { member_types, .. } => {
			// Nested struct: size from member offsets when decorated, else sequential packing.
			let mut offsets = Vec::with_capacity(member_types.len());
			let mut cursor = 0usize;
			let mut max_align = 1usize;
			for (i, &mt) in member_types.iter().enumerate() {
				let (size, align) = type_size_align(spirv, mt)?;
				max_align = max_align.max(align);
				let off = member_offset(spirv, id, i).map(|o| o as usize).unwrap_or_else(|| align_up(cursor, align));
				offsets.push(off);
				cursor = off + size;
			}
			(align_up(cursor, max_align), max_align)
		},
		other => return Err(format!("unsupported SPIR-V type for layout computation: {other:?}").into()),
	})
}

/// Member byte offsets + total size for a struct, when every member carries
/// an `Offset` decoration (uniform/storage blocks emitted by naga). Returns
/// `None` for structs without decorations (e.g. vertex inputs), where the
/// old unpadded emission is layout-correct by construction.
fn struct_layout(spirv: &Spirv, struct_id: Id, member_types: &[Id]) -> Option<(Vec<u32>, usize)> {
	let mut offsets = Vec::with_capacity(member_types.len());
	for i in 0..member_types.len() {
		offsets.push(member_offset(spirv, struct_id, i)?);
	}
	let mut max_align = 1usize;
	let mut end = 0usize;
	for (&mt, &off) in member_types.iter().zip(&offsets) {
		let (size, align) = type_size_align(spirv, mt).ok()?;
		max_align = max_align.max(align);
		end = end.max(off as usize + size);
	}
	Some((offsets, align_up(end, max_align)))
}

struct MacroInput(syn::Ident);
impl syn::parse::Parse for MacroInput { 
	fn parse(input: syn::parse::ParseStream<'_>) -> syn::Result<Self> { 
		Ok(Self(input.parse::<syn::Ident>()?)) 
	}
}

use proc_macro::{TokenTree, TokenStream, Ident, Literal, Span, quote};

#[proc_macro] pub fn shader(input: TokenStream) -> TokenStream { 
	shader_proc(syn::parse_macro_input!(input as MacroInput)).unwrap() 
}

fn shader_proc(MacroInput(name): MacroInput) -> Result<TokenStream> {
	let ref spirv = Spirv::new(bytemuck::cast_slice(&std::fs::read(&std::path::Path::new(&std::env::var("OUT_DIR")?).join(name.to_string()+".spv"))?))?;
	let mut struct_names = vec![];
	let structs = TokenStream::from_iter(spirv.types().iter().filter_map(|spirv_struct| {
		let TypeStruct{result_id: struct_id, member_types} = spirv_struct else { return None; };
		let struct_name = name_from_id(spirv, *struct_id)?;
		struct_names.push(struct_name);
		// Layout-correct emission: when the SPIR-V carries member `Offset`
		// decorations (uniform/storage blocks), insert explicit padding so
		// the Rust #[repr(C)] layout matches the shader layout byte for
		// byte — plain [f32; N] arrays pack at 4-byte alignment and would
		// silently shift vec4-class fields. Structs without decorations
		// (vertex inputs) keep the unpadded emission.
		let layout = struct_layout(spirv, *struct_id, member_types);
		let mut cursor = 0usize;
		let mut members = TokenStream::new();
		for (i, (&member_type, field)) in member_types.iter().zip(spirv.id(*struct_id).members()).enumerate() {
			if let Some((offsets, _)) = &layout {
				let off = offsets[i] as usize;
				if off > cursor {
					let pad = TokenTree::Ident(Ident::new(&format!("_spv_pad{i}"), Span::call_site()));
					let gap = TokenTree::Literal(Literal::usize_unsuffixed(off - cursor));
					members.extend(quote!(pub $pad: [u8; $gap],));
				}
			}
			let format = (struct_name == "Vertex").then(|| format(spirv, member_type));
			let member_name = field.names().iter().find_map(|instruction| {
				let MemberName { name, .. } = instruction else { return None };
				Some(TokenTree::Ident(Ident::new(name, Span::call_site())))
			}).unwrap();
			let member_ty = r#type(spirv, member_type).unwrap();
			members.extend(quote!($format pub $member_name: $member_ty,));
			if let Some((offsets, _)) = &layout {
				cursor = offsets[i] as usize + type_size_align(spirv, member_type).unwrap().0;
			}
		}
		let mut tail = TokenStream::new();
		if let Some((_, total)) = &layout {
			if *total > cursor {
				let gap = TokenTree::Literal(Literal::usize_unsuffixed(total - cursor));
				tail.extend(quote!(pub _spv_pad_tail: [u8; $gap],));
			}
		}
		let members = quote!{$members $tail};
		let vertex = (struct_name == "Vertex").then_some(quote!(vulkano::pipeline::graphics::vertex_input::Vertex));
		let struct_ident = TokenTree::Ident(Ident::new(struct_name, Span::call_site()));
		let size_assert = layout.as_ref().map(|(_, total)| {
			let total = TokenTree::Literal(Literal::usize_unsuffixed(*total));
			let name = struct_ident.clone();
			quote!{
				const _: () = assert!(std::mem::size_of::<$name>() == $total);
			}
		});
		// bytemuck::Pod => vulkano::buffer::subbuffer::BufferContents
		//Some(quote!{#[repr(C)]#[derive(Clone,Copy,self::bytemuck::Zeroable,self::bytemuck::Pod,$vertex)] pub struct $struct_name { $members }})
		Some(quote!{#[repr(C)]#[derive(Clone,Copy,Default,vulkano::buffer::subbuffer::BufferContents,$vertex)] pub struct $struct_ident { $members } $size_assert})
	}));
	let uniforms = TokenTree::Ident(Ident::new("Uniforms", Span::call_site()));
	let empty = TokenTree::Ident(Ident::new("empty", Span::call_site()));
	let maybe_define_empty_uniforms_if_not_defined = (!struct_names.contains(&"Uniforms")).then_some(quote!{
		#[repr(C)]#[derive(Clone,Copy,bytemuck::AnyBitPattern)] pub struct $uniforms(u8);
		impl $uniforms { pub fn $empty() -> Self { Self(0) } }
	});
	let vertex = TokenTree::Ident(Ident::new("Vertex", Span::call_site()));
	let maybe_define_empty_vertex_if_not_defined = (!struct_names.contains(&"Vertex")).then_some(quote!{
		#[repr(C)]#[derive(Clone,Copy,bytemuck::AnyBitPattern,vulkano::pipeline::graphics::vertex_input::Vertex)] pub struct $vertex {}
	});
	Ok(quote!{$maybe_define_empty_uniforms_if_not_defined $maybe_define_empty_vertex_if_not_defined $structs})
}
