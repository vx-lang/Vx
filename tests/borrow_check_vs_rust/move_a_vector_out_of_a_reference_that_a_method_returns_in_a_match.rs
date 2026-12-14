// The Rust twin of move_a_vector_out_of_a_reference_that_a_method_returns_in_a_match.vx.
struct Value {
    items: Vec<i64>,
}

impl Value {
    fn as_array(&self) -> Option<&Vec<i64>> {
        Some(&self.items)
    }
}

fn foo(val: Value) -> usize {
    let original: Vec<i64> = match val.as_array() {
        Some(array) => *array,
        None => Vec::new(),
    };
    original.len()
}

fn main() {
    println!("{}", foo(Value { items: Vec::new() }));
}
