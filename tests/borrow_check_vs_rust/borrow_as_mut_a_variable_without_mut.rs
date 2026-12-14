// The Rust twin of borrow_as_mut_a_variable_without_mut.vx.
fn main() {
    let v: Vec<i64> = Vec::new();
    v.push(1);
}
